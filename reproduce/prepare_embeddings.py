#!/usr/bin/env python
"""Build the embedding cache of one benchmark dataset.

The cache ``<out-dir>/<key>_precomputed.pt`` holds the tabular features, the
labels, the text and/or image embeddings and the 60/20/20 split used in the
paper. Tabular preprocessing is reproduced exactly; embeddings are recomputed
with the encoders of the paper: the ``[CLS]`` token of ELECTRA-base for texts
and the pooled features of a ResNet-50 for images (``--image-encoder dinov2``
uses DINOv2 ViT-B/14 instead). As in the pipeline of the paper, texts are
encoded in batches of 64 without an attention mask (``--mask-padding`` masks
the padding) and the vectors are mapped to 192-d by untrained linear layers
(``--embed-dim 0`` keeps the encoder dimension).

The layers of the paper were drawn from an unseeded generator.
``paper_projections.npz`` holds the ones recovered from the caches of the
paper, so the rebuilt caches of Cloth, Airbnb, Salary and PetFinder match them
up to floating-point error (``--projection seeded`` draws new ones instead).
CBIS-DDSM always gets a new layer: the cache of the paper holds no image
information for it.

Usage::

    python reproduce/prepare_embeddings.py --dataset cloth --data-dir data --out-dir data/cache
    python reproduce/prepare_embeddings.py --dataset all --data-dir data --out-dir data/cache
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from benchmark_datasets import LOADERS, RawDataset, load_raw_dataset, split_indices
from encoders import (IMAGE_ENCODER, IMAGE_ENCODERS, ImageEncoder, TextEncoder, build_image_transform, paper_projection,
                      project, random_projection)

PROJECTION_SEED_OFFSETS = {"text": 0, "image": 1}  # one random layer per modality
DEFAULT_TEXT_BATCH_SIZE = 64


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="all or a comma-separated list of: " + ", ".join(LOADERS))
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with the raw datasets (see download_data.py)")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for <key>_precomputed.pt files")
    parser.add_argument("--embed-dim", type=int, default=192,
                        help="dimension after the untrained linear projection; 0 keeps the encoder dimension")
    parser.add_argument("--projection", choices=("paper", "seeded"), default="paper",
                        help="paper: the untrained layers behind the caches of the paper where available (default); "
                             "seeded: new layers drawn from a fixed seed")
    parser.add_argument("--image-encoder", choices=IMAGE_ENCODERS, default=IMAGE_ENCODER,
                        help="resnet50 (default, the encoder of the paper's caches) or dinov2")
    parser.add_argument("--mask-padding", action="store_true",
                        help="mask padding tokens when encoding texts (the pipeline of the paper did not)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the random projections")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--text-batch-size", type=int, default=DEFAULT_TEXT_BATCH_SIZE)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--skip-existing", action="store_true", help="do not rebuild caches that already exist")
    return parser.parse_args(argv)


def projection_for(dataset: str, modality: str, encoder_dim: int, args: argparse.Namespace) -> Tuple[nn.Linear, str]:
    """The untrained layer that maps ``encoder_dim`` vectors to ``--embed-dim`` and a description of it.

    The layer of the paper is used for a modality only when its encoder outputs
    are built exactly as in the paper.
    """
    as_in_paper = (not args.mask_padding and args.text_batch_size == DEFAULT_TEXT_BATCH_SIZE) if modality == "text" \
        else args.image_encoder == IMAGE_ENCODER
    if args.projection == "paper" and as_in_paper:
        layer = paper_projection(dataset, modality, args.embed_dim)
        if layer is not None and layer.in_features == encoder_dim:
            return layer, "the untrained layer of the paper, recovered from its caches"
    seed = args.seed + PROJECTION_SEED_OFFSETS[modality]
    return random_projection(encoder_dim, args.embed_dim, seed), \
        "a new untrained nn.Linear(%d, %d) with PyTorch's default initialization, seed %d" % (encoder_dim, args.embed_dim, seed)


def build_cache(raw: RawDataset, args: argparse.Namespace) -> Dict:
    cache: Dict = {"x_tab": torch.from_numpy(raw.x_tab), "y": torch.from_numpy(raw.y)}
    meta: Dict = {
        "dataset": raw.key, "name": raw.name, "n_rows": raw.n_rows, "n_features": len(raw.feature_names),
        "n_classes": int(len(np.unique(raw.y))), "feature_names": list(raw.feature_names),
        "split": "60/20/20 with numpy.random.RandomState(42).permutation",
        "source": raw.source, "citation": raw.citation,
        "text_encoder": None, "image_encoder": None, "text_attention_mask": bool(args.mask_padding),
        "encoder_dims": {}, "embedding_dim": None, "projection": {},
    }
    projections: Dict[str, nn.Linear] = {}

    def embed(vector: np.ndarray, modality: str) -> torch.Tensor:
        meta["encoder_dims"][modality] = int(vector.shape[1])
        if args.embed_dim and args.embed_dim != vector.shape[1]:
            if modality not in projections:
                projections[modality], meta["projection"][modality] = projection_for(raw.key, modality, vector.shape[1], args)
            vector = project(vector, projections[modality])
        else:
            meta["projection"][modality] = "none"
        meta["embedding_dim"] = int(vector.shape[1])
        return torch.from_numpy(vector)

    if raw.has_text:
        started = time.perf_counter()
        encoder = TextEncoder(device=args.device)
        meta["text_encoder"] = encoder.model_name
        cache["txt_emb"] = embed(encoder.encode(raw.texts, batch_size=args.text_batch_size, mask_padding=args.mask_padding), "text")
        del encoder
        print("   text embeddings %s in %.0fs (%s)" % (
            tuple(cache["txt_emb"].shape), time.perf_counter() - started, meta["projection"]["text"]), flush=True)
    if raw.has_images:
        started = time.perf_counter()
        encoder = ImageEncoder(args.image_encoder, device=args.device)
        meta["image_encoder"] = encoder.model_name
        missing = sum(1 for path in raw.image_paths if path is None)
        meta["n_missing_images"] = int(missing)
        cache["img_emb"] = embed(encoder.encode_paths(raw.image_paths, build_image_transform(raw), raw.image_mode,
                                                      batch_size=args.image_batch_size), "image")
        del encoder
        print("   image embeddings %s in %.0fs, %d images missing (%s)" % (
            tuple(cache["img_emb"].shape), time.perf_counter() - started, missing, meta["projection"]["image"]), flush=True)
    gc.collect()
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    for name, indices in split_indices(raw.n_rows).items():
        cache[name] = torch.from_numpy(np.asarray(indices, dtype=np.int64))
    cache["meta"] = meta
    return cache


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    keys = list(LOADERS) if args.dataset == "all" else [key.strip() for key in args.dataset.split(",")]
    unknown = [key for key in keys if key not in LOADERS]
    if unknown:
        raise SystemExit("unknown dataset %s; choose from %s" % (unknown, ", ".join(LOADERS)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    for key in keys:
        out_path = args.out_dir / f"{key}_precomputed.pt"
        if args.skip_existing and out_path.exists():
            print("== %s: %s exists, skipped" % (key, out_path))
            continue
        started = time.perf_counter()
        raw = load_raw_dataset(key, args.data_dir)
        print("== %s: %d rows, %d features, %d classes, text=%s, images=%s" % (
            key, raw.n_rows, len(raw.feature_names), len(np.unique(raw.y)), raw.has_text, raw.has_images), flush=True)
        cache = build_cache(raw, args)
        torch.save(cache, out_path)
        print("   saved %s (%.1f MB) in %.0fs" % (
            out_path, out_path.stat().st_size / 2 ** 20, time.perf_counter() - started), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
