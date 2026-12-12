"""Helpers shared by the reproduction scripts.

Benchmark caches are ``<key>_precomputed.pt`` files produced by
``prepare_embeddings.py`` with the keys ``x_tab``, ``y``, ``txt_emb`` and/or
``img_emb``, ``train_idx``, ``val_idx``, ``test_idx``.
"""

from __future__ import annotations

import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "tabadapter" / "__init__.py").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # allows running from a clone without installing the package

from tabadapter import fuse_embeddings  # noqa: E402


@dataclass(frozen=True)
class BenchmarkDataset:
    key: str                     # file stem: <key>_precomputed.pt
    name: str                    # name used in the paper
    modalities: Tuple[str, ...]  # cache keys of the auxiliary embeddings


#: The five benchmark datasets, in the column order of Table 1 in the paper.
BENCHMARK: Tuple[BenchmarkDataset, ...] = (
    BenchmarkDataset("cloth", "Cloth", ("txt_emb",)),
    BenchmarkDataset("airbnb", "Airbnb", ("txt_emb",)),
    BenchmarkDataset("salary", "Salary", ("txt_emb",)),
    BenchmarkDataset("cbis_ddsm", "CBIS-DDSM", ("img_emb",)),
    BenchmarkDataset("petfinder", "PetFinder", ("img_emb", "txt_emb")),
)

#: Test accuracy reported in the paper (Table 1), shown next to reproduced numbers.
PAPER_RESULTS: Dict[str, Dict[str, float]] = {
    "Cloth": {"tabicl_only": 0.5589, "tabadapter": 0.6209},
    "Airbnb": {"tabicl_only": 0.3637, "tabadapter": 0.3937},
    "Salary": {"tabicl_only": 0.4572, "tabadapter": 0.4642},
    "CBIS-DDSM": {"tabicl_only": 0.8566, "tabadapter": 0.8566},
    "PetFinder": {"tabicl_only": 0.4170, "tabadapter": 0.4253},
}


def load_cache(path: Path) -> Dict[str, np.ndarray]:
    """Load a benchmark cache as a dict of NumPy arrays (embeddings of present modalities only)."""
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:  # cache written with a dtype that weights_only cannot restore
        raw = torch.load(path, map_location="cpu", weights_only=False)
    missing = [key for key in ("x_tab", "y", "train_idx", "test_idx") if key not in raw]
    if missing:
        raise ValueError("%s lacks the keys %s" % (path, missing))

    def array(key: str) -> np.ndarray:
        value = raw[key]
        return value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    cache: Dict[str, np.ndarray] = {
        "x_tab": array("x_tab").astype(np.float32),
        "y": array("y").astype(np.int64),
        "train_idx": array("train_idx").astype(np.int64),
        "test_idx": array("test_idx").astype(np.int64),
    }
    if raw.get("val_idx") is not None:
        cache["val_idx"] = array("val_idx").astype(np.int64)
    for key in ("txt_emb", "img_emb"):
        if raw.get(key) is not None:
            cache[key] = array(key).astype(np.float32)
    return cache


def benchmark_embeddings(cache: Dict[str, np.ndarray], modalities: Sequence[str],
                         fusion: str = "sum_normalize") -> np.ndarray:
    """Auxiliary embeddings of a dataset in row order.

    A single modality is returned as is. The image and text embeddings of
    PetFinder are added and L2-normalized row-wise (``fusion="sum_normalize"``,
    as in the paper) or concatenated (``fusion="concat"``).
    """
    return fuse_embeddings(*(cache[key] for key in modalities), mode=fusion if len(modalities) > 1 else None)


def select_datasets(names: Optional[Sequence[str]]) -> Tuple[BenchmarkDataset, ...]:
    """Resolve dataset keys or names (case-insensitive); all datasets when ``names`` is empty."""
    if not names:
        return BENCHMARK
    lookup = {dataset.key.lower(): dataset for dataset in BENCHMARK}
    lookup.update({dataset.name.lower(): dataset for dataset in BENCHMARK})
    chosen = []
    for name in names:
        if name.lower() not in lookup:
            raise SystemExit("unknown dataset %r; choose from %s" % (name, ", ".join(d.key for d in BENCHMARK)))
        chosen.append(lookup[name.lower()])
    return tuple(chosen)


def tabicl_accuracy(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, device: str,
                    checkpoint: Optional[Path] = None, kv_cache: bool = True) -> float:
    """Test accuracy of TabICL v2 fitted on the ``train_idx`` rows (the downstream model of the paper).

    ``kv_cache=True`` lets TabICL reuse the computations of the training set
    instead of repeating them for every test batch; this leaves the
    predictions unchanged up to floating-point noise.
    """
    import inspect
    from tabicl import TabICLClassifier

    supported = "kv_cache" in inspect.signature(TabICLClassifier.__init__).parameters
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        classifier = TabICLClassifier(device=device, model_path=str(checkpoint) if checkpoint else None,
                                      **({"kv_cache": kv_cache} if supported else {}))
        classifier.fit(x[train_idx], y[train_idx])
        probabilities = classifier.predict_proba(x[test_idx])
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return float((probabilities.argmax(axis=1) == y[test_idx]).mean())


def pca_columns(train_embeddings: np.ndarray, embeddings: np.ndarray, n_components: int) -> np.ndarray:
    """Training-free baseline: PCA scores of the embeddings, standardized with training-row statistics."""
    from sklearn.decomposition import PCA

    n_components = max(1, min(int(n_components), train_embeddings.shape[0] - 1, train_embeddings.shape[1]))
    pca = PCA(n_components=n_components).fit(train_embeddings)
    train_scores = pca.transform(train_embeddings)
    mean, std = train_scores.mean(axis=0), train_scores.std(axis=0) + 1e-8
    return ((pca.transform(embeddings) - mean) / std).astype(np.float32)


def format_mean_std(values: Sequence[float]) -> str:
    array = np.asarray(values, dtype=np.float64)
    return "%.4f" % array.mean() if len(array) == 1 else "%.4f (sd %.4f)" % (array.mean(), array.std())
