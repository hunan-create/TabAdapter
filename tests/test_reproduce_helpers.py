"""Tests of the helpers in ``reproduce/`` that need no pretrained model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reproduce"))

import common  # noqa: E402
import encoders  # noqa: E402
import prepare_embeddings as prep  # noqa: E402
from run_ablation import PAPER_ABLATION  # noqa: E402


def test_random_projection_is_seeded_and_matches_pytorch_initialization():
    first, again, other = (encoders.random_projection(768, 192, seed) for seed in (42, 42, 43))
    assert torch.equal(first.weight, again.weight) and torch.equal(first.bias, again.bias)
    assert not torch.equal(first.weight, other.weight)
    torch.manual_seed(42)                                           # the same layer as a global manual_seed would give
    reference = nn.Linear(768, 192)
    assert torch.equal(reference.weight, first.weight) and torch.equal(reference.bias, first.bias)
    bound = 1 / np.sqrt(768)
    assert float(first.weight.abs().max()) <= bound and float(first.bias.abs().max()) <= bound
    assert all(not parameter.requires_grad for parameter in first.parameters())
    state = torch.random.get_rng_state()                            # drawing does not touch the global generators
    encoders.random_projection(2048, 192, seed=7)
    assert torch.equal(state, torch.random.get_rng_state())


def test_paper_projection(tmp_path):
    layer = encoders.paper_projection("cloth", "text", 192)
    assert isinstance(layer, nn.Linear) and layer.in_features == 768 and layer.out_features == 192
    assert encoders.paper_projection("cbis_ddsm", "image", 192) is None       # the cache of the paper has no image layer here
    assert encoders.paper_projection("cloth", "text", 128) is None            # wrong output dimension
    assert encoders.paper_projection("cloth", "text", 192, tmp_path / "missing.npz") is None
    weight = layer.weight.detach().numpy()
    for dataset, modality, fan_in in (("cloth", "text", 768), ("salary", "text", 768), ("petfinder", "image", 2048)):
        entries = weight if dataset == "cloth" else encoders.paper_projection(dataset, modality, 192).weight.detach().numpy()
        bound = 1 / np.sqrt(fan_in)                                   # statistics of PyTorch's default initialization
        assert entries.shape == (192, fan_in) and float(np.abs(entries).max()) <= bound * (1 + 1e-5)
        assert abs(float(np.abs(entries).mean()) - bound / 2) < 0.02 * bound
    rows = np.random.RandomState(0).normal(size=(5, 768)).astype(np.float32)
    expected = rows @ weight.T + layer.bias.detach().numpy()
    assert np.allclose(encoders.project(rows, layer), expected, atol=1e-4)
    assert encoders.project(rows, None) is rows


def _args(**overrides):
    base = {"projection": "paper", "image_encoder": encoders.IMAGE_ENCODER, "mask_padding": False,
            "text_batch_size": prep.DEFAULT_TEXT_BATCH_SIZE, "embed_dim": 192, "seed": 42}
    base.update(overrides)
    return argparse.Namespace(**base)


def test_projection_for_prefers_the_layer_of_the_paper():
    paper_text = encoders.paper_projection("cloth", "text", 192).weight
    paper_image = encoders.paper_projection("petfinder", "image", 192).weight
    layer, description = prep.projection_for("cloth", "text", 768, _args())
    assert "paper" in description and torch.equal(layer.weight, paper_text)
    layer, description = prep.projection_for("cbis_ddsm", "image", 2048, _args())
    assert "paper" not in description and torch.equal(
        layer.weight, encoders.random_projection(2048, 192, 43).weight)  # seed + 1 for images
    # an option that changes one modality leaves the layer of the other one alone
    for overrides in ({"projection": "seeded"}, {"mask_padding": True}, {"text_batch_size": 32}):
        _, description = prep.projection_for("cloth", "text", 768, _args(**overrides))
        assert "paper" not in description, overrides
    for overrides in ({"image_encoder": "dinov2"}, {"projection": "seeded"}):
        _, description = prep.projection_for("petfinder", "image", 2048 if overrides.get("image_encoder") != "dinov2" else 768,
                                             _args(**overrides))
        assert "paper" not in description, overrides
    _, description = prep.projection_for("petfinder", "image", 2048, _args(mask_padding=True))
    assert "paper" in description
    layer, description = prep.projection_for("petfinder", "image", 2048, _args())
    assert torch.equal(layer.weight, paper_image)
    _, description = prep.projection_for("petfinder", "text", 768, _args(image_encoder="dinov2"))
    assert "paper" in description


def test_select_datasets_and_fusion():
    assert len(common.select_datasets(None)) == 5
    assert [dataset.key for dataset in common.select_datasets(["Cloth", "CBIS-DDSM"])] == ["cloth", "cbis_ddsm"]
    with pytest.raises(SystemExit):
        common.select_datasets(["mnist"])
    image = np.arange(12, dtype=np.float32).reshape(3, 4)
    text = np.ones((3, 4), dtype=np.float32)
    fused = common.benchmark_embeddings({"img_emb": image, "txt_emb": text}, ("img_emb", "txt_emb"))
    assert np.allclose(fused[2], (image[2] + text[2]) / np.linalg.norm(image[2] + text[2]))
    assert common.benchmark_embeddings({"img_emb": image}, ("img_emb",)) is image
    assert common.format_mean_std([0.5]) == "0.5000" and common.format_mean_std([0.5, 0.7]) == "0.6000 (sd 0.1000)"


def test_pca_columns_are_standardized_with_training_rows():
    rng = np.random.RandomState(0)
    embeddings = rng.normal(size=(200, 6)).astype(np.float32) @ rng.normal(size=(6, 6)).astype(np.float32)
    scores = common.pca_columns(embeddings[:150], embeddings, 4)
    assert scores.shape == (200, 4)
    assert np.allclose(scores[:150].mean(0), 0, atol=1e-4) and np.allclose(scores[:150].std(0), 1, atol=1e-3)
    assert common.pca_columns(embeddings[:5], embeddings, 50).shape == (200, 4)       # capped by rows - 1


def test_benchmark_defaults():
    import run_ablation
    import run_benchmark
    args = run_benchmark.parse_args(["--data-dir", "data"])
    assert args.tabicl_kv_cache and args.protocols == ["inductive", "paper"] and args.seeds == [42] and not args.skip_baselines
    assert run_benchmark.parse_args(["--data-dir", "data", "--no-tabicl-kv-cache"]).tabicl_kv_cache is False
    assert run_benchmark.parse_args(["--data-dir", "data", "--tabicl-kv-cache"]).tabicl_kv_cache is True
    assert run_ablation.parse_args(["--data-dir", "data"]).tabicl_kv_cache is True
    assert set(run_ablation.ABLATIONS) == {"full", "no_pca_init", "no_decorrelation", "narrow_torso", "fixed_columns"}
    assert set(common.PAPER_RESULTS) == set(PAPER_ABLATION["full"])


def test_image_transform_follows_the_dataset():
    transforms = pytest.importorskip("torchvision.transforms")
    raw = argparse.Namespace(image_mode="L", image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5))
    image = pytest.importorskip("PIL.Image").new("L", (300, 200))
    mammogram = encoders.build_image_transform(raw)(image)
    assert tuple(mammogram.shape) == (3, 224, 224) and float(mammogram.min()) >= -1 and float(mammogram.max()) <= 1
    rgb = encoders.build_image_transform(argparse.Namespace(image_mode="RGB", image_mean=(0.485, 0.456, 0.406), image_std=(0.229, 0.224, 0.225)))
    assert tuple(rgb(image.convert("RGB")).shape) == (3, 224, 224)
    assert isinstance(rgb.transforms[0], transforms.Resize)                            # no grayscale step for photos
