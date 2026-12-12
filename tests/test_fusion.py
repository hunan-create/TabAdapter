import numpy as np
import pytest
import torch

from tabadapter import fuse_embeddings

rng = np.random.RandomState(0)
image = rng.normal(size=(30, 8)).astype(np.float32)
text = rng.normal(size=(30, 8)).astype(np.float32)


def test_sum_normalize_matches_the_petfinder_rule():
    fused = fuse_embeddings(image, text, mode="sum_normalize")
    total = image + text
    expected = (total / (np.linalg.norm(total, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)
    assert fused.dtype == np.float32
    assert np.allclose(fused, expected, atol=1e-6)
    assert np.allclose(np.linalg.norm(fused, axis=-1), 1.0, atol=1e-5)


def test_concat_keeps_both_modalities():
    fused = fuse_embeddings(image, text, mode="concat")
    assert fused.shape == (30, 16)
    assert np.array_equal(fused[:, :8], image) and np.array_equal(fused[:, 8:], text)


def test_single_input_and_tensors():
    assert np.array_equal(fuse_embeddings(torch.tensor(image), mode=None), image)
    assert fuse_embeddings(image).shape == (30, 8)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="same number of rows"):
        fuse_embeddings(image, text[:10])
    with pytest.raises(ValueError, match="mode"):
        fuse_embeddings(image, text, mode="average")
    with pytest.raises(ValueError, match="at least one"):
        fuse_embeddings()
    with pytest.raises(ValueError, match="exactly one"):
        fuse_embeddings(image, text, mode=None)
    with pytest.raises(ValueError, match="NaN or infinite"):
        fuse_embeddings(np.full((4, 4), np.nan, dtype=np.float32))
