"""Combining embeddings of several modalities into the single input TabAdapter expects."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .utils import as_float32_array

FUSION_MODES = ("sum_normalize", "concat")


def fuse_embeddings(*parts: Sequence, mode: str = "sum_normalize") -> np.ndarray:
    """Fuse per-sample embeddings of the same rows from several modalities.

    ``mode="sum_normalize"`` adds the embeddings row-wise and L2-normalizes
    the sum (used for PetFinder in the paper). ``mode="concat"`` concatenates
    them along the feature axis. ``mode=None`` with a single input returns it
    unchanged.
    """
    arrays = [as_float32_array(part) for part in parts]
    if not arrays:
        raise ValueError("provide at least one embedding array")
    if mode is None:
        if len(arrays) != 1:
            raise ValueError("mode=None needs exactly one embedding array")
        return arrays[0]
    if mode not in FUSION_MODES:
        raise ValueError("mode must be one of %s, got %r" % (FUSION_MODES, mode))
    n_rows = {array.shape[0] for array in arrays}
    if len(n_rows) != 1:
        raise ValueError("all embeddings must have the same number of rows, got %s" % sorted(n_rows))
    if mode == "concat":
        return np.concatenate(arrays, axis=1)
    fused = arrays[0]
    for array in arrays[1:]:
        fused = fused + array
    return fused / (np.linalg.norm(fused, axis=-1, keepdims=True) + 1e-8)


__all__ = ["fuse_embeddings", "FUSION_MODES"]
