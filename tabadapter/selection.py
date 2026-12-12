"""Choosing the number of columns from the PCA spectrum of the training embeddings."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class ColumnSelection:
    """Result of :func:`choose_column_count`."""

    n_columns: int
    explained_variance_ratio: np.ndarray  # one entry per fitted principal component
    cumulative_variance: np.ndarray  # running sum of ``explained_variance_ratio``


def choose_column_count(embeddings: np.ndarray, variance_threshold: float = 0.99, min_columns: int = 8,
                        max_columns: int = 120, random_state: int = 42) -> Tuple[ColumnSelection, PCA]:
    """Return the column count and the PCA fit used to derive it.

    ``embeddings`` are the training embeddings, shape ``(rows, dims)``. The
    column count is the smallest number of principal components whose
    cumulative explained variance reaches ``variance_threshold``, clipped to
    ``[min_columns, max_columns]`` and to the number of available components.
    Embeddings without any variance yield ``min_columns``.
    """
    n_rows, n_dims = embeddings.shape
    n_components = max(1, min(n_rows, n_dims, int(max_columns)))
    with warnings.catch_warnings():
        # embeddings without any variance make PCA emit divide-by-zero warnings; handled below
        warnings.simplefilter("ignore", RuntimeWarning)
        pca = PCA(n_components=n_components, random_state=random_state).fit(embeddings)
    ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    if np.isfinite(ratio).all() and ratio.sum() > 0:
        cumulative = np.cumsum(ratio)
        reached = int(np.searchsorted(cumulative, variance_threshold)) + 1
    else:  # every embedding is identical: there is no variance to explain
        cumulative = np.nan_to_num(ratio, nan=1.0)
        reached = 1
    n_columns = int(min(max(reached, min_columns), max_columns, n_components))
    n_columns = max(1, n_columns)
    return ColumnSelection(n_columns, ratio, cumulative), pca
