"""Shared fixtures. Running the tests does not require the package to be installed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root

from tabadapter import TabAdapterConfig  # noqa: E402


def make_embeddings(n_rows: int = 600, n_dims: int = 48, seed: int = 0) -> np.ndarray:
    """Nonlinear embeddings with a decaying spectrum: five informative directions."""
    rng = np.random.RandomState(seed)
    scale = np.concatenate([np.full(5, 5.0), np.full(n_dims - 5, 0.05)])
    base = rng.normal(size=(n_rows, n_dims)) * scale
    return (np.tanh(base / 5.0) * 5.0 + 0.1 * base ** 2).astype(np.float32)


@pytest.fixture
def embeddings() -> np.ndarray:
    return make_embeddings()


@pytest.fixture
def small_config() -> TabAdapterConfig:
    """Cheap configuration for CPU tests."""
    return TabAdapterConfig(min_columns=4, max_columns=12, hidden_sizes=(32, 16), epochs=3, batch_size=64)
