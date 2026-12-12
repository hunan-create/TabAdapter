"""Input handling, device selection and RNG helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Union

import numpy as np
import torch


def resolve_device(device: Union[None, str, torch.device] = "auto") -> torch.device:
    """Return the ``torch.device`` to run on; ``"auto"`` picks CUDA when available."""
    if device is None or (isinstance(device, str) and device == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False")
    return resolved


def as_float32_array(value, name: str = "embeddings") -> np.ndarray:
    """Convert ``value`` to a finite 2-D ``float32`` array of shape (rows, dims).

    A 1-D input is interpreted as a single embedding. ``TypeError`` is raised
    for non-numeric input and ``ValueError`` for non-finite values.
    """
    if isinstance(value, torch.Tensor):
        array = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        try:
            array = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise TypeError("%s must be numeric, got %s" % (name, type(value).__name__)) from exc
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("%s must be 2-D of shape (rows, dims), got shape %s" % (name, array.shape))
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("%s must not be empty, got shape %s" % (name, array.shape))
    if not np.isfinite(array).all():
        n_bad = int((~np.isfinite(array)).any(axis=1).sum())
        raise ValueError("%s contain %d row(s) with NaN or infinite values; "
                         "impute or drop them first" % (name, n_bad))
    return np.ascontiguousarray(array, dtype=np.float32)


@contextmanager
def seeded_rng(seed: int) -> Iterator[None]:
    """Run a block with freshly seeded torch RNGs, then restore the caller's RNG state.

    Parameters are initialized and minibatches are shuffled exactly as after a
    global ``torch.manual_seed(seed)``, but ``fit`` leaves the global generators
    untouched so that the caller's own random stream is not disturbed.
    """
    seed = int(seed)
    if not -(2 ** 63) <= seed < 2 ** 64:
        raise ValueError("seed is out of the range accepted by torch.manual_seed")
    if torch.cuda.is_available():
        context = torch.random.fork_rng(devices=None)  # CPU state and every CUDA device
    else:
        context = torch.random.fork_rng(devices=[])  # CPU state only
    cudnn = torch.backends.cudnn
    was_deterministic, was_benchmark = cudnn.deterministic, cudnn.benchmark
    try:
        with context:
            torch.manual_seed(seed)
            cudnn.deterministic = True
            cudnn.benchmark = False
            yield
    finally:
        cudnn.deterministic, cudnn.benchmark = was_deterministic, was_benchmark


def device_of(module: torch.nn.Module) -> torch.device:
    """Device of ``module`` (CPU for modules without parameters or buffers)."""
    for tensor in list(module.parameters()) + list(module.buffers()):
        return tensor.device
    return torch.device("cpu")
