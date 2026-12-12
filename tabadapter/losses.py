"""Unsupervised training objectives."""

from __future__ import annotations

import torch
import torch.nn.functional as F

STD_EPS = 1e-8


def cosine_reconstruction_loss(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean cosine distance between a reconstruction and its target embedding."""
    cosine = (F.normalize(reconstruction, dim=-1) * F.normalize(target, dim=-1)).sum(dim=-1)
    return (1.0 - cosine).mean()


def decorrelation_loss(columns: torch.Tensor) -> torch.Tensor:
    """Mean squared off-identity correlation of the columns.

    ``columns`` has shape ``(rows, K)``. The loss is the mean of
    ``(corr - I) ** 2`` over the full ``K x K`` correlation matrix; it is zero
    for fewer than two columns.
    """
    if columns.shape[1] < 2:
        return columns.new_zeros(())
    standardized = (columns - columns.mean(dim=0)) / (columns.std(dim=0) + STD_EPS)
    correlation = standardized.T @ standardized / (columns.shape[0] - 1)
    identity = torch.eye(columns.shape[1], device=columns.device, dtype=columns.dtype)
    return ((correlation - identity) ** 2).mean()


def mean_absolute_correlation(columns: torch.Tensor) -> float:
    """Mean absolute off-diagonal correlation of the columns (diagnostic)."""
    with torch.no_grad():
        standardized = (columns - columns.mean(dim=0)) / (columns.std(dim=0) + STD_EPS)
        correlation = standardized.T @ standardized / max(columns.shape[0] - 1, 1)
    off_diagonal = correlation[~torch.eye(columns.shape[1], dtype=torch.bool, device=columns.device)]
    return float(off_diagonal.abs().mean()) if off_diagonal.numel() else 0.0
