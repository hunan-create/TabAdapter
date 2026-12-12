"""Network that turns one embedding into ``K`` scalar columns plus a confidence value."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

STD_EPS = 1e-8


class ColumnAdapter(nn.Module):
    """Shared torso, one linear head per column and a confidence head.

    Layers are created in the same order as in the experiments reported in the
    paper, so a given seed yields the same initial weights.

    Parameters registered after training (buffers): ``column_mean``,
    ``column_std``, ``column_alive`` and ``norm_scale`` freeze the training-set
    statistics used for inductive inference.
    """

    def __init__(self, input_dim: int, n_columns: int, hidden_sizes: Sequence[int] = (256, 128),
                 dropout: float = 0.1, confidence_floor: float = 0.1) -> None:
        super().__init__()
        if input_dim < 1 or n_columns < 1:
            raise ValueError("input_dim and n_columns must be >= 1")
        if not hidden_sizes or any(w < 1 for w in hidden_sizes):
            raise ValueError("hidden_sizes must contain at least one positive width")
        self.input_dim = int(input_dim)
        self.n_columns = int(n_columns)
        self.confidence_floor = float(confidence_floor)

        self.pre_norm = nn.LayerNorm(self.input_dim)
        layers: list = []
        for index, width in enumerate(hidden_sizes):
            layers.append(nn.Linear(self.input_dim if index == 0 else hidden_sizes[index - 1], width))
            layers.append(nn.GELU())
            if index == 0 and dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.torso = nn.Sequential(*layers)
        self.column_heads = nn.ModuleList(nn.Linear(hidden_sizes[-1], 1) for _ in range(self.n_columns))
        self.confidence_head = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))

        self.register_buffer("column_mean", torch.zeros(1, self.n_columns))
        self.register_buffer("column_std", torch.ones(1, self.n_columns))
        self.register_buffer("column_alive", torch.ones(1, self.n_columns, dtype=torch.bool))
        self.register_buffer("norm_scale", torch.zeros(1, 1))

    def raw_columns(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Unstandardized column activations, shape ``(rows, K)``."""
        hidden = self.torso(self.pre_norm(embeddings))
        if len(self.column_heads) == 1:
            return self.column_heads[0](hidden)
        return torch.cat([head(hidden) for head in self.column_heads], dim=-1)

    @staticmethod
    def standardize(raw: torch.Tensor, mean: Optional[torch.Tensor] = None,
                    std: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Standardize each column. Without ``mean``/``std`` the batch statistics are used."""
        if mean is None:
            mean = raw.mean(dim=0, keepdim=True)
        if std is None:
            std = raw.std(dim=0, keepdim=True) + STD_EPS
        return (raw - mean) / std

    def confidence(self, columns: torch.Tensor, norm_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Confidence scalar in ``[confidence_floor, 1]``, shape ``(rows, 1)``.

        It is a bounded function of the norm of the standardized columns.
        Without ``norm_scale`` the norm is divided by its batch maximum.
        """
        norm = torch.norm(columns, dim=-1, keepdim=True)
        scale = norm.max() + STD_EPS if norm_scale is None else norm_scale
        gate = torch.sigmoid(self.confidence_head(norm / scale))
        return self.confidence_floor + (1.0 - self.confidence_floor) * gate

    def make_features(self, columns: torch.Tensor, confidence: torch.Tensor,
                      include_confidence: bool = True) -> torch.Tensor:
        """Columns to append to the table: ``confidence * columns`` plus the confidence column."""
        scaled = confidence * columns
        if include_confidence:
            return torch.cat([scaled, confidence], dim=-1)
        return scaled

    def forward(self, embeddings: torch.Tensor, *, frozen: bool = False,
                include_confidence: bool = True) -> torch.Tensor:
        """Return the table columns for ``embeddings``.

        With ``frozen=False`` the columns are standardized by the statistics of
        the batch passed in (used during training and by the ``"paper"``
        protocol). With ``frozen=True`` the statistics stored by
        :meth:`freeze_statistics` are used, so each row is mapped on its own.
        """
        raw = self.raw_columns(embeddings)
        if frozen:
            columns = (raw - self.column_mean) / self.column_std * self.column_alive
            confidence = self.confidence(columns, self.norm_scale)
        else:
            columns = self.standardize(raw)
            confidence = self.confidence(columns)
        return self.make_features(columns, confidence, include_confidence)

    @torch.no_grad()
    def freeze_statistics(self, raw: torch.Tensor, std_floor: float = 1e-5) -> None:
        """Store the column statistics of ``raw`` (raw columns of the training set).

        The statistics are accumulated in double precision. Columns whose
        standard deviation is below ``std_floor`` are marked as inactive and
        map to exactly zero instead of amplifying rounding noise.
        """
        wide = raw.double()
        mean = wide.mean(dim=0, keepdim=True)
        centered = wide - mean
        n_rows = max(raw.shape[0] - 1, 1)
        std = (centered.pow(2).sum(dim=0, keepdim=True) / n_rows).sqrt()
        alive = std >= std_floor
        columns = centered / torch.where(alive, std + STD_EPS, torch.ones_like(std)) * alive
        self.column_mean.copy_(mean)
        self.column_std.copy_(std + STD_EPS)
        self.column_alive.copy_(alive)
        self.norm_scale.copy_(torch.norm(columns, dim=-1, keepdim=True).max() + STD_EPS)

    def extra_repr(self) -> str:
        return "input_dim=%d, n_columns=%d, confidence_floor=%g" % (
            self.input_dim, self.n_columns, self.confidence_floor)


class ReconstructionDecoder(nn.Module):
    """Decoder that reconstructs the embedding from the ``K`` columns (training only)."""

    def __init__(self, n_columns: int, output_dim: int, hidden_sizes: Tuple[int, int] = (256, 256)) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        first, second = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(n_columns, first), nn.GELU(),
            nn.Linear(first, second), nn.GELU(),
            nn.Linear(second, output_dim),
        )

    def forward(self, columns: torch.Tensor) -> torch.Tensor:
        return self.net(columns)
