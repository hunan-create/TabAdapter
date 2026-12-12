"""Configuration of :class:`tabadapter.TabAdapter`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Mapping, Tuple


@dataclass(frozen=True)
class TabAdapterConfig:
    """Hyper-parameters of TabAdapter.

    The defaults are the configuration used for the results reported in the
    paper. Every field can also be passed as a keyword argument to
    :class:`tabadapter.TabAdapter`.

    Column count
    ------------
    variance_threshold:
        Cumulative proportion of PCA variance of the training embeddings that
        the columns have to be able to capture. The number of columns is the
        smallest number of principal components reaching this proportion.
    min_columns, max_columns:
        Bounds applied to the column count derived from ``variance_threshold``.

    Network
    -------
    hidden_sizes:
        Widths of the shared torso. The last width is the bottleneck that the
        column heads read from.
    dropout:
        Dropout rate after the first torso layer.
    confidence_floor:
        Lower bound of the confidence scalar column (``s_min`` in the paper).

    Training
    --------
    epochs, learning_rate, weight_decay, batch_size:
        AdamW and cosine-annealing schedule of the unsupervised training.
    decorrelation_weight:
        Weight of the decorrelation loss (``alpha`` in the paper). ``0``
        disables it.
    pca_init:
        Initialize the column heads by ridge-regressing the PCA scores on the
        torso features. ``False`` keeps the random initialization.
    init_ridge, init_scale:
        Ridge coefficient and resulting head-norm of the PCA initialization.

    Output
    ------
    include_confidence:
        Append the confidence scalar as an additional (last) column.
    """

    variance_threshold: float = 0.99
    min_columns: int = 8
    max_columns: int = 120
    hidden_sizes: Tuple[int, ...] = (256, 128)
    dropout: float = 0.1
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    decorrelation_weight: float = 0.5
    confidence_floor: float = 0.1
    pca_init: bool = True
    init_ridge: float = 1e-3
    init_scale: float = 0.1
    include_confidence: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden_sizes", tuple(int(w) for w in self.hidden_sizes))

    def replace(self, **changes: Any) -> "TabAdapterConfig":
        """Return a copy with some fields changed."""
        return replace(self, **changes)

    def validate(self) -> None:
        """Raise ``ValueError`` for inconsistent settings."""
        if not 0 < self.variance_threshold <= 1:
            raise ValueError("variance_threshold must lie in (0, 1]")
        if self.min_columns < 1:
            raise ValueError("min_columns must be >= 1")
        if self.max_columns < self.min_columns:
            raise ValueError("max_columns must be >= min_columns")
        if not self.hidden_sizes or any(w < 1 for w in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain at least one positive width")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2: column statistics need at least two rows")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be > 0 and weight_decay >= 0")
        if self.decorrelation_weight < 0:
            raise ValueError("decorrelation_weight must be >= 0")
        if not 0 <= self.confidence_floor <= 1:
            raise ValueError("confidence_floor must lie in [0, 1]")
        if self.init_ridge <= 0 or self.init_scale <= 0:
            raise ValueError("init_ridge and init_scale must be > 0")

    @classmethod
    def field_names(cls) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serializable representation."""
        data = asdict(self)
        data["hidden_sizes"] = list(self.hidden_sizes)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TabAdapterConfig":
        unknown = set(data) - set(cls.field_names())
        if unknown:
            raise ValueError("unknown configuration fields: %s" % sorted(unknown))
        return cls(**data)
