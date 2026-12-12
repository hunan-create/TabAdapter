"""The TabAdapter estimator: ``fit`` on embeddings, ``transform`` to table columns."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import TabAdapterConfig
from .initialization import pca_initialize_heads
from .losses import cosine_reconstruction_loss, decorrelation_loss, mean_absolute_correlation
from .model import ColumnAdapter, ReconstructionDecoder
from .selection import choose_column_count
from .utils import as_float32_array, resolve_device, seeded_rng

PROTOCOLS = ("inductive", "paper")
_FORWARD_CHUNK = 65_536
_STATS_ROWS = 262_144
_SAVE_FORMAT = "tabadapter"
_SAVE_FORMAT_VERSION = 1


class TabAdapter:
    """Compress modality embeddings into ``K`` scalar columns for a tabular model.

    Training is unsupervised: only embeddings are needed, no labels. The
    resulting columns are appended to the tabular features before the
    downstream tabular foundation model is applied.

    Parameters
    ----------
    config : TabAdapterConfig or mapping, optional
        Hyper-parameters. Defaults to the configuration of the paper.
    columns : int, optional
        Use a fixed number of columns instead of the PCA-based choice.
    seed : int
        Seed of the network initialization, minibatch shuffling and dropout.
    device : str or torch.device
        ``"auto"`` (default), ``"cpu"`` or ``"cuda"``.
    protocol : {"inductive", "paper"}
        How columns are standardized in :meth:`transform`. ``"inductive"``
        uses statistics of the training embeddings, so every row is mapped
        on its own. ``"paper"`` standardizes each call's batch by its own
        statistics, which is how the experiments in the paper were evaluated
        and needs at least two rows per call.
    verbose : bool
        Print the training loss.
    **overrides
        Fields of :class:`TabAdapterConfig`, e.g. ``epochs=10``.

    Examples
    --------
    >>> adapter = TabAdapter().fit(train_embeddings)      # doctest: +SKIP
    >>> extra = adapter.transform(test_embeddings)        # doctest: +SKIP
    >>> table = np.hstack([test_tabular, extra])          # doctest: +SKIP
    """

    def __init__(self, config: Union[TabAdapterConfig, Mapping[str, Any], None] = None, *,
                 columns: Optional[int] = None, seed: int = 42, device: Union[None, str, torch.device] = "auto",
                 protocol: str = "inductive", verbose: bool = False, **overrides: Any) -> None:
        if config is not None and overrides:
            raise TypeError("pass either `config` or hyper-parameter keywords, not both")
        if config is None:
            config = TabAdapterConfig(**overrides)
        elif isinstance(config, Mapping):
            config = TabAdapterConfig.from_dict(config)
        elif not isinstance(config, TabAdapterConfig):
            raise TypeError("config must be a TabAdapterConfig or a mapping")
        if columns is not None:
            if int(columns) < 1:
                raise ValueError("columns must be >= 1")
            config = config.replace(min_columns=int(columns), max_columns=int(columns))
        config.validate()
        if protocol not in PROTOCOLS:
            raise ValueError("protocol must be one of %s, got %r" % (PROTOCOLS, protocol))
        self.config = config
        self.seed = int(seed)
        self.device = resolve_device(device)
        self.protocol = protocol
        self.verbose = bool(verbose)
        self._clear_fitted()

    # ------------------------------------------------------------------ fitted state
    def _clear_fitted(self) -> None:
        self.model_: Optional[ColumnAdapter] = None
        self.n_columns_: Optional[int] = None
        self.input_dim_: Optional[int] = None
        self.n_parameters_: Optional[int] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.cumulative_variance_: Optional[np.ndarray] = None
        self.history_: Dict[str, List[float]] = {}
        self.train_time_sec_: Optional[float] = None

    @property
    def fitted_(self) -> bool:
        return self.model_ is not None

    @property
    def n_features_out_(self) -> int:
        """Number of columns produced by :meth:`transform`."""
        self._check_fitted()
        return self.n_columns_ + int(self.config.include_confidence)

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("this TabAdapter is not fitted yet; call fit() first or use TabAdapter.load()")

    # ------------------------------------------------------------------ training
    def fit(self, embeddings) -> "TabAdapter":
        """Train the adapter on embeddings of shape ``(rows, dims)``.

        Only training-set embeddings must be passed. The number of columns is
        chosen from the PCA spectrum of these embeddings, the network is
        initialized, trained with the reconstruction and decorrelation losses,
        and the training-set column statistics are frozen for inference.
        """
        table = as_float32_array(embeddings)
        if table.shape[0] < 2:
            raise ValueError("fit needs at least two embeddings")
        cfg = self.config
        cfg.validate()
        self._clear_fitted()
        started = time.perf_counter()

        selection, pca = choose_column_count(table, cfg.variance_threshold, cfg.min_columns, cfg.max_columns)
        n_columns = selection.n_columns
        device = self.device
        data = torch.from_numpy(table).to(device)
        with seeded_rng(self.seed):
            model = ColumnAdapter(table.shape[1], n_columns, cfg.hidden_sizes, cfg.dropout, cfg.confidence_floor)
            if cfg.pca_init:
                pca_initialize_heads(model, pca, table, cfg.init_ridge, cfg.init_scale)
            decoder = ReconstructionDecoder(n_columns, table.shape[1]).to(device)
            model = model.to(device)
            history = self._train(model, decoder, table)

        model.eval()
        with torch.no_grad():
            model.freeze_statistics(self._raw_columns(model, data, subsample=True))

        self.model_ = model
        self.n_columns_ = n_columns
        self.input_dim_ = table.shape[1]
        self.n_parameters_ = sum(p.numel() for p in model.parameters())
        self.explained_variance_ratio_ = selection.explained_variance_ratio
        self.cumulative_variance_ = selection.cumulative_variance
        self.history_ = history
        self.train_time_sec_ = time.perf_counter() - started
        if self.verbose:
            print("TabAdapter: %d columns from %d-d embeddings on %s, %d parameters, %.1fs" % (
                n_columns, self.input_dim_, device, self.n_parameters_, self.train_time_sec_))
        return self

    def _train(self, model: ColumnAdapter, decoder: ReconstructionDecoder, table: np.ndarray) -> Dict[str, List[float]]:
        cfg = self.config
        loader = DataLoader(TensorDataset(torch.from_numpy(table)), batch_size=cfg.batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(decoder.parameters()),
                                      lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        use_decorrelation = cfg.decorrelation_weight > 0 and model.n_columns >= 2
        history: Dict[str, List[float]] = {"loss": [], "reconstruction": [], "decorrelation": []}

        model.train()
        decoder.train()
        for epoch in range(cfg.epochs):
            totals = np.zeros(3)
            n_steps = 0
            for (z_batch,) in loader:
                if z_batch.shape[0] < 2:  # batch statistics are undefined for a single row
                    continue
                z_batch = z_batch.to(self.device)
                columns = model.standardize(model.raw_columns(z_batch))
                reconstruction = cosine_reconstruction_loss(decoder(columns), z_batch)
                regularizer = decorrelation_loss(columns) if use_decorrelation else z_batch.new_zeros(())
                loss = reconstruction + cfg.decorrelation_weight * regularizer
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                totals += (loss.item(), reconstruction.item(), regularizer.item())
                n_steps += 1
            if n_steps == 0:
                raise RuntimeError("no minibatch had at least two rows; decrease batch_size")
            scheduler.step()
            history["loss"].append(float(totals[0] / n_steps))
            history["reconstruction"].append(float(totals[1] / n_steps))
            history["decorrelation"].append(float(totals[2] / n_steps))
            if self.verbose and ((epoch + 1) % 10 == 0 or epoch + 1 == cfg.epochs):
                print("  epoch %3d/%d: loss=%.6f reconstruction=%.6f decorrelation=%.6f" % (
                    epoch + 1, cfg.epochs, history["loss"][-1], history["reconstruction"][-1],
                    history["decorrelation"][-1]))
        return history

    def _raw_columns(self, model: ColumnAdapter, data: torch.Tensor, subsample: bool = False) -> torch.Tensor:
        if subsample and data.shape[0] > _STATS_ROWS:
            index = torch.linspace(0, data.shape[0] - 1, _STATS_ROWS, device=data.device).round().long()
            data = data[index]
        return torch.cat([model.raw_columns(chunk) for chunk in data.split(_FORWARD_CHUNK)])

    # ------------------------------------------------------------------ inference
    def transform(self, embeddings, *, protocol: Optional[str] = None) -> np.ndarray:
        """Map embeddings of shape ``(rows, dims)`` to columns of shape ``(rows, K [+ 1])``.

        A single embedding may be passed as a 1-D array. ``protocol``
        overrides the protocol chosen at construction for this call.
        """
        self._check_fitted()
        protocol = self.protocol if protocol is None else protocol
        if protocol not in PROTOCOLS:
            raise ValueError("protocol must be one of %s, got %r" % (PROTOCOLS, protocol))
        table = as_float32_array(embeddings)
        if table.shape[1] != self.input_dim_:
            raise ValueError("expected %d-d embeddings, got %d-d" % (self.input_dim_, table.shape[1]))
        if protocol == "paper" and table.shape[0] < 2:
            raise ValueError('protocol="paper" standardizes whole batches and needs at least two rows; '
                             'use protocol="inductive" for single rows')
        model = self.model_
        was_training = model.training
        model.eval()
        try:
            data = torch.from_numpy(table).to(self.device)
            with torch.no_grad():
                if protocol == "paper":
                    features = model(data, include_confidence=self.config.include_confidence)
                else:
                    pieces = [model(chunk, frozen=True, include_confidence=self.config.include_confidence)
                              for chunk in data.split(_FORWARD_CHUNK)]
                    features = torch.cat(pieces)
                features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        finally:
            model.train(was_training)
        return features.to(device="cpu", dtype=torch.float32).numpy()

    def fit_transform(self, embeddings, *, protocol: Optional[str] = None) -> np.ndarray:
        """Call :meth:`fit` and then :meth:`transform` on the same embeddings."""
        return self.fit(embeddings).transform(embeddings, protocol=protocol)

    def mean_column_correlation(self, embeddings) -> float:
        """Mean absolute off-diagonal correlation of the columns of ``embeddings`` (diagnostic)."""
        columns = self.transform(embeddings)
        columns = columns[:, :self.n_columns_]  # drop the confidence column
        return mean_absolute_correlation(torch.from_numpy(columns))

    # ------------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> None:
        """Save the fitted adapter to a file."""
        self._check_fitted()
        payload = {
            "format": _SAVE_FORMAT,
            "format_version": _SAVE_FORMAT_VERSION,
            "config": self.config.to_dict(),
            "seed": self.seed,
            "protocol": self.protocol,
            "input_dim": self.input_dim_,
            "n_columns": self.n_columns_,
            "n_parameters": self.n_parameters_,
            "explained_variance_ratio": torch.from_numpy(np.asarray(self.explained_variance_ratio_, dtype=np.float32)),
            "cumulative_variance": torch.from_numpy(np.asarray(self.cumulative_variance_, dtype=np.float32)),
            "history": {name: torch.tensor(values, dtype=torch.float64) for name, values in self.history_.items()},
            "train_time_sec": float(self.train_time_sec_ or 0.0),
            "state_dict": {key: value.detach().cpu() for key, value in self.model_.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[None, str, torch.device] = "auto") -> "TabAdapter":
        """Load an adapter saved with :meth:`save`."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != _SAVE_FORMAT:
            raise ValueError("%s is not a TabAdapter checkpoint" % path)
        if payload.get("format_version") != _SAVE_FORMAT_VERSION:
            raise ValueError("unsupported checkpoint format_version %r" % payload.get("format_version"))
        adapter = cls(TabAdapterConfig.from_dict(payload["config"]), seed=payload["seed"],
                      device=device, protocol=payload["protocol"])
        model = ColumnAdapter(int(payload["input_dim"]), int(payload["n_columns"]), adapter.config.hidden_sizes,
                              adapter.config.dropout, adapter.config.confidence_floor)
        model.load_state_dict(payload["state_dict"])
        model.to(adapter.device).eval()
        adapter.model_ = model
        adapter.n_columns_ = int(payload["n_columns"])
        adapter.input_dim_ = int(payload["input_dim"])
        adapter.n_parameters_ = int(payload["n_parameters"])
        adapter.explained_variance_ratio_ = payload["explained_variance_ratio"].numpy().astype(np.float64)
        adapter.cumulative_variance_ = payload["cumulative_variance"].numpy().astype(np.float64)
        adapter.history_ = {name: values.tolist() for name, values in payload["history"].items()}
        adapter.train_time_sec_ = float(payload["train_time_sec"])
        return adapter

    def __repr__(self) -> str:
        fields = ", ".join("%s=%r" % (name, list(getattr(self.config, name)) if name == "hidden_sizes"
                                      else getattr(self.config, name)) for name in TabAdapterConfig.field_names())
        text = "%s(%s, seed=%d, device=%s, protocol=%r)" % (type(self).__name__, fields, self.seed,
                                                            self.device, self.protocol)
        if self.fitted_:
            text += "  # fitted: %d columns from %d-d embeddings" % (self.n_columns_, self.input_dim_)
        return text


__all__ = ["TabAdapter", "PROTOCOLS"]
