#!/usr/bin/env python
"""TabAdapter in a nutshell, on a synthetic task (no downloads, no GPU needed).

Each row has four weak tabular features and a 384-d embedding of which only a
few directions are informative for the label. The script trains TabAdapter on
the training embeddings, appends its columns to the table and compares a
logistic regression with and without them. Any tabular model can take the
place of the logistic regression; the paper uses TabICL.

Usage::

    python examples/quickstart.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root

from tabadapter import TabAdapter  # noqa: E402


def make_data(n_rows: int = 3000, embedding_dim: int = 384, n_classes: int = 5, signal_dims: int = 6, seed: int = 0):
    """Rows (tabular features, embeddings, labels) of the synthetic task."""
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, n_classes, size=n_rows)
    prototypes = np.zeros((n_classes, embedding_dim))
    prototypes[:, :signal_dims] = rng.normal(size=(n_classes, signal_dims))  # the informative directions
    nuisance = np.tanh(rng.normal(size=(n_rows, embedding_dim)) * 1.5)      # sample-specific nonlinearity
    embeddings = 1.1 * prototypes[labels] + rng.normal(size=(n_rows, embedding_dim)) + 0.6 * nuisance
    embeddings = np.tanh(embeddings / 2.5) * 2.5
    tabular = rng.normal(size=(n_rows, 4)) * (0.6 + 0.12 * labels[:, None]) + 0.2 * prototypes[labels][:, :4]
    return tabular.astype(np.float32), embeddings.astype(np.float32), labels


def accuracy(table: np.ndarray, labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(table[train], labels[train])
    return float(classifier.score(table[test], labels[test]))


def main() -> int:
    tabular, embeddings, labels = make_data()
    train, test = np.arange(2000), np.arange(2000, len(labels))

    # 1. train on the training embeddings only; no labels are used
    adapter = TabAdapter(device="cpu").fit(embeddings[train])
    print(adapter)
    print("%d columns from %d-d embeddings: %d parameters, trained in %.1fs" % (
        adapter.n_columns_, adapter.input_dim_, adapter.n_parameters_, adapter.train_time_sec_))

    # 2. turn embeddings into table columns (also works for a single row)
    columns = adapter.transform(embeddings)
    single = adapter.transform(embeddings[test[0]])
    print("columns: %s, single row: %s, max. difference %.2e" % (
        columns.shape, single.shape, float(np.abs(single[0] - columns[test[0]]).max())))

    # 3. append them to the tabular features and train any tabular model
    table = np.hstack([tabular, columns])
    print("tabular only:                 %.3f" % accuracy(tabular, labels, train, test))
    print("tabular + TabAdapter columns: %.3f" % accuracy(table, labels, train, test))
    print("tabular + raw embeddings:     %.3f" % accuracy(np.hstack([tabular, embeddings]), labels, train, test))

    # 4. persist the adapter for later use
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "adapter.pt"
        adapter.save(path)
        reloaded = TabAdapter.load(path, device="cpu")  # use the same device for bit-identical columns
    print("reloaded adapter gives the same columns:", bool(np.array_equal(reloaded.transform(embeddings), columns)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
