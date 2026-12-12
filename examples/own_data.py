#!/usr/bin/env python
"""Using TabAdapter on your own data.

TabAdapter needs exactly one thing for training: one embedding per training
row, from any text or image encoder. At prediction time it maps embeddings to
``K + 1`` scalar columns that are appended to the table before any tabular
model is applied.

With a file ``data.npz`` holding the arrays ``x_tab`` (rows, features), ``y``
(rows,) and ``embeddings`` (rows, dims)::

    python examples/own_data.py data.npz

Without a file the script runs on synthetic data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root

from tabadapter import TabAdapter  # noqa: E402


def load_data(path: str):
    """Return ``x_tab`` (rows, features), ``y`` (rows,) and ``embeddings`` (rows, dims).

    Replace this function with your own loading code. Embeddings can come from
    any encoder; with several modalities combine them first, e.g. with
    ``tabadapter.fuse_embeddings``.
    """
    if path:
        data = np.load(path)
        return data["x_tab"], data["y"], data["embeddings"]
    rng = np.random.RandomState(0)
    labels = rng.randint(0, 3, size=2000)
    prototypes = np.zeros((3, 256))
    prototypes[:, :8] = rng.normal(size=(3, 8)) * 1.5
    embeddings = np.tanh(prototypes[labels] + rng.normal(size=(2000, 256)))    # label information ...
    tabular = rng.normal(size=(2000, 5)) * (1.0 + 0.05 * labels[:, None])      # ... almost absent from the table
    return tabular.astype(np.float32), labels, embeddings.astype(np.float32)


def main() -> int:
    tabular, labels, embeddings = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
    (tab_train, tab_test, emb_train, emb_test, y_train, y_test) = train_test_split(
        tabular, embeddings, labels, test_size=0.2, random_state=0, stratify=labels)

    # Train on the training embeddings only. Labels are never used.
    adapter = TabAdapter().fit(emb_train)
    print("%d columns for %d-d embeddings" % (adapter.n_columns_, adapter.input_dim_))

    # Append the columns to the table, then train any tabular model.
    model = HistGradientBoostingClassifier(random_state=0)
    model.fit(np.hstack([tab_train, adapter.transform(emb_train)]), y_train)
    accuracy_with = model.score(np.hstack([tab_test, adapter.transform(emb_test)]), y_test)
    model.fit(tab_train, y_train)
    accuracy_without = model.score(tab_test, y_test)
    print("test accuracy without embeddings: %.3f" % accuracy_without)
    print("test accuracy with TabAdapter columns: %.3f" % accuracy_with)

    # Keep the adapter for later predictions on new rows.
    adapter.save("tabadapter.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
