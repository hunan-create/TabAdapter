"""The released implementation must reproduce the experiment code of the paper bit for bit.

Both implementations run on the CPU with the same seed, so every tensor has to
be equal, not merely close.
"""

import numpy as np
import torch

from tabadapter import TabAdapter, TabAdapterConfig

from conftest import make_embeddings
from reference_implementation import run_reference

KEY_MAP = [  # reference parameter name -> released parameter name
    ("shared.0.", "torso.0."), ("shared.3.", "torso.3."),
    ("col_heads.", "column_heads."), ("conf_net.", "confidence_head."),
]


def released_name(reference_key):
    for old, new in KEY_MAP:
        if reference_key.startswith(old):
            return new + reference_key[len(old):]
    return reference_key


def test_training_and_features_are_bitwise_identical():
    embeddings = make_embeddings(n_rows=700, n_dims=24, seed=3)
    z_train, z_eval = embeddings[:500], embeddings
    n_columns, reference, features = run_reference(z_train, z_eval, d_in=24, epochs=3)

    config = TabAdapterConfig(epochs=3)
    adapter = TabAdapter(config, seed=42, device="cpu").fit(z_train)

    assert adapter.n_columns_ == n_columns
    reference_state = reference.state_dict()
    for key, value in reference_state.items():
        assert torch.equal(value, adapter.model_.state_dict()[released_name(key)]), key
    released = adapter.transform(z_eval, protocol="paper")
    assert np.array_equal(released, features)

    # the inductive protocol reproduces the training rows and stays finite elsewhere
    inductive = adapter.transform(z_eval)
    on_training_rows = adapter.transform(z_train, protocol="paper")
    assert np.allclose(inductive[:500], on_training_rows, atol=1e-4)
    assert np.isfinite(inductive).all()


def test_initialization_is_bitwise_identical():
    from reference_implementation import set_seed, AblationAdapter
    from tabadapter import ColumnAdapter
    from tabadapter.utils import seeded_rng

    set_seed(42)
    reference = AblationAdapter(d_in=32, K_max=9)
    with seeded_rng(42):
        released = ColumnAdapter(32, 9)
    reference_state = reference.state_dict()
    released_state = released.state_dict()
    for key, value in reference_state.items():
        assert torch.equal(value, released_state[released_name(key)]), key
