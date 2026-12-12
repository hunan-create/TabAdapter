import numpy as np
import pytest

from tabadapter import choose_column_count

from conftest import make_embeddings


def test_counts_components_reaching_the_threshold():
    embeddings = make_embeddings(n_rows=2000, n_dims=48)
    selection, pca = choose_column_count(embeddings, variance_threshold=0.99, min_columns=1, max_columns=48)
    assert selection.n_columns == 5
    assert selection.cumulative_variance[selection.n_columns - 1] >= 0.99
    assert selection.cumulative_variance[selection.n_columns - 2] < 0.99
    assert pca.components_.shape[0] == 48
    assert selection.explained_variance_ratio.shape == (48,)
    assert selection.explained_variance_ratio.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("min_columns, max_columns, expected", [(8, 120, 8), (2, 3, 3), (1, 120, 5)])
def test_bounds_are_applied(min_columns, max_columns, expected):
    selection, _ = choose_column_count(make_embeddings(), min_columns=min_columns, max_columns=max_columns)
    assert selection.n_columns == expected


def test_columns_never_exceed_available_components():
    selection, _ = choose_column_count(np.random.RandomState(0).rand(200, 3), min_columns=8, max_columns=120)
    assert selection.n_columns == 3
    selection, _ = choose_column_count(np.random.RandomState(0).rand(5, 40), min_columns=8, max_columns=120)
    assert selection.n_columns <= 5


@pytest.mark.parametrize("n_dims, expected", [(16, 8), (4, 4)])
def test_embeddings_without_variance_give_the_minimum(n_dims, expected):
    selection, _ = choose_column_count(np.ones((50, n_dims), dtype=np.float32), min_columns=8, max_columns=120)
    assert selection.n_columns == expected
    assert np.isfinite(selection.cumulative_variance).all()


def test_threshold_selects_the_first_component_that_reaches_it():
    selection, _ = choose_column_count(make_embeddings(), variance_threshold=0.5, min_columns=1, max_columns=48)
    assert selection.cumulative_variance[selection.n_columns - 1] >= 0.5
    assert selection.cumulative_variance[selection.n_columns - 2] < 0.5
