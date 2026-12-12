import numpy as np
import pytest
import torch

from tabadapter import ColumnAdapter, choose_column_count
from tabadapter.initialization import pca_initialize_heads
from tabadapter.losses import cosine_reconstruction_loss, decorrelation_loss, mean_absolute_correlation

from conftest import make_embeddings


def test_heads_track_pca_scores_after_initialization():
    embeddings = make_embeddings(n_rows=400, n_dims=24)
    selection, pca = choose_column_count(embeddings, min_columns=12, max_columns=12)
    torch.manual_seed(0)
    model = ColumnAdapter(24, selection.n_columns, hidden_sizes=(32, 16))
    pca_initialize_heads(model, pca, embeddings)

    raw = model.raw_columns(torch.from_numpy(embeddings)).detach().numpy()
    scores = pca.transform(embeddings)[:, :selection.n_columns]
    correlations = np.array([[np.corrcoef(raw[:, i], scores[:, j])[0, 1] for j in range(12)] for i in range(12)])
    for k in range(5):  # the five informative components
        assert correlations[k, k] > 0.5, k
        assert correlations[k, k] == correlations[k].max()  # head k follows component k, not another one
    for k, head in enumerate(model.column_heads):
        assert float(head.weight.detach().norm()) == pytest.approx(0.1, rel=1e-4)
        assert float(head.bias.detach().abs()) == 0.0


def test_heads_beyond_the_fitted_components_keep_their_initialization():
    embeddings = make_embeddings(n_rows=60, n_dims=24)  # 24 principal components available
    _, pca = choose_column_count(embeddings, min_columns=1, max_columns=24)
    torch.manual_seed(0)
    model = ColumnAdapter(24, 27, hidden_sizes=(16,))
    before = model.column_heads[-1].weight.detach().clone()
    pca_initialize_heads(model, pca, embeddings)
    assert torch.equal(before, model.column_heads[-1].weight)
    assert float(model.column_heads[0].weight.detach().norm()) == pytest.approx(0.1, rel=1e-4)


def test_initialization_restores_the_training_mode():
    torch.manual_seed(0)
    data = np.random.RandomState(0).randn(50, 8).astype(np.float32)
    model = ColumnAdapter(8, 4, hidden_sizes=(16,))
    pca_initialize_heads(model, choose_column_count(data)[1], data)
    assert model.training


def test_cosine_reconstruction_loss():
    z = torch.tensor([[1.0, 0.0], [0.0, 3.0]])
    assert float(cosine_reconstruction_loss(z, z)) == pytest.approx(0.0, abs=1e-6)
    assert float(cosine_reconstruction_loss(z * 2.0, z)) == pytest.approx(0.0, abs=1e-6)  # scale invariant
    assert float(cosine_reconstruction_loss(-z, z)) == pytest.approx(2.0)
    assert float(cosine_reconstruction_loss(z[:, [1, 0]], z)) == pytest.approx(1.0)


def test_decorrelation_loss():
    rng = np.random.RandomState(0)
    independent = torch.tensor(rng.normal(size=(20000, 4)), dtype=torch.float32)
    assert float(decorrelation_loss(independent)) < 1e-3
    duplicated = torch.tensor(rng.normal(size=(500, 1)).repeat(4, axis=1), dtype=torch.float32)
    assert float(decorrelation_loss(duplicated)) == pytest.approx(0.75, abs=0.01)  # 12 of 16 entries off
    assert float(decorrelation_loss(independent[:, :1])) == 0.0
    assert mean_absolute_correlation(duplicated) == pytest.approx(1.0, abs=1e-4)


def test_losses_are_differentiable():
    columns = torch.randn(64, 6, requires_grad=True)
    (cosine_reconstruction_loss(torch.randn(64, 4, requires_grad=True), torch.randn(64, 4))
     + decorrelation_loss(columns)).backward()
    assert torch.isfinite(columns.grad).all() and columns.grad.abs().sum() > 0
