import numpy as np
import pytest
import torch

from tabadapter import TabAdapter

from conftest import make_embeddings


def make_adapter(config, **kwargs):
    options = dict(seed=42, device="cpu")
    options.update(kwargs)
    return TabAdapter(config, **options)


def standardized_columns(adapter, embeddings):
    """The ``K`` standardized columns (confidence scaling undone)."""
    output = adapter.transform(embeddings)
    return output[:, :adapter.n_columns_] / output[:, adapter.n_columns_:]


def test_fit_and_transform_shapes(embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    assert adapter.fitted_
    assert 4 <= adapter.n_columns_ <= 12
    assert adapter.input_dim_ == 48
    assert adapter.n_features_out_ == adapter.n_columns_ + 1
    columns = adapter.transform(embeddings)
    assert columns.shape == (600, adapter.n_features_out_) and columns.dtype == np.float32
    assert np.isfinite(columns).all()
    assert adapter.n_parameters_ == sum(p.numel() for p in adapter.model_.parameters())
    assert len(adapter.history_["loss"]) == small_config.epochs
    assert adapter.train_time_sec_ > 0


def test_columns_are_standardized_on_the_training_rows(embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    columns = standardized_columns(adapter, embeddings)
    assert np.allclose(columns.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(columns.std(axis=0, ddof=1), 1.0, atol=1e-3)


def test_confidence_column_is_bounded(embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    output = adapter.transform(embeddings)
    confidence = output[:, -1]
    assert confidence.min() >= small_config.confidence_floor - 1e-6
    assert confidence.max() <= 1.0 + 1e-6
    assert np.allclose(output[:, :-1], confidence[:, None] * standardized_columns(adapter, embeddings), atol=1e-5)
    without = make_adapter(small_config.replace(include_confidence=False)).fit(embeddings)
    assert without.transform(embeddings).shape[1] == without.n_columns_
    assert np.array_equal(without.transform(embeddings), output[:, :-1])  # same seed, same training


def test_transform_is_independent_of_batching(embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    batched = adapter.transform(embeddings)
    one_by_one = np.vstack([adapter.transform(row) for row in embeddings])
    assert np.allclose(batched, one_by_one, atol=1e-4)
    assert np.allclose(adapter.transform(embeddings[:1]), batched[:1], atol=1e-4)
    assert np.allclose(adapter.transform(embeddings[0]), batched[:1], atol=1e-4)  # 1-D input


def test_inductive_protocol_matches_paper_protocol_on_training_rows(embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    inductive = adapter.transform(embeddings)
    paper = adapter.transform(embeddings, protocol="paper")
    assert np.allclose(inductive, paper, atol=1e-4)
    with pytest.raises(ValueError, match="at least two rows"):
        adapter.transform(embeddings[0], protocol="paper")
    with pytest.raises(ValueError, match="protocol"):
        adapter.transform(embeddings, protocol="batch")


def test_training_reduces_loss_and_decorrelates_columns(embeddings, small_config):
    trained = make_adapter(small_config).fit(embeddings)
    plain = make_adapter(small_config.replace(decorrelation_weight=0.0)).fit(embeddings)
    assert trained.history_["reconstruction"][-1] < trained.history_["reconstruction"][0]
    assert trained.mean_column_correlation(embeddings) < plain.mean_column_correlation(embeddings)
    assert np.allclose(plain.history_["decorrelation"], 0.0)


def test_same_seed_gives_identical_adapter(embeddings, small_config):
    first = make_adapter(small_config).fit(embeddings)
    second = make_adapter(small_config).fit(embeddings)
    assert torch.equal(first.model_.column_heads[0].weight, second.model_.column_heads[0].weight)
    assert np.array_equal(first.transform(embeddings), second.transform(embeddings))
    other = make_adapter(small_config, seed=7).fit(embeddings)
    assert not np.array_equal(first.transform(embeddings), other.transform(embeddings))


def test_fit_does_not_disturb_the_global_rng(embeddings, small_config):
    torch.manual_seed(123)
    expected = torch.rand(5)
    torch.manual_seed(123)
    make_adapter(small_config).fit(embeddings)
    assert torch.equal(torch.rand(5), expected)


@pytest.mark.parametrize("n_rows", [2, 20, 65, 129])  # fewer rows than a batch, or a lone last row
def test_small_and_awkward_training_sets(n_rows):
    data = make_embeddings(n_rows=n_rows, n_dims=16)
    adapter = TabAdapter(min_columns=2, max_columns=8, hidden_sizes=(16,), epochs=1, batch_size=64,
                         device="cpu").fit(data)
    assert np.isfinite(adapter.transform(data)).all()


def test_embeddings_without_variance_give_zero_columns():
    data = np.full((200, 16), 2.5, dtype=np.float32)
    adapter = TabAdapter(hidden_sizes=(16,), epochs=2, device="cpu").fit(data)
    columns = adapter.transform(data)
    assert np.isfinite(columns).all()
    assert np.allclose(columns[:, :-1], 0.0)  # exactly zero, not amplified rounding noise
    assert np.allclose(columns[:, -1], columns[0, -1])
    assert not adapter.model_.column_alive.any()


def test_accepts_tensors_and_lists(embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    reference = adapter.transform(embeddings)
    assert np.allclose(adapter.transform(torch.tensor(embeddings, dtype=torch.float64)), reference, atol=1e-4)
    assert np.array_equal(adapter.transform(embeddings.tolist()), reference)


def test_invalid_inputs_are_rejected(embeddings, small_config):
    bad = embeddings.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        make_adapter(small_config).fit(bad)
    with pytest.raises(ValueError, match="at least two"):
        make_adapter(small_config).fit(embeddings[:1])
    with pytest.raises(TypeError):
        make_adapter(small_config).fit([["a", "b"], ["c", "d"]])
    with pytest.raises(ValueError, match="shape"):
        make_adapter(small_config).fit(embeddings.reshape(600, 8, 6))
    adapter = make_adapter(small_config).fit(embeddings)
    with pytest.raises(ValueError, match="expected 48-d"):
        adapter.transform(embeddings[:, :10])
    with pytest.raises(ValueError, match="NaN or infinite"):
        adapter.transform(bad)
    with pytest.raises(RuntimeError, match="not fitted"):
        make_adapter(small_config).transform(embeddings)
    with pytest.raises(RuntimeError, match="not fitted"):
        make_adapter(small_config).save("unused.pt")


def test_save_and_load_roundtrip(tmp_path, embeddings, small_config):
    adapter = make_adapter(small_config).fit(embeddings)
    path = tmp_path / "adapter.pt"
    adapter.save(path)
    loaded = TabAdapter.load(path, device="cpu")
    assert loaded.config == adapter.config and loaded.n_columns_ == adapter.n_columns_
    assert loaded.n_parameters_ == adapter.n_parameters_
    assert np.array_equal(loaded.transform(embeddings), adapter.transform(embeddings))
    assert loaded.history_ == pytest.approx(adapter.history_)
    assert np.allclose(loaded.cumulative_variance_, adapter.cumulative_variance_)
    assert not loaded.model_.training
    other = torch.load(path, weights_only=True)  # plain tensors and Python containers only
    assert other["config"]["epochs"] == small_config.epochs


def test_fit_transform_and_verbose(embeddings, small_config, capsys):
    config = small_config.replace(epochs=10)
    columns = make_adapter(config, verbose=True).fit_transform(embeddings)
    assert columns.shape == (600, make_adapter(config).fit(embeddings).n_features_out_)
    assert "epoch  10/10" in capsys.readouterr().out


def test_statistics_use_a_subsample_for_very_large_training_sets(monkeypatch):
    import tabadapter.adapter as module
    monkeypatch.setattr(module, "_STATS_ROWS", 50)
    monkeypatch.setattr(module, "_FORWARD_CHUNK", 37)
    data = make_embeddings(n_rows=211, n_dims=12)
    adapter = TabAdapter(min_columns=2, max_columns=6, hidden_sizes=(16,), epochs=1, device="cpu").fit(data)
    columns = standardized_columns(adapter, data)
    assert np.isfinite(columns).all()
    assert np.allclose(columns.std(axis=0), 1.0, atol=0.2)


def test_repr_and_config_mapping():
    adapter = TabAdapter({"epochs": 4}, columns=5, device="cpu")
    assert "TabAdapter(" in repr(adapter) and "protocol='inductive'" in repr(adapter)
    assert adapter.config.epochs == 4 and (adapter.config.min_columns, adapter.config.max_columns) == (5, 5)
