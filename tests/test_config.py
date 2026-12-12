import pytest

from tabadapter import TabAdapter, TabAdapterConfig


def test_defaults_are_the_paper_configuration():
    config = TabAdapterConfig()
    assert config.variance_threshold == 0.99
    assert (config.min_columns, config.max_columns) == (8, 120)
    assert config.hidden_sizes == (256, 128)
    assert config.dropout == 0.1
    assert (config.epochs, config.learning_rate, config.weight_decay, config.batch_size) == (30, 1e-3, 1e-4, 128)
    assert config.decorrelation_weight == 0.5
    assert config.confidence_floor == 0.1
    assert config.pca_init is True
    assert (config.init_ridge, config.init_scale) == (1e-3, 0.1)
    assert config.include_confidence is True


def test_hidden_sizes_become_a_tuple():
    assert TabAdapterConfig(hidden_sizes=[64, 32]).hidden_sizes == (64, 32)


def test_dict_roundtrip():
    config = TabAdapterConfig(epochs=7, hidden_sizes=[64])
    restored = TabAdapterConfig.from_dict(config.to_dict())
    assert restored == config
    assert config.to_dict()["hidden_sizes"] == [64]  # JSON-friendly


def test_unknown_field_is_rejected():
    with pytest.raises(ValueError, match="unknown configuration fields"):
        TabAdapterConfig.from_dict({"epochs": 3, "typo": 1})
    with pytest.raises(TypeError):
        TabAdapterConfig(typo=1)


def test_replace_returns_a_copy():
    config = TabAdapterConfig()
    changed = config.replace(epochs=5)
    assert changed.epochs == 5 and config.epochs == 30


@pytest.mark.parametrize("changes", [
    {"variance_threshold": 0.0}, {"variance_threshold": 1.5},
    {"min_columns": 0}, {"max_columns": 4},
    {"hidden_sizes": ()}, {"hidden_sizes": (32, 0)},
    {"dropout": 1.0}, {"epochs": 0}, {"batch_size": 1},
    {"learning_rate": 0.0}, {"weight_decay": -1.0},
    {"decorrelation_weight": -0.1}, {"confidence_floor": 1.2},
    {"init_ridge": 0.0}, {"init_scale": 0.0},
])
def test_invalid_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        TabAdapter(**changes)


def test_fixed_columns_override_the_pca_choice(embeddings):
    adapter = TabAdapter(columns=5, min_columns=4, max_columns=12, hidden_sizes=(16,), epochs=1).fit(embeddings)
    assert adapter.n_columns_ == 5


def test_config_and_keywords_are_mutually_exclusive():
    with pytest.raises(TypeError, match="not both"):
        TabAdapter(TabAdapterConfig(), epochs=1)
    with pytest.raises(TypeError):
        TabAdapter(config=42)
    with pytest.raises(ValueError, match="protocol"):
        TabAdapter(protocol="batch")
