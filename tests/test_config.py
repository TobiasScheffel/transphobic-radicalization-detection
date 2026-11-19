import random

import pytest

import fraud_detection
from fraud_detection.config import PROJECT_ROOT, load_config, set_seed


def test_package_has_version():
    assert fraud_detection.__version__ == "0.1.0"


def test_default_config_loads_from_relative_path():
    config = load_config("configs/default.yaml")
    assert config["seed"] == 42
    assert config["paths"]["raw_data"] == "data/raw"


def test_load_config_accepts_absolute_path():
    config = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    assert "paths" in config


def test_load_config_rejects_non_mapping(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad)


def test_set_seed_makes_python_rng_reproducible():
    set_seed(123)
    first = [random.random() for _ in range(3)]
    set_seed(123)
    second = [random.random() for _ in range(3)]
    assert first == second


@pytest.mark.parametrize("bad_seed", ["42", 4.2, True, None])
def test_set_seed_rejects_non_int(bad_seed):
    with pytest.raises(TypeError):
        set_seed(bad_seed)
