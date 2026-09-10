import json

from config import load_config, save_config, DEFAULTS


def test_load_config_creates_defaults_when_missing(tmp_path):
    path = tmp_path / "config.json"
    assert not path.exists()

    config = load_config(path)

    assert config == DEFAULTS
    assert path.exists()


def test_load_config_merges_with_defaults(tmp_path):
    path = tmp_path / "config.json"
    save_config({"device_index": 3}, path)

    config = load_config(path)
    assert config["device_index"] == 3


def test_load_config_preserves_unknown_keys(tmp_path):
    path = tmp_path / "config.json"
    save_config({"device_index": 2, "future_setting": "x"}, path)

    config = load_config(path)
    assert config["future_setting"] == "x"


def test_load_config_falls_back_on_corrupt_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not valid json")

    config = load_config(path)
    assert config == DEFAULTS


def test_save_then_load_round_trip(tmp_path):
    path = tmp_path / "config.json"
    save_config({"device_index": 7}, path)

    raw = json.loads(path.read_text())
    assert raw["device_index"] == 7
    assert load_config(path)["device_index"] == 7
