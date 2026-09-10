"""User-editable runtime settings, kept separate from tuning constants in code.

config.json lives next to this file (created with defaults on first run) so
switching which local video device the phone feed comes in on doesn't require
editing Python source.
"""

import json
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SRC_DIR / "config.json"

DEFAULTS = {
    "device_index": 1,
}


def load_config():
    if not CONFIG_PATH.exists():
        save_config(DEFAULTS)
        return dict(DEFAULTS)

    try:
        with open(CONFIG_PATH, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Warning: failed to read {CONFIG_PATH} ({e}), using defaults.")
        return dict(DEFAULTS)

    merged = dict(DEFAULTS)
    merged.update(data)
    return merged


def save_config(config):
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
