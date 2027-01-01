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
    # Laptop webcams usually take 0 and 1, so stay clear of them.
    "device_index": 9,
    # Optional side panels, remembered between runs.
    "show_preview": False,
    "show_debug": False,
}


def load_config(path=None):
    """Load config from `path` (default CONFIG_PATH). Accepts an explicit
    path so tests can use tmp_path instead of monkeypatching module state."""
    path = Path(path) if path is not None else CONFIG_PATH

    if not path.exists():
        save_config(DEFAULTS, path)
        return dict(DEFAULTS)

    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Warning: failed to read {path} ({e}), using defaults.")
        return dict(DEFAULTS)

    merged = dict(DEFAULTS)
    merged.update(data)
    return merged


def save_config(config, path=None):
    path = Path(path) if path is not None else CONFIG_PATH
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
