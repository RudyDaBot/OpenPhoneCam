import copy
import os

# Both PyQt5 and PyQt6 are installed on this machine; pin pytest-qt to the
# one the app actually uses so it doesn't pick PyQt5 by binding-detection
# order and hand back the wrong QWidget class.
os.environ.setdefault("PYTEST_QT_API", "pyqt6")

import pytest

from framing import DEFAULT_TRACKER_CONFIG


@pytest.fixture
def tracker_config():
    return copy.deepcopy(DEFAULT_TRACKER_CONFIG)
