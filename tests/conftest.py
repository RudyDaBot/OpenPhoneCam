import copy
import os

# Several Qt bindings are installed on this machine; pin pytest-qt to the
# one the app actually uses so it does not pick another by binding-detection
# order and hand back the wrong QWidget class.
os.environ.setdefault("PYTEST_QT_API", "pyside6")

import pytest

from framing import DEFAULT_TRACKER_CONFIG


@pytest.fixture
def tracker_config():
    return copy.deepcopy(DEFAULT_TRACKER_CONFIG)
