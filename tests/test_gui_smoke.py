"""Real Qt integration test for TabMain's signal wiring - offscreen, no
camera/model involved (unlike TabCammy, whose __init__ loads YOLO + opens a
VideoCapture, which would mean mocking half the pipeline to test).

Run with: QT_QPA_PLATFORM=offscreen pytest -m gui
"""

from pathlib import Path

import pytest

pytestqt = pytest.importorskip("pytestqt")

pytestmark = pytest.mark.gui

SRC_DIR = Path(__file__).resolve().parent.parent / "src"


@pytest.fixture
def bare_main_window(qtbot):
    from PyQt6 import uic
    from PyQt6.QtWidgets import QMainWindow

    window = QMainWindow()
    uic.loadUi(str(SRC_DIR / "newMainWindow.ui"), window)
    qtbot.addWidget(window)
    return window


def test_tab_main_constructs_and_wires_signals(bare_main_window):
    from tab_main import TabMain

    tab = TabMain(bare_main_window)

    assert tab.connected_serial is None
    assert bare_main_window.refreshButtonADB.receivers(bare_main_window.refreshButtonADB.clicked) >= 1


def test_selecting_a_device_sets_connected_serial(bare_main_window, qtbot):
    from PyQt6 import QtCore
    from PyQt6.QtWidgets import QListWidgetItem
    from tab_main import TabMain, SERIAL_ROLE

    tab = TabMain(bare_main_window)

    item = QListWidgetItem("ABC123")
    item.setData(SERIAL_ROLE, "ABC123")
    bare_main_window.listADBDevices.addItem(item)
    bare_main_window.listADBDevices.setCurrentItem(item)

    assert tab.connected_serial == "ABC123"
