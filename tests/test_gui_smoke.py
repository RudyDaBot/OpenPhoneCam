"""Real Qt integration test for TabMain's signal wiring - offscreen, no
camera/model involved (unlike TabCammy, whose __init__ loads YOLO + opens a
VideoCapture, which would mean mocking half the pipeline to test).

Run with: QT_QPA_PLATFORM=offscreen pytest -m gui
"""

import sys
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


@pytest.fixture
def tab_without_phone(bare_main_window, monkeypatch):
    """A TabMain that never runs adb or scrcpy."""
    from tab_main import TabMain

    tab = TabMain(bare_main_window)
    monkeypatch.setattr(tab, "load_cameras", lambda: None)
    monkeypatch.setattr(tab, "refresh_battery", lambda: None)
    return tab


def adb_listing(*lines):
    from process import CommandResult

    return CommandResult(returncode=0, stdout="List of devices attached\n" + "\n".join(lines))


def test_first_ready_phone_is_selected(tab_without_phone, bare_main_window):
    tab_without_phone._show_devices(adb_listing(
        "BAD unauthorized usb:1-1",
        "GOOD device usb:1-2 model:Pixel_8",
    ))

    assert tab_without_phone.connected_serial == "GOOD"
    assert bare_main_window.comboPhone.currentText() == "Pixel 8 (GOOD)"
    assert not bare_main_window.comboPhone.model().item(0).isEnabled()


def test_unplugged_phone_is_dropped_on_refresh(tab_without_phone, bare_main_window):
    tab_without_phone._show_devices(adb_listing("GOOD device"))
    tab_without_phone._show_devices(adb_listing())

    assert tab_without_phone.connected_serial is None
    assert bare_main_window.comboPhone.count() == 0


def test_camera_choice_fills_resolution_and_fps(tab_without_phone, bare_main_window):
    from process import CommandResult

    tab_without_phone.connected_serial = "GOOD"
    tab_without_phone._show_cameras("GOOD", CommandResult(returncode=0, stdout=(
        "--camera-id=0 (back, 4080x3060, fps={30, 60})\n - 4080x3060\n - 1920x1080\n"
        "--camera-id=1 (front, 640x480, fps={15})\n - 640x480\n"
    )))
    window = bare_main_window
    assert (window.comboResolution.currentText(), window.comboFPS.currentText()) == ("1920x1080", "30")
    args = tab_without_phone.stream_args("/dev/video9")
    assert "--camera-id=0" in args and "--camera-size=1920x1080" in args

    window.comboCamera.setCurrentIndex(1)
    assert (window.comboResolution.currentText(), window.comboFPS.currentText()) == ("640x480", "15")


def test_side_panels_toggle_and_are_remembered(bare_main_window, qtbot, tmp_path):
    from PyQt6.QtWidgets import QMainWindow
    from PyQt6 import uic
    from panels import Panels

    config = tmp_path / "config.json"
    seen = []
    panels = Panels(bare_main_window, config, seen.append)
    bare_main_window.show()
    narrow = bare_main_window.width()
    assert bare_main_window.sidePanel.isHidden()

    panels.preview_button.click()
    assert not bare_main_window.sidePanel.isHidden()
    assert bare_main_window.groupTerminal.isHidden()
    assert bare_main_window.width() > narrow
    assert seen == [False, True]

    reopened = QMainWindow()
    uic.loadUi(str(SRC_DIR / "newMainWindow.ui"), reopened)
    qtbot.addWidget(reopened)
    assert Panels(reopened, config).preview_button.isChecked()

    panels.preview_button.click()
    assert bare_main_window.sidePanel.isHidden()
    assert bare_main_window.width() == narrow


def test_app_messages_reach_the_status_bar_but_scrcpy_output_does_not(bare_main_window):
    from tab_main import TabMain

    tab = TabMain(bare_main_window)
    tab.log("app message")
    tab.log("[scrcpy] noise", status=False)

    assert bare_main_window.statusbar.currentMessage() == "app message"
    assert "noise" in bare_main_window.textTerminal.toPlainText()


def test_missing_scrcpy_is_reported_not_logged_as_started(bare_main_window, qtbot, monkeypatch, tmp_path):
    import tab_main

    monkeypatch.setattr(tab_main, "IS_LINUX", False)  # no loopback setup
    monkeypatch.setenv("PATH", str(tmp_path))
    tab = tab_main.TabMain(bare_main_window)
    tab.connected_serial = "ABC123"

    tab.start_scrcpy()

    terminal = bare_main_window.textTerminal
    qtbot.waitUntil(lambda: "failed to start" in terminal.toPlainText())
    assert "scrcpy started" not in terminal.toPlainText()
    assert tab.scrcpyProcess is None


def test_battery_result_for_a_deselected_device_is_ignored(bare_main_window):
    from process import CommandResult
    from tab_main import TabMain

    tab = TabMain(bare_main_window)
    tab.connected_serial = "NEW"
    bare_main_window.batteryPercentage.setValue(50)

    tab._show_battery("OLD", CommandResult(error="timed out"))

    assert tab.connected_serial == "NEW"
    assert bare_main_window.batteryPercentage.value() == 50


@pytest.mark.parametrize("program, arguments, error", [
    ("definitely-not-a-program", [], "not found"),
    (sys.executable, ["-c", "import time; time.sleep(5)"], "timed out"),
    (sys.executable, ["-c", "print('ok')"], None),
])
def test_async_command_reports_once(qtbot, program, arguments, error):
    from PyQt6.QtCore import QObject
    from process import AsyncCommand

    results = []
    parent = QObject()
    AsyncCommand(program, arguments, 500, results.append, parent).start()
    qtbot.waitUntil(lambda: bool(results), timeout=3000)
    qtbot.wait(100)

    assert [r.error for r in results] == [error]
