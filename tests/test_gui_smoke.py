"""Real Qt integration test for TabMain's signal wiring - offscreen, no
camera/model involved (unlike TabCammy, whose __init__ opens a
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
    from PySide6.QtWidgets import QMainWindow
    from uiload import load_ui

    window = QMainWindow()
    load_ui(window)
    qtbot.addWidget(window)
    return window


def test_tab_main_constructs_and_wires_signals(bare_main_window):
    from tab_main import TabMain

    tab = TabMain(bare_main_window)

    assert tab.connected_serial is None
    assert bare_main_window.refreshButtonADB.receivers("2clicked(bool)") >= 1


@pytest.fixture
def tab_without_phone(bare_main_window, monkeypatch):
    """A TabMain that never runs adb or scrcpy."""
    from tab_main import TabMain

    tab = TabMain(bare_main_window)
    monkeypatch.setattr(tab, "load_cameras", lambda: None)
    monkeypatch.setattr(tab, "load_lenses", lambda: None)
    monkeypatch.setattr(tab, "load_device_name", lambda serial: None)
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
    assert bare_main_window.comboPhone.currentText() == "Pixel 8"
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

    def shown(combo):
        return combo.currentText(), combo.placeholderText()

    # Empty fields, with the default greyed out.
    assert shown(window.comboCamera) == ("", "Main")
    assert shown(window.comboResolution) == ("", "1920x1080 (1080p Full HD)")
    assert shown(window.comboFPS) == ("", "30")
    assert shown(window.comboBitrate) == ("", "40M")
    args = tab_without_phone.stream_args("/dev/video9")
    assert "--camera-size=1920x1080" in args
    assert not any(a.startswith("--camera-id=") for a in args)  # scrcpy's default

    window.comboCamera.setCurrentIndex(1)
    assert shown(window.comboResolution) == ("", "640x480 (480p SD)")
    assert shown(window.comboFPS) == ("", "15")


def test_side_panels_toggle_and_are_remembered(bare_main_window, qtbot, tmp_path):
    from PySide6.QtWidgets import QMainWindow
    from uiload import load_ui
    from panels import Panels

    config = tmp_path / "config.json"
    seen = []
    panels = Panels(bare_main_window, config, seen.append)
    bare_main_window.show()
    narrow = bare_main_window.width()
    assert bare_main_window.sidePanel.isHidden()

    def click(button):
        button.click()
        qtbot.waitUntil(lambda: panels.animation.state() == panels.animation.State.Stopped)

    # It slides: part way through, the window is between the two widths.
    panels.preview_button.click()
    qtbot.wait(100)
    part_way = bare_main_window.width()
    qtbot.waitUntil(lambda: panels.animation.state() == panels.animation.State.Stopped)
    assert narrow < part_way < bare_main_window.width()
    assert not bare_main_window.sidePanel.isHidden()
    assert bare_main_window.groupTerminal.isHidden()
    assert bare_main_window.width() > narrow
    assert seen == [False, True]

    # Debug opens beside the preview, not under it.
    one_panel = bare_main_window.width()
    click(panels.debug_button)
    assert bare_main_window.width() > one_panel
    preview, debug = bare_main_window.videoPreviewGroup, bare_main_window.groupTerminal
    left = preview.mapTo(bare_main_window, preview.rect().topLeft())
    right = debug.mapTo(bare_main_window, debug.rect().topLeft())
    assert right.x() >= left.x() + preview.width()
    assert right.y() == left.y()
    click(panels.debug_button)
    assert bare_main_window.width() == one_panel

    reopened = QMainWindow()
    load_ui(reopened)
    qtbot.addWidget(reopened)
    assert Panels(reopened, config).preview_button.isChecked()

    click(panels.preview_button)
    assert bare_main_window.sidePanel.isHidden()
    assert seen[-1] is False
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
    from PySide6.QtCore import QObject
    from process import AsyncCommand

    results = []
    parent = QObject()
    AsyncCommand(program, arguments, 500, results.append, parent).start()
    qtbot.waitUntil(lambda: bool(results), timeout=3000)
    qtbot.wait(100)

    assert [r.error for r in results] == [error]


def test_custom_opens_a_box_and_only_valid_values_stick(tab_without_phone, bare_main_window):
    import choices

    window = bare_main_window
    combo, box = window.comboResolution, window.customResolution
    changes = []
    tab_without_phone.settings_changed.connect(lambda: changes.append(choices.value(combo, box)))
    assert box.isHidden()

    combo.setCurrentText(choices.CUSTOM)
    assert not box.isHidden()
    assert changes == []  # nothing typed yet

    box.setText("1600x900")
    box.editingFinished.emit()
    box.setText("huge")
    box.editingFinished.emit()
    assert changes == ["1600x900", "1920x1080"]
    assert box.text() == ""

    combo.setCurrentText(choices.label("1280x720"))
    assert box.isHidden()
    assert changes[-1] == "1280x720"


def test_phone_is_listed_by_its_retail_name(tab_without_phone, bare_main_window):
    from process import CommandResult

    tab_without_phone._show_devices(adb_listing("ABC device model:SM_S921B"))
    tab_without_phone._show_device_name("ABC", CommandResult(
        returncode=0, stdout="manufacturer=samsung\ndefault=Galaxy S24\n"
    ))

    assert bare_main_window.comboPhone.currentText() == "Samsung Galaxy S24"
    assert tab_without_phone.connected_serial == "ABC"


def test_custom_values_the_camera_cannot_do_are_refused(tab_without_phone, bare_main_window):
    import choices
    from process import CommandResult

    tab_without_phone.connected_serial = "GOOD"
    tab_without_phone._show_cameras("GOOD", CommandResult(returncode=0, stdout=(
        "--camera-id=0 (back, 4080x3060, fps={30, 60})\n - 1920x1080\n - 1920x1440\n"
    )))
    window = bare_main_window
    window.comboResolution.setCurrentText(choices.CUSTOM)

    window.customResolution.setText("1600x720")
    window.customResolution.editingFinished.emit()
    assert window.customResolution.text() == ""
    assert "can't do 1600x720" in window.statusbar.currentMessage()
    assert window.customResolution.placeholderText() == "1600x720 not supported"

    window.customResolution.setText("1920x1440")
    window.customResolution.editingFinished.emit()
    assert window.customResolution.text() == "1920x1440"


def test_serial_numbers_show_only_in_debug_mode(tab_without_phone, bare_main_window):
    tab = tab_without_phone
    window = bare_main_window
    tab._show_devices(adb_listing("SER1 device model:Pixel_8", "SER2 device model:Pixel_8"))
    tab.log("Capture failed: Could not find ADB device SER1")

    def shown():
        phones = [window.comboPhone.itemText(i) for i in range(window.comboPhone.count())]
        return phones, window.statusbar.currentMessage()

    assert shown() == (["Pixel 8 #1", "Pixel 8 #2"], "Capture failed: Could not find ADB device Pixel 8 #1")

    tab.set_debug_mode(True)
    assert shown()[0] == ["Pixel 8 (SER1)", "Pixel 8 (SER2)"]
    tab.log("Connected to SER2")
    assert shown()[1] == "Connected to SER2"

    tab.set_debug_mode(False)
    assert shown() == (["Pixel 8 #1", "Pixel 8 #2"], "Connected to Pixel 8 #2")


def test_cameras_are_named_and_the_lens_note_can_be_dismissed(tab_without_phone, bare_main_window):
    from process import CommandResult

    tab = tab_without_phone
    tab.connected_serial = "GOOD"
    window = bare_main_window
    cameras = CommandResult(returncode=0, stdout=(
        "--camera-id=0 (back, 4080x3060, fps={30})\n--camera-id=2 (back, 4000x3000, fps={30})\n"
    ))
    dump = "".join(
        f"== Camera HAL device device@1.1/internal/{n} (v1.2) static information: ==\n"
        f"  android.lens.facing (80005): byte[1]\n    [BACK ]\n"
        f"  android.lens.info.availableFocalLengths (90002): float[1]\n    [{focal} ]\n"
        f"  android.sensor.info.physicalSize (f0005): float[2]\n    [{size} ]\n"
        for n, focal, size in ((0, 7.0, "3.648 2.736"), (2, 2.2, "5.6 4.2"), (20, 5.4, "8.16 6.12"))
    )

    tab._show_cameras("GOOD", cameras)
    window.comboCamera.setCurrentIndex(1)
    assert window.buttonLensNote.isHidden()
    tab._show_lenses("GOOD", CommandResult(returncode=0, stdout=dump))

    assert [window.comboCamera.itemText(i) for i in range(2)] == ["Main", "Ultrawide"]
    assert window.comboCamera.currentData() == "2"  # selection survives renaming
    assert not window.buttonLensNote.isHidden()
    assert "telephoto" in tab.lens_note()

    tab.dismiss_lens_note()
    tab._label_cameras()
    assert window.buttonLensNote.isHidden()

    # A new run of the app shows it again.
    from tab_main import TabMain

    assert TabMain(window).dismissed_lens_notes == set()


def test_resolutions_show_everyday_names_but_send_plain_numbers(tab_without_phone, bare_main_window):
    import choices

    tab_without_phone.connected_serial = "GOOD"
    combo = bare_main_window.comboResolution
    combo.setCurrentText("3840x2160 (4K)")

    assert choices.value(combo, bare_main_window.customResolution) == "3840x2160"
    assert "--camera-size=3840x2160" in tab_without_phone.stream_args(None)


def test_extra_arguments_live_in_the_debug_panel(bare_main_window):
    window = bare_main_window
    assert window.groupTerminal.isAncestorOf(window.lineOther)


class FakeCamera:
    cap = None
    connecting = False

    def connect_when_ready(self):
        self.connecting = True

    def start_camera(self):
        self.cap = "webcam"

    def stop_camera(self):
        self.cap, self.connecting = None, False


def test_one_button_starts_and_stops_the_stream_and_camera(tab_without_phone, bare_main_window, monkeypatch):
    from capture import CaptureControl

    phone, camera = tab_without_phone, FakeCamera()

    def start():
        phone.scrcpyProcess = object()
        phone.stream_changed.emit()

    def stop():
        if phone.scrcpyProcess:
            phone.scrcpyProcess = None
            phone.stream_changed.emit()

    monkeypatch.setattr(phone, "start_scrcpy", start)
    monkeypatch.setattr(phone, "stop_scrcpy", stop)
    button = bare_main_window.buttonCapture
    CaptureControl(button, phone, camera)

    button.click()  # no phone: just the webcam
    assert camera.cap and not phone.scrcpyProcess
    assert button.text() == "Stop Capture"
    button.click()
    assert camera.cap is None and button.text() == "Start Capture"

    phone.connected_serial = "GOOD"
    button.click()
    assert phone.scrcpyProcess and camera.connecting

    restarted = []
    monkeypatch.setattr(phone, "restart_scrcpy", lambda: (stop(), start(), restarted.append(1)))
    phone.decoder_failed.emit()  # hardware decoding gave up: start over
    assert restarted and camera.connecting and button.text() == "Stop Capture"

    stop()  # the stream dies on its own
    assert not camera.connecting and button.text() == "Start Capture"


def test_more_settings_slides_open_and_shut(bare_main_window, qtbot):
    from panels import Collapsible

    window = bare_main_window
    more = Collapsible(window, window.buttonMore, window.moreSettings)
    window.show()
    window.tabWidget.setCurrentIndex(0)
    height = window.height()
    assert not window.comboBitrate.isVisible()

    for opened in (True, False):
        window.buttonMore.click()
        qtbot.waitUntil(lambda: more.animation.state() == more.animation.State.Stopped)
        assert window.comboBitrate.isVisible() is opened
    assert window.height() == height


def test_settings_survive_a_restart(tab_without_phone, bare_main_window, qtbot, tmp_path):
    from PySide6.QtWidgets import QMainWindow
    from uiload import load_ui
    from process import CommandResult
    from settings import SettingsStore
    from tab_main import TabMain
    import choices

    config = tmp_path / "config.json"
    cameras = CommandResult(returncode=0, stdout=(
        "--camera-id=0 (back, 4080x3060, fps={30, 60})\n - 3840x2160\n - 1920x1080\n"
        "--camera-id=1 (front, 640x480, fps={30, 60})\n - 3840x2160\n - 1920x1080\n"
    ))
    tab, window = tab_without_phone, bare_main_window
    store = SettingsStore(window, tab, config)
    tab.connected_serial = "GOOD"
    tab._show_cameras("GOOD", cameras)
    window.comboCamera.setCurrentIndex(1)
    window.comboResolution.setCurrentText(choices.label("3840x2160"))
    window.comboBitrate.setCurrentText(choices.CUSTOM)
    window.customBitrate.setText("12M")
    window.customBitrate.editingFinished.emit()
    window.checkBoxCenterStage.setChecked(False)

    again = QMainWindow()
    load_ui(again)
    qtbot.addWidget(again)
    tab2 = TabMain(again)
    SettingsStore(again, tab2, config)
    assert choices.value(again.comboResolution, again.customResolution) == "3840x2160"
    assert choices.value(again.comboBitrate, again.customBitrate) == "12M"
    assert again.comboFPS.currentIndex() == -1  # never picked: follows the default
    assert not again.checkBoxCenterStage.isChecked()
    tab2.connected_serial = "GOOD"
    tab2._show_cameras("GOOD", cameras)
    assert again.comboCamera.currentData() == "1"


def test_the_decoding_chip_is_always_shown(tab_without_phone, bare_main_window):
    from hwdecode import Chip

    tab, label = tab_without_phone, bare_main_window.labelDecoder
    first, second = Chip("NVIDIA GTX 1650", "cuda", ""), Chip("AMD graphics", "vaapi", "/dev/x")
    tab.chips = [first, second]
    tab._show_decoder()
    assert label.text() == "Decoder: NVIDIA GTX 1650"

    tab.scrcpyProcess, tab.decoding_chip = object(), first
    tab._show_decoder()
    assert label.text() == "Decoding: NVIDIA GTX 1650"

    tab.scrcpyProcess = None
    tab._fall_back()
    tab._show_decoder()
    assert label.text() == "Decoder: AMD graphics"
    tab.failed_chips.add(second)
    tab._show_decoder()
    assert label.text() == "Decoder: CPU"


def test_android_below_12_warns_and_refuses_capture(tab_without_phone, bare_main_window, monkeypatch):
    from capture import CaptureControl
    from process import CommandResult

    tab, window = tab_without_phone, bare_main_window
    camera = FakeCamera()
    CaptureControl(window.buttonCapture, tab, camera)
    tab.connected_serial = "OLDPHONE"
    tab._states = {"OLDPHONE": "device"}
    tab._show_cameras("OLDPHONE", CommandResult(returncode=0, stdout=(
        "--camera-id=0 (back, 1920x1080, fps={30})\n - 1920x1080\n"
    )))
    assert tab.cameras

    # Android 10 arrives: clears cameras, disables Start Capture, warns in status bar.
    tab._show_device_name("OLDPHONE", CommandResult(
        returncode=0, stdout="manufacturer=samsung\nmodel=SM-A750F\nsdk=29\nrelease=10\n"
    ))
    assert tab.cameras == {}
    assert window.comboCamera.placeholderText() == "Android 12+ required"
    assert not window.buttonCapture.isEnabled()
    assert "Android 12 or newer" in window.buttonCapture.toolTip()
    assert "Android 10 (API 29)" in window.statusbar.currentMessage()

    # Even if start_scrcpy is called directly, it refuses outright.
    monkeypatch.setattr(tab, "_v4l2_sink", lambda: pytest.fail("should refuse before loopback"))
    tab.start_scrcpy()
    assert tab.scrcpyProcess is None

    # Late camera listing from before the SDK arrived is ignored.
    tab._show_cameras("OLDPHONE", CommandResult(returncode=0, stdout=(
        "--camera-id=0 (back, 1920x1080, fps={30})\n - 1920x1080\n"
    )))
    assert tab.cameras == {}

    # Switching to an Android 12+ phone re-enables capture and clears the placeholder.
    monkeypatch.setattr(tab, "load_cameras", lambda: None)
    monkeypatch.setattr(tab, "load_lenses", lambda: None)
    monkeypatch.setattr(tab, "refresh_battery", lambda: None)
    tab.android_versions["NEWPHONE"] = (37, "17")
    tab.select_device("NEWPHONE")
    assert window.buttonCapture.isEnabled()
    assert window.buttonCapture.toolTip() == ""
    assert window.comboCamera.placeholderText() == ""


def test_screen_attention_warns_without_blocking(tab_without_phone, bare_main_window):
    from process import CommandResult

    tab, window = tab_without_phone, bare_main_window
    tab.connected_serial = "S24"
    tab._states = {"S24": "device"}
    tab._show_device_name("S24", CommandResult(
        returncode=0,
        stdout=(
            "manufacturer=samsung\ndefault=Galaxy S24\nsdk=37\nrelease=17\n"
            "intelligent_sleep=1\nadaptive_sleep=1\n"
        ),
    ))
    assert tab.screen_attention["S24"] is True
    assert "Keep screen on while viewing" in window.statusbar.currentMessage()
    assert window.buttonCapture.isEnabled()  # warning only, not a refusal

    tab._show_device_name("S24", CommandResult(
        returncode=0,
        stdout=(
            "manufacturer=samsung\ndefault=Galaxy S24\nsdk=37\nrelease=17\n"
            "intelligent_sleep=0\nadaptive_sleep=0\n"
        ),
    ))
    assert tab.screen_attention["S24"] is False
