from pathlib import Path

from PyQt6 import QtCore, QtGui

import uilog
from adb import (
    parse_device_list,
    parse_device_models,
    parse_battery_level,
    parse_camera_sizes,
    build_scrcpy_args,
)
from config import load_config
from loopback import IS_LINUX, device_path, ensure_v4l2loopback, is_loopback
from process import AsyncCommand
from sessionlog import session_log, DEFAULT_LOG_DIR
PREFERRED_SIZE = "1920x1080"
PREFERRED_FPS = "30"


def _refill(combo, entries, preferred):
    """Replace a combo's (text, data) entries without signals, keeping the
    current choice if it is still offered, else `preferred`, else the first."""
    current = combo.currentText()
    combo.blockSignals(True)
    combo.clear()
    for text, data in entries:
        combo.addItem(text, data)
    for choice in (current, preferred):
        index = combo.findText(choice)
        if index >= 0:
            combo.setCurrentIndex(index)
            break
    combo.blockSignals(False)


class TabMain(QtCore.QObject):
    def __init__(self, ui):
        super().__init__(ui)
        self.ui = ui

        self.scrcpyProcess = None
        self.connected_serial = None
        self._commands = {}  # name -> AsyncCommand still running

        self.running_args = None  # what the current scrcpy was started with
        self.cameras = {}  # id -> entry from parse_camera_sizes

        self.refreshTimer = QtCore.QTimer(self.ui)
        self.refreshTimer.setInterval(2000)
        self.refreshTimer.timeout.connect(self.refresh)

        self.ui.refreshButtonADB.clicked.connect(self.list_adb_devices)
        self.ui.comboPhone.currentIndexChanged.connect(self.on_phone_changed)
        self.ui.comboCamera.currentIndexChanged.connect(self.show_camera_options)
        self.ui.buttonCapture.clicked.connect(self.toggle_capture)

        self.ui.buttonLog.clicked.connect(self.toggle_logging)
        self.ui.buttonOpenLog.clicked.connect(self.open_log_location)

    def log(self, text, status=True):
        uilog.log(self.ui, text, status)

    def _log_dir(self):
        return Path(self.ui.lineLog.text().strip() or DEFAULT_LOG_DIR).expanduser()

    def start_logging(self):
        try:
            path = session_log.start(self._log_dir())
        except (OSError, RuntimeError) as e:
            self.log(f"Couldn't start logging: {e}")
            return
        self.ui.buttonLog.setText("Stop Logging")
        self.log(f"Logging to {path}")

    def stop_logging(self):
        if session_log.active:
            self.log("Logging stopped.")
            session_log.stop()
        self.ui.buttonLog.setText("Start Logging")

    def toggle_logging(self):
        if session_log.active:
            self.stop_logging()
        else:
            self.start_logging()

    def open_log_location(self):
        try:
            directory = self._log_dir()
            directory.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError) as e:
            self.log(f"Couldn't open log location: {e}")
            return
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(directory))):
            self.log(f"Couldn't open {directory}")

    def _run(self, name, program, arguments, timeout_ms, on_done):
        """Start a command unless one with this name is still running."""
        if name in self._commands:
            return

        def done(result):
            del self._commands[name]
            on_done(result)

        command = AsyncCommand(program, arguments, timeout_ms, done, self)
        self._commands[name] = command
        command.start()

    def read_process_output(self, process):

        out = process.readAllStandardOutput().data().decode(errors="replace")
        err = process.readAllStandardError().data().decode(errors="replace")
        if out:
            for line in out.splitlines():
                self.log(f"[scrcpy] {line}", status=False)
        if err:
            for line in err.splitlines():
                self.log(f"[scrcpy-err] {line}", status=False)

    def list_adb_devices(self):
        self._run("devices", "adb", ["devices", "-l"], 5000, self._show_devices)

    def _show_devices(self, result):
        if result.error:
            self.log(f"adb devices: {result.error}")
            return

        devices = parse_device_list(result.stdout)
        models = parse_device_models(result.stdout)
        combo = self.ui.comboPhone
        combo.blockSignals(True)
        combo.clear()
        ready = []
        for serial, state in devices:
            name = f"{models[serial]} ({serial})" if serial in models else serial
            combo.addItem(name if state == "device" else f"{name} - {state}", serial)
            if state == "device":
                ready.append(serial)
            else:
                combo.model().item(combo.count() - 1).setEnabled(False)

        chosen = self.connected_serial if self.connected_serial in ready else next(iter(ready), None)
        combo.setCurrentIndex(combo.findData(chosen) if chosen else -1)
        combo.blockSignals(False)

        if chosen:
            self.select_device(chosen)
        else:
            if self.connected_serial:
                self.disconnect_device()
            self.log("No phone ready. Check the cable and USB debugging, then Refresh.")

    def on_phone_changed(self, index):
        serial = self.ui.comboPhone.itemData(index)
        if serial:
            self.select_device(serial)

    def select_device(self, serial):
        if serial != self.connected_serial:
            self.stop_scrcpy()
            self.connected_serial = serial
            self._show_no_cameras()
            self.log(f"Connected to {serial}")
            self.refreshTimer.start()
            self.refresh_battery()
        if not self.cameras:
            self.load_cameras()

    def disconnect_device(self):
        self.refreshTimer.stop()
        self.stop_scrcpy()
        self.connected_serial = None
        self.ui.comboPhone.setCurrentIndex(-1)
        self._show_no_cameras()
        self.ui.batteryPercentage.setValue(0)
        self.log("Device disconnected.")

    def refresh(self):
        if not self.connected_serial:
            return
        self.refresh_battery()

    def refresh_battery(self):
        serial = self.connected_serial
        self._run(
            "battery", "adb", ["-s", serial, "shell", "dumpsys", "battery"], 3000,
            lambda result: self._show_battery(serial, result),
        )

    def _show_battery(self, serial, result):
        if serial != self.connected_serial:
            return
        if result.error or result.returncode != 0 or not result.stdout:
            self.log(f"Device lost during battery check ({result.error or result.stderr.strip() or 'no output'}).")
            self.disconnect_device()
            return

        level = parse_battery_level(result.stdout)
        if level is not None:
            self.ui.batteryPercentage.setValue(level)

    def load_cameras(self):
        serial = self.connected_serial
        self._run(
            f"cameras:{serial}", "scrcpy", ["--list-camera-sizes", "-s", serial], 10000,
            lambda result: self._show_cameras(serial, result),
        )

    def _show_cameras(self, serial, result):
        if serial != self.connected_serial:
            return
        if result.error:
            self.log(f"Listing cameras: {result.error}")
            return

        cameras = parse_camera_sizes(result.stdout)
        if not cameras:
            self.log("No cameras found (or scrcpy failed): " + (result.stderr.strip() or "no output"))
            return

        self.cameras = {camera["id"]: camera for camera in cameras}
        entries = [
            (f"{c['id']} ({c['facing']})" if c["facing"] else c["id"], c["id"]) for c in cameras
        ]
        _refill(self.ui.comboCamera, entries, entries[0][0])
        self.show_camera_options()

    def _show_no_cameras(self):
        self.cameras = {}
        self.ui.comboCamera.blockSignals(True)
        self.ui.comboCamera.clear()
        self.ui.comboCamera.blockSignals(False)

    def show_camera_options(self):
        """Offer the resolutions and frame rates of the selected camera."""
        camera = self.cameras.get(self.ui.comboCamera.currentData())
        if not camera:
            return
        if camera["sizes"]:
            entries = [(f"{w}x{h}", None) for w, h in camera["sizes"]]
            _refill(self.ui.comboResolution, entries, PREFERRED_SIZE)
        if camera["fps"]:
            entries = [(str(fps), None) for fps in camera["fps"]]
            _refill(self.ui.comboFPS, entries, PREFERRED_FPS)

    def _v4l2_sink(self):
        """The loopback device scrcpy should write to, or None if there is no
        usable one."""
        device_index = load_config()["device_index"]
        ensure_v4l2loopback(device_index, log=self.log)
        if not is_loopback(device_index):
            self.log(
                f"Not starting capture: {device_path(device_index)} is not a v4l2loopback device. "
                "Set device_index in src/config.json to a free or loopback number."
            )
            return None
        return device_path(device_index)

    def stream_args(self, sink):
        """scrcpy arguments for the current settings. Raises ValueError."""
        return build_scrcpy_args(
            self.connected_serial,
            bitrate=self.ui.lineBitrate.text(),
            fps=self.ui.comboFPS.currentText(),
            other=self.ui.lineOther.text(),
            camera_id=self.ui.comboCamera.currentData() or "",
            camera_size=self.ui.comboResolution.currentText(),
            keep_awake=self.ui.checkBoxKeepAwake.isChecked(),
            v4l2_sink=sink,
        )

    def settings_differ(self):
        """True if scrcpy is running with settings other than those shown."""
        if not self.scrcpyProcess:
            return False
        sink = device_path(load_config()["device_index"]) if IS_LINUX else None
        try:
            return self.stream_args(sink) != self.running_args
        except ValueError as e:
            self.log(f"Invalid 'Other Flags': {e}")
            return False

    def toggle_capture(self):
        if self.scrcpyProcess:
            self.stop_scrcpy()
        else:
            self.start_scrcpy()

    def restart_scrcpy(self):
        self.stop_scrcpy()
        self.start_scrcpy()

    def start_scrcpy(self):
        if self.scrcpyProcess:
            self.log("scrcpy is already running.")
            return

        if not self.connected_serial:
            self.log("No device connected.")
            return

        sink = None
        if IS_LINUX:
            sink = self._v4l2_sink()
            if sink is None:
                return

        try:
            arguments = self.stream_args(sink)
        except ValueError as e:
            self.log(f"Invalid 'Other Flags': {e}")
            return

        process = QtCore.QProcess(self)
        process.setProgram("scrcpy")
        process.setArguments(arguments)
        process.readyReadStandardOutput.connect(lambda: self.read_process_output(process))
        process.readyReadStandardError.connect(lambda: self.read_process_output(process))
        process.started.connect(lambda: self.log(f"scrcpy started: scrcpy {' '.join(arguments)}"))
        process.errorOccurred.connect(lambda error: self.on_scrcpy_error(process, error))
        process.finished.connect(lambda code, status: self.on_scrcpy_finished(process, code))

        self.running_args = arguments
        self.scrcpyProcess = process
        self.ui.buttonCapture.setText("Stop Capture")
        process.start()

    def on_scrcpy_error(self, process, error):
        # Every other error is followed by finished(); this one isn't.
        if error != QtCore.QProcess.ProcessError.FailedToStart:
            return
        self.log(f"scrcpy failed to start: {process.errorString()}")
        self._forget_scrcpy(process)

    def on_scrcpy_finished(self, process, code):
        self.read_process_output(process)
        self.log(f"scrcpy finished (exit code {code})")
        self._forget_scrcpy(process)

    def _forget_scrcpy(self, process):
        if self.scrcpyProcess is process:
            self.scrcpyProcess = None
            self.ui.buttonCapture.setText("Start Capture")
        process.deleteLater()

    def stop_scrcpy(self):
        process = self.scrcpyProcess
        if not process:
            return
        process.terminate()  # finished() fires during the wait
        # A clean scrcpy exit takes just over a second.
        if not process.waitForFinished(3000):
            process.kill()
            process.waitForFinished(1000)
        self.scrcpyProcess = None
        self.ui.buttonCapture.setText("Start Capture")
        self.log("scrcpy stopped.")

    def shutdown(self):
        self.refreshTimer.stop()
        for command in list(self._commands.values()):
            command.cancel()
        self._commands.clear()
        self.stop_scrcpy()
        self.stop_logging()
