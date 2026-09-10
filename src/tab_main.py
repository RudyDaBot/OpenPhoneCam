import subprocess
from PyQt6 import QtCore
from PyQt6.QtWidgets import QListWidgetItem
from pathlib import Path

from adb import (
    parse_device_list,
    parse_battery_level,
    parse_camera_list,
    build_scrcpy_args,
)
from config import load_config
from virtualcam import IS_LINUX

SRC_DIR = Path(__file__).resolve().parent

SERIAL_ROLE = QtCore.Qt.ItemDataRole.UserRole


class TabMain(QtCore.QObject):
    def __init__(self, ui):
        super().__init__(ui)
        self.ui = ui

        self.scrcpyProcess = None
        self.connected_serial = None

        self.refreshTimer = QtCore.QTimer(self.ui)
        self.refreshTimer.setInterval(2000)
        self.refreshTimer.timeout.connect(self.refresh)

        self.ui.refreshButtonADB.clicked.connect(self.list_adb_devices)
        self.ui.listADBDevices.currentItemChanged.connect(self.connect_to_device)
        self.ui.buttonStartScrcpy.clicked.connect(self.start_scrcpy)
        self.ui.buttonStopScrcpy.clicked.connect(self.stop_scrcpy)
        self.ui.buttonFindCameras.clicked.connect(self.find_cameras)
        self.ui.listCameraID.currentItemChanged.connect(self.select_camera)

    def log(self, text):
        self.ui.textTerminal.append(text)

    def read_process_output(self, process):
        if not process or process.state() == QtCore.QProcess.ProcessState.NotRunning:
            return

        out = process.readAllStandardOutput().data().decode(errors="replace")
        err = process.readAllStandardError().data().decode(errors="replace")
        if out:
            for line in out.splitlines():
                self.log(f"[scrcpy] {line}")
        if err:
            for line in err.splitlines():
                self.log(f"[scrcpy-err] {line}")

    def list_adb_devices(self):
        self.ui.listADBDevices.clear()
        try:
            completed = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=5)
        except FileNotFoundError:
            self.log("adb not found on PATH.")
            return
        except subprocess.TimeoutExpired:
            self.log("adb devices timed out.")
            return

        for serial, state in parse_device_list(completed.stdout):
            display_text = f"{serial} ({state})" if state != "device" else serial
            item = QListWidgetItem(display_text)
            item.setData(SERIAL_ROLE, serial)
            if state != "device":
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEnabled)
            self.ui.listADBDevices.addItem(item)

    def connect_to_device(self, current=None, previous=None):
        item = current if current is not None else self.ui.listADBDevices.currentItem()
        if not item:
            return
        serial = item.data(SERIAL_ROLE)
        if not serial:
            return
        self.connected_serial = serial
        self.log(f"Connected to {item.text()}")
        self.refreshTimer.start()

    def disconnect_device(self):
        self.refreshTimer.stop()
        self.stop_scrcpy()
        self.connected_serial = None
        self.ui.batteryPercentage.setValue(0)
        self.log("Device disconnected.")

    def refresh(self):
        if not self.connected_serial:
            return
        if self.scrcpyProcess and self.scrcpyProcess.state() == QtCore.QProcess.ProcessState.NotRunning:
            self.log("scrcpy process ended.")
            self.scrcpyProcess = None
        self.refresh_battery()

    def refresh_battery(self):
        try:
            result = subprocess.run(
                ["adb", "-s", self.connected_serial, "shell", "dumpsys", "battery"],
                capture_output=True, text=True, timeout=3,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            self.log(f"Battery check failed: {e}")
            self.disconnect_device()
            return

        if result.returncode != 0 or not result.stdout:
            self.log("Device lost during battery check.")
            self.disconnect_device()
            return

        level = parse_battery_level(result.stdout)
        if level is not None:
            self.ui.batteryPercentage.setValue(level)

    def find_cameras(self):
        if not self.connected_serial:
            self.log("No device connected - select one from the list first.")
            return
        try:
            result = subprocess.run(
                ["scrcpy", "--list-cameras", "-s", self.connected_serial],
                capture_output=True, text=True, timeout=10,
            )
        except FileNotFoundError:
            self.log("scrcpy not found on PATH.")
            return
        except subprocess.TimeoutExpired:
            self.log("scrcpy --list-cameras timed out.")
            return

        self.ui.listCameraID.clear()
        cameras = parse_camera_list(result.stdout)
        if not cameras:
            self.log("No cameras found (or scrcpy failed): " + (result.stderr.strip() or "no output"))
            return

        for camera_id, description in cameras:
            display_text = f"{camera_id} ({description})" if description else camera_id
            item = QListWidgetItem(display_text)
            item.setData(SERIAL_ROLE, camera_id)
            self.ui.listCameraID.addItem(item)

    def select_camera(self, current=None, previous=None):
        item = current if current is not None else self.ui.listCameraID.currentItem()
        if not item:
            return
        camera_id = item.data(SERIAL_ROLE)
        if camera_id:
            self.ui.lineCameraID.setText(str(camera_id))

    def _v4l2_sink(self):
        if not IS_LINUX:
            return None
        device_index = load_config()["device_index"]
        return f"/dev/video{device_index}"

    def start_scrcpy(self):
        if self.scrcpyProcess:
            self.log("scrcpy is already running.")
            return

        serial = self.connected_serial
        if not serial:
            self.log("No device connected.")
            return

        try:
            arguments = build_scrcpy_args(
                serial,
                bitrate=self.ui.lineBitrate.text(),
                fps=self.ui.lineFPS.text(),
                other=self.ui.lineOther.text(),
                camera_id=self.ui.lineCameraID.text(),
                camera_size=self.ui.lineResolution.text(),
                keep_awake=self.ui.checkBoxKeepAwake.isChecked(),
                v4l2_sink=self._v4l2_sink(),
            )
        except ValueError as e:
            self.log(f"Invalid 'Other Flags': {e}")
            return

        self.scrcpyProcess = QtCore.QProcess(self.ui)
        self.scrcpyProcess.setProgram("scrcpy")
        self.scrcpyProcess.setArguments(arguments)

        self.scrcpyProcess.readyReadStandardOutput.connect(
            lambda: self.read_process_output(self.scrcpyProcess)
        )
        self.scrcpyProcess.readyReadStandardError.connect(
            lambda: self.read_process_output(self.scrcpyProcess)
        )
        self.scrcpyProcess.finished.connect(self.on_scrcpy_finished)

        self.scrcpyProcess.start()

        self.log(f"scrcpy started: scrcpy {' '.join(arguments)}")

    def on_scrcpy_finished(self):
        if self.scrcpyProcess:
            try:
                self.scrcpyProcess.readyReadStandardOutput.disconnect()
                self.scrcpyProcess.readyReadStandardError.disconnect()
            except TypeError:
                pass
        self.log("scrcpy finished")
        self.scrcpyProcess = None

    def stop_scrcpy(self):
        if self.scrcpyProcess:
            self.scrcpyProcess.terminate()
            if not self.scrcpyProcess.waitForFinished(1000):
                self.scrcpyProcess.kill()
            self.scrcpyProcess = None
            self.log("scrcpy stopped.")
