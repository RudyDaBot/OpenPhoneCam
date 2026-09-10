import csv
import subprocess
from PyQt6 import QtCore
import shlex
import time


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
        self.ui.connectButtonADB.clicked.connect(self.connect_to_device)
        self.ui.disconnectButtonADB.clicked.connect(self.disconnect_device)
        self.ui.buttonStartScrcpy.clicked.connect(self.start_scrcpy)
        self.ui.buttonStopScrcpy.clicked.connect(self.stop_scrcpy)
        self.ui.pushButton.clicked.connect(self.list_camera_IDs)

    def get_phone_name(self, serial):
        # This fetches the phone's marketing name via ADB.
        try:
            model = subprocess.run(
                ["adb", "-s", serial, "shell", "getprop", "ro.product.model"],
                capture_output=True, text=True, timeout=5
            ).stdout.strip()
            return model
        except Exception as e:
            return "Unknown Device"

    def log(self, text):
        # starts verbose logging to the default directory, but i need to program this more..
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
        completed = subprocess.run(["adb", "devices"], capture_output=True, text=True, check=True)
        lines = completed.stdout.strip().splitlines()
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 1:
                serial = parts[0]
                device_name = self.get_phone_name(serial)
                display_text = f"{device_name} ({serial})"
                self.ui.listADBDevices.addItem(display_text)

    # this one is a bit funky, need to get this triggered with the button and the selected text, dunno if this will work or not lmao
    def get_available_cameras(self):
        """Query available cameras from connected device"""
        item = self.ui.listADBDevices.currentItem()
        if not item and not self.connected_serial:
            self.log("No device selected.")
            return []
        text = item.text() if item else ""
        serial = text.split("(")[-1].rstrip(")") if text else self.connected_serial
        try:
            result = subprocess.run(
               ["scrcpy", '-s', serial, "--list-cameras"],
               capture_output=True, text=True, timeout=5
            )
            cameras = []
            for line in result.stdout.splitlines():
                if "--camera-id=" in line:
                    cameras.append(line.strip())
            return cameras
        except Exception as e:
            self.log(f"Failed to query cameras: {e}")
            return []

    def list_camera_IDs(self):
        """Fetch cameras and populate the camera list widget"""
        self.ui.listCameraID.clear()
        cameras = self.get_available_cameras()
        if not cameras:
            self.log("No cameras found.")
            return
        for camera in cameras:
            self.ui.listCameraID.addItem(camera)

    def connect_to_device(self):
        item = self.ui.listADBDevices.currentItem()
        if not item:
            self.log("No device selected.")
            return
        text = item.text()
        serial = text.split("(")[-1].rstrip(")")
        self.connected_serial = serial
        self.log(f"Connected to {text}")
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
        result = subprocess.run([
            "adb", "-s", self.connected_serial, "shell", "dumpsys", "battery"
        ], capture_output=True, text=True, timeout=3)
        if result.returncode != 0 or not result.stdout:
            self.log("Device lost during battery check.")
            self.disconnect_device()
            return
        for line in result.stdout.splitlines():
            if "level:" in line:
                level = int(line.split(":", 1)[1].strip())
                self.ui.batteryPercentage.setValue(level)

    def get_extra_options(self):
        args = []
        bitrate = self.ui.lineBitrate.text().strip()
        if bitrate:
            args += ["--video-bit-rate=" + bitrate]
        fps = self.ui.lineFPS.text().strip()
        if fps:
            args += ["--camera-fps=" + fps]
        rez = self.ui.lineResolution.text().strip()
        if rez:
            args += ["--camera-size=" + rez]
        disable_control = self.ui.lineDisableControl.text().strip().lower()
        if disable_control in ("true", "1", "yes", "y"):
            args.append("--no-control")
        other = self.ui.lineOther.text().strip()
        if other:
            args += shlex.split(other)
        return args

    def start_scrcpy(self):
        if self.scrcpyProcess:
            self.log("scrcpy is already running.")
            return

        item = self.ui.listADBDevices.currentItem()
        if not item and not self.connected_serial:
            self.log("No device selected.")
            return

        serial = self.connected_serial or item.text().split("(")[-1].rstrip(")")
        arguments = ["-s", serial] + self.get_extra_options() + ["--list-cameras"]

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
            except:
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