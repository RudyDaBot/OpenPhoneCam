import subprocess

from adb import parse_scrcpy_version, parse_adb_version

__version__ = "0.1.5"


class TabAbout:
    def __init__(self, ui):
        self.ui = ui

        self.ui.controllerVersion.setText(f"Version = {__version__}")
        self.ui.scrcpyVersion.setText(f"scrcpy version - {self._scrcpy_version()}")
        self.ui.ADBVersion.setText(f"ADB version = {self._adb_version()}")

        self.egg_active = False
        self.ui.enableEgg.clicked.connect(self.toggle_egg)

    def _scrcpy_version(self):
        try:
            result = subprocess.run(["scrcpy", "--version"], capture_output=True, text=True, timeout=5)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return "not found"
        return parse_scrcpy_version(result.stdout) or "unknown"

    def _adb_version(self):
        try:
            result = subprocess.run(["adb", "version"], capture_output=True, text=True, timeout=5)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return "not found"
        return parse_adb_version(result.stdout) or "unknown"

    def toggle_egg(self):
        self.egg_active = not self.egg_active
        text = "you found the egg :)" if self.egg_active else "work in progress!!."
        self.ui.kanavEasterEgg.setText(text)
