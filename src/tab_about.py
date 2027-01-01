from adb import parse_scrcpy_version, parse_adb_version
from loopback import IS_LINUX
from process import AsyncCommand

__version__ = "0.1.5"


class TabAbout:
    def __init__(self, ui):
        self.ui = ui

        self.ui.controllerVersion.setText(f"Version = {__version__}")
        self._commands = [
            self._query_version(
                "adb", ["version"], parse_adb_version,
                self.ui.ADBVersion, "ADB version = ",
            ),
        ]
        if IS_LINUX:
            from direct_phone import VERSION

            self.ui.scrcpyVersion.setText(f"scrcpy server {VERSION}")
        else:
            self._commands.append(self._query_version(
                "scrcpy", ["--version"], parse_scrcpy_version,
                self.ui.scrcpyVersion, "scrcpy version - ",
            ))

        self.egg_active = False
        self.ui.enableEgg.clicked.connect(self.toggle_egg)

    def _query_version(self, program, arguments, parse, label, prefix):
        label.setText(f"{prefix}checking...")

        def done(result):
            if result.error:
                version = result.error
            else:
                version = parse(result.stdout) or "unknown"
            label.setText(f"{prefix}{version}")

        return AsyncCommand(program, arguments, 5000, done, self.ui).start()

    def shutdown(self):
        for command in self._commands:
            command.cancel()  # no-op for ones that already finished

    def toggle_egg(self):
        self.egg_active = not self.egg_active
        text = "you found the egg :)" if self.egg_active else "work in progress!!."
        self.ui.kanavEasterEgg.setText(text)
