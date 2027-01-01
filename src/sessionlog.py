"""Writes a copy of the on-screen terminal to a file. Standard library only."""

from datetime import datetime
from pathlib import Path

from mediafiles import timestamped_filename

DEFAULT_LOG_DIR = "~/.local/share/OpenPhoneCam"


class SessionLog:
    def __init__(self):
        self.path = None
        self._file = None

    @property
    def active(self):
        return self._file is not None

    def start(self, directory):
        """Open a new log file in `directory`. Raises OSError if it can't."""
        self.stop()
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / timestamped_filename("log", "txt")
        self._file = open(path, "a", encoding="utf-8", buffering=1)
        self.path = path
        return path

    def write(self, text):
        if self._file is None:
            return
        try:
            self._file.write(f"{datetime.now():%H:%M:%S} {text}\n")
        except OSError as e:
            print(f"Logging stopped: {e}")
            self.stop()

    def stop(self):
        if self._file is None:
            return
        try:
            self._file.close()
        except OSError:
            pass
        self._file = None


# Both tabs write to the same file.
session_log = SessionLog()
