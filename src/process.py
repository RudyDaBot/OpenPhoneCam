"""Run a short command without blocking the GUI thread."""

from dataclasses import dataclass

from PySide6 import QtCore


@dataclass
class CommandResult:
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    error: str = None  # None, "not found", "timed out" or "crashed"


class AsyncCommand(QtCore.QObject):
    """Calls on_done(CommandResult) exactly once, unless cancelled first.

    `parent` keeps the command alive while it runs, so it is required.
    """

    def __init__(self, program, arguments, timeout_ms, on_done, parent):
        super().__init__(parent)
        self._on_done = on_done
        self._timed_out = False
        self._done = False

        self._process = QtCore.QProcess(self)
        self._process.setProgram(program)
        self._process.setArguments(arguments)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._error)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(timeout_ms)
        self._timer.timeout.connect(self._timeout)

    def start(self):
        self._timer.start()
        self._process.start()
        return self

    def cancel(self):
        if self._done:
            return
        self._done = True
        self._timer.stop()
        self._process.kill()
        self._process.waitForFinished(500)
        self.deleteLater()

    def _timeout(self):
        self._timed_out = True
        self._process.kill()

    def _error(self, error):
        # Every other error is followed by finished(); this one isn't.
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self._complete(CommandResult(error="not found"))

    def _finished(self, code, status):
        error = None
        if self._timed_out:
            error = "timed out"
        elif status == QtCore.QProcess.ExitStatus.CrashExit:
            error = "crashed"
        self._complete(CommandResult(
            returncode=code,
            stdout=self._process.readAllStandardOutput().data().decode(errors="replace"),
            stderr=self._process.readAllStandardError().data().decode(errors="replace"),
            error=error,
        ))

    def _complete(self, result):
        if self._done:
            return
        self._done = True
        self._timer.stop()
        self.deleteLater()
        self._on_done(result)
