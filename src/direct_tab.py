"""Use the regular app's camera controls with the lab's direct phone input."""

from PySide6 import QtCore

import choices
from direct_capture import DirectCapture
from direct_phone import CameraSettings, list_cameras
from framing import parse_resolution, validate_fps
from process import CommandResult
from tab_main import TabMain


class CameraDiscovery(QtCore.QThread):
    def __init__(self, serial, parent):
        super().__init__(parent)
        self.serial = serial
        self.result = None

    def run(self):
        try:
            self.result = CommandResult(returncode=0, stdout=list_cameras(self.serial))
        except Exception as exc:
            self.result = CommandResult(stderr=str(exc), error=str(exc))


class DirectTabMain(TabMain):
    direct_ready = QtCore.Signal(object)

    def __init__(self, ui):
        super().__init__(ui)
        self.discovery = None
        self.ui.lineOther.setEnabled(False)
        self.ui.lineOther.setToolTip("Desktop scrcpy arguments are unavailable in the direct build.")
        self.ui.checkBoxKeepAwake.setEnabled(False)
        self.ui.checkBoxKeepAwake.setToolTip("The direct build uses a video-only phone session.")

    def load_cameras(self):
        if self.unsupported_reason(self.connected_serial):
            return
        if self.discovery is None and self.scrcpyProcess is None and self.connected_serial:
            self.discovery = CameraDiscovery(self.connected_serial, self)
            self.discovery.finished.connect(self._discovery_finished)
            self.discovery.start()

    @QtCore.Slot()
    def _discovery_finished(self):
        job = self.discovery
        if job is None:
            return
        self.discovery = None
        job.deleteLater()
        self._show_cameras(job.serial, job.result)
        if job.serial != self.connected_serial and not self.cameras:
            self.load_cameras()

    def _direct_settings(self):
        size = parse_resolution(choices.value(self.ui.comboResolution, self.ui.customResolution))
        fps = validate_fps(choices.value(self.ui.comboFPS, self.ui.customFPS))
        rate = choices.value(self.ui.comboBitrate, self.ui.customBitrate)
        if not size or any(n % 2 for n in size) or not fps or not choices.valid_bitrate(rate):
            raise ValueError("Choose an even camera width and height, FPS and video bitrate.")
        suffix = rate[-1].lower()
        bitrate = int(rate[:-1]) * {"k": 1_000, "m": 1_000_000}[suffix] if suffix in "km" else int(rate)
        if bitrate > 2_147_483_647:
            raise ValueError("Video bitrate is too high for the phone encoder.")
        return CameraSettings(self.connected_serial, size, fps, bitrate, self.ui.comboCamera.currentData())

    def settings_differ(self):
        try:
            return self.running_args != self._direct_settings()
        except ValueError as exc:
            self.log(str(exc))
            return False

    def start_scrcpy(self):
        if self.scrcpyProcess is not None or not self.connected_serial:
            return
        reason = self.unsupported_reason()
        if reason:
            self.log(f"Refusing to start capture: {reason}")
            return
        if self.discovery is not None:
            self.log("Reading the phone's camera sizes. Try Start Capture when the camera list is ready.")
            return
        try:
            settings = self._direct_settings()
        except ValueError as exc:
            self.log(str(exc))
            return
        self.running_args = settings
        worker = DirectCapture(settings, self.chips, self)
        self.scrcpyProcess = worker
        worker.ready.connect(self._direct_ready)
        worker.decoder.connect(self._set_decoder)
        worker.note.connect(self.log)
        worker.failed.connect(self._direct_failed)
        worker.finished.connect(self._direct_finished)
        worker.start()
        self.stream_changed.emit()

    @QtCore.Slot()
    def _direct_ready(self):
        if self.scrcpyProcess is not None and self.sender() is self.scrcpyProcess:
            self.direct_ready.emit(self.scrcpyProcess)

    @QtCore.Slot(object)
    def _set_decoder(self, chip):
        if self.scrcpyProcess is not None and self.sender() is self.scrcpyProcess:
            self.decoding_chip = chip
            self._show_decoder()

    @QtCore.Slot(str)
    def _direct_failed(self, message):
        if self.scrcpyProcess is not None and self.sender() is self.scrcpyProcess:
            if "Camera disconnected" in message and self.screen_attention.get(self.connected_serial):
                self.log(
                    "Capture stopped: the phone disconnected the camera "
                    "('Keep screen on while viewing' / Screen attention is on). "
                    "Turn it off in Display settings or lock the phone screen."
                )
            else:
                self.log(f"Direct capture stopped. {message}")

    @QtCore.Slot()
    def _direct_finished(self):
        if self.scrcpyProcess is not None and self.sender() is self.scrcpyProcess:
            self.stop_scrcpy()

    def stop_scrcpy(self):
        worker, self.scrcpyProcess = self.scrcpyProcess, None
        if worker is not None:
            worker.stop()
            worker.deleteLater()
            self.running_args = None
            self.decoding_chip = None
            self.stream_changed.emit()

    def shutdown(self):
        if self.discovery is not None:
            self.discovery.wait()
        super().shutdown()
