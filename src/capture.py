"""The one Start/Stop Capture button: the phone stream and the camera that
reads it."""

import theme


class CaptureControl:
    def __init__(self, button, phone, camera, direct=False):
        """`phone` is the TabMain, `camera` the TabCammy."""
        self.button = button
        self.phone = phone
        self.camera = camera
        self.connect = camera.wait_for_direct if direct else camera.connect_when_ready
        button.clicked.connect(self.toggle)
        phone.stream_changed.connect(self._stream_changed)
        phone.decoder_failed.connect(self._restart)
        camera.state_changed = self.refresh

    @property
    def running(self):
        return bool(
            self.phone.scrcpyProcess or self.camera.cap is not None or self.camera.connecting
        )

    def toggle(self):
        if self.running:
            # The reader lets go before the stream does.
            self.camera.stop_camera()
            self.phone.stop_scrcpy()
        elif self.phone.connected_serial:
            self.phone.start_scrcpy()
            if self.phone.scrcpyProcess:
                self.connect()
        else:
            self.camera.start_camera()  # no phone: an ordinary webcam
        self.refresh()

    def _restart(self):
        # The reader lets go first: the device keeps its format while open.
        self.camera.stop_camera()
        self.phone.restart_scrcpy()
        if self.phone.scrcpyProcess:
            self.connect()
        self.refresh()

    def _stream_changed(self):
        # However the stream ended, there is nothing left to read.
        if not self.phone.scrcpyProcess:
            self.camera.stop_camera()
        self.refresh()

    def refresh(self):
        running = self.running
        reason = None if running else self.phone.unsupported_reason()
        self.button.setEnabled(reason is None)
        self.button.setToolTip(reason or "")
        self.button.setText("Stop Capture" if running else "Start Capture")
        theme.set_active(self.button, running)
