"""Virtual-camera output thread. pyvirtualcam picks a native backend (Unity
Capture on Windows, OBS's virtual cam on macOS) on its own and needs a device
path only on Linux. Loopback setup lives in loopback.py."""

import threading
import time

import cv2
import pyvirtualcam
from PyQt6.QtCore import QThread, pyqtSignal

from loopback import IS_LINUX, device_path, set_close_on_exec


class VirtualCamWorker(QThread):
    failed = pyqtSignal(str)

    def __init__(self, width, height, fps, device_nr):
        super().__init__()
        self.width = width
        self.height = height
        self.fps = fps
        self.device_nr = device_nr
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.cam = None

    def update_frame(self, frame):
        """The caller hands `frame` over and must not change it afterwards."""
        with self.lock:
            self.frame = frame

    def run(self):
        # An exception escaping a QThread aborts the whole app under PyQt6.
        try:
            self._send_frames()
        except Exception as e:
            self.failed.emit(str(e))

    def _send_frames(self):
        camera_kwargs = dict(width=self.width, height=self.height, fps=self.fps)
        if IS_LINUX:
            camera_kwargs["device"] = device_path(self.device_nr)
        self.cam = pyvirtualcam.Camera(**camera_kwargs)
        if IS_LINUX:
            set_close_on_exec(camera_kwargs["device"])

        frame_time = 1 / self.fps
        try:
            while self.running:
                start = time.perf_counter()

                with self.lock:
                    frame = self.frame

                if frame is not None:
                    fh, fw = frame.shape[:2]
                    if fw != self.width or fh != self.height:
                        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                    self.cam.send(frame)

                elapsed = time.perf_counter() - start
                time.sleep(max(0, frame_time - elapsed))
        finally:
            self.cam.close()

    def stop(self):
        self.running = False
        self.wait()
