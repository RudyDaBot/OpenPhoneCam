"""Virtual-camera output thread.

On Linux, frames are piped to ffmpeg, which writes the v4l2loopback device.
Windows and macOS have no such device, so there pyvirtualcam picks a native
backend (Unity Capture or OBS's virtual cam).
"""

import subprocess
import tempfile
import threading
import time

import cv2
from PySide6.QtCore import QThread, Signal

from loopback import IS_LINUX, build_output_args, device_path


class FfmpegCamera:
    """A v4l2loopback device fed through ffmpeg. Takes RGB frames."""

    def __init__(self, width, height, fps, device):
        # I420 needs even dimensions.
        self.width, self.height = width - width % 2, height - height % 2
        # A file, not a pipe: nothing reads it until ffmpeg has gone.
        self.errors = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            ["ffmpeg", *build_output_args(self.width, self.height, fps, device)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.errors,
        )

    def send(self, frame):
        # Converting here is far cheaper than leaving it to ffmpeg.
        yuv = cv2.cvtColor(frame[:self.height, :self.width], cv2.COLOR_RGB2YUV_I420)
        try:
            self.process.stdin.write(yuv)
            self.process.stdin.flush()
        except OSError:
            raise RuntimeError(self._why_it_stopped()) from None

    def _why_it_stopped(self):
        self.process.wait()
        self.errors.seek(0)
        lines = self.errors.read().decode(errors="replace").strip().splitlines()
        return lines[0] if lines else f"ffmpeg exited with code {self.process.returncode}"

    def kill(self):
        self.process.kill()

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:  # it has already gone
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.errors.close()


class VirtualCamWorker(QThread):
    failed = Signal(str)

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
        # An exception escaping a QThread would stop it without the app knowing.
        try:
            self._send_frames()
        except Exception as e:
            # Stopping can cut a write short; that isn't a failure.
            if self.running:
                self.failed.emit(str(e))

    def _open_camera(self):
        if IS_LINUX:
            return FfmpegCamera(self.width, self.height, self.fps, device_path(self.device_nr))
        import pyvirtualcam

        return pyvirtualcam.Camera(width=self.width, height=self.height, fps=self.fps)

    def _send_frames(self):
        self.cam = self._open_camera()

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
        # A stalled ffmpeg would leave the thread stuck in a write.
        if not self.wait(3000) and isinstance(self.cam, FfmpegCamera):
            self.cam.kill()
        self.wait()
