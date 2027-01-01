"""Decode phone frames off the GUI thread and keep the newest complete image."""

import os
import re
import socket
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np
from PySide6 import QtCore

from direct_phone import stop_process, video_url
from hwdecode import build_ffmpeg_args


def decoder_args(chip, url, fps):
    args = build_ffmpeg_args(chip, url, "pipe:1") if chip else [
        "-hide_banner", "-loglevel", "info", "-nostdin", "-flags", "low_delay",
        "-probesize", "32768", "-analyzeduration", "0", "-threads", "2",
        "-f", "matroska", "-i", url, "-an", "-vf", "format=nv12", "-fps_mode",
        "passthrough", "-f", "rawvideo", "pipe:1",
    ]
    args[args.index("-loglevel") + 1] = "info"
    source_format = args.index("matroska")
    args[source_format:source_format + 1] = ["h264", "-framerate", str(fps)]
    if "-threads:v" in args:
        args[args.index("-threads:v"):] = ["-threads:v", "1", "-f", "rawvideo", "pipe:1"]
    else:
        args[-3:] = ["-threads:v", "1", "-f", "rawvideo", "pipe:1"]
    return ["ffmpeg", "-nostats", "-xerror", *args]


class LatestFrame:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None

    def put(self, frame):
        with self.lock:
            self.frame = frame

    def take(self):
        with self.lock:
            frame, self.frame = self.frame, None
        return frame


def log_tail(log):
    end = os.fstat(log.fileno()).st_size
    offset = max(0, end - 8192)
    return os.pread(log.fileno(), end - offset, offset).decode(errors="replace").strip()


def receive_frame(sock, buffer, cancelled):
    offset = 0
    deadline = time.monotonic() + 6
    while offset < len(buffer):
        if cancelled.is_set():
            return False
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for a decoded image.")
        try:
            n = sock.recv_into(buffer[offset:])
        except TimeoutError:
            continue
        if not n:
            raise EOFError("FFmpeg closed its output.")
        offset += n
    return True


class DirectCapture(QtCore.QThread):
    ready = QtCore.Signal()
    decoder = QtCore.Signal(object)
    note = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, settings, chips, parent):
        super().__init__(parent)
        self.settings = settings
        self.chips = chips
        self.cancelled = threading.Event()
        self.latest = LatestFrame()

    def read(self):
        frame = self.latest.take()
        return frame is not None, frame

    def release(self):
        # TabMain owns the worker and closes it after TabCammy detaches.
        self.latest.take()

    def stop(self):
        self.cancelled.set()
        self.wait()

    def run(self):
        try:
            for chip in [*self.chips, None]:
                if self.cancelled.is_set():
                    return
                self.decoder.emit(chip)
                try:
                    self._capture(chip)
                    return
                except HardwareDecodeError as exc:
                    if not self.cancelled.is_set():
                        self.note.emit(f"{chip.name} decode failed. Trying the next decoder. {exc}")
        except Exception as exc:
            if not self.cancelled.is_set():
                self.failed.emit(str(exc))

    def _capture(self, chip):
        with tempfile.TemporaryFile() as server_log:
            try:
                with video_url(self.settings, server_log, self.cancelled) as url:
                    if not self.cancelled.is_set():
                        self._decode(url, chip)
            except HardwareDecodeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"{exc}\n{log_tail(server_log)}".strip()) from exc

    def _decode(self, url, chip):
        width, height = self.settings.size
        raw = np.empty((height * 3 // 2, width), dtype=np.uint8)
        buffer = memoryview(raw).cast("B")
        with tempfile.TemporaryFile() as ff_log:
            rx, tx = socket.socketpair()
            with rx, tx:
                rx.settimeout(0.2)
                process = subprocess.Popen(decoder_args(chip, url, self.settings.fps),
                                           stdin=subprocess.DEVNULL, stdout=tx, stderr=ff_log)
                tx.close()
                first = True
                try:
                    while receive_frame(rx, buffer, self.cancelled):
                        if first:
                            output = re.search(r"Video: rawvideo.*nv12.*?\b(\d+)x(\d+)\b", log_tail(ff_log))
                            if not output or tuple(map(int, output.groups())) != (width, height):
                                raise RuntimeError("FFmpeg output dimensions differ from the camera settings.")
                        # The GUI and tracking worker can retain this BGR array. Only NV12 is reused.
                        self.latest.put(cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV12))
                        if first:
                            self.ready.emit()
                            first = False
                except (EOFError, TimeoutError) as exc:
                    details = log_tail(ff_log)
                    if first and chip and re.search(
                        r"libcuda|libnvcuvid|hwaccel|vaapi|cuvid|device creation|hwdownload|cuda error",
                        details, re.I,
                    ):
                        raise HardwareDecodeError(details.splitlines()[-1]) from exc
                    raise RuntimeError(f"{exc}\n{details}".strip()) from exc
                finally:
                    rx.close()
                    stop_process(process, grace=0.2)


class HardwareDecodeError(RuntimeError):
    pass
