"""Virtual-camera output thread. v4l2loopback setup only applies on Linux -
pyvirtualcam picks a native backend (Unity Capture on Windows, OBS's virtual
cam on macOS) on its own and needs no device path there."""

import os
import subprocess
import sys
import threading
import time

import cv2
import pyvirtualcam
from PyQt6.QtCore import QThread

IS_LINUX = sys.platform.startswith("linux")

# Shared with tab_main.py (which needs it to build --v4l2-sink=/dev/videoN
# for scrcpy) so the sink device number and the one TabCammy reads with
# OpenCV can never drift apart.
DEFAULT_LOOPBACK_VIDEO_NR = 10


def ensure_v4l2loopback(loopback_video_nr, card_label, log=print):
    """Make sure a v4l2loopback device exists, creating one via modprobe if needed.

    No-op (returns True) outside Linux, since v4l2loopback doesn't exist there.
    """
    if not IS_LINUX:
        return True

    device_path = f"/dev/video{loopback_video_nr}"

    if os.path.exists(device_path):
        log(f"Using existing loopback device: {device_path}")
        return True

    log("Creating v4l2loopback device...")
    try:
        result = subprocess.run(
            [
                "sudo", "modprobe", "v4l2loopback",
                "devices=3",
                f"video_nr=0,1,{loopback_video_nr}",
                f"card_label=\"OBS Virtual Camera\",\"Phone Input\",{card_label}",
                "exclusive_caps=1",
            ],
            capture_output=True, text=True, timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        log(f"modprobe failed to run: {e}")
        return False

    if result.returncode != 0:
        log(f"modprobe failed: {result.stderr.strip()}")
        return False

    time.sleep(0.5)
    return os.path.exists(device_path)


def remove_v4l2loopback(log=print):
    if not IS_LINUX:
        return
    try:
        subprocess.run(["sudo", "rmmod", "v4l2loopback"], capture_output=True, timeout=10)
    except (subprocess.TimeoutExpired, OSError) as e:
        log(f"rmmod failed to run: {e}")


class VirtualCamWorker(QThread):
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
        with self.lock:
            self.frame = frame.copy()

    def run(self):
        camera_kwargs = dict(width=self.width, height=self.height, fps=self.fps)
        if IS_LINUX:
            camera_kwargs["device"] = f"/dev/video{self.device_nr}"
        self.cam = pyvirtualcam.Camera(**camera_kwargs)

        frame_time = 1 / self.fps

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
            sleep_time = max(0, frame_time - elapsed)
            time.sleep(sleep_time)

        self.cam.close()

    def stop(self):
        self.running = False
        self.wait()
