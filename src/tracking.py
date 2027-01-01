"""Face-detection worker thread. See framing.py for the pure pan/zoom
smoothing state machine (FaceTracker) this feeds into."""

import threading

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from framing import pick_box, box_to_center


class YoloWorker(QThread):
    detection_ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, model, inference_size, face_y_bias):
        super().__init__()
        self.model = model
        self.inference_size = inference_size
        self.face_y_bias = face_y_bias
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

    def update_frame(self, frame):
        """`frame` is BGR: Ultralytics assumes that for numpy input."""
        # Shrink here: far cheaper than copying a whole 4K frame across.
        small = cv2.resize(frame, self.inference_size)
        height, width = frame.shape[:2]
        with self.lock:
            self.frame = (small, width, height)

    def run(self):
        # An exception escaping a QThread aborts the whole app under PyQt6.
        try:
            self._detect_frames()
        except Exception as e:
            self.failed.emit(str(e))

    def _detect_frames(self):
        while self.running:
            if self.frame is None:
                self.msleep(1)
                continue

            with self.lock:
                small, w, h = self.frame
                self.frame = None

            scale_x = w / self.inference_size[0]
            scale_y = h / self.inference_size[1]

            results = self.model(small, verbose=False)

            if len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                box = pick_box(boxes)
                center = box_to_center(box, scale_x, scale_y, self.face_y_bias)
                self.detection_ready.emit(center)
            else:
                self.detection_ready.emit(None)

    def stop(self):
        self.running = False
        self.quit()
        self.wait()
