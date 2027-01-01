"""Face-detection worker thread. See framing.py for the pure pan/zoom
smoothing state machine (FaceTracker) this feeds into.

The detector is YuNet, run by OpenCV on the CPU. The model comes from
https://github.com/opencv/opencv_zoo (MIT licence, kept beside it).
"""

import threading
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal

from framing import box_to_center, faces_to_boxes, fit_width, pick_box

MODEL_PATH = Path(__file__).resolve().parent / "face_detection_yunet_2023mar.onnx"


class FaceWorker(QThread):
    detection_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, inference_width, confidence, face_y_bias):
        super().__init__()
        self.inference_width = inference_width
        self.confidence = confidence
        self.face_y_bias = face_y_bias
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

    def update_frame(self, frame):
        """`frame` is BGR, which is what the detector expects."""
        # Shrink here: far cheaper than copying a whole 4K frame across.
        height, width = frame.shape[:2]
        size = fit_width(width, height, self.inference_width)
        small = cv2.resize(frame, size)
        with self.lock:
            self.frame = (small, width / size[0], height / size[1])

    def run(self):
        # An exception escaping a QThread would stop it without the app knowing.
        try:
            self._detect_frames()
        except Exception as e:
            self.failed.emit(str(e))

    def _detect_frames(self):
        detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), self.confidence)
        while self.running:
            if self.frame is None:
                self.msleep(1)
                continue

            with self.lock:
                small, scale_x, scale_y = self.frame
                self.frame = None

            detector.setInputSize((small.shape[1], small.shape[0]))
            boxes = faces_to_boxes(detector.detect(small)[1])

            if boxes:
                center = box_to_center(pick_box(boxes), scale_x, scale_y, self.face_y_bias)
                self.detection_ready.emit(center)
            else:
                self.detection_ready.emit(None)

    def stop(self):
        self.running = False
        self.quit()
        self.wait()
