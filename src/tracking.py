"""Face-detection worker thread and the smoothing/crop logic that follows it."""

import threading

import cv2
from PyQt6.QtCore import QThread, pyqtSignal


class YoloWorker(QThread):
    detection_ready = pyqtSignal(object)

    def __init__(self, model, inference_size, face_y_bias):
        super().__init__()
        self.model = model
        self.inference_size = inference_size
        self.face_y_bias = face_y_bias
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

    def update_frame(self, frame):
        with self.lock:
            self.frame = frame.copy()

    def run(self):
        while self.running:
            if self.frame is None:
                self.msleep(1)
                continue

            with self.lock:
                frame = self.frame
                self.frame = None

            h, w = frame.shape[:2]
            small = cv2.resize(frame, self.inference_size)

            scale_x = w / self.inference_size[0]
            scale_y = h / self.inference_size[1]

            results = self.model(small, verbose=False)

            if len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                box = boxes[0]

                x1, y1, x2, y2 = box[:4]

                cx = (x1 + x2) / 2
                cy = y1 + (y2 - y1) * self.face_y_bias

                cx *= scale_x
                cy *= scale_y
                face_w = (x2 - x1) * scale_x

                self.detection_ready.emit((int(cx), int(cy), face_w))
            else:
                self.detection_ready.emit(None)

    def stop(self):
        self.running = False
        self.quit()
        self.wait()


class FaceTracker:
    """Turns raw per-frame detections into a smoothed pan/zoom crop target.

    `on_detection` folds a new detection (or a miss) into the tracked target
    position/crop size; `step` advances the smoothed "current" values one
    frame closer to that target and returns the crop to apply, if any.
    """

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.target_cx = None
        self.target_cy = None
        self.current_cx = None
        self.current_cy = None
        self.history = []
        self.miss_count = 0
        self.target_crop_w = None
        self.target_crop_h = None
        self.current_crop_w = None
        self.current_crop_h = None

    def on_detection(self, center, frame_size, target_ratio):
        cfg = self.config
        if center is None:
            self.miss_count += 1
            if self.miss_count > cfg["max_misses"]:
                self.reset()
            return

        self.miss_count = 0
        cx, cy, face_w = center
        frame_w, frame_h = frame_size

        raw_crop_w = face_w / cfg["target_face_fraction"]
        max_crop_w = frame_w * cfg["crop_max_fraction"]
        min_crop_w = frame_w * cfg["crop_min_fraction"]
        raw_crop_w = max(min_crop_w, min(max_crop_w, raw_crop_w))
        raw_crop_h = raw_crop_w / target_ratio

        if raw_crop_h > frame_h:
            raw_crop_h = frame_h
            raw_crop_w = raw_crop_h * target_ratio

        self.target_crop_w = raw_crop_w
        self.target_crop_h = raw_crop_h

        if self.target_cx is None or self.target_cy is None:
            self.target_cx = cx
            self.target_cy = cy
            self.history = [(cx, cy)]
            return

        dx = cx - self.target_cx
        dy = cy - self.target_cy
        diag = frame_w**2 + frame_h**2
        max_jump = diag * cfg["max_jump_fraction"]
        distance = dx**2 + dy**2

        if distance > max_jump:
            self.target_cx = cx
            self.target_cy = cy
            self.history = [(cx, cy)]
            return

        self.history.append((cx, cy))
        if len(self.history) > cfg["history_size"]:
            self.history.pop(0)

        self.target_cx = round(sum(p[0] for p in self.history) / len(self.history), 2)
        self.target_cy = round(sum(p[1] for p in self.history) / len(self.history), 2)

    def step(self):
        """Advance smoothed position/crop one frame. Returns (cx, cy, crop_w, crop_h) or None."""
        cfg = self.config

        if self.target_cx is None or self.target_cy is None:
            pass
        elif self.current_cx is None or self.current_cy is None:
            self.current_cx = float(self.target_cx)
            self.current_cy = float(self.target_cy)
        else:
            dx = self.target_cx - self.current_cx
            dy = self.target_cy - self.current_cy
            distance = (dx**2 + dy**2) ** 0.5
            if distance > cfg["pan_activation_radius"]:
                alpha = cfg["pan_alpha"]
                self.current_cx = self.current_cx * (1 - alpha) + self.target_cx * alpha
                self.current_cy = self.current_cy * (1 - alpha) + self.target_cy * alpha

        if self.target_crop_w is not None:
            if self.current_crop_w is None:
                self.current_crop_w = self.target_crop_w
                self.current_crop_h = self.target_crop_h
            else:
                alpha = cfg["zoom_alpha"]
                self.current_crop_w += (self.target_crop_w - self.current_crop_w) * alpha
                self.current_crop_h += (self.target_crop_h - self.current_crop_h) * alpha

        if self.current_cx is None or self.current_cy is None or self.current_crop_w is None:
            return None

        return self.current_cx, self.current_cy, int(self.current_crop_w), int(self.current_crop_h)
