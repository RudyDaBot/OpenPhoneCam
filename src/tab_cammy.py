import cv2
import numpy as np
from PyQt6 import QtGui, QtCore
from ultralytics import YOLO
from pathlib import Path

from tracking import YoloWorker, FaceTracker
from virtualcam import ensure_v4l2loopback, remove_v4l2loopback, VirtualCamWorker
from config import load_config

SRC_DIR = Path(__file__).resolve().parent

# Tuning constants for the tracker/virtual-cam pipeline. For settings that
# depend on the user's machine (e.g. which local video device the phone feed
# shows up on), see config.json / config.py instead - those shouldn't require
# editing this file.
CONFIG = {
    "inference_size": (416, 234),
    "face_y_bias": 0.35,
    "history_size": 10,
    "max_misses": 5,
    "max_jump_fraction": 0.12,
    "pan_activation_radius": 6,
    "pan_alpha": 0.15,
    "target_face_fraction": 0.2,
    "zoom_alpha": 0.1,
    "crop_min_fraction": 0.2,
    "crop_max_fraction": 0.95,
    "loopback_video_nr": 10,
    "loopback_card_label": "OpenPhoneCam",
}

USER_CONFIG = load_config()
device_index = USER_CONFIG["device_index"]


class TabCammy:
    def __init__(self, ui):
        self.ui = ui

        cap = cv2.VideoCapture(device_index)
        if not cap.isOpened():
            self.log(
                f"Warning: device_index {device_index} (config.json) didn't open on startup. "
                "Run scripts/list_cameras.py to find the right index for this machine."
            )
        self.maxFPS = cap.get(cv2.CAP_PROP_FPS) or 30
        self.maxW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.maxH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        self.cap = None
        self.fps = self.maxFPS
        self.resolution = [self.maxW, self.maxH]
        self.aspectRatio = None
        self.mirror_xaxis = False
        self.mirror_yaxis = False

        self.ui.lineEditFPS.setText(f"{int(self.maxFPS)}")
        self.ui.lineEditResolution.setText(f"{self.maxW}x{self.maxH}")

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.ui.btnConnect.clicked.connect(self.start_camera)
        self.ui.btnDisconnect.clicked.connect(self.stop_camera)

        self.ui.lineEditFPS.editingFinished.connect(self.update_settings)
        self.ui.lineEditResolution.editingFinished.connect(self.update_settings)
        self.ui.comboBoxAspectRatio.currentIndexChanged.connect(self.update_settings)

        self.ui.checkBoxMirror_xaxis.stateChanged.connect(self.update_mirror)
        self.ui.checkBoxMirror_yaxis.stateChanged.connect(self.update_mirror)

        self.model = YOLO(str(SRC_DIR / "model.pt"))
        self.inference_size = CONFIG["inference_size"]
        self.tracker = FaceTracker(CONFIG)

        self.virtual_cam_enabled = True
        self.yolo_worker = None
        self.virtual_cam_worker = None

        self.last_out_w = None
        self.last_out_h = None

        self.output_width = 1920
        self.output_height = 1080

    def log(self, text):
        if hasattr(self.ui, "textTerminal"):
            self.ui.textTerminal.append(text)
        else:
            print(text)

    def start_camera(self):
        self.cap = cv2.VideoCapture(device_index)

        if not self.cap.isOpened():
            self.log(
                f"Failed to open camera at device_index {device_index} (from config.json). "
                "Run scripts/list_cameras.py to find the right index for this machine."
            )
            self.cap = None
            return

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 9999)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 9999)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.log(f"Camera running at: {actual_width}x{actual_height}")

        self.output_width = actual_width
        self.output_height = actual_height
        self.resolution = [actual_width, actual_height]

        self.yolo_worker = YoloWorker(self.model, self.inference_size, CONFIG["face_y_bias"])
        self.yolo_worker.detection_ready.connect(self.on_detection)
        self.yolo_worker.start()

        if self.virtual_cam_enabled:
            if not ensure_v4l2loopback(CONFIG["loopback_video_nr"], CONFIG["loopback_card_label"], self.log):
                self.log("Virtual camera disabled: no v4l2loopback device available.")
                self.virtual_cam_enabled = False
            else:
                out_w, out_h = self.compute_output_dims()
                self.virtual_cam_worker = VirtualCamWorker(out_w, out_h, int(self.fps), CONFIG["loopback_video_nr"])
                self.virtual_cam_worker.start()
                self.last_out_w = out_w
                self.last_out_h = out_h

        self.timer.start(int(1000 / self.fps))

        self.ui.btnConnect.setEnabled(False)
        self.ui.btnDisconnect.setEnabled(True)

    def stop_camera(self):
        self.timer.stop()

        if self.cap:
            self.cap.release()
            self.cap = None

        if self.virtual_cam_worker is not None:
            self.virtual_cam_worker.stop()
            self.virtual_cam_worker = None

        if self.yolo_worker is not None:
            self.yolo_worker.stop()
            self.yolo_worker = None

        self.tracker.reset()
        self.last_out_w = None
        self.last_out_h = None

        self.ui.btnConnect.setEnabled(True)
        self.ui.btnDisconnect.setEnabled(False)

    def on_detection(self, center):
        target_ratio = self.get_target_ratio() if (self.aspectRatio and self.aspectRatio != "Auto") else None
        if target_ratio is None:
            frame_w, frame_h = self.resolution
            target_ratio = frame_w / frame_h if frame_h > 0 else 16 / 9
        self.tracker.on_detection(center, tuple(self.resolution), target_ratio)

    def update_frame(self):
        if not self.cap:
            return

        ret, frame_bgr = self.cap.read()
        if not ret:
            self.log("Lost camera feed.")
            self.stop_camera()
            return

        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.yolo_worker is not None:
            self.yolo_worker.update_frame(frame)

        fh, fw = frame.shape[:2]
        crop = self.tracker.step()

        if crop is not None:
            cx, cy, crop_w, crop_h = crop
            frame = self.process_frame(frame, cx, cy, crop_w, crop_h)
        elif self.aspectRatio and self.aspectRatio != "Auto":
            target_ratio = self.get_target_ratio()
            if (fw / fh) > target_ratio:
                crop_w = int(fh * target_ratio)
                crop_h = fh
            else:
                crop_w = fw
                crop_h = int(fw / target_ratio)
            frame = self.process_frame(frame, fw / 2, fh / 2, crop_w, crop_h)

        out_w = self.last_out_w or self.output_width
        out_h = self.last_out_h or self.output_height

        output_frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        flip_code = None
        if self.mirror_xaxis and self.mirror_yaxis:
            flip_code = -1
        elif self.mirror_xaxis:
            flip_code = 0
        elif self.mirror_yaxis:
            flip_code = 1

        if flip_code is not None:
            output_frame = cv2.flip(output_frame, flip_code)

        output_frame = np.ascontiguousarray(output_frame)

        if self.virtual_cam_worker is not None:
            self.virtual_cam_worker.update_frame(output_frame)

        preview_frame = cv2.resize(
            output_frame, (out_w // 2, out_h // 2), interpolation=cv2.INTER_AREA
        )

        h, w, ch = preview_frame.shape
        qimg = QtGui.QImage(
            preview_frame.data, w, h, w * ch, QtGui.QImage.Format.Format_RGB888
        )

        self.ui.labelVideoPreview.setPixmap(QtGui.QPixmap.fromImage(qimg))

    def process_frame(self, frame, cx, cy, crop_w, crop_h):
        h, w = frame.shape[:2]
        crop_w = max(1, min(crop_w, w))
        crop_h = max(1, min(crop_h, h))

        x1 = int(round(max(0, min(cx - crop_w / 2, w - crop_w))))
        y1 = int(round(max(0, min(cy - crop_h / 2, h - crop_h))))

        return frame[y1:y1 + crop_h, x1:x1 + crop_w]

    def compute_output_dims(self):
        if not self.aspectRatio or self.aspectRatio == "Auto":
            return self.output_width, self.output_height
        target_ratio = self.get_target_ratio()
        if (self.output_width / self.output_height) > target_ratio:
            out_w = int(self.output_height * target_ratio)
            out_h = self.output_height
        else:
            out_w = self.output_width
            out_h = int(self.output_width / target_ratio)
        out_w -= out_w % 2
        out_h -= out_h % 2
        return out_w, out_h

    def restart_virtual_cam(self, width, height):
        if not self.virtual_cam_enabled:
            return

        if self.virtual_cam_worker is not None:
            self.virtual_cam_worker.stop()
            self.virtual_cam_worker = None

        remove_v4l2loopback(self.log)

        if not ensure_v4l2loopback(CONFIG["loopback_video_nr"], CONFIG["loopback_card_label"], self.log):
            self.log("Virtual camera restart failed.")
            self.virtual_cam_enabled = False
            return

        self.virtual_cam_worker = VirtualCamWorker(width, height, int(self.fps), CONFIG["loopback_video_nr"])
        self.virtual_cam_worker.start()
        self.last_out_w = width
        self.last_out_h = height
        self.log(f"Virtual cam restarted at {width}x{height}")

    def update_settings(self):
        try:
            self.fps = int(self.ui.lineEditFPS.text())
        except ValueError:
            pass
        try:
            self.resolution = [int(x) for x in self.ui.lineEditResolution.text().split("x")]
        except ValueError:
            pass
        self.aspectRatio = self.ui.comboBoxAspectRatio.currentText()

        if self.cap is not None:
            out_w, out_h = self.compute_output_dims()
            if out_w != self.last_out_w or out_h != self.last_out_h:
                self.restart_virtual_cam(out_w, out_h)

    def update_mirror(self):
        self.mirror_xaxis = self.ui.checkBoxMirror_xaxis.isChecked()
        self.mirror_yaxis = self.ui.checkBoxMirror_yaxis.isChecked()

    def get_target_ratio(self):
        parts = self.aspectRatio.split(":")
        return float(parts[0]) / float(parts[1])
