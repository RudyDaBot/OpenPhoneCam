import cv2
import numpy as np
from PyQt6 import QtGui, QtCore
from ultralytics import YOLO
from pathlib import Path

from framing import (
    FaceTracker,
    parse_aspect_ratio,
    parse_resolution,
    validate_fps,
    compute_output_dims,
    crop_rect,
)
from tracking import YoloWorker
from virtualcam import (
    ensure_v4l2loopback,
    remove_v4l2loopback,
    VirtualCamWorker,
    DEFAULT_LOOPBACK_VIDEO_NR,
)
from mediafiles import timestamped_filename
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
    "loopback_video_nr": DEFAULT_LOOPBACK_VIDEO_NR,
    "loopback_card_label": "OpenPhoneCam",
}

DEFAULT_MEDIA_DIR = "~/Videos/OpenPhoneCamCapture"


class TabCammy:
    def __init__(self, ui):
        self.ui = ui

        user_config = load_config()
        self.device_index = user_config["device_index"]

        cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            self.log(
                f"Warning: device_index {self.device_index} (config.json) didn't open on startup. "
                "Run scripts/list_cameras.py to find the right index for this machine."
            )
        self.maxFPS = cap.get(cv2.CAP_PROP_FPS) or 30
        self.maxW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.maxH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        self.cap = None
        self.fps = self.maxFPS
        # Requested (user-typed) resolution used when opening the capture,
        # vs frame_size (the real dimensions of frames actually being read) -
        # tracking math must only ever use the latter.
        self.requested_resolution = (self.maxW, self.maxH)
        self.frame_size = (self.maxW, self.maxH)
        self.aspectRatio = None
        self.mirror_xaxis = False
        self.mirror_yaxis = False
        self.center_stage_enabled = False
        self.last_output_frame = None
        self.recording_writer = None
        self.recording_path = None
        self.recording_dims = None
        self._last_status_text = None

        self.ui.lineEditFPS.setText(f"{int(self.maxFPS)}")
        self.ui.lineEditResolution.setText(f"{self.maxW}x{self.maxH}")

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.ui.btnConnect.clicked.connect(self.start_camera)
        self.ui.btnDisconnect.clicked.connect(self.stop_camera)

        self.ui.lineEditFPS.editingFinished.connect(self.update_fps_setting)
        self.ui.lineEditResolution.editingFinished.connect(self.update_resolution_setting)
        self.ui.comboBoxAspectRatio.currentIndexChanged.connect(self.update_aspect_ratio_setting)

        self.ui.checkBoxMirror_xaxis.stateChanged.connect(self.update_mirror)
        self.ui.checkBoxMirror_yaxis.stateChanged.connect(self.update_mirror)
        self.ui.checkBoxCenterStage.stateChanged.connect(self.update_center_stage)

        self.ui.buttonTakeScreenshot.clicked.connect(self.take_screenshot)
        self.ui.buttonStartRecord.clicked.connect(self.start_recording)
        self.ui.buttonStopRecord.clicked.connect(self.stop_recording)
        self.ui.buttonStopRecord.setEnabled(False)

        self.center_stage_enabled = self.ui.checkBoxCenterStage.isChecked()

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

        self.set_preview_status("No video signal")

    def log(self, text):
        if hasattr(self.ui, "textTerminal"):
            self.ui.textTerminal.append(text)
        else:
            print(text)

    def set_preview_status(self, text):
        if text == self._last_status_text:
            return
        self._last_status_text = text
        self.ui.labelPreviewStatus.setText(text)

    def start_camera(self):
        self.cap = cv2.VideoCapture(self.device_index)

        if not self.cap.isOpened():
            self.log(
                f"Failed to open camera at device_index {self.device_index} (from config.json). "
                "Run scripts/list_cameras.py to find the right index for this machine."
            )
            self.cap = None
            return

        req_w, req_h = self.requested_resolution

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.log(f"Camera running at: {actual_width}x{actual_height}")

        self.output_width = actual_width
        self.output_height = actual_height
        self.frame_size = (actual_width, actual_height)

        self.yolo_worker = YoloWorker(self.model, self.inference_size, CONFIG["face_y_bias"])
        self.yolo_worker.detection_ready.connect(self.on_detection)
        self.yolo_worker.start()

        if self.virtual_cam_enabled:
            if not ensure_v4l2loopback(CONFIG["loopback_video_nr"], CONFIG["loopback_card_label"], self.log):
                self.log("Virtual camera disabled: no v4l2loopback device available.")
                self.virtual_cam_enabled = False
            else:
                out_w, out_h = self._compute_output_dims()
                self.virtual_cam_worker = VirtualCamWorker(out_w, out_h, int(self.fps), CONFIG["loopback_video_nr"])
                self.virtual_cam_worker.start()
                self.last_out_w = out_w
                self.last_out_h = out_h

        self.timer.start(int(1000 / self.fps))

        self.ui.btnConnect.setEnabled(False)
        self.ui.btnDisconnect.setEnabled(True)
        self.set_preview_status(f"{actual_width}x{actual_height} @ {int(self.fps)}fps")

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

        if self.recording_writer is not None:
            self.stop_recording()

        self.tracker.reset()
        self.last_out_w = None
        self.last_out_h = None
        self.last_output_frame = None

        self.ui.btnConnect.setEnabled(True)
        self.ui.btnDisconnect.setEnabled(False)
        self.set_preview_status("No video signal")

    def on_detection(self, center):
        if not self.center_stage_enabled:
            return
        target_ratio = parse_aspect_ratio(self.aspectRatio)
        if target_ratio is None:
            frame_w, frame_h = self.frame_size
            target_ratio = frame_w / frame_h if frame_h > 0 else 16 / 9
        self.tracker.on_detection(center, self.frame_size, target_ratio)

    def update_frame(self):
        if not self.cap:
            return

        ret, frame_bgr = self.cap.read()
        if not ret:
            self.log("Lost camera feed.")
            self.stop_camera()
            return

        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.yolo_worker is not None and self.center_stage_enabled:
            self.yolo_worker.update_frame(frame)

        fh, fw = frame.shape[:2]
        crop = self.tracker.step() if self.center_stage_enabled else None

        tracking_state = None
        if crop is not None:
            cx, cy, crop_w, crop_h = crop
            frame = self._apply_crop(frame, cx, cy, crop_w, crop_h)
            tracking_state = "Tracking"
        else:
            target_ratio = parse_aspect_ratio(self.aspectRatio)
            if target_ratio is not None:
                crop_w, crop_h = compute_output_dims(fw, fh, target_ratio)
                frame = self._apply_crop(frame, fw / 2, fh / 2, crop_w, crop_h)
            if self.center_stage_enabled:
                tracking_state = "No face detected"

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
        self.last_output_frame = output_frame

        if self.virtual_cam_worker is not None:
            self.virtual_cam_worker.update_frame(output_frame)

        if self.recording_writer is not None:
            if (out_w, out_h) != self.recording_dims:
                self.log("Output size changed mid-recording; stopping recording.")
                self.stop_recording()
            else:
                self.recording_writer.write(cv2.cvtColor(output_frame, cv2.COLOR_RGB2BGR))

        preview_w, preview_h = max(1, out_w // 2), max(1, out_h // 2)
        preview_frame = cv2.resize(
            output_frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA
        )

        h, w, ch = preview_frame.shape
        qimg = QtGui.QImage(
            preview_frame.data, w, h, w * ch, QtGui.QImage.Format.Format_RGB888
        )

        self.ui.labelVideoPreview.setPixmap(QtGui.QPixmap.fromImage(qimg))

        status = f"{out_w}x{out_h} @ {int(self.fps)}fps"
        if tracking_state:
            status += f" | {tracking_state}"
        elif not self.center_stage_enabled:
            status += " | Center Stage off"
        self.set_preview_status(status)

    def _apply_crop(self, frame, cx, cy, crop_w, crop_h):
        h, w = frame.shape[:2]
        x1, y1, crop_w, crop_h = crop_rect(w, h, cx, cy, crop_w, crop_h)
        return frame[y1:y1 + crop_h, x1:x1 + crop_w]

    def _compute_output_dims(self):
        target_ratio = parse_aspect_ratio(self.aspectRatio)
        return compute_output_dims(self.output_width, self.output_height, target_ratio)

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

    def update_fps_setting(self):
        text = self.ui.lineEditFPS.text()
        fps = validate_fps(text)
        if fps is None:
            self.log(f"Invalid FPS '{text}', reverting.")
            self.ui.lineEditFPS.setText(str(int(self.fps)))
            return
        if fps == self.fps:
            return
        self.fps = fps
        if self.cap is not None:
            self.log(f"Applying new FPS ({fps}) - restarting capture.")
            self.stop_camera()
            self.start_camera()

    def update_resolution_setting(self):
        text = self.ui.lineEditResolution.text()
        res = parse_resolution(text)
        if res is None:
            self.log(f"Invalid resolution '{text}', reverting.")
            self.ui.lineEditResolution.setText(
                f"{self.requested_resolution[0]}x{self.requested_resolution[1]}"
            )
            return
        if res == self.requested_resolution:
            return
        self.requested_resolution = res
        if self.cap is not None:
            self.log(f"Applying new resolution ({res[0]}x{res[1]}) - restarting capture.")
            self.stop_camera()
            self.start_camera()

    def update_aspect_ratio_setting(self):
        self.aspectRatio = self.ui.comboBoxAspectRatio.currentText()
        if self.cap is not None:
            out_w, out_h = self._compute_output_dims()
            if (out_w, out_h) != (self.last_out_w, self.last_out_h):
                self.restart_virtual_cam(out_w, out_h)

    def update_mirror(self):
        self.mirror_xaxis = self.ui.checkBoxMirror_xaxis.isChecked()
        self.mirror_yaxis = self.ui.checkBoxMirror_yaxis.isChecked()

    def update_center_stage(self):
        self.center_stage_enabled = self.ui.checkBoxCenterStage.isChecked()
        if not self.center_stage_enabled:
            self.tracker.reset()

    def _media_dir(self):
        text = self.ui.lineMediaDir.text().strip() or DEFAULT_MEDIA_DIR
        directory = Path(text).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def take_screenshot(self):
        if self.last_output_frame is None:
            self.log("No frame to screenshot yet.")
            return
        directory = self._media_dir()
        path = directory / timestamped_filename("screenshot", "png")
        bgr = cv2.cvtColor(self.last_output_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), bgr)
        self.log(f"Screenshot saved: {path}")

    def start_recording(self):
        if self.recording_writer is not None:
            self.log("Already recording.")
            return
        if self.cap is None:
            self.log("Connect the camera before recording.")
            return

        directory = self._media_dir()
        self.recording_path = directory / timestamped_filename("recording", "mp4")
        out_w = self.last_out_w or self.output_width
        out_h = self.last_out_h or self.output_height
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.recording_writer = cv2.VideoWriter(str(self.recording_path), fourcc, self.fps, (out_w, out_h))
        self.recording_dims = (out_w, out_h)

        self.ui.buttonStartRecord.setEnabled(False)
        self.ui.buttonStopRecord.setEnabled(True)
        self.log(f"Recording started: {self.recording_path}")

    def stop_recording(self):
        if self.recording_writer is None:
            return
        self.recording_writer.release()
        self.recording_writer = None
        self.ui.buttonStartRecord.setEnabled(True)
        self.ui.buttonStopRecord.setEnabled(False)
        self.log(f"Recording saved: {self.recording_path}")
