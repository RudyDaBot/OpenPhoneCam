import time

import cv2
import numpy as np
from PySide6 import QtGui, QtCore
from pathlib import Path

from framing import (
    FaceTracker,
    FrameRateMeter,
    frame_rate_label,
    parse_aspect_ratio,
    parse_resolution,
    validate_fps,
    compute_output_dims,
    fit_to_ratio,
    crop_rect,
    limit_long_side,
)
from tracking import FaceWorker
from loopback import (
    IS_LINUX,
    OUTPUT_VIDEO_NR,
    device_path,
    ensure_v4l2loopback,
    is_loopback,
)
from virtualcam import VirtualCamWorker
from mediafiles import timestamped_filename, frames_due
import choices
import theme
import uilog
from config import load_config

SRC_DIR = Path(__file__).resolve().parent

# Tuning constants for the tracker/virtual-cam pipeline. For settings that
# depend on the user's machine (e.g. which local video device the phone feed
# shows up on), see config.json / config.py instead - those shouldn't require
# editing this file.
CONFIG = {
    "inference_width": 416,
    "inference_fps": 10,
    "face_confidence": 0.7,
    "face_y_bias": 0.35,
    "history_size": 3,
    "max_misses": 5,
    "max_jump_fraction": 0.12,
    "pan_activation_radius": 6,
    "pan_alpha": 0.3,
    "target_face_fraction": 0.216,
    "zoom_alpha": 0.1,
    "crop_min_fraction": 0.2,
    "crop_max_fraction": 0.95,
    "loopback_video_nr": OUTPUT_VIDEO_NR,
}

DEFAULT_MEDIA_DIR = "~/Videos/OpenPhoneCamCapture"

# Recordings are encoded on the GUI thread. A phone's full sensor size takes
# far longer than one frame interval to encode, so they are scaled down.
MAX_RECORDING_SIDE = 1920

RETRY_INTERVAL_MS = 500
RETRY_ATTEMPTS = 20


class TabCammy:
    def __init__(self, ui):
        self.ui = ui

        user_config = load_config()
        self.device_index = user_config["device_index"]

        self.cap = None
        self.using_direct = False
        self.waiting_for_direct = False
        self.state_changed = lambda: None  # set by CaptureControl
        self.fps = 30
        self.frame_meter = FrameRateMeter()
        # frame_size is the real size of the frames being read, which may differ
        # from the resolution asked for. Tracking math must only use this.
        self.frame_size = (1920, 1080)
        self.preview_enabled = False
        self.opened_format = None
        self._retries_left = 0
        self._retry_timer = QtCore.QTimer()
        self._retry_timer.setSingleShot(True)
        self._retry_timer.setInterval(RETRY_INTERVAL_MS)
        self._retry_timer.timeout.connect(self._retry)
        self.aspectRatio = None
        self.mirror_xaxis = False
        self.mirror_yaxis = False
        self.center_stage_enabled = False
        self.last_output_frame = None
        self.recording_writer = None
        self.recording_path = None
        self.recording_dims = None  # output size when recording began
        self.recording_size = None  # size written to the file
        self.recording_started = None
        self.recording_frames = 0
        self._last_status_text = None

        self.timer = QtCore.QTimer()
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.update_frame)

        choices.wire(
            self.ui.comboBoxAspectRatio, self.ui.customRatio, "ratio",
            self.update_aspect_ratio_setting, self.log,
        )

        self.ui.checkBoxMirror_xaxis.stateChanged.connect(self.update_mirror)
        self.ui.checkBoxMirror_yaxis.stateChanged.connect(self.update_mirror)
        self.ui.checkBoxCenterStage.stateChanged.connect(self.update_center_stage)

        self.ui.buttonTakeScreenshot.clicked.connect(self.take_screenshot)
        self.ui.buttonRecord.clicked.connect(self.toggle_recording)

        self.center_stage_enabled = self.ui.checkBoxCenterStage.isChecked()

        self.tracker = FaceTracker(CONFIG)

        self.face_worker = None
        self.virtual_cam_worker = None

        self.last_out_w = None
        self.last_out_h = None

        self.output_width = 1920
        self.output_height = 1080

        self.set_preview_status("No video signal")

    def log(self, text):
        uilog.log(self.ui, text)

    def set_preview_status(self, text):
        if text == self._last_status_text:
            return
        self._last_status_text = text
        self.ui.labelPreviewStatus.setText(text)

    def requested_format(self):
        """((width, height), fps) as chosen on this tab."""
        # An empty combo shows its default as placeholder text.
        size = choices.value(self.ui.comboResolution, self.ui.customResolution)
        fps = choices.value(self.ui.comboFPS, self.ui.customFPS)
        return parse_resolution(size) or (1920, 1080), validate_fps(fps) or 30

    @property
    def connecting(self):
        return self.waiting_for_direct or self._retries_left > 0

    def wait_for_direct(self):
        self.waiting_for_direct = True
        self.set_preview_status("Connecting directly to the phone...")
        self.state_changed()

    def start_direct(self, source):
        self.waiting_for_direct = False
        self.using_direct = True
        self.cap = source
        self.fps = source.settings.fps
        self.opened_format = (source.settings.size, self.fps)
        self._start_processing(*source.settings.size)

    def connect_when_ready(self):
        """Connect to a stream that is still starting up, retrying for a while."""
        self._retries_left = RETRY_ATTEMPTS
        self.set_preview_status("Connecting...")
        self._retry_timer.start()
        self.state_changed()

    def _retry(self):
        self._retries_left -= 1
        last = self._retries_left == 0
        if self.start_camera(quiet=not last):
            return
        if last:
            self.stop_camera()
        else:
            self._retry_timer.start()

    def start_camera(self, quiet=False):
        """Open the capture device. With `quiet`, failure is silent and a frame
        must actually arrive. Returns True on success."""
        if IS_LINUX:
            # Before opening: on a fresh boot the input device doesn't exist yet.
            ensure_v4l2loopback(self.device_index, CONFIG["loopback_video_nr"], self.log)

        self.cap = cv2.VideoCapture(self.device_index)
        (req_w, req_h), self.fps = self.requested_format()
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self.cap.isOpened() or (quiet and not self.cap.read()[0]):
            self.cap.release()
            self.cap = None
            if not quiet:
                self.log(
                    f"Failed to open camera at device_index {self.device_index} (from config.json). "
                    "Plug in a phone and press Refresh, or run scripts/list_cameras.py to check the index."
                )
            return False

        self._retries_left = 0
        self._retry_timer.stop()
        # What was asked for; a webcam may answer with something else.
        self.opened_format = ((req_w, req_h), self.fps)

        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._start_processing(actual_width, actual_height)
        return True

    def _start_processing(self, actual_width, actual_height):
        self.log(f"Camera running at: {actual_width}x{actual_height}")

        self.output_width = actual_width
        self.output_height = actual_height
        self.frame_size = (actual_width, actual_height)

        self.face_worker = FaceWorker(
            CONFIG["inference_width"], CONFIG["face_confidence"],
            CONFIG["face_y_bias"], CONFIG["inference_fps"],
        )
        self.face_worker.detection_ready.connect(self.on_detection)
        self.face_worker.failed.connect(self.on_tracking_failed)
        self.face_worker.start()

        # Set the output size even if the virtual camera can't start, so that
        # preview and recordings are cropped rather than stretched.
        self.last_out_w, self.last_out_h = self._compute_output_dims()
        self._start_virtual_cam()

        self.frame_meter.reset()
        self.timer.start(5 if self.using_direct else int(1000 / self.fps))

        self.set_preview_status(f"{actual_width}x{actual_height}")
        self.state_changed()

    def stop_camera(self):
        self.waiting_for_direct = False
        self.using_direct = False
        self.timer.stop()
        self._retry_timer.stop()
        self._retries_left = 0

        if self.cap:
            self.cap.release()
            self.cap = None

        self._stop_virtual_cam()

        if self.face_worker is not None:
            self.face_worker.stop()
            self.face_worker = None

        if self.recording_writer is not None:
            self.stop_recording()

        self.tracker.reset()
        self.last_out_w = None
        self.last_out_h = None
        self.last_output_frame = None
        self.ui.labelVideoPreview.clear()

        self.set_preview_status("No video signal")
        self.state_changed()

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
        if not ret or frame_bgr is None:
            if self.using_direct:
                return  # The worker publishes only new frames and reports its own failures.
            self.log("Lost camera feed.")
            self.stop_camera()
            return
        measured_fps = self.frame_meter.tick(time.monotonic())

        # Keep frames in BGR: full-frame BGR->RGB at 4K wastes ~5 ms and 25 MB
        # every frame, while the preview thumbnail converts in ~6 microseconds.
        if self.face_worker is not None and self.center_stage_enabled:
            self.face_worker.update_frame(frame_bgr)

        fh, fw = frame_bgr.shape[:2]
        crop = self.tracker.step() if self.center_stage_enabled else None

        tracking_state = None
        if crop is not None:
            cx, cy, crop_w, crop_h = crop
            frame = self._apply_crop(frame_bgr, cx, cy, crop_w, crop_h)
            tracking_state = "Tracking"
        else:
            target_ratio = parse_aspect_ratio(self.aspectRatio)
            if target_ratio is not None:
                crop_w, crop_h = compute_output_dims(fw, fh, target_ratio)
                frame = self._apply_crop(frame_bgr, fw / 2, fh / 2, crop_w, crop_h)
            else:
                frame = frame_bgr
            if self.center_stage_enabled:
                tracking_state = "No face detected"

        out_w = self.last_out_w or self.output_width
        out_h = self.last_out_h or self.output_height

        # Skip resize when dimensions already match: INTER_AREA at 4K->4K wastes ~8 ms.
        if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
            output_frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        else:
            output_frame = frame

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
                self._write_recording(output_frame)

        if self.preview_enabled:
            self._draw_preview(output_frame)

        status = f"{out_w}x{out_h}{frame_rate_label(measured_fps, self.fps)}"
        if tracking_state:
            status += f" | {tracking_state}"
        elif not self.center_stage_enabled:
            status += " | Center Stage off"
        self.set_preview_status(status)

    def _draw_preview(self, frame):
        label = self.ui.labelVideoPreview
        width, height = label.width(), label.height()
        if width < 2 or height < 2:
            return
        size = fit_to_ratio(width, height, frame.shape[1] / frame.shape[0])
        # Shrinking a 4K frame smoothly takes over 10ms, so skip pixels first:
        # what is left is still at least twice the preview size.
        step = max(1, frame.shape[1] // (2 * max(1, size[0])))
        frame = frame[::step, ::step]
        small = cv2.resize(
            frame, (max(1, size[0]), max(1, size[1])), interpolation=cv2.INTER_LINEAR
        )
        small = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        h, w, ch = small.shape
        image = QtGui.QImage(small.data, w, h, w * ch, QtGui.QImage.Format.Format_RGB888)
        label.setPixmap(QtGui.QPixmap.fromImage(image))

    def set_preview_enabled(self, enabled):
        self.preview_enabled = enabled
        if not enabled:
            self.ui.labelVideoPreview.clear()

    def _apply_crop(self, frame, cx, cy, crop_w, crop_h):
        h, w = frame.shape[:2]
        x1, y1, crop_w, crop_h = crop_rect(w, h, cx, cy, crop_w, crop_h)
        return frame[y1:y1 + crop_h, x1:x1 + crop_w]

    def _compute_output_dims(self):
        target_ratio = parse_aspect_ratio(self.aspectRatio)
        return compute_output_dims(self.output_width, self.output_height, target_ratio)

    def _start_virtual_cam(self):
        output_nr = CONFIG["loopback_video_nr"]
        if IS_LINUX and not is_loopback(output_nr):
            self.log(f"Virtual camera off: {device_path(output_nr)} is not a v4l2loopback device.")
            return
        worker = VirtualCamWorker(self.last_out_w, self.last_out_h, int(self.fps), output_nr)
        worker.failed.connect(self.on_virtual_cam_failed)
        self.virtual_cam_worker = worker
        worker.start()

    def _stop_virtual_cam(self):
        if self.virtual_cam_worker is not None:
            self.virtual_cam_worker.stop()
            self.virtual_cam_worker = None

    def on_virtual_cam_failed(self, message):
        self.log(f"Virtual camera stopped: {message}")
        self._stop_virtual_cam()

    def on_tracking_failed(self, message):
        self.log(f"Face tracking stopped: {message}")
        self.tracker.reset()

    def update_aspect_ratio_setting(self):
        self.aspectRatio = choices.value(self.ui.comboBoxAspectRatio, self.ui.customRatio)
        if self.cap is not None:
            out_w, out_h = self._compute_output_dims()
            if (out_w, out_h) != (self.last_out_w, self.last_out_h):
                self._stop_virtual_cam()
                self.last_out_w, self.last_out_h = out_w, out_h
                self._start_virtual_cam()

    def update_mirror(self):
        self.mirror_xaxis = self.ui.checkBoxMirror_xaxis.isChecked()
        self.mirror_yaxis = self.ui.checkBoxMirror_yaxis.isChecked()

    def update_center_stage(self):
        self.center_stage_enabled = self.ui.checkBoxCenterStage.isChecked()
        if not self.center_stage_enabled:
            self.tracker.reset()

    def _media_dir(self):
        """The media directory, created if needed, or None if it can't be."""
        text = self.ui.lineMediaDir.text().strip() or DEFAULT_MEDIA_DIR
        try:
            directory = Path(text).expanduser()
            directory.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError) as e:
            self.log(f"Can't use media directory '{text}': {e}")
            return None
        return directory

    def take_screenshot(self):
        if self.last_output_frame is None:
            self.log("No frame to screenshot yet.")
            return
        directory = self._media_dir()
        if directory is None:
            return
        path = directory / timestamped_filename("screenshot", "png")
        try:
            saved = cv2.imwrite(str(path), self.last_output_frame)
        except cv2.error as e:
            self.log(f"Screenshot failed: {e}")
            return
        self.log(f"Screenshot saved: {path}" if saved else f"Screenshot failed: couldn't write {path}")

    def toggle_recording(self):
        if self.recording_writer is None:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        if self.recording_writer is not None:
            self.log("Already recording.")
            return
        if self.cap is None:
            self.log("Start capture before recording.")
            return

        directory = self._media_dir()
        if directory is None:
            return
        self.recording_path = directory / timestamped_filename("recording", "mp4")
        out_w = self.last_out_w or self.output_width
        out_h = self.last_out_h or self.output_height
        size = limit_long_side(out_w, out_h, MAX_RECORDING_SIDE)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.recording_path), fourcc, self.fps, size)
        if not writer.isOpened():
            writer.release()
            self.log(f"Recording failed: couldn't open {self.recording_path}")
            return
        self.recording_writer = writer
        self.recording_dims = (out_w, out_h)
        self.recording_size = size
        self.recording_started = None
        self.recording_frames = 0

        self.ui.buttonRecord.setText("Stop && Save")
        theme.set_active(self.ui.buttonRecord, True)
        self.log(f"Recording started at {size[0]}x{size[1]}: {self.recording_path}")

    def _write_recording(self, frame):
        now = time.monotonic()
        if self.recording_started is None:
            self.recording_started = now
        due = frames_due(now - self.recording_started, self.fps, self.recording_frames)
        if due:
            if (frame.shape[1], frame.shape[0]) != self.recording_size:
                frame = cv2.resize(frame, self.recording_size, interpolation=cv2.INTER_AREA)
            for _ in range(due):
                self.recording_writer.write(frame)
            self.recording_frames += due

    def stop_recording(self):
        if self.recording_writer is None:
            return
        self.recording_writer.release()
        self.recording_writer = None
        self.ui.buttonRecord.setText("Record")
        theme.set_active(self.ui.buttonRecord, False)
        # VideoWriter.write reports nothing, so check what reached the disk.
        path = self.recording_path
        if self.recording_frames and path.exists() and path.stat().st_size > 0:
            self.log(f"Recording saved: {path}")
        else:
            self.log(f"Recording failed: nothing was written to {path}")

    def shutdown(self):
        self.stop_camera()
