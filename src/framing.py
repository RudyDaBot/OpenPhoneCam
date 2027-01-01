"""Pure pan/zoom tracking + geometry logic - no cv2, no Qt.

Kept dependency-free on purpose so it can be unit tested without pulling in
the rest of the app's (heavy) import graph. tab_cammy.py and tracking.py glue
this to the actual camera/inference pipeline.
"""

# Tracker tuning defaults. tab_cammy.CONFIG holds the copy actually used by
# the app; this one exists so tests don't need to import tab_cammy (which
# would drag in cv2 and Qt).
DEFAULT_TRACKER_CONFIG = {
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
}

_ASPECT_CHOICES = {"16:9", "4:3", "1:1", "21:9", "9:16", "3:2"}


def parse_aspect_ratio(text):
    """"Auto"/empty -> None (caller should fall back to frame ratio). "W:H" -> float. Malformed -> None."""
    if not text:
        return None
    text = text.strip()
    if not text or text.lower() == "auto":
        return None
    parts = text.split(":")
    if len(parts) != 2:
        return None
    try:
        w, h = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    if h <= 0 or w <= 0:
        return None
    return w / h


def parse_resolution(text):
    """"1920x1080" -> (1920, 1080). Anything else (missing x, wrong part count,
    non-numeric, non-positive) -> None instead of raising."""
    if not text:
        return None
    parts = text.lower().split("x")
    if len(parts) != 2:
        return None
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if w <= 0 or h <= 0:
        return None
    return w, h


def validate_fps(text):
    """Positive int, else None. Rejects 0/negative - those cause div-by-zero downstream."""
    if not text:
        return None
    try:
        fps = int(text)
    except ValueError:
        return None
    return fps if fps > 0 else None


def fit_to_ratio(width, height, target_ratio):
    """Largest (w, h) with the given aspect ratio that fits inside width x height."""
    if (width / height) > target_ratio:
        out_h = height
        out_w = int(height * target_ratio)
    else:
        out_w = width
        out_h = int(width / target_ratio)
    return out_w, out_h


def compute_output_dims(width, height, target_ratio):
    """fit_to_ratio, then round down to even dimensions (some encoders/virtual
    cams require even width/height). target_ratio=None means "no cropping"."""
    if target_ratio is None:
        return width, height
    out_w, out_h = fit_to_ratio(width, height, target_ratio)
    out_w -= out_w % 2
    out_h -= out_h % 2
    return out_w, out_h


def limit_long_side(width, height, max_side):
    """Scale (width, height) down so neither exceeds max_side, keeping the
    shape and even dimensions. Smaller sizes are returned unchanged."""
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    out_w = width * max_side // longest
    out_h = height * max_side // longest
    return out_w - out_w % 2, out_h - out_h % 2


def crop_rect(frame_w, frame_h, cx, cy, crop_w, crop_h):
    """Top-left-anchored crop rect (x, y, w, h) centered on (cx, cy), clamped
    to stay fully inside the frame."""
    crop_w = max(1, min(crop_w, frame_w))
    crop_h = max(1, min(crop_h, frame_h))
    x1 = int(round(max(0, min(cx - crop_w / 2, frame_w - crop_w))))
    y1 = int(round(max(0, min(cy - crop_h / 2, frame_h - crop_h))))
    return x1, y1, crop_w, crop_h


def fit_width(width, height, target_width):
    """(w, h) for the detector: `target_width` wide at most, same shape."""
    if width <= target_width:
        return width, height
    return target_width, max(1, round(height * target_width / width))


def faces_to_boxes(faces):
    """YuNet rows (x, y, w, h, landmarks..., score), or None for no faces, as
    xyxy boxes with the most confident first."""
    if faces is None:
        return []
    ranked = sorted(faces, key=lambda face: face[-1], reverse=True)
    return [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in ranked]


def pick_box(boxes):
    """Pick which detected box to track: the first, which faces_to_boxes makes
    the most confident."""
    return boxes[0]


def box_to_center(box, scale_x, scale_y, face_y_bias):
    """xyxy box (in inference-resolution space) -> (cx, cy, face_w) in
    original-frame space. face_y_bias biases the vertical anchor toward the
    top of the box (faces sit in the upper part of a person-detection box)."""
    x1, y1, x2, y2 = box[:4]
    cx = (x1 + x2) / 2
    cy = y1 + (y2 - y1) * face_y_bias
    cx *= scale_x
    cy *= scale_y
    face_w = (x2 - x1) * scale_x
    return int(cx), int(cy), face_w


class FrameRateMeter:
    """Measures how often frames really arrive, averaged over `window` seconds."""

    def __init__(self, window=1.0):
        self.window = window
        self.reset()

    def reset(self):
        self.fps = None  # unknown until one window has passed
        self._start = None
        self._frames = 0

    def tick(self, now):
        """Count a frame seen at `now` (seconds). Returns the latest rate."""
        if self._start is None:
            self._start = now
            return self.fps
        self._frames += 1
        elapsed = now - self._start
        if elapsed >= self.window:
            self.fps = self._frames / elapsed
            self._start, self._frames = now, 0
        return self.fps


def frame_rate_label(measured, requested):
    """The frame rate part of the status line; says so when it falls short."""
    if measured is None:
        return ""
    text = f" @ {round(measured)}fps"
    if measured < requested * 0.9:
        text += f" (asked for {int(requested)})"
    return text


class FaceTracker:
    """Turns raw per-frame detections into a smoothed pan/zoom crop target.

    `on_detection` folds a new detection (or a miss) into the tracked target
    position/crop size; `step` advances the smoothed "current" values one
    frame closer to that target and returns the crop to apply, if any.
    """

    def __init__(self, config=None):
        self.config = config or DEFAULT_TRACKER_CONFIG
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
