"""FaceTracker state-machine tests. See framing.py's docstring for the
model: on_detection() folds detections into a target, step() eases a
smoothed "current" value toward that target and returns the crop to apply.
"""

import math

import pytest

from framing import FaceTracker


def make_tracker(cfg, **overrides):
    cfg = dict(cfg, **overrides)
    return FaceTracker(cfg), cfg


def test_step_returns_none_before_any_detection(tracker_config):
    tracker, _ = make_tracker(tracker_config)
    assert tracker.step() is None


def test_first_detection_snaps_with_no_easing(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 200), frame_size, 16 / 9)

    result = tracker.step()
    assert result is not None
    cx, cy, crop_w, crop_h = result
    assert cx == 960 and cy == 540
    # No ease-in: current snaps straight to target on the very first frame.
    expected_crop_w = 200 / cfg["target_face_fraction"]
    assert crop_w == pytest.approx(expected_crop_w, abs=1)


def test_history_averages_and_caps_at_history_size(tracker_config):
    tracker, cfg = make_tracker(tracker_config, max_jump_fraction=1.0)
    frame_size = (1920, 1080)

    # Feed history_size + 5 nearby detections; oldest should be evicted (FIFO).
    for i in range(cfg["history_size"] + 5):
        tracker.on_detection((960 + i, 540, 200), frame_size, 16 / 9)

    assert len(tracker.history) == cfg["history_size"]
    # Target is the rolling average of only the most recent history_size points.
    recent_xs = list(range(5, cfg["history_size"] + 5))
    expected = round((960 + sum(recent_xs) / len(recent_xs)), 2)
    assert tracker.target_cx == pytest.approx(expected, abs=0.01)


def test_jump_at_exactly_threshold_is_not_rejected(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1000, 1000)
    tracker.on_detection((500, 500, 100), frame_size, 1.0)

    diag = frame_size[0] ** 2 + frame_size[1] ** 2
    max_jump = diag * cfg["max_jump_fraction"]
    # distance == max_jump exactly (not >) so this must NOT reset history.
    dx = math.sqrt(max_jump)
    tracker.on_detection((500 + dx, 500, 100), frame_size, 1.0)

    assert len(tracker.history) == 2


def test_jump_beyond_threshold_replaces_target_but_not_current(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1000, 1000)
    tracker.on_detection((500, 500, 100), frame_size, 1.0)
    tracker.step()  # seed current_cx/cy

    # A huge jump, comfortably past max_jump_fraction * diagonal.
    tracker.on_detection((999, 999, 100), frame_size, 1.0)

    assert tracker.target_cx == 999 and tracker.target_cy == 999
    assert len(tracker.history) == 1
    # current_cx/cy is untouched by on_detection - only step() moves it.
    assert tracker.current_cx == 500 and tracker.current_cy == 500


def test_pan_dead_zone_freezes_current_while_zoom_still_advances(tracker_config):
    tracker, cfg = make_tracker(tracker_config, max_jump_fraction=1.0)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 100), frame_size, 16 / 9)
    tracker.step()

    # Move the target by less than pan_activation_radius, but change face
    # size so the crop target changes too.
    small_move = cfg["pan_activation_radius"] - 1
    tracker.on_detection((960 + small_move, 540, 300), frame_size, 16 / 9)
    cx, cy, crop_w, crop_h = tracker.step()

    assert cx == 960 and cy == 540  # pan frozen
    assert crop_w > 100 / cfg["target_face_fraction"]  # zoom still moved toward new target


def test_pan_converges_by_pan_alpha_outside_dead_zone(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((0, 0, 100), frame_size, 16 / 9)
    tracker.step()

    # A jump past max_jump_fraction of the diagonal replaces target directly
    # (no history averaging), so this isolates pan easing in step().
    diag = frame_size[0] ** 2 + frame_size[1] ** 2
    move = int((diag * cfg["max_jump_fraction"]) ** 0.5) + 50
    tracker.on_detection((move, 0, 100), frame_size, 16 / 9)
    assert tracker.target_cx == move  # sanity: confirms the replace-branch fired

    cx, cy, _, _ = tracker.step()
    expected = 0 * (1 - cfg["pan_alpha"]) + move * cfg["pan_alpha"]
    assert cx == pytest.approx(expected, abs=1e-6)


def test_zoom_seeds_then_eases(tracker_config):
    tracker, cfg = make_tracker(tracker_config, max_jump_fraction=1.0)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 100), frame_size, 16 / 9)
    _, _, crop_w1, _ = tracker.step()
    expected_seed = 100 / cfg["target_face_fraction"]
    assert crop_w1 == pytest.approx(expected_seed, abs=1)

    tracker.on_detection((960, 540, 400), frame_size, 16 / 9)
    _, _, crop_w2, _ = tracker.step()
    target = min(400 / cfg["target_face_fraction"], frame_size[0] * cfg["crop_max_fraction"])
    # Eased partway from crop_w1 toward target, not snapped.
    assert crop_w1 < crop_w2 < target


def test_misses_hold_last_crop_then_reset_past_max_misses(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 200), frame_size, 16 / 9)
    tracker.step()

    for _ in range(cfg["max_misses"]):
        tracker.on_detection(None, frame_size, 16 / 9)
        assert tracker.step() is not None  # still holding last known crop

    tracker.on_detection(None, frame_size, 16 / 9)  # miss_count now > max_misses
    assert tracker.step() is None


def test_detection_at_max_misses_resets_miss_counter(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 200), frame_size, 16 / 9)

    for _ in range(cfg["max_misses"]):
        tracker.on_detection(None, frame_size, 16 / 9)
    assert tracker.miss_count == cfg["max_misses"]

    tracker.on_detection((960, 540, 200), frame_size, 16 / 9)
    assert tracker.miss_count == 0


def test_crop_width_clamped_to_min_fraction(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 1), frame_size, 16 / 9)  # tiny face
    assert tracker.target_crop_w == pytest.approx(frame_size[0] * cfg["crop_min_fraction"])


def test_crop_width_clamped_to_max_fraction(tracker_config):
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 5000), frame_size, 16 / 9)  # huge face
    assert tracker.target_crop_w <= frame_size[0] * cfg["crop_max_fraction"] + 1e-6


def test_reacquisition_after_reset_snaps_without_easing(tracker_config):
    """Documents current (post-refactor) behavior: a full reset() on miss
    overflow clears crop state, so re-acquiring a face snaps zoom rather than
    easing in. This is a visible behavior change worth pinning explicitly."""
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    tracker.on_detection((960, 540, 200), frame_size, 16 / 9)
    tracker.step()

    for _ in range(cfg["max_misses"] + 1):
        tracker.on_detection(None, frame_size, 16 / 9)
    assert tracker.step() is None

    tracker.on_detection((960, 540, 200), frame_size, 16 / 9)  # stays under crop_max_fraction
    _, _, crop_w, _ = tracker.step()
    expected_seed = 200 / cfg["target_face_fraction"]
    assert crop_w == pytest.approx(expected_seed, abs=1)


def test_extreme_narrow_ratio_height_overflow_can_undercut_min_crop(tracker_config):
    """Documents a latent bug: at a very narrow target_ratio, the
    raw_crop_h > frame_h clamp rewrites crop width below crop_min_fraction.
    Not reachable from the UI today (narrowest combo item is 9:16=0.5625),
    so this is pinned rather than fixed."""
    tracker, cfg = make_tracker(tracker_config)
    frame_size = (1920, 1080)
    extreme_ratio = 0.2

    tracker.on_detection((960, 540, 100), frame_size, extreme_ratio)

    min_crop_w = frame_size[0] * cfg["crop_min_fraction"]
    assert tracker.target_crop_w < min_crop_w
