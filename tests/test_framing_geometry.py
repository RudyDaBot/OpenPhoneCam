import pytest

from framing import (
    parse_aspect_ratio,
    parse_resolution,
    validate_fps,
    fit_to_ratio,
    compute_output_dims,
    crop_rect,
    box_to_center,
)


@pytest.mark.parametrize("text,expected", [
    ("Auto", None),
    ("auto", None),
    ("", None),
    (None, None),
    ("16:9", 16 / 9),
    ("4:3", 4 / 3),
    ("1:1", 1.0),
    ("21:9", 21 / 9),
    ("9:16", 9 / 16),
    ("3:2", 3 / 2),
    ("garbage", None),
    ("16:0", None),
    ("0:9", None),
    ("16", None),
    ("16:9:extra", None),
])
def test_parse_aspect_ratio(text, expected):
    result = parse_aspect_ratio(text)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("text,expected", [
    ("1920x1080", (1920, 1080)),
    ("1920X1080", (1920, 1080)),
    ("1920", None),
    ("1920x1080x30", None),
    ("", None),
    (None, None),
    ("axb", None),
    ("0x1080", None),
    ("-100x1080", None),
])
def test_parse_resolution(text, expected):
    assert parse_resolution(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("30", 30),
    ("1", 1),
    ("0", None),
    ("-5", None),
    ("", None),
    (None, None),
    ("abc", None),
    ("30.5", None),
])
def test_validate_fps(text, expected):
    assert validate_fps(text) == expected


def test_fit_to_ratio_wider_than_target():
    # 1920x1080 (16:9) fit into 4:3 -> height-limited
    out_w, out_h = fit_to_ratio(1920, 1080, 4 / 3)
    assert out_h == 1080
    assert out_w == int(1080 * 4 / 3)


def test_fit_to_ratio_narrower_than_target():
    out_w, out_h = fit_to_ratio(1080, 1920, 16 / 9)
    assert out_w == 1080
    assert out_h == int(1080 / (16 / 9))


def test_compute_output_dims_none_ratio_returns_input():
    assert compute_output_dims(1920, 1080, None) == (1920, 1080)


def test_compute_output_dims_rounds_down_to_even():
    out_w, out_h = compute_output_dims(1921, 1081, 1.0)
    assert out_w % 2 == 0
    assert out_h % 2 == 0


def test_crop_rect_centers_and_stays_in_bounds():
    x1, y1, w, h = crop_rect(1920, 1080, 960, 540, 400, 300)
    assert (x1, y1, w, h) == (760, 390, 400, 300)


def test_crop_rect_clamps_when_center_near_edge():
    x1, y1, w, h = crop_rect(1920, 1080, 10, 10, 400, 300)
    assert x1 == 0 and y1 == 0
    assert w == 400 and h == 300


def test_crop_rect_clamps_oversized_crop_to_frame():
    x1, y1, w, h = crop_rect(1920, 1080, 960, 540, 5000, 5000)
    assert w == 1920 and h == 1080
    assert x1 == 0 and y1 == 0


def test_box_to_center_scales_and_biases_y():
    # box in inference-resolution space; scale up 2x in both dims.
    box = (100, 100, 200, 300)  # x1,y1,x2,y2 -> w=100, h=200
    cx, cy, face_w = box_to_center(box, scale_x=2, scale_y=2, face_y_bias=0.0)
    assert cx == int((100 + 200) / 2 * 2)
    assert cy == int(100 * 2)  # face_y_bias=0 -> anchored at top edge
    assert face_w == pytest.approx(200)  # (200-100)*2


def test_box_to_center_face_y_bias_shifts_down():
    box = (0, 0, 100, 100)
    _, cy_top, _ = box_to_center(box, 1, 1, face_y_bias=0.0)
    _, cy_mid, _ = box_to_center(box, 1, 1, face_y_bias=0.5)
    assert cy_mid > cy_top


def test_limit_long_side_scales_large_frames_and_keeps_small_ones():
    from framing import limit_long_side

    assert limit_long_side(4080, 3060, 1920) == (1920, 1440)
    assert limit_long_side(3060, 4080, 1920) == (1440, 1920)
    assert limit_long_side(1280, 720, 1920) == (1280, 720)


def test_frame_rate_meter_reports_what_arrives():
    from framing import FrameRateMeter

    meter = FrameRateMeter(window=1.0)
    rates = [meter.tick(i / 30) for i in range(40)]
    assert rates[0] is None
    assert rates[-1] == pytest.approx(30)
    meter.reset()
    assert meter.fps is None


def test_frame_rate_label_flags_a_shortfall():
    from framing import frame_rate_label

    assert frame_rate_label(None, 60) == ""
    assert frame_rate_label(59.6, 60) == " @ 60fps"
    assert frame_rate_label(30.1, 60) == " @ 30fps (asked for 60)"


def test_detector_size_keeps_the_picture_shape():
    from framing import fit_width

    assert fit_width(3840, 2160, 416) == (416, 234)
    assert fit_width(4000, 3000, 416) == (416, 312)
    assert fit_width(320, 240, 416) == (320, 240)


def test_faces_become_boxes_with_the_most_confident_first():
    from framing import faces_to_boxes, pick_box

    weak = [0, 0, 10, 10] + [0] * 10 + [0.7]
    strong = [100, 50, 20, 30] + [0] * 10 + [0.9]

    assert pick_box(faces_to_boxes([weak, strong])) == (100, 50, 120, 80)
    assert faces_to_boxes(None) == []
