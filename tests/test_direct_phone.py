import hashlib

from direct_phone import SERVER, SHA256, CameraSettings


def test_bundled_server_is_the_pinned_one():
    assert hashlib.sha256(SERVER.read_bytes()).hexdigest() == SHA256


def test_server_is_asked_for_a_raw_camera_stream():
    options = CameraSettings("serial", (1920, 1080), 30, 40_000_000, "2").options("0000abcd")

    assert {"raw_stream=true", "video_source=camera", "camera_size=1920x1080",
            "camera_fps=30", "video_bit_rate=40000000", "camera_id=2"} <= set(options)
