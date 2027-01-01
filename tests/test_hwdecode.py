from adb import build_scrcpy_args
from hwdecode import Chip, build_ffmpeg_args, find_chips, is_failure


def test_chips_are_found_with_nvidia_first(tmp_path):
    for node, driver in (("renderD128", "amdgpu"), ("renderD129", "nvidia"), ("renderD130", "virtio")):
        (tmp_path / "drivers" / driver).mkdir(parents=True)
        device = tmp_path / "drm" / node / "device"
        device.mkdir(parents=True)
        (device / "driver").symlink_to(tmp_path / "drivers" / driver)
    card = tmp_path / "gpus" / "0000:01:00.0"
    card.mkdir(parents=True)
    (card / "information").write_text("Model: \t\t NVIDIA GeForce GTX 1650\nIRQ: 1\n")

    assert find_chips(tmp_path / "drm", proc_root=tmp_path / "gpus") == [
        Chip("NVIDIA GTX 1650", "cuda", ""),
        Chip("AMD graphics", "vaapi", "/dev/dri/renderD128"),
    ]
    assert find_chips(tmp_path / "nothing") == []


def test_ffmpeg_reads_the_pipe_and_writes_the_device():
    for chip in (Chip("n", "cuda", ""), Chip("a", "vaapi", "/dev/dri/renderD128")):
        args = build_ffmpeg_args(chip, "/tmp/x/video", "/dev/video1")

        assert args[args.index("-hwaccel") + 1] == chip.api
        assert ("-hwaccel_device" in args) == bool(chip.device)
        assert args[args.index("-i") + 1] == "/tmp/x/video"
        assert args[-5:] == ["-threads:v", "1", "-f", "v4l2", "/dev/video1"]
        assert "low_delay" in args and "nobuffer" not in args


def test_recording_into_a_pipe_replaces_the_v4l2_sink():
    args = build_scrcpy_args("abc", record="/tmp/x/video")

    assert {"--record=/tmp/x/video", "--record-format=mkv", "--no-audio"} <= set(args)
    assert not any(a.startswith("--v4l2-sink") for a in args)


def test_hardware_failures_are_recognised():
    assert is_failure("[h264 @ 0x1] Failed setup for format vaapi: hwaccel initialisation")
    assert not is_failure("[matroska] Stream #0: not enough frames to estimate rate")
