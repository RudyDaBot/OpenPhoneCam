import pytest

from adb import build_scrcpy_args


def test_basic_args_include_camera_source_and_no_control():
    args = build_scrcpy_args("ABC123")
    assert args[:2] == ["-s", "ABC123"]
    assert "--video-source=camera" in args
    assert "--no-control" in args
    assert "--no-playback" in args


def test_bitrate_and_fps_flags():
    args = build_scrcpy_args("ABC123", bitrate="8M", fps="60")
    assert "-b" in args and args[args.index("-b") + 1] == "8M"
    assert "--camera-fps=60" in args
    assert "--max-fps" not in args  # screen capture only


def test_camera_id_and_size():
    args = build_scrcpy_args("ABC123", camera_id="1", camera_size="1920x1080")
    assert "--camera-id=1" in args
    assert "--camera-size=1920x1080" in args


def test_keep_awake_flag():
    awake = build_scrcpy_args("ABC123", keep_awake=True)
    assert "--stay-awake" in awake
    assert "--no-control" not in awake  # scrcpy rejects the pair
    assert "--no-playback" in awake

    normal = build_scrcpy_args("ABC123", keep_awake=False)
    assert "--stay-awake" not in normal
    assert "--no-control" in normal


def test_v4l2_sink_flag():
    args = build_scrcpy_args("ABC123", v4l2_sink="/dev/video10")
    assert "--v4l2-sink=/dev/video10" in args


def test_v4l2_sink_omitted_when_none():
    args = build_scrcpy_args("ABC123", v4l2_sink=None)
    assert not any(a.startswith("--v4l2-sink") for a in args)


def test_other_flags_are_shlex_split():
    args = build_scrcpy_args("ABC123", other="--crop 100:200:0:0")
    assert "--crop" in args
    assert "100:200:0:0" in args


def test_other_flags_with_quotes():
    args = build_scrcpy_args("ABC123", other='--window-title "My Phone"')
    assert "My Phone" in args


def test_other_flags_unbalanced_quote_raises_value_error():
    with pytest.raises(ValueError):
        build_scrcpy_args("ABC123", other='--foo "bar')


def test_blank_fields_use_the_built_in_defaults():
    args = build_scrcpy_args("ABC123", bitrate="", fps="", camera_id="", camera_size="", other="")
    assert args[args.index("-b") + 1] == "40M"
    assert "--camera-fps=30" in args
    assert "--camera-size=1920x1080" in args
    assert not any(a.startswith("--camera-id=") for a in args)


def test_no_window_is_opened():
    for keep_awake in (False, True):
        assert "--no-window" in build_scrcpy_args("ABC123", keep_awake=keep_awake)


def test_default_size_gives_way_to_hand_written_sizing():
    args = build_scrcpy_args("ABC123", other="--max-size=1024")
    assert not any(a.startswith("--camera-size=") for a in args)
