from adb import (
    parse_device_list,
    parse_battery_level,
    parse_camera_sizes,
    parse_device_models,
    parse_device_name,
    parse_android_version,
    parse_screen_attention,
    unsupported_android_message,
    name_cameras,
    hidden_lenses,
    lens_kind,
    parse_scrcpy_version,
    parse_adb_version,
)


def test_parse_device_list_skips_header_and_daemon_noise():
    stdout = (
        "* daemon not running; starting now at tcp:5037\n"
        "* daemon started successfully\n"
        "List of devices attached\n"
        "ABC123\tdevice\n"
    )
    assert parse_device_list(stdout) == [("ABC123", "device")]


def test_parse_device_list_exposes_offline_and_unauthorized():
    stdout = (
        "List of devices attached\n"
        "ABC123\tdevice\n"
        "DEF456\toffline\n"
        "GHI789\tunauthorized\n"
    )
    assert parse_device_list(stdout) == [
        ("ABC123", "device"),
        ("DEF456", "offline"),
        ("GHI789", "unauthorized"),
    ]


def test_parse_device_list_skips_blank_lines():
    stdout = "List of devices attached\n\nABC123\tdevice\n\n"
    assert parse_device_list(stdout) == [("ABC123", "device")]


def test_parse_device_list_empty():
    assert parse_device_list("List of devices attached\n") == []
    assert parse_device_list("") == []


def test_parse_battery_level():
    stdout = "Current Battery Service state:\n  AC powered: false\n  level: 87\n  scale: 100\n"
    assert parse_battery_level(stdout) == 87


def test_parse_battery_level_missing():
    assert parse_battery_level("no battery info here\n") is None


def test_parse_scrcpy_version():
    stdout = "scrcpy 4.1 <https://github.com/Genymobile/scrcpy>\n"
    assert parse_scrcpy_version(stdout) == "4.1"


def test_parse_scrcpy_version_empty():
    assert parse_scrcpy_version("") is None


def test_parse_adb_version():
    stdout = "Android Debug Bridge version 1.0.41\nVersion 37.0.0-android-tools\n"
    assert parse_adb_version(stdout) == "1.0.41"


def test_parse_adb_version_empty():
    assert parse_adb_version("") is None


# The shape scrcpy 5.1 prints for a Galaxy S24 (shortened).
CAMERA_SIZES = """\
[server] INFO: List of cameras:
    --camera-id=0    (back, 4080x3060, fps={15, 30, 60}, zoom-range=[0.6, 10])
        - 1920x1080
        - 4080x3060
        - 1280x720
      High speed capture (--camera-high-speed):
        - 1280x720 (fps={120, 240})
        - 2000x1000
    --camera-id=1    (front, 4000x3000, fps=[30])
        - 640x480
"""


def test_camera_sizes_are_sorted_and_high_speed_is_skipped():
    back, front = parse_camera_sizes(CAMERA_SIZES)
    assert back == {
        "id": "0", "facing": "back", "fps": [15, 30, 60],
        "sizes": [(4080, 3060), (1920, 1080), (1280, 720)],
    }
    assert front == {"id": "1", "facing": "front", "fps": [30], "sizes": [(640, 480)]}


def test_camera_sizes_of_unrelated_output_is_empty():
    assert parse_camera_sizes("ERROR: Could not find any ADB device\n") == []


def test_device_models_from_long_listing():
    stdout = (
        "List of devices attached\n"
        "ABC123   device usb:1-1 product:x model:SM_S921B device:e1s\n"
        "XYZ789   unauthorized usb:1-2\n"
    )
    assert parse_device_models(stdout) == {"ABC123": "SM S921B"}


def test_device_name_joins_maker_and_retail_name():
    stdout = "manufacturer=samsung\nmarketname=\nmarketing=\ndefault=Galaxy S24\nmodel=SM-S921B\n"
    assert parse_device_name(stdout) == "Samsung Galaxy S24"


def test_device_name_falls_back_to_model_without_repeating_the_maker():
    assert parse_device_name("manufacturer=Google\ndefault=null\nmodel=Pixel 8\n") == "Google Pixel 8"
    assert parse_device_name("manufacturer=OnePlus\nmarketname=OnePlus 12\n") == "OnePlus 12"
    assert parse_device_name("") is None


def test_parse_android_version():
    assert parse_android_version("model=SM-A750F\nsdk=29\nrelease=10\n") == (29, "10")
    assert parse_android_version("sdk=37\nrelease=null\n") == (37, "")
    assert parse_android_version("sdk=nope\nrelease=10\n") is None
    assert parse_android_version("model=SM-A750F\n") is None


def test_unsupported_android_message():
    assert unsupported_android_message(None) is None
    assert unsupported_android_message((31, "12")) is None
    assert unsupported_android_message((37, "17")) is None
    assert unsupported_android_message((29, "10")) == (
        "Android 12 or newer is required for camera mirroring; "
        "this phone is running Android 10 (API 29)."
    )
    assert unsupported_android_message((30, "")) == (
        "Android 12 or newer is required for camera mirroring; "
        "this phone is running API 30."
    )


def test_parse_screen_attention():
    assert parse_screen_attention("intelligent_sleep=1\nadaptive_sleep=0\n") is True
    assert parse_screen_attention("intelligent_sleep=0\nadaptive_sleep=1\n") is True
    assert parse_screen_attention("intelligent_sleep=1\nadaptive_sleep=1\n") is True
    assert parse_screen_attention("intelligent_sleep=0\nadaptive_sleep=0\n") is False
    assert parse_screen_attention("intelligent_sleep=null\nadaptive_sleep=null\n") is False
    assert parse_screen_attention("") is False


def test_camera_names_without_lens_data():
    cameras = [{"id": str(n), "facing": f} for n, f in enumerate(["back", "front", "back", "front"])]
    assert name_cameras(cameras, []) == {"0": "Main", "1": "Front", "2": "Back", "3": "Front #2"}
    assert hidden_lenses(cameras, []) == []


def lens(camera_id, equivalent, facing="back"):
    return {"id": camera_id, "facing": facing, "focal": equivalent / 10, "equivalent": equivalent}


def test_hidden_lenses_lists_every_one_the_phone_keeps_back():
    main_only = [{"id": "0", "facing": "back"}]
    lenses = [lens("0", 66), lens("20", 23), lens("21", 14), lens("22", 115)]
    assert hidden_lenses(main_only, lenses) == [("back", 14), ("back", 66), ("back", 115)]


def test_hidden_lens_is_not_assumed_to_be_the_long_one():
    cameras = [{"id": "0", "facing": "back"}, {"id": "2", "facing": "back"}]
    lenses = [lens("0", 23), lens("2", 66), lens("20", 14)]
    assert hidden_lenses(cameras, lenses) == [("back", 14)]
    assert lens_kind(14) == "ultrawide"
