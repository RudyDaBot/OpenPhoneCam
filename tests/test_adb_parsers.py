from adb import (
    parse_device_list,
    parse_battery_level,
    parse_camera_list,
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


def test_parse_camera_list():
    stdout = (
        "Camera 0:\n"
        "    --camera-id=0    (back, 4032x3024, fps=[30])\n"
        "    --camera-id=1    (front, 3840x2160, fps=[30, 60])\n"
    )
    assert parse_camera_list(stdout) == [
        ("0", "(back, 4032x3024, fps=[30])"),
        ("1", "(front, 3840x2160, fps=[30, 60])"),
    ]


def test_parse_camera_list_none_found():
    assert parse_camera_list("no cameras here\n") == []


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
