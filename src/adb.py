"""Pure parsing/formatting helpers for adb and scrcpy output. No subprocess
calls live here - tab_main.py owns process invocation, this module only
turns text in and structured data out, so it's fully unit-testable."""

import shlex

_NOISE_PREFIXES = ("* daemon", "List of devices")


def parse_device_list(stdout):
    """`adb devices` output -> [(serial, state), ...].

    Skips the header line and daemon-startup noise (e.g. "* daemon not
    running; starting now at ...", "* daemon started successfully"), and
    keeps the state field ("device", "offline", "unauthorized", ...) instead
    of assuming every listed serial is ready to use.
    """
    devices = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line or line.startswith(_NOISE_PREFIXES):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        devices.append((serial, state))
    return devices


def parse_battery_level(stdout):
    """`adb shell dumpsys battery` output -> battery percentage, or None if
    not found / not parseable."""
    for line in stdout.splitlines():
        if "level:" in line:
            value = line.split(":", 1)[1].strip()
            try:
                return int(value)
            except ValueError:
                return None
    return None


def parse_camera_list(stdout):
    """`scrcpy --list-cameras` output -> [(camera_id, description), ...].

    scrcpy prints lines like:
        --camera-id=0    (back, 4032x3024, fps=[30])
    """
    cameras = []
    for line in stdout.splitlines():
        line = line.strip()
        if "--camera-id=" not in line:
            continue
        prefix, _, rest = line.partition("--camera-id=")
        id_part, _, description = rest.partition(" ")
        camera_id = id_part.strip()
        if camera_id:
            cameras.append((camera_id, description.strip()))
    return cameras


def parse_scrcpy_version(stdout):
    """First line of `scrcpy --version` is like "scrcpy 4.1 <url>"."""
    first_line = stdout.strip().splitlines()[0] if stdout.strip() else ""
    parts = first_line.split()
    return parts[1] if len(parts) >= 2 else None


def parse_adb_version(stdout):
    """First line of `adb version` is like "Android Debug Bridge version 1.0.41"."""
    first_line = stdout.strip().splitlines()[0] if stdout.strip() else ""
    parts = first_line.split()
    return parts[-1] if parts else None


def build_scrcpy_args(
    serial,
    bitrate="",
    fps="",
    other="",
    camera_id="",
    camera_size="",
    keep_awake=False,
    v4l2_sink=None,
):
    """Build the scrcpy CLI argument list for camera-mirroring mode.

    Raises ValueError if `other` contains unbalanced quotes (shlex.split
    failure) - the caller should catch this and report it, rather than let
    it propagate as an unexplained crash from a button click.
    """
    args = ["-s", serial, "--video-source=camera", "--no-control", "--no-playback"]

    if bitrate.strip():
        args += ["-b", bitrate.strip()]
    if fps.strip():
        args += ["--max-fps", fps.strip()]
    if camera_id.strip():
        args += [f"--camera-id={camera_id.strip()}"]
    if camera_size.strip():
        args += [f"--camera-size={camera_size.strip()}"]
    if keep_awake:
        args.append("--stay-awake")
    if v4l2_sink:
        args += [f"--v4l2-sink={v4l2_sink}"]

    other = other.strip()
    if other:
        args += shlex.split(other)

    return args
