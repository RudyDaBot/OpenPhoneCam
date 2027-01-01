"""Pure parsing/formatting helpers for adb and scrcpy output. No subprocess
calls live here - tab_main.py owns process invocation, this module only
turns text in and structured data out, so it's fully unit-testable."""

import re
import shlex

_NOISE_PREFIXES = ("* daemon", "List of devices")

# Used when a setting is left blank.
DEFAULT_BITRATE = "40M"
DEFAULT_SIZE = "1920x1080"
DEFAULT_FPS = "30"

_CAMERA_LINE = re.compile(r"--camera-id=(\S+)\s*(?:\((.*)\))?")
_CAMERA_FPS = re.compile(r"fps=[\[{]([^\]}]*)[\]}]")
_CAMERA_SIZE = re.compile(r"-\s+(\d+)x(\d+)$")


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


def parse_device_models(stdout):
    """`adb devices -l` output -> {serial: model name}, where adb reports one."""
    models = {}
    for serial, _ in parse_device_list(stdout):
        for line in stdout.splitlines():
            parts = line.split()
            if not parts or parts[0] != serial:
                continue
            for part in parts[2:]:
                if part.startswith("model:"):
                    models[serial] = part[len("model:"):].replace("_", " ")
    return models


# One shell call for parse_device_name. default_device_name is the retail name
# on Samsung and others; device_name is the owner's nickname, so not used.
DEVICE_NAME_COMMAND = (
    "echo manufacturer=$(getprop ro.product.manufacturer);"
    "echo marketname=$(getprop ro.product.marketname);"
    "echo marketing=$(getprop ro.config.marketing_name);"
    "echo default=$(settings get global default_device_name);"
    "echo model=$(getprop ro.product.model)"
)


def parse_device_name(stdout):
    """DEVICE_NAME_COMMAND output -> e.g. "Samsung Galaxy S24", or None."""
    values = {}
    for line in stdout.splitlines():
        key, sep, text = line.strip().partition("=")
        if sep and text and text != "null":
            values[key] = text
    name = next(
        (values[k] for k in ("marketname", "marketing", "default", "model") if k in values), None
    )
    maker = values.get("manufacturer", "")
    if name and maker and not name.lower().startswith(maker.lower()):
        name = f"{maker[0].upper()}{maker[1:]} {name}"
    return name


def parse_camera_sizes(stdout):
    """`scrcpy --list-camera-sizes` output -> one dict per camera:
    {"id": "0", "facing": "back", "fps": [15, 30], "sizes": [(4080, 3060), ...]},
    sizes largest first.

    The high-speed section is skipped: those modes need --camera-high-speed.
    """
    cameras = []
    collecting = False
    for line in stdout.splitlines():
        line = line.strip()
        header = _CAMERA_LINE.search(line)
        if header:
            description = header.group(2) or ""
            fps = _CAMERA_FPS.search(description)
            cameras.append({
                "id": header.group(1),
                "facing": description.split(",")[0].strip(),
                "fps": [int(n) for n in re.findall(r"\d+", fps.group(1))] if fps else [],
                "sizes": [],
            })
            collecting = True
        elif line.startswith("High speed"):
            collecting = False
        elif collecting:
            size = _CAMERA_SIZE.match(line)
            if size:
                cameras[-1]["sizes"].append((int(size.group(1)), int(size.group(2))))

    for camera in cameras:
        camera["sizes"].sort(key=lambda s: (s[0] * s[1], s[0]), reverse=True)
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
    args = ["-s", serial, "--video-source=camera", "--no-window", "--no-playback"]
    # scrcpy refuses --stay-awake without control. With --no-window there is
    # nothing to send input from, so leaving control on is harmless.
    args.append("--stay-awake" if keep_awake else "--no-control")

    args += ["-b", bitrate.strip() or DEFAULT_BITRATE]
    args.append(f"--camera-fps={fps.strip() or DEFAULT_FPS}")
    if camera_id.strip():
        args += [f"--camera-id={camera_id.strip()}"]
    extra = shlex.split(other.strip())
    # scrcpy rejects --camera-size together with its other ways of sizing.
    sized_by_hand = any(a.startswith(("-m", "--max-size", "--camera-ar")) for a in extra)
    if camera_size.strip() or not sized_by_hand:
        args += [f"--camera-size={camera_size.strip() or DEFAULT_SIZE}"]
    if v4l2_sink:
        args += [f"--v4l2-sink={v4l2_sink}"]

    return args + extra
