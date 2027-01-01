"""Pure parsing/formatting helpers for adb and scrcpy output. No subprocess
calls live here - tab_main.py owns process invocation, this module only
turns text in and structured data out, so it's fully unit-testable."""

import math
import re
import shlex

_NOISE_PREFIXES = ("* daemon", "List of devices")

# Used when a setting is left blank.
DEFAULT_BITRATE = "40M"
DEFAULT_SIZE = "1920x1080"
DEFAULT_FPS = "30"
MIN_CAMERA_SDK = 31  # Android 12; scrcpy rejects camera mirroring below this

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
    "echo model=$(getprop ro.product.model);"
    "echo sdk=$(getprop ro.build.version.sdk);"
    "echo release=$(getprop ro.build.version.release);"
    "echo intelligent_sleep=$(settings get system intelligent_sleep_mode);"
    "echo adaptive_sleep=$(settings get secure adaptive_sleep)"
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


def parse_android_version(stdout):
    """DEVICE_NAME_COMMAND output -> (sdk_int, release_str), or None."""
    values = {}
    for line in stdout.splitlines():
        key, sep, text = line.strip().partition("=")
        if sep and text and text != "null":
            values[key] = text
    try:
        sdk = int(values["sdk"])
    except (KeyError, ValueError):
        return None
    return sdk, values.get("release", "")


def unsupported_android_message(version):
    """User-facing refusal text if `version` (sdk, release) predates Android 12."""
    if not version or version[0] >= MIN_CAMERA_SDK:
        return None
    sdk, release = version
    found = f"Android {release} (API {sdk})" if release else f"API {sdk}"
    return (
        "Android 12 or newer is required for camera mirroring; "
        f"this phone is running {found}."
    )


def parse_screen_attention(stdout):
    """True if DEVICE_NAME_COMMAND shows Samsung 'Keep screen on while viewing'
    (intelligent_sleep_mode) or AOSP Screen attention (adaptive_sleep) is on."""
    values = {}
    for line in stdout.splitlines():
        key, sep, text = line.strip().partition("=")
        if sep and text and text != "null":
            values[key] = text
    return any(values.get(k) == "1" for k in ("intelligent_sleep", "adaptive_sleep"))


_HAL_CAMERA = re.compile(r"Camera HAL device \S+/(\d+) .*(static information|dumpState)")
_HAL_KEY = re.compile(
    r"android\.(lens\.facing|lens\.info\.availableFocalLengths|sensor\.info\.physicalSize) \("
)


def parse_lenses(stdout):
    """`adb shell dumpsys media.camera` output -> one dict per camera the
    hardware layer describes, including ones apps aren't offered:
    {"id": "2", "facing": "back", "focal": 2.2, "equivalent": 14}
    where "equivalent" is the 35mm-equivalent focal length in mm.
    """
    found, camera, key = {}, None, None
    for line in stdout.splitlines():
        header = _HAL_CAMERA.search(line)
        if header:
            camera = header.group(1) if header.group(2) == "static information" else None
            key = None
            continue
        if camera is None:
            continue
        match = _HAL_KEY.search(line)
        if match:
            key = match.group(1)
            continue
        value = re.search(r"\[([^\]]*)\]", line) if key else None
        if value:
            found.setdefault(camera, {})[key] = value.group(1).split()
            key = None

    lenses = []
    for camera_id, values in found.items():
        try:
            facing = values["lens.facing"][0].lower()
            focal = float(values["lens.info.availableFocalLengths"][0])
            width, height = map(float, values["sensor.info.physicalSize"][:2])
            equivalent = round(focal * 43.27 / math.hypot(width, height))
        except (KeyError, IndexError, ValueError, ZeroDivisionError):
            continue
        lenses.append({
            "id": camera_id, "facing": facing, "focal": round(focal, 2), "equivalent": equivalent,
        })
    return lenses


def name_cameras(cameras, lenses):
    """{camera id: "Main" / "Ultrawide" / "Front" / ...} for the cameras from
    parse_camera_sizes, using parse_lenses output where it helps.

    The first back camera is the main one by Android convention. Its entry in
    the hardware list is not trusted: phones with several back lenses put a
    combined camera there. The others are matched to the hardware by id.
    """
    by_id = {lens["id"]: lens for lens in lenses}
    names, first = {}, {}
    for camera in cameras:
        camera_id, facing = camera["id"], camera["facing"]
        equivalent = by_id.get(camera_id, {}).get("equivalent")
        if facing not in first:
            first[facing] = equivalent
            name = {"back": "Main", "front": "Front"}.get(facing, facing.capitalize() or "Camera")
        elif facing == "back" and equivalent and equivalent < 19:
            name = "Ultrawide"
        elif facing == "back" and equivalent and equivalent > 40:
            name = "Telephoto"
        elif facing == "front" and equivalent and first[facing] and equivalent > first[facing]:
            name = "Front (close-up)"
        else:
            name = facing.capitalize() or "Camera"
        taken = sum(1 for n in names.values() if n == name or n.startswith(f"{name} #"))
        names[camera_id] = f"{name} #{taken + 1}" if taken else name
    return names


def lens_kind(equivalent):
    """What a 35mm-equivalent focal length is usually called."""
    if equivalent < 19:
        return "ultrawide"
    return "telephoto" if equivalent > 40 else "wide"


def hidden_lenses(cameras, lenses):
    """Lenses the phone has beyond what it offers as cameras, as a list of
    (facing, equivalent), shortest first. Compared per side, by distinct focal
    length; which ones are missing is a best guess.
    """
    by_id = {lens["id"]: lens for lens in lenses}
    hidden = []
    for facing in ("back", "front"):
        remaining = {
            lens["focal"]: lens["equivalent"] for lens in lenses if lens["facing"] == facing
        }
        offered = [camera for camera in cameras if camera["facing"] == facing]
        extra = len(remaining) - len(offered)
        if not offered or extra <= 0:
            continue
        # Cross off what the offered cameras use: the others by id, then the
        # main camera as the lens nearest a normal wide angle.
        for camera in offered[1:]:
            lens = by_id.get(camera["id"])
            if lens:
                remaining.pop(lens["focal"], None)
        if remaining:
            del remaining[min(remaining, key=lambda focal: abs(remaining[focal] - 24))]
        # Longest first when trimming: phones usually keep those to themselves.
        missing = sorted(remaining.values(), reverse=True)[:extra]
        hidden += [(facing, mm) for mm in sorted(missing)]
    return hidden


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
    record=None,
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
    if record:
        # For hwdecode. Recording would otherwise take in the phone's mic too.
        args += [f"--record={record}", "--record-format=mkv", "--no-audio"]

    return args + extra
