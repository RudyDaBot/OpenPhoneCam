"""Decoding the phone's video on a graphics chip (Linux).

scrcpy can't decode in hardware while it writes to a v4l2loopback device, so it
only receives: it "records" the untouched stream into a named pipe, and ffmpeg
decodes that and writes the device. NVIDIA's decoder (NVDEC) is tried first,
then VA-API on an AMD or Intel chip, then scrcpy on the CPU. Stdlib only.
"""

import shutil
from pathlib import Path
from typing import NamedTuple

VAAPI_DRIVERS = {"amdgpu": "AMD graphics", "i915": "Intel graphics", "xe": "Intel graphics"}

# ffmpeg output that means this chip won't work on this machine.
FAILURE_MARKERS = (
    "hwaccel", "hardware accelerator", "vaapi", "cuda", "cuvid", "nvdec",
    "device creation failed", "hwdownload", "initializing filters",
    "impossible to convert", "vidioc",
)


class Chip(NamedTuple):
    name: str  # for the user
    api: str  # ffmpeg's -hwaccel
    device: str  # the render node, for VA-API


def _drivers(sys_root):
    """(render node name, driver name) for each graphics chip."""
    for entry in sorted(Path(sys_root).glob("renderD*")):
        try:
            yield entry.name, (entry / "device" / "driver").resolve().name
        except OSError:
            continue


def nvidia_name(proc_root="/proc/driver/nvidia/gpus"):
    """E.g. "NVIDIA GTX 1650"."""
    for info in sorted(Path(proc_root).glob("*/information")):
        for line in info.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "Model":
                return value.strip().replace("GeForce ", "")
    return "NVIDIA graphics"


def find_chips(sys_root="/sys/class/drm", dev_root="/dev/dri",
               proc_root="/proc/driver/nvidia/gpus"):
    """The chips that could decode, best first."""
    nvidia, others = [], []
    for node, driver in _drivers(sys_root):
        if driver == "nvidia":
            nvidia.append(Chip(nvidia_name(proc_root), "cuda", ""))
        elif driver in VAAPI_DRIVERS:
            others.append(Chip(VAAPI_DRIVERS[driver], "vaapi", f"{dev_root}/{node}"))
    return nvidia[:1] + others


def usable_chips():
    return find_chips() if shutil.which("ffmpeg") else []


def build_ffmpeg_args(chip, source, sink):
    """Decode the Matroska stream in `source` into the loopback device `sink`.

    low_delay matters: without it ffmpeg holds back about 13 frames. Don't add
    "-fflags nobuffer", which drops the first frames and breaks decoding.
    "-threads:v 1" on the output keeps rawvideo from holding 2-3 frames back
    while packing them across worker threads. NV12 is what the chip produces,
    so passing it on saves a conversion.
    """
    return [
        "-hide_banner", "-loglevel", "warning", "-nostdin",
        "-flags", "low_delay", "-probesize", "32768", "-analyzeduration", "0",
        "-hwaccel", chip.api,
        *(["-hwaccel_device", chip.device] if chip.device else []),
        "-hwaccel_output_format", chip.api,
        "-f", "matroska", "-i", source,
        "-an", "-vf", "hwdownload,format=nv12", "-fps_mode", "passthrough",
        "-threads:v", "1", "-f", "v4l2", sink,
    ]


def is_failure(line):
    return any(marker in line.lower() for marker in FAILURE_MARKERS)
