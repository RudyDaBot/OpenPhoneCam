"""v4l2loopback device checks and setup. Standard library only, so the Main
tab can use it without importing cv2 and the tests can run without hardware.

Everything here is Linux-only; callers gate on IS_LINUX.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

IS_LINUX = sys.platform.startswith("linux")

# The device the processed video is published on. The phone-input device
# number is per-machine and comes from config.json (device_index).
OUTPUT_VIDEO_NR = 10

INPUT_CARD_LABEL = "Phone Input"
OUTPUT_CARD_LABEL = "OpenPhoneCam"

SYSFS_VIDEO_DIR = Path("/sys/class/video4linux")
MODULE_DIR = Path("/sys/module/v4l2loopback")


def device_path(video_nr):
    return f"/dev/video{video_nr}"


def device_exists(video_nr, sysfs=SYSFS_VIDEO_DIR):
    return (Path(sysfs) / f"video{video_nr}").exists()


def is_loopback(video_nr, sysfs=SYSFS_VIDEO_DIR):
    """True if /dev/video<nr> exists and is a virtual device. Real webcams
    resolve under a PCI/USB path in sysfs, loopbacks under devices/virtual."""
    node = Path(sysfs) / f"video{video_nr}"
    return node.exists() and "virtual" in node.resolve().parts


def set_close_on_exec(path, fd_dir="/proc/self/fd"):
    """Stop child processes inheriting this process's open handles on `path`.

    pyvirtualcam opens the output device without close-on-exec. A child that
    inherits it (scrcpy, an adb poll) keeps the device busy after we close it,
    and the virtual camera then fails to restart.
    """
    for name in os.listdir(fd_dir):
        try:
            if os.readlink(os.path.join(fd_dir, name)) == path:
                os.set_inheritable(int(name), False)
        except OSError:  # closed since it was listed
            pass


def build_modprobe_command(devices):
    """[(video_nr, card_label), ...] -> argv. `sudo -n` fails immediately
    rather than waiting for a password the GUI can't ask for. modprobe quotes
    values containing spaces itself, so labels carry no quotes here."""
    return [
        "sudo", "-n", "modprobe", "v4l2loopback",
        f"devices={len(devices)}",
        "video_nr=" + ",".join(str(nr) for nr, _ in devices),
        "card_label=" + ",".join(label for _, label in devices),
        "exclusive_caps=" + ",".join("1" for _ in devices),
    ]


def ensure_v4l2loopback(input_nr, output_nr=OUTPUT_VIDEO_NR, log=print,
                        sysfs=SYSFS_VIDEO_DIR, module_dir=MODULE_DIR, run=subprocess.run):
    """Load v4l2loopback with the input and output devices if it isn't loaded.

    Only creates numbers that are free, so a real webcam at input_nr is left
    alone. Never unloads the module: other programs may be using it. Callers
    check the device they need with is_loopback().
    """
    if input_nr == output_nr:
        log(f"device_index {input_nr} is reserved for the virtual camera output; change config.json.")
        return

    wanted = [(input_nr, INPUT_CARD_LABEL), (output_nr, OUTPUT_CARD_LABEL)]
    missing = [(nr, label) for nr, label in wanted if not device_exists(nr, sysfs)]
    if not missing:
        return

    numbers = ", ".join(device_path(nr) for nr, _ in missing)
    if Path(module_dir).exists():
        log(
            f"v4l2loopback is loaded but {numbers} is missing. Close programs using the virtual "
            "cameras, run 'sudo modprobe -r v4l2loopback' yourself, then try again."
        )
        return

    log(f"Loading v4l2loopback for {numbers}...")
    try:
        result = run(build_modprobe_command(missing), capture_output=True, text=True, timeout=10)
    except (subprocess.TimeoutExpired, OSError) as e:
        log(f"modprobe failed to run: {e}")
        return

    if result.returncode != 0:
        log(
            f"modprobe failed: {result.stderr.strip()} "
            "(if it needs a password, run scripts/setup_v4l2loopback_sudoers.sh)"
        )
        return

    time.sleep(0.5)  # let udev create the /dev nodes
