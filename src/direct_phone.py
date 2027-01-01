"""Run the pinned stock scrcpy server as the Android shell user."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess as sp
import time

SERVER = Path(__file__).resolve().parents[1] / "vendor" / "scrcpy-server"
VERSION = "5.1"
SHA256 = "7adb82c9634e015df3b34d7eef44a2a0fde4cd2a5d302a886e438e47f15c1739"
MAIN = "com.genymobile.scrcpy.Server"


@dataclass(frozen=True)
class CameraSettings:
    serial: str
    size: tuple[int, int]
    fps: int
    bitrate: int
    camera: str | None

    def options(self, scid):
        width, height = self.size
        options = [
            f"scid={scid}", "tunnel_forward=true", "audio=false", "control=false",
            "cleanup=false", "power_on=false", "raw_stream=true", "video_source=camera",
            "video_codec=h264", f"camera_size={width}x{height}", f"camera_fps={self.fps}",
            f"video_bit_rate={self.bitrate}", "downsize_on_error=false",
        ]
        if self.camera is not None:
            options.append(f"camera_id={self.camera}")
        return options


def check_host():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        if path.parent.name == str(os.getpid()):
            continue
        try:
            args = path.read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        exe = Path(args[0]).name.lower()
        if exe in ("openphonecam", "scrcpy") or (
            exe.startswith(("python", "pypy")) and any(
                Path(arg).name == "program.py" or arg.lower() in ("openphonecam", "src.program")
                for arg in args[1:]
            )
        ):
            raise RuntimeError(f"OpenPhoneCam or scrcpy is already running (PID {path.parent.name}).")


def run(*args, timeout=6):
    result = sp.run(args, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"{args[0]} failed")
    return result.stdout.strip()


def assert_idle(adb):
    if MAIN in run(*adb, "shell", "ps -A -ww -o PID,ARGS"):
        raise RuntimeError("A scrcpy server is already running on this phone.")
    active = run(*adb, "shell", "dumpsys media.camera | grep -A1 -m1 '^Active Camera Clients:'")
    if active.splitlines()[-1:] != ["[]"]:
        raise RuntimeError("The phone camera is busy or its status could not be checked.")


def stop_process(process, grace=0.5):
    try:
        process.wait(grace)
    except sp.TimeoutExpired:
        process.terminate()
        try:
            process.wait(1)
        except sp.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def uploaded(serial, prefix):
    check_host()
    if not SERVER.is_file() or hashlib.sha256(SERVER.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(f"Expected the lab's pinned scrcpy {VERSION} server at {SERVER}.")
    adb = ("adb", "-s", serial)
    scid = f"{secrets.randbits(31):08x}"
    jar = f"/data/local/tmp/openphonecam-{prefix}-{scid}.jar"
    run(*adb, "shell", "test", "!", "-e", jar)
    try:
        run(*adb, "push", str(SERVER), jar)
        yield adb, scid, jar
    finally:
        run(*adb, "shell", "rm", "-f", jar)


def shell_command(jar, options):
    return f"export CLASSPATH={jar}; exec " + shlex.join(["app_process", "/", MAIN, VERSION, *options])


def list_cameras(serial):
    with uploaded(serial, "list") as (adb, _, jar):
        return run(*adb, "shell", shell_command(jar, ["list_camera_sizes=true", "cleanup=false"]),
                   timeout=8)


def stop_server(adb, process, scid):
    stop_process(process)
    # Also handle cancellation before the one-shot socket accepted its client.
    for line in run(*adb, "shell", "ps -A -ww -o PID,ARGS").splitlines():
        fields = line.split()
        if MAIN in fields and f"scid={scid}" in fields and fields[0].isdigit():
            run(*adb, "shell", "kill", fields[0])


@contextmanager
def video_url(settings, log, cancelled):
    check_host()
    assert_idle(("adb", "-s", settings.serial))
    with uploaded(settings.serial, "direct") as (adb, scid, jar):
        name = "scrcpy_" + scid
        target = "localabstract:" + name
        port = int(run(*adb, "forward", "--no-rebind", "tcp:0", target))
        try:
            # Refuse a non-loopback listener. This port carries live camera data.
            listeners = run("ss", "-H", "-ltn", f"sport = :{port}").splitlines()
            if not listeners or any(
                not re.fullmatch(r"(127\.0\.0\.1|\[::1\]):\d+", line.split()[3])
                for line in listeners
            ):
                raise RuntimeError("ADB did not create a loopback-only TCP listener.")
            command = shell_command(jar, settings.options(scid))
            with sp.Popen([*adb, "shell", command], stdin=sp.DEVNULL,
                          stdout=log, stderr=sp.STDOUT) as process:
                try:
                    deadline = time.monotonic() + 8
                    # A TCP readiness probe would consume scrcpy's video connection.
                    while not run(*adb, "shell", f"grep -F '@{name}' /proc/net/unix || true"):
                        if cancelled.wait(0.04):
                            break
                        if process.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError("The phone server did not open its video socket.")
                    yield f"tcp://127.0.0.1:{port}?timeout=5000000"
                finally:
                    stop_server(adb, process, scid)
        finally:
            rules = [line.split() for line in run(*adb, "forward", "--list").splitlines()]
            if [settings.serial, f"tcp:{port}", target] in rules:
                run(*adb, "forward", "--remove", f"tcp:{port}")
