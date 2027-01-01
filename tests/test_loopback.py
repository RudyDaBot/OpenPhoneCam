import os
import subprocess

import pytest

import loopback
from loopback import (
    build_modprobe_command,
    ensure_v4l2loopback,
    is_loopback,
    set_close_on_exec,
)


@pytest.fixture
def fake_sysfs(tmp_path, monkeypatch):
    """A stand-in /sys tree. add(nr, virtual) creates a video device."""
    monkeypatch.setattr(loopback.time, "sleep", lambda seconds: None)
    sysfs = tmp_path / "class"
    sysfs.mkdir()

    def add(nr, virtual=True):
        parent = tmp_path / "devices" / ("virtual" if virtual else "pci0000")
        target = parent / f"video{nr}"
        target.mkdir(parents=True)
        (sysfs / f"video{nr}").symlink_to(target)

    add.sysfs = sysfs
    add.module_dir = tmp_path / "module"
    return add


def run_ensure(fake_sysfs, input_nr=9, returncode=0):
    calls, logs = [], []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, returncode, "", "a password is required")

    ensure_v4l2loopback(
        input_nr, 10, logs.append,
        sysfs=fake_sysfs.sysfs, module_dir=fake_sysfs.module_dir, run=run,
    )
    return calls, logs


def test_modprobe_command_sets_exclusive_caps_for_every_device():
    command = build_modprobe_command([(9, "Phone Input"), (10, "OpenPhoneCam")])
    assert command[:4] == ["sudo", "-n", "modprobe", "v4l2loopback"]
    assert "devices=2" in command
    assert "video_nr=9,10" in command
    assert "card_label=Phone Input,OpenPhoneCam" in command
    assert "exclusive_caps=1,1" in command


def test_real_webcam_is_not_a_loopback(fake_sysfs):
    fake_sysfs(0, virtual=False)
    fake_sysfs(10)
    assert not is_loopback(0, fake_sysfs.sysfs)
    assert is_loopback(10, fake_sysfs.sysfs)
    assert not is_loopback(5, fake_sysfs.sysfs)


def test_loads_module_with_both_devices(fake_sysfs):
    calls, _ = run_ensure(fake_sysfs)
    assert "video_nr=9,10" in calls[0]


def test_does_not_request_a_number_a_webcam_holds(fake_sysfs):
    fake_sysfs(0, virtual=False)
    calls, _ = run_ensure(fake_sysfs, input_nr=0)
    assert "video_nr=10" in calls[0]


def test_nothing_to_do_when_devices_exist(fake_sysfs):
    fake_sysfs(9)
    fake_sysfs(10)
    assert run_ensure(fake_sysfs) == ([], [])


def test_loaded_module_is_never_touched(fake_sysfs):
    fake_sysfs.module_dir.mkdir()
    calls, logs = run_ensure(fake_sysfs)
    assert calls == []
    assert "/dev/video9" in logs[0]


def test_input_cannot_be_the_output_device(fake_sysfs):
    calls, logs = run_ensure(fake_sysfs, input_nr=10)
    assert calls == []
    assert "reserved" in logs[0]


def test_failed_modprobe_points_to_sudoers_script(fake_sysfs):
    _, logs = run_ensure(fake_sysfs, returncode=1)
    assert "setup_v4l2loopback_sudoers.sh" in logs[-1]


@pytest.mark.skipif(not loopback.IS_LINUX, reason="needs /proc")
def test_handles_on_the_device_stop_being_inheritable(tmp_path):
    path = tmp_path / "video10"
    path.touch()
    fd = os.open(path, os.O_RDONLY)
    try:
        os.set_inheritable(fd, True)
        set_close_on_exec(str(path.resolve()))
        assert not os.get_inheritable(fd)
    finally:
        os.close(fd)
