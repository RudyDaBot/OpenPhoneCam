# OpenPhoneCam

FOSS app that turns an Android phone into a webcam, with an experimental
YOLO-based auto-framing ("Centre Stage"-style) feature that pans/zooms to
keep a detected face centered.

**Status: work in progress.** Core scrcpy connect/stream + tracking +
virtual-cam pipeline runs, but a lot of the UI (settings tab, several
main/cammy tab controls) isn't wired up yet. Expect rough edges.

## How it works

1. [scrcpy](https://github.com/Genymobile/scrcpy) mirrors the phone's screen
   over `adb` and (depending on how it's launched) exposes that as a local
   video device.
2. The app reads frames from that device with OpenCV, runs a YOLO model to
   find a face, and smoothly pans/crops/zooms to keep it framed.
3. The processed frame is pushed to a virtual camera via `pyvirtualcam`, so
   any app that lets you pick a webcam (browser, Zoom, OBS, etc.) can use it.

On Linux, step 3 needs a `v4l2loopback` kernel module device; see
[`docs/V4L2.md`](docs/V4L2.md). `pyvirtualcam` uses a different backend on
Windows/macOS and doesn't need that.

## Requirements

- Python 3.10+
- `adb` and `scrcpy` on your `PATH`
- A phone running Android 11+ with USB debugging enabled
- For the YOLO tracking: a CPU from the last ~4 years, or a CUDA GPU (AMD
  support is untested)
- Linux: a `v4l2loopback`-capable kernel (see [`docs/V4L2.md`](docs/V4L2.md))

Cross-platform note: this was originally Linux-only. The `v4l2loopback`
dependency is now gated to Linux only (see `src/virtualcam.py`), and
`pyvirtualcam` handles Windows/macOS with their native virtual-camera
backends. That path is untested on those platforms, though — the `adb`/
`scrcpy` process handling in `src/tab_main.py` hasn't been verified there
either. Treat Windows/macOS as "should mostly work," not "confirmed."

## Setup

```bash
pip install -r requirements.txt
```

Linux only, so the app can create its virtual camera device without a sudo
password prompt hanging the GUI:

```bash
./scripts/setup_v4l2loopback_sudoers.sh
```

Find which local video device index the phone's stream shows up on:

```bash
python3 scripts/list_cameras.py
```

Put that value in `src/config.json` (auto-created on first run with a
default of `1`):

```json
{ "device_index": 1 }
```

## Running

```bash
cd src
python3 program.py
```

In the app: connect your phone over `adb`, start scrcpy from the Main tab,
then use the Cammy tab to start the camera/tracking pipeline.

## Project layout

```
src/
  program.py      entry point, loads the main window UI
  tab_main.py      ADB device list + scrcpy process management
  tab_cammy.py     camera capture, tracking orchestration, virtual-cam output
  tracking.py      YOLO inference worker + face-tracking pan/zoom smoothing
  virtualcam.py    v4l2loopback setup + virtual-cam output thread
  tab_about.py     about tab (placeholder)
  config.py        loads src/config.json (per-machine settings, gitignored)
  newMainWindow.ui active Qt Designer UI file (loaded by program.py)
  model.pt         YOLO weights used for face detection
scripts/
  list_cameras.py                    find the right device_index
  setup_v4l2loopback_sudoers.sh      opt-in passwordless sudo for v4l2loopback
docs/
  V4L2.md          Linux virtual-camera setup details
```

## Known gaps

- Settings tab and several main/cammy tab controls aren't implemented yet
- No automated tests
- Windows/macOS support is new and unverified end-to-end

## License

Copyright (C) 2026 Rudraksh Tiku, Vedant Jain

Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See
[`LICENSE`](LICENSE).

This project incorporates [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(AGPL-3.0).
