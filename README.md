# OpenPhoneCam

FOSS app that turns an Android phone into a webcam, with an experimental
YOLO-based auto-framing ("Centre Stage"-style) feature that pans/zooms to
keep a detected face centered.

**Status: work in progress.** Core scrcpy connect/stream + tracking +
virtual-cam pipeline is wired end to end now, but some controls (the
Logging group) still aren't implemented. Expect rough edges.

## How it works

1. [scrcpy](https://github.com/Genymobile/scrcpy) mirrors the phone's **camera**
   (not its screen) over `adb`, and on Linux writes that stream straight into a
   `v4l2loopback` device via `--v4l2-sink`.
2. The app reads frames from that device with OpenCV, runs a YOLO model to
   find a face, and smoothly pans/crops/zooms to keep it framed (toggle this
   with the Center Stage checkbox on the Camera tab).
3. The processed frame is pushed to a virtual camera via `pyvirtualcam`, so
   any app that lets you pick a webcam (browser, Zoom, OBS, etc.) can use it.

On Linux, step 1/3 need a `v4l2loopback` kernel module device; see
[`docs/V4L2.md`](docs/V4L2.md). `pyvirtualcam` uses a different backend on
Windows/macOS and doesn't need that (camera-source scrcpy mirroring isn't
wired up for those platforms yet — see Known gaps).

## Requirements

- Python 3.10+
- `adb` and `scrcpy` on your `PATH`
- A phone running Android 12+ with USB debugging enabled (camera mirroring,
  via `scrcpy --video-source=camera`, needs Android 12+; earlier versions can
  still screen-mirror but that's not what this app uses)
- For the YOLO tracking: a CPU from the last ~4 years, or a CUDA GPU (AMD
  support is untested)
- Linux: a `v4l2loopback`-capable kernel (see [`docs/V4L2.md`](docs/V4L2.md))

Cross-platform note: this was originally Linux-only. The `v4l2loopback`
dependency is now gated to Linux only (see `src/virtualcam.py`), and
`pyvirtualcam` handles Windows/macOS with their native virtual-camera
backends. That path is untested on those platforms, though, and `--v4l2-sink`
(step 1 above) is Linux-only in scrcpy itself — camera mirroring on
Windows/macOS needs a different sink mechanism that doesn't exist yet. Treat
Windows/macOS as "not yet functional for the camera pipeline," not
"confirmed."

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

In the app: connect your phone (select it in the ADB device list — battery
level fills in once connected), use Find Cameras to pick which phone camera
to mirror, Start Capture on the Main tab, then Connect on the Camera tab to
start the tracking/virtual-cam pipeline.

## Testing

```bash
pip install -r requirements-dev.txt
pytest                          # fast suite: pure logic only, no Qt/cv2/torch
QT_QPA_PLATFORM=offscreen pytest -m gui   # + Qt signal-wiring checks
```

The fast suite runs in well under a second and is what CI runs on every push
(`.github/workflows/tests.yml`). See `CLAUDE.md` for how the test layout maps
to the module split.

## Project layout

```
src/
  program.py       entry point, loads the main window UI
  tab_main.py      ADB device list, camera discovery, scrcpy process management
  tab_cammy.py     camera capture, tracking orchestration, virtual-cam output,
                   screenshot/recording
  tab_about.py     about tab (version info, easter egg)
  framing.py       pure pan/zoom tracking math + geometry (no cv2/Qt/torch)
  adb.py           pure adb/scrcpy output parsing + scrcpy arg building
  tracking.py      YOLO inference worker (glues framing.py to cv2/Qt)
  virtualcam.py    v4l2loopback setup + virtual-cam output thread
  mediafiles.py    screenshot/recording filename helpers
  config.py        loads src/config.json (per-machine settings, gitignored)
  newMainWindow.ui active Qt Designer UI file (loaded by program.py)
  model.pt         YOLO weights used for face detection
tests/             pytest suite - see Testing above
scripts/
  list_cameras.py                    find the right device_index
  setup_v4l2loopback_sudoers.sh      opt-in passwordless sudo for v4l2loopback
docs/
  V4L2.md          Linux virtual-camera setup details
```

## Known gaps

- Logging group (Main tab: log directory / start / stop / open log location)
  isn't implemented yet
- Camera-source mirroring is Linux-only (`--v4l2-sink` is a Linux-only scrcpy
  flag); Windows/macOS need a different approach, not yet built
- Blocking `subprocess` calls run on the GUI thread in a few places (battery
  polling, camera-name lookup) — can cause brief UI stalls
- Tracker tuning (jump-rejection threshold, re-acquisition snap behavior) is
  pinned by tests as currently-observed behavior, not validated against real
  video — treat as a starting point, not a final calibration

## License

Copyright (C) 2026 Rudraksh Tiku, Vedant Jain

Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See
[`LICENSE`](LICENSE).

This project incorporates [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(AGPL-3.0).
