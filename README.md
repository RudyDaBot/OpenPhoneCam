# OpenPhoneCam

FOSS app that turns an Android phone into a webcam, with an experimental
face-tracking auto-framing ("Centre Stage"-style) feature that pans/zooms to
keep a detected face centered.

**Status: work in progress.** Core scrcpy connect/stream + tracking +
virtual-cam pipeline is wired end to end now. Expect rough edges.

## How it works

1. [scrcpy](https://github.com/Genymobile/scrcpy) mirrors the phone's **camera**
   (not its screen) over `adb`, and on Linux writes that stream straight into a
   `v4l2loopback` device via `--v4l2-sink`.
2. The app reads frames from that device with OpenCV, runs the YuNet face detector to
   find a face, and smoothly pans/crops/zooms to keep it framed (toggle this
   with the Center Stage checkbox).
3. The processed frame is pushed to a virtual camera (through `ffmpeg` on
   Linux, which must be installed, and `pyvirtualcam` elsewhere), so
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
- Face tracking runs on the CPU; no GPU is needed for it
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

Linux only, so the app can create its video devices (it never prompts for a
sudo password, so without this it can't load the module itself):

```bash
./scripts/setup_v4l2loopback_sudoers.sh
```

`src/config.json` (auto-created on first run) sets which video device the
phone stream goes through:

```json
{ "device_index": 9 }
```

For phone capture this must be a v4l2loopback device or an unused number, not a
real webcam. The app creates it, and the `/dev/video10` output, when it loads
the module. To see which devices already work:

```bash
python3 scripts/list_cameras.py
```

## Running

On Linux, add an application-menu entry and a desktop icon once, then
double-click it:

```bash
./scripts/install_desktop_entry.sh
```

Or start it from a terminal with `./run.sh`. When launched from the icon,
output goes to `~/.local/share/OpenPhoneCam/launcher.log`.

In the app:

1. Plug in your phone. The first ready one is selected and its cameras are
   listed; pick a camera, resolution and FPS.
2. Press **Start Capture**. This starts the phone stream, face tracking and the
   virtual camera together. Without a phone, it uses the local camera at
   `device_index`.

On Linux with `ffmpeg` installed, the video is decoded on a graphics chip:
NVIDIA's first, otherwise AMD or Intel (on Fedora, AMD needs
`mesa-va-drivers-freeworld` from RPM Fusion for H.264). Failing both, it is
decoded on the CPU. The line under the video status shows which is in use.

**More settings** holds bitrate, aspect ratio, the media folder, mirror, flip
and keep-awake. Changing a stream setting while capturing restarts the stream
and reconnects.

The **Preview** and **Debug** buttons in the bottom bar open optional side
panels, side by side. Both start closed. Your settings and which panels are
open are remembered in `src/config.json`. Blank settings use
the default shown greyed out in the field. Each dropdown lists common values and
ends with **Custom...**, which opens a text box.

## Testing

```bash
pip install -r requirements-dev.txt
pytest                          # fast suite: pure logic only, no Qt/cv2
QT_QPA_PLATFORM=offscreen pytest -m gui   # + Qt signal-wiring checks
```

The fast suite runs in well under a second and is what CI runs on every push
(`.github/workflows/tests.yml`). See `CLAUDE.md` for how the test layout maps
to the module split.

## Project layout

```
src/
  program.py       entry point, loads the main window UI
  tab_main.py      phone and camera pickers, scrcpy process management
  panels.py        optional preview/debug side panels
  uilog.py         app messages: debug panel, log file, status bar
  tab_cammy.py     camera capture, tracking orchestration, virtual-cam output,
                   screenshot/recording
  tab_about.py     about tab (version info, easter egg)
  framing.py       pure pan/zoom tracking math + geometry (no cv2/Qt)
  loopback.py      v4l2loopback checks and setup (stdlib only)
  process.py       runs short commands without blocking the window
  sessionlog.py    copies the terminal to a log file
  adb.py           pure adb/scrcpy output parsing + scrcpy arg building
  tracking.py      face detection worker (glues framing.py to cv2/Qt)
  virtualcam.py    virtual-cam output thread
  mediafiles.py    screenshot/recording filename helpers
  config.py        loads src/config.json (per-machine settings, gitignored)
  newMainWindow.ui active Qt Designer UI file (loaded by program.py)
  face_detection_yunet_2023mar.onnx  face detector (MIT, licence beside it)
tests/             pytest suite - see Testing above
scripts/
  list_cameras.py                    find the right device_index
  setup_v4l2loopback_sudoers.sh      opt-in passwordless sudo for v4l2loopback
docs/
  V4L2.md          Linux virtual-camera setup details
```

## Known gaps

- Recordings are scaled to at most 1920 pixels on the long side, because
  encoding happens on the GUI thread
- Camera-source mirroring is Linux-only (`--v4l2-sink` is a Linux-only scrcpy
  flag); Windows/macOS need a different approach, not yet built
- Camera frames are read on the GUI thread, so the window can stall if the
  phone feed stops
- Tracker tuning (jump-rejection threshold, re-acquisition snap behavior) is
  pinned by tests as currently-observed behavior, not validated against real
  video — treat as a starting point, not a final calibration

## License

Copyright (c) 2026 Rudraksh Tiku, Vedant Jain

OpenPhoneCam's own code is under the [MIT License](LICENSE). The libraries and
programs it uses keep their own licenses.

Face detection uses the [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
model by Shiqi Yu (MIT), in `src/face_detection_yunet_2023mar.onnx`.
