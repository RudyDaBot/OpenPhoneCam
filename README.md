# OpenPhoneCam

Use your Android phone as a webcam. OpenPhoneCam takes the picture from your
phone's camera over USB, can follow your face by panning and zooming, and
shows up in your browser, Zoom or OBS as an ordinary camera.

Nothing is installed on the phone.

**Platform:** Linux. Windows and macOS don't work yet (see
[Limitations](#limitations)).

> **`direct-server` branch (experimental, Linux only).** The app runs the
> scrcpy server on the phone itself and decodes its video with `ffmpeg`, with no
> scrcpy desktop program, pipe or "Phone Input" camera. The server in
> [`vendor/`](vendor/README.md) is Apache 2.0. Extra scrcpy arguments and Keep
> awake don't work here, and parts of this README still describe `main`.

## Features

- Up to 4K from the phone, if the phone offers it
- Video decoding on your graphics card (NVIDIA, AMD or Intel), with the CPU as
  a fallback
- Face tracking that keeps you in frame, on by default
- Pick any lens the phone makes available: main, front, ultrawide
- Screenshots and recording
- Mirror, flip and aspect ratio cropping
- Optional preview and debug panels
- Your settings are remembered

## Quick start

### 1. Install the system tools

| Tool | What it does here |
|---|---|
| `adb` | Talks to the phone over USB |
| [`scrcpy`](https://github.com/Genymobile/scrcpy) | Gets the camera's video off the phone |
| `ffmpeg` | Decodes that video and writes the virtual camera |
| [`v4l2loopback`](https://github.com/umlaeute/v4l2loopback) | A kernel module that provides virtual cameras |

You also need Python 3.10 or newer. Developed on Fedora 44 with `scrcpy` 5.1.
On Fedora, `v4l2loopback` and the codecs needed for hardware decoding come from
[RPM Fusion](https://rpmfusion.org/): `libavcodec-freeworld`, plus
`mesa-va-drivers-freeworld` for AMD graphics.

### 2. Get the app

```bash
git clone https://github.com/RudyDaBot/OpenPhoneCam.git
cd OpenPhoneCam
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Let the app create its virtual cameras

Loading a kernel module needs administrator rights, and the app never asks for
your password. This script allows that one command without a password. **Read
it first**; it shows the rule and asks before changing anything.

```bash
./scripts/setup_v4l2loopback_sudoers.sh
```

If you would rather not, load the module yourself; see
[`docs/V4L2.md`](docs/V4L2.md).

### 4. Turn on USB debugging on the phone

The phone needs Android 12 or newer.

1. **Settings → About phone**, then tap **Build number** seven times.
2. In **Developer options**, turn on **USB debugging**.
3. Plug the phone in and accept the prompt on its screen.

### 5. Run it

```bash
./run.sh
```

To get an application menu entry and a desktop icon instead:

```bash
./scripts/install_desktop_entry.sh
```

## Using it

1. Plug in your phone. It is selected automatically.
2. Pick a camera, resolution and frame rate.
3. Press **Start Capture**.
4. In your video call app, choose the camera named **OpenPhoneCam**. If it
   isn't listed, restart that app.

Without a phone, **Start Capture** uses the local camera set by `device_index`.

| Control | What it does |
|---|---|
| **Center Stage** | Follows your face |
| **More settings** | Bitrate, aspect ratio, media folder, mirror, flip, keep awake |
| **Preview** | Shows what your video call will see |
| **Debug** | Log output, log files and extra `scrcpy` arguments |

Screenshots and recordings go to `~/Videos/OpenPhoneCamCapture` unless you
change the folder.

## How it works

```
 phone camera
      │  H.264 video over USB
      ▼
   scrcpy            receives the stream, without decoding it
      │  named pipe
      ▼
   ffmpeg            decodes it on the graphics card
      │
      ▼
  v4l2loopback       "Phone Input", a virtual camera only the app reads
      │
      ▼
  OpenPhoneCam       finds your face (YuNet), crops and zooms
      │
      ▼
   ffmpeg            passes the finished frames on
      │
      ▼
  v4l2loopback       "OpenPhoneCam", the camera your video call uses
```

- **Decoding** means turning compressed video back into pictures. It is the
  heaviest step, so it goes to the graphics card: NVIDIA first, then AMD or
  Intel. If neither works, `scrcpy` decodes on the CPU and writes "Phone Input"
  itself. The line under the video status shows which is in use.
- **Why two `ffmpeg`s and a pipe:** `scrcpy` can't use the graphics card while
  it writes to a virtual camera, so the two jobs are split.
- **Face tracking** runs on a small copy of each frame, on the CPU. The
  position is scaled back up and smoothed so the picture glides.

## Troubleshooting

| Problem | Try this |
|---|---|
| "No phone found" | Check USB debugging and the cable, accept the prompt on the phone, press **Refresh** |
| 60 FPS selected but the status says 30 | Many phones only give other apps 30 FPS at 4K. Use 1080p for 60 |
| The status says `Decoder: CPU` | Check that `ffmpeg` and your graphics driver are installed |
| Capture won't start after editing settings | Clear **Extra scrcpy arguments** in the Debug panel; it is remembered |
| A lens is missing | Some phones don't offer every lens to other apps. The ⓘ next to the camera list says which |
| Virtual camera won't load | See [`docs/V4L2.md`](docs/V4L2.md) |

If it closes by itself when started from the icon, look in
`~/.local/share/OpenPhoneCam/launcher.log`.

## Configuration

Settings are saved in `src/config.json`, created on first run.

`device_index` is the number of the "Phone Input" camera (`/dev/videoN`). It
must be a virtual camera or an unused number, never a real webcam. The output
camera is always `/dev/video10`. To see which cameras work:

```bash
python3 scripts/list_cameras.py
```

## Limitations

- **Linux only for now.** Getting the phone's video in relies on
  `v4l2loopback`. The Windows and macOS code paths are unfinished and untested.
- Recordings are at most 1920 pixels on the long side.
- Video is processed on the same thread as the window, so a slow computer may
  stutter at 4K.
- Face tracking follows one face.

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest                                     # pure logic, under a second
QT_QPA_PLATFORM=offscreen pytest -m gui    # window wiring
```

GitHub runs both on every push.

```
src/
  program.py       entry point
  uiload.py        loads newMainWindow.ui
  capture.py       the Start/Stop Capture button
  tab_main.py      phone and camera pickers, scrcpy and decoder processes
  tab_cammy.py     reading, tracking, output, screenshots, recording
  tab_about.py     About tab
  panels.py        sliding preview, debug and More settings sections
  settings.py      saves and restores your choices
  choices.py       dropdown values and "Custom..." boxes
  theme.py         stylesheet
  tracking.py      face detection thread
  virtualcam.py    virtual camera output thread
  hwdecode.py      graphics card detection and ffmpeg arguments
  loopback.py      v4l2loopback checks and setup
  framing.py       pan, zoom and crop math (no Qt or OpenCV)
  adb.py           adb and scrcpy parsing and arguments
  process.py       short commands that don't block the window
  config.py        config.json
  mediafiles.py    screenshot and recording names
  sessionlog.py    log files
  uilog.py         app messages
tests/             pytest suite
scripts/           setup and helper scripts
docs/              v4l2loopback details
```

## License

Copyright (c) 2026 Rudraksh Tiku, Vedant Jain

OpenPhoneCam's own code is under the [MIT License](LICENSE). The libraries and
programs it uses keep their own licenses.

Face detection uses the
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
model by Shiqi Yu (MIT), in `src/face_detection_yunet_2023mar.onnx`.
