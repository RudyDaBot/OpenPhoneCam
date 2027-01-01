import os
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

import choices
import hwdecode
import uilog
from framing import parse_resolution
from adb import (
    DEFAULT_BITRATE,
    DEFAULT_FPS,
    DEFAULT_SIZE,
    DEVICE_NAME_COMMAND,
    parse_android_version,
    parse_device_name,
    parse_screen_attention,
    parse_device_list,
    parse_device_models,
    parse_battery_level,
    parse_camera_sizes,
    parse_lenses,
    name_cameras,
    hidden_lenses,
    lens_kind,
    unsupported_android_message,
    build_scrcpy_args,
)
from config import load_config
from loopback import IS_LINUX, device_path, ensure_v4l2loopback, is_loopback
from process import AsyncCommand
from sessionlog import session_log, DEFAULT_LOG_DIR
LENS_FOOTNOTE = (
    "Lenses are estimated from what the phone reports about itself, so this may be inaccurate."
)


class TabMain(QtCore.QObject):
    settings_changed = QtCore.Signal()  # a stream setting was edited
    stream_changed = QtCore.Signal()  # scrcpy was started or has stopped
    decoder_failed = QtCore.Signal()  # restart to decode on the CPU instead

    def __init__(self, ui):
        super().__init__(ui)
        self.ui = ui

        self.scrcpyProcess = None
        self.connected_serial = None
        self._commands = {}  # name -> AsyncCommand still running

        self.device_names = {}  # serial -> "Samsung Galaxy S24"
        self.android_versions = {}  # serial -> (sdk, release)
        self.screen_attention = {}  # serial -> bool (smart stay / adaptive sleep)
        self._models = {}  # serial -> model code, until the name arrives
        self._states = {}  # serial -> adb state, for the listed phones
        self.show_serials = False  # follows the Debug toggle
        self.running_args = None  # what the current scrcpy was started with
        self.decoder = None  # ffmpeg, when the graphics chip is decoding
        self.pipe = None  # the named pipe from scrcpy to ffmpeg
        self.chips = hwdecode.usable_chips() if IS_LINUX else []  # best first
        self.failed_chips = set()  # until the app is restarted
        self.decoding_chip = None  # what the running ffmpeg is using
        self._decoder_broke = False  # ffmpeg reported a hardware problem
        self._camera_disconnected = False  # scrcpy reported Camera disconnected
        self.last_error = None
        self.cameras = {}  # id -> entry from parse_camera_sizes
        self.preferred_camera = None  # id last picked, restored by SettingsStore
        self.lenses = []  # from parse_lenses, for the connected phone
        self.dismissed_lens_notes = set()  # serials; forgotten on exit

        self.refreshTimer = QtCore.QTimer(self.ui)
        self.refreshTimer.setInterval(2000)
        self.refreshTimer.timeout.connect(self.refresh)

        self._show_decoder()
        self.stream_changed.connect(self._show_decoder)

        self.ui.refreshButtonADB.clicked.connect(self.list_adb_devices)
        self.ui.comboPhone.currentIndexChanged.connect(self.on_phone_changed)
        self.ui.comboCamera.currentIndexChanged.connect(self.show_camera_options)
        self.ui.buttonLensNote.clicked.connect(self.show_lens_note)
        self.ui.buttonLensNote.hide()

        for combo, box, kind, options, default in (
            (ui.comboResolution, ui.customResolution, "size", choices.SIZES, DEFAULT_SIZE),
            (ui.comboFPS, ui.customFPS, "fps", choices.FPS, DEFAULT_FPS),
            (ui.comboBitrate, ui.customBitrate, "bitrate", choices.BITRATES, DEFAULT_BITRATE),
        ):
            choices.set_options(combo, options, default)
            check = {"size": self._unsupported_size, "fps": self._unsupported_fps}.get(kind)
            choices.wire(
                combo, box, kind, self.settings_changed.emit, self.log,
                check or (lambda text: None),
            )
        choices.set_options(ui.comboBoxAspectRatio, choices.RATIOS, "Auto")

        self.ui.buttonLog.clicked.connect(self.toggle_logging)
        self.ui.buttonOpenLog.clicked.connect(self.open_log_location)

    def _next_chip(self):
        return next((c for c in self.chips if c not in self.failed_chips), None)

    def _show_decoder(self):
        """Say which chip is decoding, or would be."""
        if self.scrcpyProcess:
            chip = self.decoding_chip
            text = f"Decoding: {chip.name if chip else 'CPU'}"
        else:
            chip = self._next_chip()
            text = f"Decoder: {chip.name if chip else 'CPU'}"
        self.ui.labelDecoder.setText(text)

    def log(self, text, status=True):
        uilog.log(self.ui, text, status)
        if status:
            self._show_status(text)

    def _show_status(self, text):
        """Put `text` in the status bar, naming phones instead of showing their
        serials unless Debug is on. scrcpy's errors quote serials."""
        if not self.show_serials:
            for serial in self._states:
                text = text.replace(serial, self.phone_label(serial))
        self.ui.statusbar.showMessage(text)
        self.ui.statusbar.setToolTip(text)

    def _phone_name(self, serial):
        return self.device_names.get(serial) or self._models.get(serial) or "Phone"

    def phone_label(self, serial):
        name = self._phone_name(serial)
        if self.show_serials:
            return f"{name} ({serial})"
        # Two of the same phone are numbered instead.
        twins = [s for s in self._states if self._phone_name(s) == name]
        return f"{name} #{twins.index(serial) + 1}" if len(twins) > 1 else name

    def _label_phones(self):
        combo = self.ui.comboPhone
        for index in range(combo.count()):
            serial = combo.itemData(index)
            state = self._states.get(serial, "device")
            label = self.phone_label(serial)
            combo.setItemText(index, label if state == "device" else f"{label} - {state}")

    def set_debug_mode(self, enabled):
        message = self.ui.statusbar.currentMessage()
        self.show_serials = enabled
        self._label_phones()
        if message:
            self._show_status(message)

    def _log_dir(self):
        return Path(self.ui.lineLog.text().strip() or DEFAULT_LOG_DIR).expanduser()

    def start_logging(self):
        try:
            path = session_log.start(self._log_dir())
        except (OSError, RuntimeError) as e:
            self.log(f"Couldn't start logging: {e}")
            return
        self.ui.buttonLog.setText("Stop Logging")
        self.log(f"Logging to {path}")

    def stop_logging(self):
        if session_log.active:
            self.log("Logging stopped.")
            session_log.stop()
        self.ui.buttonLog.setText("Start Logging")

    def toggle_logging(self):
        if session_log.active:
            self.stop_logging()
        else:
            self.start_logging()

    def open_log_location(self):
        try:
            directory = self._log_dir()
            directory.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError) as e:
            self.log(f"Couldn't open log location: {e}")
            return
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(directory))):
            self.log(f"Couldn't open {directory}")

    def _run(self, name, program, arguments, timeout_ms, on_done):
        """Start a command unless one with this name is still running."""
        if name in self._commands:
            return

        def done(result):
            del self._commands[name]
            on_done(result)

        command = AsyncCommand(program, arguments, timeout_ms, done, self)
        self._commands[name] = command
        command.start()

    def read_process_output(self, process):
        out = process.readAllStandardOutput().data().decode(errors="replace")
        err = process.readAllStandardError().data().decode(errors="replace")
        for prefix, text in (("[scrcpy]", out), ("[scrcpy-err]", err)):
            for line in text.splitlines():
                if "ERROR:" in line:
                    self.last_error = line.split("ERROR:", 1)[1].strip()
                if "Camera disconnected" in line:
                    self._camera_disconnected = True
                self.log(f"{prefix} {line}", status="ERROR:" in line)

    def list_adb_devices(self):
        self._run("devices", "adb", ["devices", "-l"], 5000, self._show_devices)

    def _show_devices(self, result):
        if result.error:
            self.log(f"adb devices: {result.error}")
            return

        devices = parse_device_list(result.stdout)
        self._models = parse_device_models(result.stdout)
        self._states = dict(devices)
        combo = self.ui.comboPhone
        combo.blockSignals(True)
        combo.clear()
        ready = []
        for serial, state in devices:
            combo.addItem("", serial)
            if state == "device":
                ready.append(serial)
            else:
                combo.model().item(combo.count() - 1).setEnabled(False)
        self._label_phones()

        chosen = self.connected_serial if self.connected_serial in ready else next(iter(ready), None)
        combo.setCurrentIndex(combo.findData(chosen) if chosen else -1)
        combo.blockSignals(False)

        for serial in ready:
            if (
                serial not in self.device_names
                or serial not in self.android_versions
                or serial not in self.screen_attention
            ):
                self.load_device_name(serial)

        if chosen:
            self.select_device(chosen)
        else:
            if self.connected_serial:
                self.disconnect_device()
            self.log("No phone ready. Check the cable and USB debugging, then Refresh.")

    def load_device_name(self, serial):
        self._run(
            f"name:{serial}", "adb", ["-s", serial, "shell", DEVICE_NAME_COMMAND], 5000,
            lambda result: self._show_device_name(serial, result),
        )

    def unsupported_reason(self, serial=None):
        """Refusal message if `serial` (default: connected phone) is too old."""
        target = self.connected_serial if serial is None else serial
        if not target:
            return None
        return unsupported_android_message(self.android_versions.get(target))

    def _reject_unsupported(self, serial):
        reason = self.unsupported_reason(serial)
        if not reason:
            return False
        self.stop_scrcpy()
        self._show_no_cameras()
        self.ui.comboCamera.setPlaceholderText("Android 12+ required")
        self.log(f"Warning: {reason}")
        self.stream_changed.emit()
        return True

    def _show_device_name(self, serial, result):
        if result.error:
            return
        name = parse_device_name(result.stdout)
        version = parse_android_version(result.stdout)
        attention = parse_screen_attention(result.stdout)
        if name:
            self.device_names[serial] = name
            self._label_phones()
        if version is not None:
            self.android_versions[serial] = version
        self.screen_attention[serial] = attention
        if serial != self.connected_serial:
            return
        if self._reject_unsupported(serial):
            return
        if name:
            self.log(f"Connected to {self.phone_label(serial)}")
        if attention:
            self.log(
                "Heads-up: 'Keep screen on while viewing' / Screen attention is on "
                "— it may cut capture every ~20 s. Turn it off in Display settings or lock the screen."
            )

    def on_phone_changed(self, index):
        serial = self.ui.comboPhone.itemData(index)
        if serial:
            self.select_device(serial)

    def select_device(self, serial):
        if serial != self.connected_serial:
            self.stop_scrcpy()
            self.connected_serial = serial
            self._show_no_cameras()
            if self._reject_unsupported(serial):
                self.refreshTimer.start()
                self.refresh_battery()
                return
            self.log(f"Connected to {self.phone_label(serial)}")
            self.refreshTimer.start()
            self.refresh_battery()
            self.stream_changed.emit()
        elif self._reject_unsupported(serial):
            return
        if not self.cameras:
            self.load_cameras()
            self.load_lenses()

    def disconnect_device(self):
        self.refreshTimer.stop()
        self.stop_scrcpy()
        self.connected_serial = None
        self.ui.comboPhone.setCurrentIndex(-1)
        self._show_no_cameras()
        self.ui.batteryPercentage.setValue(0)
        self.log("Device disconnected.")
        self.stream_changed.emit()

    def refresh(self):
        if not self.connected_serial:
            return
        self.refresh_battery()

    def refresh_battery(self):
        serial = self.connected_serial
        self._run(
            "battery", "adb", ["-s", serial, "shell", "dumpsys", "battery"], 3000,
            lambda result: self._show_battery(serial, result),
        )

    def _show_battery(self, serial, result):
        if serial != self.connected_serial:
            return
        if result.error or result.returncode != 0 or not result.stdout:
            self.log(f"Device lost during battery check ({result.error or result.stderr.strip() or 'no output'}).")
            self.disconnect_device()
            return

        level = parse_battery_level(result.stdout)
        if level is not None:
            self.ui.batteryPercentage.setValue(level)

    def load_cameras(self):
        serial = self.connected_serial
        if self.unsupported_reason(serial):
            return
        self._run(
            f"cameras:{serial}", "scrcpy", ["--list-camera-sizes", "-s", serial], 10000,
            lambda result: self._show_cameras(serial, result),
        )

    def load_lenses(self):
        serial = self.connected_serial
        if self.unsupported_reason(serial):
            return
        self._run(
            f"lenses:{serial}", "adb", ["-s", serial, "shell", "dumpsys", "media.camera"], 10000,
            lambda result: self._show_lenses(serial, result),
        )

    def _show_lenses(self, serial, result):
        # Only used for names and the note, so failure just leaves them plain.
        if serial != self.connected_serial or result.error or self.unsupported_reason(serial):
            return
        self.lenses = parse_lenses(result.stdout)
        self._label_cameras()

    def _label_cameras(self):
        """Fill the camera picker by name, keeping the selection by id."""
        cameras = list(self.cameras.values())
        if not cameras:
            return
        names = name_cameras(cameras, self.lenses)
        combo = self.ui.comboCamera
        selected = combo.currentData() or self.preferred_camera
        combo.blockSignals(True)
        combo.clear()
        for camera in cameras:
            combo.addItem(names[camera["id"]], camera["id"])
        combo.setPlaceholderText(names[cameras[0]["id"]])
        combo.setCurrentIndex(combo.findData(selected) if selected else -1)
        combo.blockSignals(False)

        self.ui.buttonLensNote.setVisible(
            bool(hidden_lenses(cameras, self.lenses)) and self.connected_serial not in self.dismissed_lens_notes
        )

    def lens_note(self):
        hidden = hidden_lenses(list(self.cameras.values()), self.lenses)
        listed = "\n".join(
            f"  • {facing.capitalize()} {lens_kind(mm)} (about {mm}mm)" for facing, mm in hidden
        )
        return (
            "Your phone has lenses that it isn't offering to apps:\n\n"
            f"{listed}\n\n"
            f"Due to this limitation, {'this camera' if len(hidden) == 1 else 'these cameras'} "
            "can't be selected."
        )

    def show_lens_note(self):
        menu = QtWidgets.QMenu(self.ui)
        label = QtWidgets.QLabel(self.lens_note())
        label.setWordWrap(True)
        label.setFixedWidth(260)
        label.setContentsMargins(10, 8, 10, 8)
        footnote = QtWidgets.QLabel(LENS_FOOTNOTE)
        footnote.setWordWrap(True)
        footnote.setFixedWidth(260)
        footnote.setContentsMargins(10, 0, 10, 6)
        footnote.setStyleSheet("font-size: 11px; color: palette(placeholder-text);")
        for widget in (label, footnote):
            holder = QtWidgets.QWidgetAction(menu)
            holder.setDefaultWidget(widget)
            menu.addAction(holder)
        menu.addAction("Dismiss", self.dismiss_lens_note)
        menu.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        button = self.ui.buttonLensNote
        menu.popup(button.mapToGlobal(button.rect().bottomLeft()))

    def dismiss_lens_note(self):
        """Hide the note for this phone until the app is restarted."""
        self.dismissed_lens_notes.add(self.connected_serial)
        self.ui.buttonLensNote.hide()

    def _show_cameras(self, serial, result):
        if serial != self.connected_serial or self.unsupported_reason(serial):
            return
        if result.error:
            self.log(f"Listing cameras: {result.error}")
            return

        cameras = parse_camera_sizes(result.stdout)
        if not cameras:
            self.log("No cameras found (or scrcpy failed): " + (result.stderr.strip() or "no output"))
            return

        self.cameras = {camera["id"]: camera for camera in cameras}
        self._label_cameras()
        self.show_camera_options()

    def _show_no_cameras(self):
        self.cameras = {}
        self.lenses = []
        self.ui.buttonLensNote.hide()
        self.ui.comboCamera.blockSignals(True)
        self.ui.comboCamera.clear()
        self.ui.comboCamera.setPlaceholderText("")
        self.ui.comboCamera.blockSignals(False)

    def _selected_camera(self):
        """The camera scrcpy will use, or None before the list has loaded."""
        # Nothing picked means scrcpy's default, the first camera listed.
        chosen = self.cameras.get(self.ui.comboCamera.currentData())
        return chosen or next(iter(self.cameras.values()), None)

    def _unsupported_size(self, text):
        camera = self._selected_camera()
        if not camera or not camera["sizes"] or parse_resolution(text) in camera["sizes"]:
            return None
        sizes = ", ".join(f"{w}x{h}" for w, h in camera["sizes"][:8])
        return f"This camera can't do {text}. It offers e.g. {sizes}"

    def _unsupported_fps(self, text):
        camera = self._selected_camera()
        if not camera or not camera["fps"] or int(text) in camera["fps"]:
            return None
        return f"This camera can't do {text} FPS. It offers {', '.join(map(str, camera['fps']))}"

    def show_camera_options(self):
        """Offer the resolutions and frame rates of the selected camera."""
        camera = self._selected_camera()
        if not camera:
            return
        for combo, supported, common, preferred in (
            (self.ui.comboResolution, [f"{w}x{h}" for w, h in camera["sizes"]], choices.SIZES, DEFAULT_SIZE),
            (self.ui.comboFPS, [str(fps) for fps in camera["fps"]], choices.FPS, DEFAULT_FPS),
        ):
            if supported:
                offered = [v for v in common if v in supported] or supported[:5]
                default = preferred if preferred in offered else offered[0]
                choices.set_options(combo, offered, default)

    def _v4l2_sink(self):
        """The loopback device scrcpy should write to, or None if there is no
        usable one."""
        device_index = load_config()["device_index"]
        ensure_v4l2loopback(device_index, log=self.log)
        if not is_loopback(device_index):
            self.log(
                f"Not starting capture: {device_path(device_index)} is not a v4l2loopback device. "
                "Set device_index in src/config.json to a free or loopback number."
            )
            return None
        return device_path(device_index)

    def stream_args(self, sink, pipe=None):
        """scrcpy arguments for the current settings. With `pipe`, scrcpy only
        passes the stream on for ffmpeg to decode. Raises ValueError."""
        return build_scrcpy_args(
            self.connected_serial,
            bitrate=choices.value(self.ui.comboBitrate, self.ui.customBitrate),
            fps=choices.value(self.ui.comboFPS, self.ui.customFPS),
            other=self.ui.lineOther.text(),
            camera_id=self.ui.comboCamera.currentData() or "",
            camera_size=choices.value(self.ui.comboResolution, self.ui.customResolution),
            keep_awake=self.ui.checkBoxKeepAwake.isChecked(),
            v4l2_sink=None if pipe else sink,
            record=pipe,
        )

    def settings_differ(self):
        """True if scrcpy is running with settings other than those shown."""
        if not self.scrcpyProcess:
            return False
        sink = device_path(load_config()["device_index"]) if IS_LINUX else None
        try:
            return self.stream_args(sink, self.pipe) != self.running_args
        except ValueError as e:
            self.log(f"Invalid 'Other Flags': {e}")
            return False

    def restart_scrcpy(self):
        self.stop_scrcpy()
        self.start_scrcpy()

    def start_scrcpy(self):
        if self.scrcpyProcess:
            self.log("scrcpy is already running.")
            return

        if not self.connected_serial:
            self.log("No device connected.")
            return

        reason = self.unsupported_reason()
        if reason:
            self.log(f"Refusing to start capture: {reason}")
            return

        sink = None
        if IS_LINUX:
            sink = self._v4l2_sink()
            if sink is None:
                return

        chip = self._next_chip() if sink else None
        pipe = self._make_pipe() if chip else None
        try:
            arguments = self.stream_args(sink, pipe)
        except ValueError as e:
            self.log(f"Invalid 'Other Flags': {e}")
            self._remove_pipe(pipe)
            return
        self.pipe = pipe
        self._decoder_broke = False
        self.decoding_chip = chip if pipe else None
        if pipe:
            self._start_decoder(hwdecode.build_ffmpeg_args(chip, pipe, sink))

        process = QtCore.QProcess(self)
        process.setProgram("scrcpy")
        process.setArguments(arguments)
        process.readyReadStandardOutput.connect(lambda: self.read_process_output(process))
        process.readyReadStandardError.connect(lambda: self.read_process_output(process))
        process.started.connect(lambda: self.on_scrcpy_started(arguments))
        process.errorOccurred.connect(lambda error: self.on_scrcpy_error(process, error))
        process.finished.connect(lambda code, status: self.on_scrcpy_finished(process, code))

        self.running_args = arguments
        self.last_error = None
        self._camera_disconnected = False
        self.scrcpyProcess = process
        process.start()
        self.stream_changed.emit()

    def on_scrcpy_started(self, arguments):
        # The command line is for the debug panel, not the status bar.
        self.log(f"scrcpy started: scrcpy {' '.join(arguments)}", status=False)
        name = self.decoding_chip.name if self.decoding_chip else "CPU"
        self.log(f"Capture started, decoding on {name}.")

    def on_scrcpy_error(self, process, error):
        # Every other error is followed by finished(); this one isn't.
        if error != QtCore.QProcess.ProcessError.FailedToStart:
            return
        self.log(f"scrcpy failed to start: {process.errorString()}")
        self._stop_decoder()
        self._forget_scrcpy(process)

    def on_scrcpy_finished(self, process, code):
        self.read_process_output(process)
        # stop_scrcpy() exits cleanly, so anything else is a failure.
        failed = code != 0 and self.scrcpyProcess is process
        self.log(f"scrcpy finished (exit code {code})", status=False)
        if self.scrcpyProcess is process:
            if self.decoder:
                self._read_decoder(self.decoder)
            if failed and self._decoder_broke:
                self._fall_back()
                return
            self._stop_decoder()
        self._forget_scrcpy(process)
        if failed:
            if self._camera_disconnected:
                if self.screen_attention.get(self.connected_serial):
                    self.log(
                        "Capture stopped: the phone disconnected the camera "
                        "('Keep screen on while viewing' / Screen attention is on). "
                        "Turn it off in Display settings or lock the phone screen."
                    )
                else:
                    self.log(
                        "Capture stopped: the phone disconnected the camera "
                        "(another app or system feature grabbed it)."
                    )
            else:
                self.log(f"Capture failed: {self.last_error or f'scrcpy exit code {code}'}")

    def _forget_scrcpy(self, process):
        process.deleteLater()
        if self.scrcpyProcess is process:
            self.scrcpyProcess = None
            self.stream_changed.emit()

    def stop_scrcpy(self):
        process = self.scrcpyProcess
        if not process:
            self._stop_decoder()
            return
        process.terminate()  # finished() fires during the wait
        # A clean scrcpy exit takes just over a second.
        if not process.waitForFinished(3000):
            process.kill()
            process.waitForFinished(1000)
        self._stop_decoder()
        self.log("scrcpy stopped.")
        # finished() has normally done this already.
        if self.scrcpyProcess is process:
            self.scrcpyProcess = None
            self.stream_changed.emit()

    def _make_pipe(self):
        try:
            path = os.path.join(tempfile.mkdtemp(prefix="openphonecam-"), "video.mkv")
            os.mkfifo(path)
        except (OSError, AttributeError) as e:
            self.log(f"Decoding on the CPU: couldn't make a pipe ({e})")
            return None
        return path

    def _remove_pipe(self, path):
        if not path:
            return
        try:
            os.remove(path)
            os.rmdir(os.path.dirname(path))
        except OSError:
            pass

    def _start_decoder(self, arguments):
        process = QtCore.QProcess(self)
        process.setProgram("ffmpeg")
        process.setArguments(arguments)
        process.readyReadStandardError.connect(lambda: self._read_decoder(process))
        process.finished.connect(lambda code, status: self._on_decoder_finished(process, code))
        self.decoder = process
        process.start()

    def _read_decoder(self, process):
        for line in process.readAllStandardError().data().decode(errors="replace").splitlines():
            self._decoder_broke = self._decoder_broke or hwdecode.is_failure(line)
            self.log(f"[ffmpeg] {line}", status=False)

    def _on_decoder_finished(self, process, code):
        if self.decoder is not process:
            return  # stopped on purpose
        self._read_decoder(process)
        # Otherwise scrcpy is ending too, and reports why itself.
        if code != 0 and self._decoder_broke and self.scrcpyProcess:
            self._fall_back()

    def _fall_back(self):
        failed = self.decoding_chip
        self.failed_chips.add(failed)
        chip = self._next_chip()
        self.log(f"{failed.name} couldn't decode the video. Using {chip.name if chip else 'the CPU'} instead.")
        self.decoder_failed.emit()

    def _stop_decoder(self):
        """Call once scrcpy has stopped, so that ffmpeg sees the stream end."""
        process, self.decoder = self.decoder, None
        if process:
            if not process.waitForFinished(1000):
                process.kill()
                process.waitForFinished(1000)
            process.deleteLater()
        pipe, self.pipe = self.pipe, None
        self._remove_pipe(pipe)

    def shutdown(self):
        self.refreshTimer.stop()
        for command in list(self._commands.values()):
            command.cancel()
        self._commands.clear()
        self.stop_scrcpy()
        self.stop_logging()
