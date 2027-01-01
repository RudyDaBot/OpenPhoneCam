import sys
import threading
import traceback
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication, QMainWindow

import theme
from capture import CaptureControl
from loopback import IS_LINUX
from panels import Collapsible, Panels
from settings import SettingsStore
from tab_main import TabMain
from tab_cammy import TabCammy
from tab_about import TabAbout
from uiload import load_ui

if IS_LINUX:
    from direct_phone import check_host
    from direct_tab import DirectTabMain

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        load_ui(self)
        if IS_LINUX:
            self.tab_main = DirectTabMain(self)
            self.tab_cammy = TabCammy(self)
            self.tab_main.direct_ready.connect(self.tab_cammy.start_direct)
        else:
            self.tab_main = TabMain(self)
            self.tab_cammy = TabCammy(self)
        self.tab_about = TabAbout(self)
        self.capture = CaptureControl(
            self.buttonCapture, self.tab_main, self.tab_cammy, direct=IS_LINUX
        )
        # Before Panels, which sizes the window from what is showing.
        self.more = Collapsible(self, self.buttonMore, self.moreSettings)
        self.panels = Panels(
            self,
            on_preview_changed=self.tab_cammy.set_preview_enabled,
            on_debug_changed=self.tab_main.set_debug_mode,
        )
        signals = [self.tab_main.settings_changed, self.comboCamera.currentIndexChanged]
        if not IS_LINUX:
            signals += [self.lineOther.editingFinished, self.checkBoxKeepAwake.toggled]
        for signal in signals:
            signal.connect(self.apply_stream_settings)
        self.settings = SettingsStore(self, self.tab_main)
        # Fill the device list without waiting for a click on Refresh.
        self.tab_main.list_adb_devices()

    def apply_stream_settings(self, *_):
        """Make a running stream match the settings shown."""
        main, camera = self.tab_main, self.tab_cammy
        connected = camera.cap is not None or camera.connecting
        if main.scrcpyProcess:
            if not main.settings_differ():
                return
            # The reader must let go first: v4l2loopback keeps its format while
            # anything has the device open.
            if connected:
                camera.stop_camera()
            main.restart_scrcpy()
            if connected and main.scrcpyProcess:
                if IS_LINUX:
                    camera.wait_for_direct()
                else:
                    camera.connect_when_ready()
        elif camera.cap is not None:
            if camera.requested_format() != camera.opened_format:
                camera.stop_camera()
                camera.start_camera()

    def closeEvent(self, event):
        self.settings.save()  # a text field may still have focus
        # Camera first, so a recording is finalised; logging stops last.
        self.tab_cammy.shutdown()
        self.tab_about.shutdown()
        self.tab_main.shutdown()
        super().closeEvent(event)


def install_excepthook(window):
    """Show an unhandled exception in a slot in the app, not just the terminal."""

    def hook(exc_type, exc, tb):
        traceback.print_exception(exc_type, exc, tb)
        # Widgets may only be touched from the GUI thread.
        if threading.current_thread() is threading.main_thread():
            window.tab_main.log(f"Unexpected error: {exc_type.__name__}: {exc}")

    sys.excepthook = hook


if __name__ == "__main__":
    if IS_LINUX:
        try:
            check_host()
        except RuntimeError as error:
            sys.exit(str(error))
    # OpenCV's default 12-thread pool thrashes badly at 1440p/4K (800k+
    # preemptions on one worker in profiling); 4 threads is faster and far leaner.
    cv2.setNumThreads(4)
    app = QApplication(sys.argv)
    theme.apply(app)
    window = MainWindow()
    install_excepthook(window)
    window.show()
    sys.exit(app.exec())
