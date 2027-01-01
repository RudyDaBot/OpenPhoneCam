"""The optional Preview and Debug side panels, and their status-bar toggles."""

from PyQt6.QtWidgets import QPushButton

from config import load_config, save_config

PREVIEW_WIDTH = 480
DEBUG_WIDTH = 400
SIDE_HEIGHT = 480

class Panels:
    def __init__(self, window, config_path=None, on_preview_changed=lambda visible: None,
                 on_debug_changed=lambda visible: None):
        self.window = window
        self.config_path = config_path
        self.on_preview_changed = on_preview_changed
        self.on_debug_changed = on_debug_changed
        self._compact_size = window.size()

        config = load_config(config_path)
        self.preview_button = self._toggle("Preview", config["show_preview"])
        self.debug_button = self._toggle("Debug", config["show_debug"])
        self._apply()
        self.preview_button.toggled.connect(self._changed)
        self.debug_button.toggled.connect(self._changed)

    def _toggle(self, text, checked):
        button = QPushButton(text)
        button.setCheckable(True)
        button.setChecked(bool(checked))
        self.window.statusbar.addPermanentWidget(button)
        return button

    def _apply(self):
        window = self.window
        preview = self.preview_button.isChecked()
        debug = self.debug_button.isChecked()
        side = window.sidePanel
        was_shown = not side.isHidden()
        show = preview or debug
        size = window.size()  # read first: showing widgets can grow the window

        if show and not was_shown:
            self._compact_size = size
        window.videoPreviewGroup.setVisible(preview)
        window.groupTerminal.setVisible(debug)
        side.setVisible(show)
        self.on_preview_changed(preview)
        self.on_debug_changed(debug)

        if show or was_shown:
            # Inner layouts first, or a stale minimum size blocks shrinking.
            side.layout().activate()
            window.centralWidget().layout().activate()
            window.layout().activate()
            compact = self._compact_size
            if show:
                width = compact.width() + PREVIEW_WIDTH * preview + DEBUG_WIDTH * debug
                window.resize(width, max(compact.height(), SIDE_HEIGHT))
            else:
                window.resize(compact)

    def _changed(self):
        self._apply()
        try:
            config = load_config(self.config_path)
            config["show_preview"] = self.preview_button.isChecked()
            config["show_debug"] = self.debug_button.isChecked()
            save_config(config, self.config_path)
        except OSError as e:
            print(f"Couldn't remember panel settings: {e}")
