"""The optional Preview and Debug side panels, and their status-bar toggles.

A panel slides open or shut: it sits in a clipping area whose width is
animated along with the window's, so its contents are revealed rather than
squashed.
"""

from PySide6.QtCore import QEasingCurve, QSize, Qt, QVariantAnimation
from PySide6.QtWidgets import QFrame, QPushButton, QScrollArea

from config import load_config, save_config

PREVIEW_WIDTH = 480
DEBUG_WIDTH = 400
SIDE_HEIGHT = 480
SLIDE_MS = 220
_GAP = 6  # layout spacing taken out of each panel's width while sliding
_UNLIMITED = 16777215  # Qt's QWIDGETSIZE_MAX


class Panels:
    def __init__(self, window, config_path=None, on_preview_changed=lambda visible: None,
                 on_debug_changed=lambda visible: None):
        self.window = window
        self.config_path = config_path
        self.on_preview_changed = on_preview_changed
        self.on_debug_changed = on_debug_changed
        self._compact_size = window.size()

        side = window.sidePanel.layout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(_GAP)
        self._areas = [
            self._clip(side, window.videoPreviewGroup, PREVIEW_WIDTH),
            self._clip(side, window.groupTerminal, DEBUG_WIDTH),
        ]
        self.animation = QVariantAnimation(window)
        self.animation.setDuration(SLIDE_MS)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.valueChanged.connect(self._step)
        self.animation.finished.connect(self._finish)
        self._slide = None  # (area start and end widths, window start and end sizes)

        config = load_config(config_path)
        self.preview_button = self._toggle("Preview", config["show_preview"])
        self.debug_button = self._toggle("Debug", config["show_debug"])
        self._apply()
        self.preview_button.toggled.connect(self._changed)
        self.debug_button.toggled.connect(self._changed)

    def _clip(self, layout, content, width):
        area = QScrollArea()
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.removeWidget(content)
        area.setWidget(content)
        # Let the window background show through, as it did without the area.
        area.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        layout.addWidget(area, width)
        return area

    def _toggle(self, text, checked):
        button = QPushButton(text)
        button.setCheckable(True)
        button.setChecked(bool(checked))
        self.window.statusbar.addPermanentWidget(button)
        return button

    def _apply(self):
        """Move to what the buttons ask for, sliding if the window is on screen."""
        window = self.window
        wanted = [self.preview_button.isChecked(), self.debug_button.isChecked()]
        was_shown = not window.sidePanel.isHidden()
        size = window.size()  # read first: showing widgets can grow the window
        sliding = self.animation.state() == QVariantAnimation.State.Running
        self.animation.stop()

        if any(wanted) and not was_shown and not sliding:
            self._compact_size = size

        starts = [0 if area.isHidden() or not was_shown else area.width() for area in self._areas]
        ends = []
        for area, show, width, start in zip(
            self._areas, wanted, (PREVIEW_WIDTH, DEBUG_WIDTH), starts
        ):
            ends.append(width - _GAP if show else 0)
            content = area.widget()
            if show or start:
                area.setFixedWidth(start)
                # Hold the contents at their open width while the area moves.
                content.setMinimumWidth(width - _GAP if show else start)
                content.show()
                area.show()
            else:
                content.hide()
                area.hide()
        window.sidePanel.setVisible(was_shown or any(wanted))

        # Turn on straight away; turn off only once the panel is out of sight.
        if wanted[0]:
            self.on_preview_changed(True)
        if wanted[1]:
            self.on_debug_changed(True)

        compact = self._compact_size
        if any(wanted):
            target = QSize(
                compact.width() + PREVIEW_WIDTH * wanted[0] + DEBUG_WIDTH * wanted[1],
                max(compact.height(), SIDE_HEIGHT),
            )
        else:
            target = compact if was_shown else size
        self._slide = (starts, ends, size, target)

        if window.isVisible():
            self.animation.start()
        else:
            self._finish()

    def _step(self, progress):
        if self._slide is None:
            return
        starts, ends, first, last = self._slide

        def between(a, b):
            return round(a + (b - a) * progress)

        for area, start, end in zip(self._areas, starts, ends):
            if not area.isHidden():
                area.setFixedWidth(between(start, end))
        self._relayout()
        self.window.resize(between(first.width(), last.width()),
                           between(first.height(), last.height()))

    def _finish(self):
        if self._slide is None:
            return
        _, ends, _, target = self._slide
        self._slide = None
        window = self.window
        for area, end in zip(self._areas, ends):
            content = area.widget()
            content.setMinimumWidth(0)
            area.setMaximumWidth(_UNLIMITED)
            area.setMinimumWidth(content.minimumSizeHint().width() if end else 0)
            content.setVisible(bool(end))
            area.setVisible(bool(end))
        window.sidePanel.setVisible(any(ends))
        self._relayout()
        window.resize(target)
        if not self.preview_button.isChecked():
            self.on_preview_changed(False)
        if not self.debug_button.isChecked():
            self.on_debug_changed(False)

    def _relayout(self):
        # Inner layouts first, or a stale minimum size blocks shrinking.
        self.window.sidePanel.layout().activate()
        self.window.centralWidget().layout().activate()
        self.window.layout().activate()

    def _changed(self):
        self._apply()
        try:
            config = load_config(self.config_path)
            config["show_preview"] = self.preview_button.isChecked()
            config["show_debug"] = self.debug_button.isChecked()
            save_config(config, self.config_path)
        except OSError as e:
            print(f"Couldn't remember panel settings: {e}")


class Collapsible:
    """A checkable button that slides a section of the window open and shut."""

    def __init__(self, window, button, content):
        self.window = window
        self.button = button
        self.content = content
        self._label = button.text().rstrip(" ▸▾")
        self._height_before = window.height()

        # Clip the section while it moves, rather than squashing it.
        self.area = QScrollArea()
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content.parentWidget().layout().replaceWidget(content, self.area)
        self.area.setWidget(content)
        self.area.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        self.area.hide()

        self.animation = QVariantAnimation(window)
        self.animation.setDuration(SLIDE_MS)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.valueChanged.connect(self.area.setFixedHeight)
        self.animation.finished.connect(self._finish)
        button.toggled.connect(self._toggle)

    def _full_height(self):
        return self.content.sizeHint().height()

    def _toggle(self, opening):
        start = 0 if self.area.isHidden() else self.area.height()
        self.animation.stop()
        self.button.setText(f"{self._label} {'▾' if opening else '▸'}")
        # The contents keep their size while the area around them moves.
        self.content.setMinimumHeight(self._full_height())
        if opening and self.area.isHidden():
            self._height_before = self.window.height()
        self.area.setFixedHeight(start)
        self.area.show()
        self.animation.setStartValue(start)
        self.animation.setEndValue(self._full_height() if opening else 0)
        self.animation.start()

    def _finish(self):
        if self.button.isChecked():
            # Free to grow again, e.g. when a "Custom..." box appears.
            self.content.setMinimumHeight(0)
            self.area.setMaximumHeight(_UNLIMITED)
            self.area.setMinimumHeight(self.content.minimumSizeHint().height())
        else:
            self.area.hide()
            self.window.centralWidget().layout().activate()
            self.window.layout().activate()
            self.window.resize(self.window.width(), self._height_before)
