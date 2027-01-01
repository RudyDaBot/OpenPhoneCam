"""The app's look. Colours come from the system palette, so light and dark
desktop themes both work."""

from pathlib import Path

CHEVRON = Path(__file__).resolve().parent.parent / "assets" / "chevron.svg"

# Buttons with role="primary" are filled with the accent colour; set_active()
# turns them into a "stop" button while the thing they started is running.
STYLE = """
QTabWidget::pane { border: 1px solid palette(mid); border-radius: 10px; top: -1px; }
QTabBar::tab {
    padding: 7px 18px; margin-right: 2px; border: none;
    border-bottom: 2px solid transparent; background: transparent;
}
QTabBar::tab:selected { border-bottom-color: palette(highlight); }
QTabBar::tab:hover:!selected { border-bottom-color: palette(mid); }

QLineEdit, QComboBox {
    min-height: 22px; padding: 4px 8px; border: 1px solid palette(mid);
    border-radius: 6px; background: palette(base);
}
QLineEdit:focus, QComboBox:focus { border-color: palette(highlight); }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { image: url("%(chevron)s"); width: 12px; height: 12px; }

QPushButton {
    min-height: 22px; padding: 5px 14px; border: 1px solid palette(mid);
    border-radius: 6px; background: palette(button); color: palette(button-text);
}
QPushButton:hover { border-color: palette(highlight); }
QPushButton:pressed { background: palette(midlight); }

QPushButton[role="primary"] {
    min-height: 28px; font-weight: bold; border-color: palette(highlight);
    background: palette(highlight); color: palette(highlighted-text);
}
QPushButton[role="primary"][active="true"], QPushButton#buttonRecord[active="true"] {
    background: #c0392b; border-color: #c0392b; color: white;
}

QProgressBar {
    max-height: 16px; border: none; border-radius: 8px;
    background: palette(midlight); text-align: center;
}
QProgressBar::chunk { border-radius: 8px; background: palette(highlight); }

QGroupBox {
    border: 1px solid palette(mid); border-radius: 10px;
    margin-top: 18px; padding-top: 4px; font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; }
QTextEdit { border: none; border-radius: 6px; background: palette(base); font-weight: normal; }

QPushButton#buttonMore { border: none; background: transparent; text-align: left; padding: 2px 0; }
QToolButton#buttonLensNote { border: none; padding: 2px; color: palette(highlight); font-size: 16px; }

QLabel#labelDecoder { color: palette(highlight); font-size: 11px; }
QStatusBar::item { border: none; }
QStatusBar QPushButton { padding: 2px 14px; margin: 0 2px 4px 2px; }
QStatusBar QPushButton:checked {
    background: palette(highlight); color: palette(highlighted-text);
    border-color: palette(highlight);
}
""" % {"chevron": CHEVRON.as_posix()}


def apply(app):
    # Fusion draws the same on every desktop, so the stylesheet behaves too.
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)


def set_active(button, active):
    """Mark a button as "running" so the stylesheet can recolour it."""
    button.setProperty("active", active)
    button.style().unpolish(button)
    button.style().polish(button)
