"""Dropdowns of common values with a "Custom..." entry that opens a text box.

A dropdown starts empty and shows its default as greyed-out placeholder text.
"""

import re

from framing import parse_aspect_ratio, parse_resolution, validate_fps

CUSTOM = "Custom..."

SIZES = ["3840x2160", "2560x1440", "1920x1080", "1280x720", "640x480"]
FPS = ["15", "24", "30", "60"]
BITRATES = ["8M", "16M", "24M", "40M", "64M"]
RATIOS = ["Auto", "16:9", "4:3", "1:1", "9:16"]


def valid_bitrate(text):
    return re.fullmatch(r"[1-9]\d*[KkMm]?", text) is not None


def valid_ratio(text):
    return text.lower() == "auto" or parse_aspect_ratio(text) is not None


VALIDATORS = {
    "size": lambda text: parse_resolution(text) is not None,
    "fps": lambda text: validate_fps(text) is not None,
    "bitrate": valid_bitrate,
    "ratio": valid_ratio,
}


def value(combo, box):
    """The typed or picked value, else the default shown greyed out."""
    text = box.text().strip() if combo.currentText() == CUSTOM else combo.currentText()
    return text or combo.placeholderText()


def set_options(combo, options, default):
    """Replace the entries without signals, keeping the current pick if it is
    still offered and staying empty otherwise."""
    current = combo.currentText()
    combo.blockSignals(True)
    combo.clear()
    combo.addItems([*options, CUSTOM])
    combo.setPlaceholderText(default)
    combo.setCurrentIndex(combo.findText(current) if current else -1)
    combo.blockSignals(False)


def wire(combo, box, kind, on_change, log, check=lambda text: None):
    """Show `box` while Custom is picked and call on_change() when the value
    changes. Picking Custom changes nothing until something is typed.

    `check(text)` may return why a well-formed value still can't be used."""

    def picked(_index):
        custom = combo.currentText() == CUSTOM
        box.setVisible(custom)
        if custom:
            box.setFocus()
        if not custom or box.text().strip():
            on_change()

    example = box.placeholderText()

    def typed():
        text = box.text().strip()
        if text:
            valid = VALIDATORS[kind](text)
            problem = check(text) if valid else f"'{text}' isn't a valid value"
            if problem:
                log(f"{problem}. Using {combo.placeholderText()}.")
                box.clear()
                # Also say so where the user is looking: later status
                # messages replace this one.
                box.setPlaceholderText(f"{text} not supported")
                box.setToolTip(problem)
            else:
                box.setPlaceholderText(example)
                box.setToolTip("")
        on_change()

    box.setVisible(False)
    combo.currentIndexChanged.connect(picked)
    box.editingFinished.connect(typed)
