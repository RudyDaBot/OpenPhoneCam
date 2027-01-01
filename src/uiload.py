"""Load newMainWindow.ui into a window, with each widget as an attribute of it
(`window.buttonCapture`). PySide6 has no uic.loadUi, so this provides that."""

from pathlib import Path

from PySide6.QtUiTools import loadUiType

UI_FILE = Path(__file__).resolve().parent / "newMainWindow.ui"
_form_class = None


def load_ui(window):
    global _form_class
    if _form_class is None:
        _form_class, _ = loadUiType(str(UI_FILE))
    form = _form_class()
    form.setupUi(window)
    for name, widget in vars(form).items():
        setattr(window, name, widget)
