"""Statically verify every `self.ui.<name>` access in src/*.py resolves to
either a widget in newMainWindow.ui or an attribute QMainWindow itself has.

This is the check that would have caught the app failing to launch:
tab_main.py referenced connectButtonADB/disconnectButtonADB/switchToTCPIP/
lineDisableControl, none of which existed in the .ui file, so
uic.loadUi + TabMain(self) raised AttributeError on the very first run.
"""

import ast
import xml.etree.ElementTree as ET
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
UI_FILE = SRC_DIR / "newMainWindow.ui"

# self.ui *is* the QMainWindow (uic.loadUi(path, self)), so names resolvable
# on QMainWindow itself (not just Designer-named widgets) are also valid.
QMAINWINDOW_ATTRS = {
    "close", "show", "hide", "statusBar", "setWindowTitle", "windowTitle",
    "centralWidget", "setCentralWidget", "resize", "move", "size", "geometry",
    "setGeometry", "update", "repaint", "setEnabled", "isEnabled", "setVisible",
    "isVisible", "objectName", "setObjectName", "deleteLater", "children",
    "findChild", "findChildren", "setStyleSheet", "styleSheet",
}


def _ui_widget_names():
    tree = ET.parse(UI_FILE)
    return {w.get("name") for w in tree.iter() if w.tag == "widget" and w.get("name")}


def _ui_attr_accesses():
    """Yield (name, filename, lineno) for every `self.ui.<name>` attribute
    access found via AST across src/*.py."""
    for py_file in sorted(SRC_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "ui"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
            ):
                yield node.attr, py_file.name, node.lineno


def test_ui_file_exists():
    assert UI_FILE.exists(), f"{UI_FILE} not found"


def test_every_ui_reference_resolves():
    widget_names = _ui_widget_names()
    known = widget_names | QMAINWINDOW_ATTRS

    missing = [
        (name, filename, lineno)
        for name, filename, lineno in _ui_attr_accesses()
        if name not in known
    ]

    assert not missing, (
        "self.ui.<name> references with no matching widget in "
        f"{UI_FILE.name} and no QMainWindow attribute of that name:\n"
        + "\n".join(f"  {filename}:{lineno} -> {name}" for name, filename, lineno in missing)
    )
