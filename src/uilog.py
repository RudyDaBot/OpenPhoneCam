"""The one place app messages go: debug panel, log file and status bar."""

from sessionlog import session_log


def log(ui, text, status=True):
    """`status=False` keeps noisy subprocess output out of the status bar."""
    ui.textTerminal.append(text)
    session_log.write(text)
    if status:
        ui.statusbar.showMessage(text)
        ui.statusbar.setToolTip(text)
