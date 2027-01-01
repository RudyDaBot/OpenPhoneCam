"""Pure filename helpers for screenshots/recordings - no filesystem I/O,
so these are testable without touching disk."""

from datetime import datetime


def timestamped_filename(prefix, ext, now=None):
    now = now or datetime.now()
    return f"{prefix}_{now.strftime('%Y%m%d_%H%M%S')}.{ext}"


def frames_due(elapsed, fps, written):
    """How many copies of the current frame to write so a constant-rate video
    keeps pace with real time. 0 when the source is running ahead of `fps`."""
    return max(0, int(elapsed * fps) + 1 - written)
