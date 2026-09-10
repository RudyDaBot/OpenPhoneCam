"""Pure filename helpers for screenshots/recordings - no filesystem I/O,
so these are testable without touching disk."""

from datetime import datetime


def timestamped_filename(prefix, ext, now=None):
    now = now or datetime.now()
    return f"{prefix}_{now.strftime('%Y%m%d_%H%M%S')}.{ext}"
