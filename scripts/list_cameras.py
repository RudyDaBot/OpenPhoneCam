#!/usr/bin/env python3
"""Probe local video capture devices and report which indices actually work.

Run this to find the right `device_index` for src/config.json instead of
guessing - it opens each index in turn, tries to read one real frame, and
reports the resolution it got. Works the same way on Linux (V4L2), Windows
(DirectShow/MSMF), and macOS (AVFoundation) since it goes through OpenCV's
default backend for the platform.

Usage: python3 scripts/list_cameras.py [max_index]
"""

import sys

import cv2


def probe(max_index=10):
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue

        ret, frame = cap.read()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if ret and frame is not None:
            found.append((index, width, height))

    return found


if __name__ == "__main__":
    max_index = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    devices = probe(max_index)

    if not devices:
        print(f"No working camera devices found in range 0-{max_index - 1}.")
        sys.exit(1)

    print("Working camera devices:")
    for index, width, height in devices:
        print(f"  index {index}: {width}x{height}")
    print("\nSet the matching index as \"device_index\" in src/config.json.")
