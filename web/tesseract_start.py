"""Start Tesseract on a Mac without copying the scorer process first.

pytesseract starts one process per read. On macOS Python forks for that, and a fork copies the memory map of the whole
scorer while every thread waits: 16 ms with 1.3 GB of Metal memory held, against 0.3 ms with posix_spawn. Python only
uses posix_spawn for a program given by its full path and with close_fds off. Python's own files are never inherited.
Linux already starts processes without the copy, so nothing changes there.
"""
from __future__ import annotations

import shutil
import sys


def without_fork() -> None:
    """Let pytesseract use posix_spawn on a Mac. Does nothing elsewhere, without Tesseract, or a second time."""
    from pytesseract import pytesseract as pt

    if sys.platform != "darwin" or hasattr(pt.subprocess_args, "plain"):
        return
    path = shutil.which(pt.tesseract_cmd)
    if path is None:
        return
    plain = pt.subprocess_args

    def spawnable(*args, **kwargs):
        return {**plain(*args, **kwargs), "close_fds": False}

    spawnable.plain = plain
    pt.tesseract_cmd, pt.subprocess_args = path, spawnable
