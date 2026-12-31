"""On a Mac, starting Tesseract must not copy the whole scorer process."""
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
from pytesseract import pytesseract as pt

from web import tesseract_start


@pytest.fixture(autouse=True)
def untouched(monkeypatch):
    """Undo what a test, or an earlier import of the app, changed in pytesseract."""
    monkeypatch.setattr(pt, "tesseract_cmd", "tesseract")
    monkeypatch.setattr(pt, "subprocess_args", getattr(pt.subprocess_args, "plain", pt.subprocess_args))


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("tesseract") is None, reason="needs a Mac with Tesseract")
def test_a_mac_reads_a_score_without_forking(monkeypatch):
    spawned, real = [], subprocess.Popen._posix_spawn
    monkeypatch.setattr(subprocess.Popen, "_posix_spawn", lambda self, args, *rest: (spawned.append(args[0]), real(self, args, *rest))[1])
    picture = np.full((120, 300), 255, np.uint8)
    cv2.putText(picture, "248", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 8)

    before = pt.image_to_string(picture, config="--psm 7")
    assert not spawned
    tesseract_start.without_fork()
    assert pt.image_to_string(picture, config="--psm 7") == before
    assert before.strip() == "248"
    assert spawned == [shutil.which("tesseract")]


@pytest.mark.parametrize("platform, found", [("linux", "/usr/bin/tesseract"), ("darwin", None)])
def test_other_systems_and_a_missing_tesseract_stay_as_they_are(monkeypatch, platform, found):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(shutil, "which", lambda name: found)
    plain = pt.subprocess_args
    tesseract_start.without_fork()
    assert (pt.tesseract_cmd, pt.subprocess_args) == ("tesseract", plain)


def test_a_second_call_changes_nothing(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: "/opt/homebrew/bin/tesseract")
    tesseract_start.without_fork()
    once = pt.subprocess_args
    tesseract_start.without_fork()
    assert pt.subprocess_args is once
    assert once()["close_fds"] is False
