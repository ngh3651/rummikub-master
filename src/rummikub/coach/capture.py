"""Frame sources: the phone screen as numpy RGB arrays.

* ``AdbScreencap`` - ``adb exec-out screencap`` over USB/Wi-Fi debugging. No extra
  software beyond adb; about 2-5 frames per second, plenty for a turn-based game.
* ``ScreenRegion`` - grab the region of the PC screen where the ``scrcpy`` mirror
  window is (needs ``pip install mss``). Lower latency, any frame rate.
* ``ImageFolder`` - screenshots on disk, for testing and calibration.

Recommended setup: ``scrcpy --no-audio --max-fps 10 --stay-awake`` to mirror, and
either source to read it (scrcpy itself does not hand frames to Python).
"""

from __future__ import annotations

import glob
import os
import struct
import subprocess
from typing import Iterator, Optional

import numpy as np


class AdbScreencap:
    def __init__(self, serial: Optional[str] = None, adb: str = "adb"):
        self.cmd = [adb] + (["-s", serial] if serial else []) + ["exec-out", "screencap"]

    def grab(self) -> np.ndarray:
        data = subprocess.run(self.cmd, capture_output=True, check=True, timeout=10).stdout
        w, h, fmt = struct.unpack("<III", data[:12])
        if fmt != 1:  # RGBA_8888
            raise RuntimeError(f"unsupported screencap pixel format {fmt}")
        header = len(data) - w * h * 4          # 12 bytes, or 16 on Android 12+ (colour space)
        px = np.frombuffer(data, np.uint8, count=w * h * 4, offset=header)
        return px.reshape(h, w, 4)[:, :, :3].copy()

    def frames(self) -> Iterator[np.ndarray]:
        while True:
            yield self.grab()


class ScreenRegion:
    """A rectangle of the PC screen (e.g. the scrcpy window). ``left, top, width, height`` in pixels."""

    def __init__(self, left: int, top: int, width: int, height: int):
        import mss  # optional dependency

        self.sct = mss.mss()
        self.box = {"left": left, "top": top, "width": width, "height": height}

    def grab(self) -> np.ndarray:
        shot = np.asarray(self.sct.grab(self.box))      # BGRA
        return shot[:, :, 2::-1].copy()

    def frames(self) -> Iterator[np.ndarray]:
        while True:
            yield self.grab()


class ImageFolder:
    def __init__(self, path: str, pattern: str = "*.png"):
        self.files = sorted(glob.glob(os.path.join(path, pattern)))

    def frames(self) -> Iterator[np.ndarray]:
        from PIL import Image

        for f in self.files:
            yield np.asarray(Image.open(f).convert("RGB"))
