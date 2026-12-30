"""Bounded video I/O for jobs with spare CPU cores.

The caller extracts private camera crops. Workers only resize and
encode them. Prompt processing stays in source order on the caller.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2


def worker_count(enabled: bool) -> int:
    """Zero keeps the synchronous path. Leave CPUs for FFmpeg and inference."""
    if not enabled:
        return 0
    from web.cpu_budget import effective_cpu_count
    cpus = effective_cpu_count()
    return min(4, cpus // 3) if cpus >= 6 else 0


def write_jpeg(path, crop, scale):
    size = (int(crop.shape[1] * scale), int(crop.shape[0] * scale))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(path, small, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"failed to write tracking frame {path}")


class FrameWriter:
    """Resize and encode independent camera crops. Join before SAM opens files."""

    def __init__(self, workers: int):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sam-export")
        self._limit = 2 * workers
        self._pending = deque()

    def submit(self, path, crop, scale):
        # CameraView.extract returns a private array. The caller must not
        # modify it after submission. Prompt crops stay on the caller thread.
        if len(self._pending) >= self._limit:
            self._pending[0].result()
            self._pending.popleft()
        self._pending.append(self._pool.submit(write_jpeg, path, crop, scale))

    def close(self, *, cancel=False):
        self._pool.shutdown(wait=True, cancel_futures=cancel)
        if not cancel:
            while self._pending:
                self._pending.popleft().result()


class FrameReader:
    """Read ahead on a single decoder, preserving every source frame in order.

    The caller owns the capture, seeks before starting and closes this reader
    before releasing it. One producer and a small bounded buffer per match.
    """

    def __init__(self, capture, depth=6, *, record_position=False):
        from queue import Queue
        from threading import Event, Thread

        if depth < 1:
            raise ValueError("Frame buffer must be bounded")
        self._frames = Queue(maxsize=depth)
        self._record_position = record_position
        self.position = None
        self._stop = Event()
        self._thread = Thread(target=self._run, args=(capture,), name="analysis-decode")
        self._thread.start()

    def _run(self, capture):
        from queue import Full

        while not self._stop.is_set():
            position = None
            try:
                result = capture.read()
                if self._record_position and result[0]:
                    position = capture.get(cv2.CAP_PROP_POS_FRAMES)
            except Exception as error:
                result = error
            while not self._stop.is_set():
                try:
                    self._frames.put((result, position), timeout=0.05)
                    break
                except Full:
                    continue
            if isinstance(result, Exception) or not result[0]:
                break

    def read(self):
        result, self.position = self._frames.get()
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        self._stop.set()
        self._thread.join()
