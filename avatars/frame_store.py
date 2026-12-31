"""Danh sách khung hình nền, giữ ảnh ở dạng nén và giải nén khi cần.

250 khung 1280x720 giải nén sẵn chiếm khoảng 690MB mỗi nhân vật; giữ JPEG gốc chỉ khoảng 45MB,
đổi lại vài mili giây giải nén mỗi khung (một khung Wav2Lip trên CPU mất hơn 100ms).
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import cv2
import numpy as np


class FrameStore:
    def __init__(self, cache_size: int = 12):
        self._items: list = []
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self._lock = threading.Lock()

    def append(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
        self._items.append(buf if ok else frame)

    def append_file(self, path: str) -> bool:
        try:
            buf = np.fromfile(path, dtype=np.uint8)
        except OSError:
            return False
        if buf.size == 0 or cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_8) is None:
            return False
        self._items.append(buf)
        return True

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> np.ndarray:
        """Ảnh trả về dùng chung với bộ đệm: phải .copy() trước khi vẽ lên."""
        n = len(self._items)
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        with self._lock:
            hit = self._cache.get(i)
            if hit is not None:
                self._cache.move_to_end(i)
                return hit
        item = self._items[i]
        img = item if item.ndim == 3 else cv2.imdecode(item, cv2.IMREAD_COLOR)
        with self._lock:
            self._cache[i] = img
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return img

    def __iter__(self):
        for i in range(len(self._items)):
            yield self[i]
