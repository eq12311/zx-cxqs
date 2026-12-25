"""兼容中文路径的 OpenCV 图像读写辅助。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path, flags: int) -> np.ndarray | None:
    """读取图像，兼容 Windows 下包含中文的路径。"""
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path: Path, image: np.ndarray) -> bool:
    """写入图像，避免 cv2.imwrite 在中文路径下静默失败。"""
    suffix = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))
    return True
