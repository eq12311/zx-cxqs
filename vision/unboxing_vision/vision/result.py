"""视觉识别结果数据结构。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QrCandidate:
    """二维码单帧候选结果。"""

    qr_id: int
    px: int
    py: int
    xyz: tuple[float, float, float]
    area: float
    corners: np.ndarray | None = None


@dataclass(frozen=True)
class RecognitionResult:
    """单次识别任务结果。"""

    result: str
    code: int
    point: Any
    recognized_at: str = ""
    elapsed_seconds: float = 0.0
    result_image: np.ndarray | None = None
    raw_color: np.ndarray | None = None
    raw_depth: np.ndarray | None = None
    message: str = ""
