"""相机帧数据与坐标计算。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """RGB 相机内参。"""

    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


@dataclass(frozen=True)
class CameraFrame:
    """已对齐到 RGB 坐标系的相机帧。"""

    color: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    depth_scale: float = 0.001


def pixel_to_xyz(px: int, py: int, depth_mm: float, intrinsics: CameraIntrinsics) -> tuple[float, float, float]:
    """使用 RGB 内参把像素点和深度值转换为相机坐标。

    :param px: RGB 图像像素 x。
    :param py: RGB 图像像素 y。
    :param depth_mm: 已换算为毫米的深度值。
    :param intrinsics: RGB 相机内参。
    :return: `(x, y, z)`，单位为毫米。
    """
    x = (px - intrinsics.ppx) * depth_mm / intrinsics.fx
    y = (py - intrinsics.ppy) * depth_mm / intrinsics.fy
    return (round(x, 6), round(y, 6), round(depth_mm, 6))

