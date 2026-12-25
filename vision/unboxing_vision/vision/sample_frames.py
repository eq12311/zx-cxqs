"""离线样图帧提供器。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2

from unboxing_vision.camera.frame import CameraFrame, CameraIntrinsics
from unboxing_vision.image_io import read_image

_SAMPLE_FRAME_INDEX_BY_PREFIX: dict[str, int] = {}


def find_sample_frame_pairs(prefix: str, root: Path = Path("img")) -> list[tuple[Path, Path]]:
    """按指令前缀查找 RGB/depth 样图对，兼容 raw 和 img 两种命名。"""
    pairs: list[tuple[Path, Path]] = []
    color_paths = sorted(root.glob(f"{prefix}*.jpg"))

    for color_path in color_paths:
        depth_path = _resolve_depth_path(color_path)
        if depth_path is not None and depth_path.exists():
            pairs.append((color_path, depth_path))
    return pairs


def build_sample_frame_provider(
    prefix: str,
    root: Path = Path("img"),
    intrinsics: CameraIntrinsics | None = None,
    sample_index: int | None = None,
) -> Callable[[], CameraFrame | None] | None:
    """把样图对加载为可循环读取的 frame provider。"""
    pairs = find_sample_frame_pairs(prefix=prefix, root=root)
    if not pairs:
        return None

    frames: list[CameraFrame] = []
    for color_path, depth_path in pairs:
        color = read_image(color_path, flags=cv2.IMREAD_COLOR)
        depth = read_image(depth_path, flags=cv2.IMREAD_UNCHANGED)
        if color is None or depth is None:
            continue
        height, width = depth.shape[:2]
        frame_intrinsics = intrinsics or CameraIntrinsics(
            width=width,
            height=height,
            fx=width * 0.9,
            fy=height * 1.6,
            ppx=width / 2.0,
            ppy=height / 2.0,
        )
        frames.append(
            CameraFrame(
                color=color,
                depth=depth,
                intrinsics=frame_intrinsics,
            )
        )
    if not frames:
        return None

    if sample_index is None:
        selected_index = _SAMPLE_FRAME_INDEX_BY_PREFIX.get(prefix, 0) % len(frames)
        _SAMPLE_FRAME_INDEX_BY_PREFIX[prefix] = selected_index + 1
    else:
        selected_index = int(sample_index) % len(frames)
    base_frame = frames[selected_index]

    def provider() -> CameraFrame | None:
        return CameraFrame(
            color=base_frame.color.copy(),
            depth=base_frame.depth.copy(),
            intrinsics=base_frame.intrinsics,
            depth_scale=base_frame.depth_scale,
        )

    return provider


def _resolve_depth_path(color_path: Path) -> Path | None:
    """从 RGB 文件名推导对应的 depth 文件名。"""
    stem = color_path.stem
    if stem.endswith("_ori"):
        stem = stem[:-4]
    if not stem:
        return None
    if stem.endswith("_raw"):
        return color_path.with_name(f"{stem[:-4]}_depth.png")
    legacy_depth_path = color_path.with_name(f"{stem}_depth.png")
    if legacy_depth_path.exists():
        return legacy_depth_path
    return color_path.with_name(f"{stem}.png")
