"""识别结果图的 XYZ 坐标叠加。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


_PANEL_FILL_COLOR = (28, 20, 12)
_PANEL_BORDER_COLOR = (238, 211, 34)
_PANEL_TEXT_COLOR = (242, 248, 252)
_PANEL_SUBTEXT_COLOR = (255, 240, 190)
_POINT_COLOR = (94, 197, 34)
_POINT_RING_COLOR = (245, 245, 245)
_TAG_FILL_COLOR = (184, 112, 10)
_TAG_TEXT_COLOR = (248, 250, 252)


@dataclass(frozen=True)
class ResultXyzEntry:
    """单个结果点位的 XYZ 叠加信息。"""

    label: str
    x: float
    y: float
    z: float
    px: int
    py: int


def draw_result_xyz_overlay(
    image: np.ndarray | None,
    task_type: str,
    point: Any,
) -> np.ndarray | None:
    """在结果图上叠加最终 XYZ 坐标信息。"""
    if image is None:
        return None
    entries = build_result_xyz_entries(task_type, point)
    if not entries:
        return image
    output = image.copy()
    _draw_summary_panel(output, entries)
    _draw_point_tags(output, entries)
    return output


def build_result_xyz_entries(task_type: str, point: Any) -> list[ResultXyzEntry]:
    """把不同协议结果结构统一提取为可绘制的 XYZ 条目。"""
    if isinstance(point, dict):
        return _entries_from_mapping(task_type, point)
    if _is_point_row(point):
        single = _single_entry_from_row(task_type, point)
        return [single] if single is not None else []
    if isinstance(point, list):
        return _entries_from_sequence_rows(task_type, point)
    return []


def _entries_from_mapping(task_type: str, point: dict[str, Any]) -> list[ResultXyzEntry]:
    """从字典结构提取单点或多点结果。"""
    if _has_xyz_fields(point):
        single = _entry_from_xyz_mapping("CENTER", point)
        return [single] if single is not None else []
    if task_type == "boxFlipPage":
        entries: list[ResultXyzEntry] = []
        active_sides = _active_flip_overlay_sides(point)
        for prefix, side_name in (("T", "top"), ("B", "bottom"), ("L", "left"), ("R", "right")):
            if active_sides is not None and side_name not in active_sides:
                continue
            side_points = point.get(side_name)
            if isinstance(side_points, list):
                entries.extend(_entries_from_sequence_rows(prefix, side_points))
        return entries
    if isinstance(point.get("points"), list):
        prefix = "S" if task_type == "globalYarnSpindle" else "P"
        return _entries_from_sequence_rows(prefix, point["points"])
    return []


def _entries_from_sequence_rows(task_type_or_prefix: str, rows: list[Any]) -> list[ResultXyzEntry]:
    """从点位数组批量提取 XYZ 条目。"""
    if task_type_or_prefix in {"T", "B", "L", "R", "P", "S"}:
        prefix = task_type_or_prefix
        task_type = ""
    else:
        task_type = task_type_or_prefix
        prefix = _label_prefix_for_task(task_type)
    entries: list[ResultXyzEntry] = []
    for index, row in enumerate(rows, start=1):
        if not _is_point_row(row):
            continue
        xyz_row = _normalize_point_row(task_type, row)
        if xyz_row is None:
            continue
        entry = _entry_from_normalized_row(f"{prefix}{index}", xyz_row)
        if entry is not None:
            entries.append(entry)
    return entries


def _active_flip_overlay_sides(point: dict[str, Any]) -> set[str] | None:
    """按翻页状态推导当前应显示的页片点，避免默认占位点干扰排查。"""
    sheets = point.get("sheetsInPlace")
    if not isinstance(sheets, dict):
        return None
    top_bottom = {
        side_name
        for side_name in ("top", "bottom")
        if int(sheets.get(side_name, 1)) == 0
    }
    if top_bottom:
        return top_bottom
    return {
        side_name
        for side_name in ("left", "right")
        if int(sheets.get(side_name, 1)) == 0
    }


def _single_entry_from_row(task_type: str, row: list[Any]) -> ResultXyzEntry | None:
    """从单行点位结构提取一条 XYZ 条目。"""
    normalized = _normalize_point_row(task_type, row)
    if normalized is None:
        return None
    if task_type == "qrCode":
        qr_id = int(float(row[0]))
        label = f"QR{qr_id}"
    else:
        label = _label_prefix_for_task(task_type)
    return _entry_from_normalized_row(label, normalized)


def _normalize_point_row(task_type: str, row: list[Any]) -> list[Any] | None:
    """统一把点位数组规整成 [x, y, z, px, py]。"""
    if task_type == "qrCode" and len(row) >= 6 and _is_number(row[1]) and _is_number(row[5]):
        return [row[1], row[2], row[3], row[4], row[5]]
    if len(row) >= 5 and all(_is_number(value) for value in row[:5]):
        return [row[0], row[1], row[2], row[3], row[4]]
    return None


def _entry_from_normalized_row(label: str, row: list[Any]) -> ResultXyzEntry | None:
    """从标准化点位行创建叠加条目。"""
    if len(row) < 5:
        return None
    return ResultXyzEntry(
        label=label,
        x=float(row[0]),
        y=float(row[1]),
        z=float(row[2]),
        px=int(round(float(row[3]))),
        py=int(round(float(row[4]))),
    )


def _entry_from_xyz_mapping(label: str, point: dict[str, Any]) -> ResultXyzEntry | None:
    """从带 x/y/z/px/py 的字典创建叠加条目。"""
    if not _has_xyz_fields(point):
        return None
    return ResultXyzEntry(
        label=label,
        x=float(point["x"]),
        y=float(point["y"]),
        z=float(point["z"]),
        px=int(round(float(point["px"]))),
        py=int(round(float(point["py"]))),
    )


def _has_xyz_fields(point: dict[str, Any]) -> bool:
    """判断字典是否包含完整 XYZ 与像素坐标。"""
    return all(key in point and _is_number(point[key]) for key in ("x", "y", "z", "px", "py"))


def _is_point_row(value: Any) -> bool:
    """判断对象是否像单行点位数组。"""
    return isinstance(value, list) and len(value) >= 5


def _is_number(value: Any) -> bool:
    """判断值是否可作为坐标数值。"""
    return isinstance(value, (int, float, np.integer, np.floating))


def _label_prefix_for_task(task_type: str) -> str:
    """为不同任务选择更易识别的点位前缀。"""
    if task_type == "singleYarnSpindle":
        return "S"
    if task_type in {"globalYarnSpindle", "yarnSpindlePlacement"}:
        return "P"
    if task_type == "pallet":
        return "CENTER"
    return "P"


def _draw_summary_panel(image: np.ndarray, entries: list[ResultXyzEntry]) -> None:
    """绘制左上角 XYZ 信息总览卡片。"""
    line_height = 22
    panel_width = min(max(int(image.shape[1] * 0.34), 250), max(image.shape[1] - 24, 120))
    panel_height = 18 + line_height * (len(entries) + 1)
    left = 12
    top = 12
    right = min(left + panel_width, image.shape[1] - 12)
    bottom = min(top + panel_height, image.shape[0] - 12)
    overlay = image.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), _PANEL_FILL_COLOR, -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0.0, image)
    cv2.rectangle(image, (left, top), (right, bottom), _PANEL_BORDER_COLOR, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        "XYZ Coordinates",
        (left + 12, top + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        _PANEL_BORDER_COLOR,
        2,
        cv2.LINE_AA,
    )
    for index, entry in enumerate(entries, start=1):
        text = f"{entry.label}  X:{entry.x:.1f}  Y:{entry.y:.1f}  Z:{entry.z:.1f}"
        cv2.putText(
            image,
            text,
            (left + 12, top + 22 + line_height * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            _PANEL_TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )


def _draw_point_tags(image: np.ndarray, entries: list[ResultXyzEntry]) -> None:
    """在每个点位附近绘制标记与标签。"""
    for entry in entries:
        px = int(np.clip(entry.px, 0, image.shape[1] - 1))
        py = int(np.clip(entry.py, 0, image.shape[0] - 1))
        cv2.circle(image, (px, py), 7, _POINT_RING_COLOR, 2, cv2.LINE_AA)
        cv2.circle(image, (px, py), 4, _POINT_COLOR, -1, cv2.LINE_AA)
        tag_text = f"{entry.label} ({entry.x:.0f},{entry.y:.0f},{entry.z:.0f})"
        _draw_text_tag(
            image=image,
            text=tag_text,
            anchor_x=px + 10,
            anchor_y=max(py - 12, 18),
        )


def _draw_text_tag(image: np.ndarray, text: str, anchor_x: int, anchor_y: int) -> None:
    """绘制点位附近的高对比标签。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    left = max(min(anchor_x, image.shape[1] - text_width - 18), 6)
    top = max(anchor_y - text_height - 10, 6)
    right = min(left + text_width + 12, image.shape[1] - 6)
    bottom = min(top + text_height + baseline + 10, image.shape[0] - 6)
    overlay = image.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), _TAG_FILL_COLOR, -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0.0, image)
    cv2.rectangle(image, (left, top), (right, bottom), _PANEL_BORDER_COLOR, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        text,
        (left + 6, bottom - baseline - 5),
        font,
        scale,
        _TAG_TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )
