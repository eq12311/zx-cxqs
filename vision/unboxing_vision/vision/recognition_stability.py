"""识别结果稳定判定。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RecognitionStabilityProgress:
    """单次推入后的稳定判定进度。"""

    stable: bool
    accepted_count: int
    merged_point: Any
    restarted: bool = False


class RecognitionStabilityTracker:
    """跟踪连续成功结果，直到满足稳定输出条件。"""

    def __init__(
        self,
        task_name: str,
        tolerance_mm: float,
        required_success_count: int = 2,
    ) -> None:
        self._task_name = task_name
        self._tolerance_mm = float(tolerance_mm)
        self._required_success_count = max(int(required_success_count), 1)
        self._accepted_count = 0
        self._merged_point: Any = None

    @property
    def accepted_count(self) -> int:
        """返回当前连续稳定成功次数。"""
        return self._accepted_count

    @property
    def merged_point(self) -> Any:
        """返回当前累计后的结果。"""
        return self._merged_point

    def push(self, point: Any) -> RecognitionStabilityProgress:
        """推入一次识别成功结果，并返回当前稳定状态。"""
        if self._accepted_count == 0 or self._merged_point is None:
            self._merged_point = deepcopy(point)
            self._accepted_count = 1
            return RecognitionStabilityProgress(
                stable=self._accepted_count >= self._required_success_count,
                accepted_count=self._accepted_count,
                merged_point=deepcopy(self._merged_point),
            )

        if _points_match(self._task_name, self._merged_point, point, self._tolerance_mm):
            self._merged_point = _merge_payload(self._task_name, self._merged_point, point)
            self._accepted_count += 1
            return RecognitionStabilityProgress(
                stable=self._accepted_count >= self._required_success_count,
                accepted_count=self._accepted_count,
                merged_point=deepcopy(self._merged_point),
            )

        self._merged_point = deepcopy(point)
        self._accepted_count = 1
        return RecognitionStabilityProgress(
            stable=False,
            accepted_count=self._accepted_count,
            merged_point=deepcopy(self._merged_point),
            restarted=True,
        )


def _points_match(task_name: str, left: Any, right: Any, tolerance_mm: float) -> bool:
    """判断两次识别结果是否在允许偏差范围内。"""
    if _is_qrcode_row(task_name, left) and _is_qrcode_row(task_name, right):
        return int(left[0]) == int(right[0]) and _coords_within_tolerance(left[1:4], right[1:4], tolerance_mm)
    if _is_point_row(left) and _is_point_row(right):
        # 切缝沿 Y 方向的稳定性要求更严格；X/Z 仍使用全局稳定阈值。
        y_tolerance = 8.0 if task_name in {"boxLeftCutSeam", "boxRightCutSeam"} else None
        return len(left) == len(right) and _coords_within_tolerance(
            left[:3], right[:3], tolerance_mm, y_tolerance_mm=y_tolerance
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _points_match(task_name, left_item, right_item, tolerance_mm)
            for left_item, right_item in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left.keys()) != set(right.keys()):
            return False
        for key in left:
            left_value = left[key]
            right_value = right[key]
            if key in {"x", "y", "z", "height"} and _is_number(left_value) and _is_number(right_value):
                if abs(float(left_value) - float(right_value)) > tolerance_mm:
                    return False
                continue
            if key in {"px", "py", "angle"} and _is_number(left_value) and _is_number(right_value):
                continue
            if isinstance(left_value, (list, dict)) or isinstance(right_value, (list, dict)):
                if not _points_match(task_name, left_value, right_value, tolerance_mm):
                    return False
                continue
            if left_value != right_value:
                return False
        return True
    return left == right


def _merge_payload(task_name: str, left: Any, right: Any) -> Any:
    """把两次稳定结果合成为均值结果。"""
    if _is_qrcode_row(task_name, left) and _is_qrcode_row(task_name, right):
        merged = list(deepcopy(right))
        merged[0] = int(left[0])
        merged[1] = _average_float(left[1], right[1])
        merged[2] = _average_float(left[2], right[2])
        merged[3] = _average_float(left[3], right[3])
        merged[4] = _average_int(left[4], right[4])
        merged[5] = _average_int(left[5], right[5])
        return merged
    if _is_point_row(left) and _is_point_row(right):
        merged = list(deepcopy(right))
        merged[0] = _average_float(left[0], right[0])
        merged[1] = _average_float(left[1], right[1])
        merged[2] = _average_float(left[2], right[2])
        merged[3] = _average_int(left[3], right[3])
        merged[4] = _average_int(left[4], right[4])
        for index in range(5, min(len(left), len(right))):
            if _is_number(left[index]) and _is_number(right[index]):
                merged[index] = _average_float(left[index], right[index])
        return merged
    if isinstance(left, list) and isinstance(right, list):
        return [_merge_payload(task_name, left_item, right_item) for left_item, right_item in zip(left, right)]
    if isinstance(left, dict) and isinstance(right, dict):
        merged: dict[str, Any] = {}
        for key in right:
            left_value = left[key]
            right_value = right[key]
            if key in {"x", "y", "z", "height"} and _is_number(left_value) and _is_number(right_value):
                merged[key] = _average_float(left_value, right_value)
                continue
            if key in {"px", "py"} and _is_number(left_value) and _is_number(right_value):
                merged[key] = _average_int(left_value, right_value)
                continue
            if key == "angle" and _is_number(left_value) and _is_number(right_value):
                merged[key] = _average_float(left_value, right_value)
                continue
            if isinstance(left_value, (list, dict)) or isinstance(right_value, (list, dict)):
                merged[key] = _merge_payload(task_name, left_value, right_value)
                continue
            merged[key] = deepcopy(right_value)
        return merged
    return deepcopy(right)


def _coords_within_tolerance(
    left: list[Any],
    right: list[Any],
    tolerance_mm: float,
    *,
    y_tolerance_mm: float | None = None,
) -> bool:
    """判断 XYZ 三轴是否都在阈值以内。"""
    tolerances = (tolerance_mm, y_tolerance_mm if y_tolerance_mm is not None else tolerance_mm, tolerance_mm)
    return all(
        abs(float(left[index]) - float(right[index])) <= tolerances[index]
        for index in range(3)
    )


def _is_qrcode_row(task_name: str, value: Any) -> bool:
    """判断是否为二维码输出行。"""
    return (
        task_name == "qrCode"
        and isinstance(value, list)
        and len(value) >= 6
        and _is_number(value[0])
        and all(_is_number(item) for item in value[1:6])
    )


def _is_point_row(value: Any) -> bool:
    """判断是否为通用点位行。"""
    return (
        isinstance(value, list)
        and len(value) >= 5
        and all(_is_number(item) for item in value[:5])
    )


def _is_number(value: Any) -> bool:
    """判断值是否为数值。"""
    return isinstance(value, (int, float, np.integer, np.floating))


def _average_float(left: Any, right: Any) -> float:
    """返回保留 1 位小数的均值。"""
    return round((float(left) + float(right)) / 2.0, 1)


def _average_int(left: Any, right: Any) -> int:
    """返回像素坐标的整数均值。"""
    return int(round((float(left) + float(right)) / 2.0))
