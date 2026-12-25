"""纸箱系识别逻辑。"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import random
import time
from datetime import datetime
from typing import Callable

import cv2
import numpy as np

from config.log import logger
from unboxing_vision.camera.frame import CameraFrame, pixel_to_xyz

from . import process_debug
from .recognition_stability import RecognitionStabilityTracker
from .onnx_detector import YoloOnnxDetector
from .result import RecognitionResult


class BoxRecognizer:
    """纸箱定位、中缝、切缝和抓取点识别器。"""

    def __init__(self, flip_avoid_detector: YoloOnnxDetector | None = None) -> None:
        self._flip_avoid_detector = flip_avoid_detector if flip_avoid_detector is not None else _load_flip_detector()

    def recognize_box_locate(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别纸箱四个角点。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="boxLocate",
            handler=self._detect_box_locate,
            fail_message="未检测到纸箱轮廓",
        )

    def recognize_box_center_seam(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别纸箱中缝上下端点。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="boxCenterSeamLocate",
            handler=self._detect_box_center_seam,
            fail_message="未检测到纸箱中缝",
        )

    def recognize_box_cut_seam(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        box_lr: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别纸箱切缝采样点。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="boxLeftCutSeam" if box_lr == 0 else "boxRightCutSeam",
            handler=lambda frame: self._detect_box_cut_seam(frame, box_lr=box_lr),
            fail_message="未检测到纸箱切缝",
        )

    def recognize_box_grasp_point(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        box_lr: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别纸箱抓取点。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="boxGraspPoint",
            handler=lambda frame: self._detect_box_grasp_point(frame, box_lr=box_lr),
            fail_message="未检测到纸箱抓取点",
        )

    def recognize_box_flip_page(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        box_length: int,
        box_width: int,
        flip_direction: int,
        sort_rule: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别翻页状态并输出四个方向的翻页点位。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="boxFlipPage",
            handler=lambda frame: self._detect_box_flip_page(
                frame,
                box_length=box_length,
                box_width=box_width,
                flip_direction=flip_direction,
                sort_rule=sort_rule,
            ),
            fail_message="未检测到纸箱翻页状态",
        )

    def _recognize(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        stable_tolerance_mm: float,
        task_name: str,
        handler: Callable[[CameraFrame], tuple[object, np.ndarray] | None],
        fail_message: str,
    ) -> RecognitionResult:
        """在限定时间内读取多帧，找到首个可用结果。"""
        logger.info(
            "🚀 %s 开始识别 timeout=%.2f max_frames=%s stable_tolerance_mm=%.1f",
            task_name,
            timeout_seconds,
            max_frames,
            stable_tolerance_mm,
        )
        start_time = time.monotonic()
        frame_count = 0
        none_frame_count = 0
        duplicate_frame_count = 0
        handler_none_count = 0
        last_fail_reason = "not_started"
        processed_frame_ids: set[int] = set()
        last_frame: CameraFrame | None = None
        stable_tracker = RecognitionStabilityTracker(task_name=task_name, tolerance_mm=stable_tolerance_mm)
        if frame_provider is None:
            logger.warning("⚠️ %s 识别失败 last_fail_reason=frame_provider_none message=%s", task_name, fail_message)
            return self._build_fail_result(None, start_time, fail_message)

        while frame_count < max_frames and time.monotonic() - start_time <= timeout_seconds:
            try:
                frame = frame_provider()
            except Exception as exc:
                logger.error(
                    "❌ %s 取帧异常 frame_count=%s elapsed_seconds=%.3f reason=frame_provider_exception error=%s",
                    task_name,
                    frame_count,
                    _format_elapsed_seconds(time.monotonic() - start_time),
                    exc,
                    exc_info=True,
                )
                raise
            if frame is None:
                none_frame_count += 1
                last_fail_reason = "frame_provider_returned_none"
                time.sleep(0.02)
                continue
            frame_id = id(frame)
            if frame_id in processed_frame_ids:
                duplicate_frame_count += 1
                last_fail_reason = "duplicate_frame_ignored"
                time.sleep(0.01)
                continue
            processed_frame_ids.add(frame_id)
            frame_count += 1
            last_frame = frame
            try:
                detected = handler(frame)
            except Exception as exc:
                logger.error(
                    "❌ %s handler异常 frame_count=%s frame=%s reason=handler_exception error=%s",
                    task_name,
                    frame_count,
                    _frame_debug_summary(frame),
                    exc,
                    exc_info=True,
                )
                raise
            if detected is None:
                handler_none_count += 1
                last_fail_reason = "handler_returned_none"
                logger.debug("🔍 %s 单帧未识别 frame_count=%s reason=%s", task_name, frame_count, last_fail_reason)
                continue
            if detected is not None:
                point, result_image = detected
                progress = stable_tracker.push(point)
                if progress.restarted:
                    last_fail_reason = "stability_restarted"
                    logger.info(
                        "🔍 %s 坐标偏差超阈值 tolerance_mm=%.1f，已丢弃前序结果并重新累计",
                        task_name,
                        stable_tolerance_mm,
                    )
                if not progress.stable:
                    last_fail_reason = "waiting_for_stability"
                    logger.debug("🔍 %s 稳定累计 accepted=%s/2", task_name, progress.accepted_count)
                    continue
                result = RecognitionResult(
                    result="pass",
                    code=0,
                    point=progress.merged_point,  # type: ignore[arg-type]
                    recognized_at=_now_text(),
                    elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
                    result_image=result_image,
                    raw_color=frame.color.copy(),
                    raw_depth=frame.depth.copy(),
                    message="识别成功",
                )
                process_debug.show_process_image(f"{task_name}/result", result_image)
                logger.info(
                    "✅ %s 识别成功 frame_count=%s stable_success_count=%s",
                    task_name,
                    frame_count,
                    progress.accepted_count,
                )
                return result
        if stable_tracker.accepted_count > 0:
            fail_message = f"{fail_message}，未满足连续2次稳定结果"
        stop_reason = "max_frames_reached" if frame_count >= max_frames else "timeout"
        logger.warning(
            "⚠️ %s 识别失败 stop_reason=%s frame_count=%s none_frame_count=%s duplicate_frame_count=%s "
            "handler_none_count=%s stable_success_count=%s elapsed_seconds=%.3f last_fail_reason=%s frame=%s message=%s",
            task_name,
            stop_reason,
            frame_count,
            none_frame_count,
            duplicate_frame_count,
            handler_none_count,
            stable_tracker.accepted_count,
            _format_elapsed_seconds(time.monotonic() - start_time),
            last_fail_reason,
            _frame_debug_summary(last_frame),
            fail_message,
        )
        return self._build_fail_result(last_frame, start_time, fail_message)

    def _build_fail_result(
        self,
        frame: CameraFrame | None,
        start_time: float,
        message: str,
    ) -> RecognitionResult:
        """统一构造失败结果，保留最后一帧便于排障。"""
        return RecognitionResult(
            result="fail",
            code=1001,
            point=[],
            recognized_at=_now_text(),
            elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
            result_image=frame.color.copy() if frame is not None else None,
            raw_color=frame.color.copy() if frame is not None else None,
            raw_depth=frame.depth.copy() if frame is not None else None,
            message=message,
        )

    def _detect_box_locate(self, frame: CameraFrame) -> tuple[list[list[float | int]], np.ndarray] | None:
        """从深度阈值区域中提取纸箱矩形轮廓。"""
        mask, contour = _build_box_locate_depth_mask(frame.depth)
        process_debug.show_process_image("boxLocate/mask", mask)
        if contour is None:
            logger.debug("🔍 boxLocate contour_count=0")
            return None
        # 角点精修依赖边界上的稠密轮廓点，因此这里保留原始 contour 点集。
        logger.debug("🔍 boxLocate contour_area=%.1f", cv2.contourArea(contour))
        if cv2.contourArea(contour) < 5000:
            return None
        rect = cv2.minAreaRect(contour)
        box = _order_box_points(cv2.boxPoints(rect))
        refined_box = _refine_box_corners_from_contour(contour, box)
        if refined_box is not None:
            box = refined_box
        rgb_line_refined_box = _refine_box_corners_from_rgb_lines(frame.color, box)
        if refined_box is None:
            if rgb_line_refined_box is not None:
                box = rgb_line_refined_box
        elif rgb_line_refined_box is not None and _box_locate_rgb_line_refine_is_reasonable(box, rgb_line_refined_box):
            box = rgb_line_refined_box
        image_refined_box = _refine_box_corners_from_image_edges(frame.color, box)
        if image_refined_box is not None and _box_locate_rgb_edge_refine_is_reasonable(box, image_refined_box):
            box = _merge_box_locate_rgb_refine(box, image_refined_box)
        center = box.mean(axis=0)
        center_depth = _median_depth(
            frame,
            int(round(center[0])),
            int(round(center[1])),
            radius=120,
            min_depth=400,
            max_depth=900,
        )
        if center_depth is None:
            return None

        points: list[list[float | int]] = []
        output = frame.color.copy()
        cv2.polylines(output, [box.astype(np.int32)], True, (0, 255, 0), 2)
        for index, point in enumerate(box):
            px = int(round(point[0]))
            py = int(round(point[1]))
            sampled_point = _sample_box_corner_depth_point(
                frame,
                px,
                py,
                center=center,
                radius=45,
                min_depth=max(center_depth - 120, 1),
                max_depth=center_depth + 120,
            )
            if sampled_point is None:
                return None
            sample_px, sample_py, depth_mm = sampled_point
            points.append(_build_xyz_point(frame, px, py, depth_mm))
            cv2.circle(output, (px, py), 5, (0, 0, 255), -1)
            if sample_px != px or sample_py != py:
                cv2.circle(output, (sample_px, sample_py), 4, (255, 255, 0), -1)
                cv2.line(output, (px, py), (sample_px, sample_py), (255, 255, 0), 1)
            cv2.putText(
                output,
                str(index + 1),
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        process_debug.show_process_image("boxLocate/result", output)
        return points, output

    def _detect_box_center_seam(
        self,
        frame: CameraFrame,
    ) -> tuple[list[list[float | int]], np.ndarray] | None:
        """寻找中缝左右边缘后取中线，输出上下端点。"""
        mask = np.where((frame.depth > 300) & (frame.depth < 500), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        masked = cv2.bitwise_and(frame.color, frame.color, mask=mask)
        edges = cv2.Canny(cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY), 20, 80)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        process_debug.show_process_image("boxCenterSeamLocate/edges", edges)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            int(frame.color.shape[0] / 6),
            minLineLength=int(frame.color.shape[0] / 8),
            maxLineGap=int(frame.color.shape[0] / 4),
        )
        if lines is None:
            return None

        vertical_lines: list[tuple[float, tuple[int, int, int, int]]] = []
        mid_y = frame.color.shape[0] / 2
        for line in lines:
            x1, y1, x2, y2 = [int(value) for value in line[0]]
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(abs(angle) - 90) > 20:
                continue
            x_mid = _line_x_at_y(x1, y1, x2, y2, mid_y)
            if x_mid is None:
                continue
            vertical_lines.append((x_mid, (x1, y1, x2, y2)))
        if len(vertical_lines) < 2:
            return None

        candidate_output = frame.color.copy()
        for _, (x1, y1, x2, y2) in vertical_lines:
            cv2.line(candidate_output, (x1, y1), (x2, y2), (0, 180, 255), 1)
        process_debug.show_process_image("boxCenterSeamLocate/candidates", candidate_output)
        logger.debug("🔍 boxCenterSeamLocate candidate_line_count=%s", len(vertical_lines))
        vertical_lines.sort(key=lambda item: item[0])
        left = vertical_lines[0][1]
        right = vertical_lines[-1][1]
        top_px = int(round((_line_x_at_y(*left, 0.0) + _line_x_at_y(*right, 0.0)) / 2))
        bottom_px = int(
            round(
                (
                    _line_x_at_y(*left, float(frame.color.shape[0] - 1))
                    + _line_x_at_y(*right, float(frame.color.shape[0] - 1))
                )
                / 2
            )
        )
        top_py = 0
        bottom_py = frame.color.shape[0] - 1
        top_depth = _median_depth(frame, top_px, top_py + 40, radius=45, min_depth=300, max_depth=500)
        bottom_depth = _median_depth(
            frame,
            bottom_px,
            bottom_py - 40,
            radius=45,
            min_depth=300,
            max_depth=500,
        )
        if top_depth is None or bottom_depth is None:
            return None

        output = frame.color.copy()
        for x1, y1, x2, y2 in (left, right):
            cv2.line(output, (x1, y1), (x2, y2), (255, 0, 0), 1)
        cv2.line(output, (top_px, top_py), (bottom_px, bottom_py), (0, 255, 0), 2)
        cv2.circle(output, (top_px, top_py + 40), 5, (0, 0, 255), -1)
        cv2.circle(output, (bottom_px, bottom_py - 40), 5, (0, 0, 255), -1)
        process_debug.show_process_image("boxCenterSeamLocate/result", output)
        return [
            _build_xyz_point(frame, top_px, top_py + 40, top_depth),
            _build_xyz_point(frame, bottom_px, bottom_py - 40, bottom_depth),
        ], output

    def _detect_box_cut_seam(
        self,
        frame: CameraFrame,
        box_lr: int,
    ) -> tuple[list[list[float | int]], np.ndarray] | None:
        """识别切缝主线，并沿主线均匀输出 20 个采样点。"""
        mask = np.where((frame.depth > 300) & (frame.depth < 500), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        masked = cv2.bitwise_and(frame.color, frame.color, mask=mask)
        full_blurred = cv2.GaussianBlur(masked, (3, 3), 0)
        edges_full = cv2.Canny(cv2.cvtColor(full_blurred, cv2.COLOR_BGR2GRAY), 20, 80)
        center_y = frame.color.shape[0] // 2
        roi_min_y = max(center_y - 60, 0)
        roi_max_y = min(center_y + 60, frame.color.shape[0])
        roi = masked[roi_min_y:roi_max_y, :]
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 20, 80)
        task_name = "boxLeftCutSeam" if box_lr == 0 else "boxRightCutSeam"
        process_debug.show_process_image(f"{task_name}/edges", edges)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            80,
            minLineLength=frame.color.shape[1] // 4,
            maxLineGap=100,
        )
        if lines is None:
            return None

        selected_line = _select_cut_seam_line_with_anchor(
            lines=lines,
            edges_full=edges_full,
            roi_min_y=roi_min_y,
            roi_mid_y=roi.shape[0] / 2,
            image_width=frame.color.shape[1],
            box_lr=box_lr,
            color_image=masked,
        )
        if selected_line is None:
            return None

        x1, y1, x2, y2 = selected_line
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x2 == x1:
            return None

        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        width = frame.color.shape[1]
        if box_lr == 0:
            start_x = max(0, x1)
            end_x = width - 1
        else:
            start_x = 0
            end_x = min(width - 1, x2)
        if end_x - start_x < 200:
            start_x = max(0, x1)
            end_x = min(width - 1, x2)
        angle = round(math.degrees(math.atan2(y2 - y1, x2 - x1)), 1)
        seam_y = int(round((y1 + y2) / 2))
        if box_lr == 0:
            refined_endpoint = _refine_cut_seam_endpoint_with_vertical_edges(
                edges=edges_full,
                start_x=x1,
                line_angle=angle,
                x1=start_x,
                y1=int(round(slope * start_x + intercept)),
                x2=end_x,
                y2=int(round(slope * end_x + intercept)),
                seam_y=seam_y,
                prefer_left=True,
            )
            if refined_endpoint is not None:
                start_x = refined_endpoint[0]
        else:
            refined_endpoint = _refine_cut_seam_endpoint_with_vertical_edges(
                edges=edges_full,
                start_x=x2,
                line_angle=angle,
                x1=start_x,
                y1=int(round(slope * start_x + intercept)),
                x2=end_x,
                y2=int(round(slope * end_x + intercept)),
                seam_y=seam_y,
                prefer_left=False,
            )
            if refined_endpoint is not None:
                end_x = refined_endpoint[0]
        fitted_line = _fit_cut_seam_line_ransac(
            edges=edges_full,
            seed_line=(x1, y1, x2, y2),
            start_x=start_x,
            end_x=end_x,
        )
        if fitted_line is not None:
            slope, intercept = fitted_line
            angle = round(math.degrees(math.atan(slope)), 1)

        min_sample_depth = 350.0
        max_sample_depth = 500.0
        sample_count = 150
        sample_radius = _cut_seam_sample_radius(start_x, end_x)
        if box_lr == 0:
            adjusted_start_x = _find_cut_seam_depth_supported_endpoint(
                frame=frame,
                slope=slope,
                intercept=intercept,
                endpoint_x=start_x,
                opposite_x=end_x,
                sample_radius=sample_radius,
                min_depth=min_sample_depth,
                max_depth=max_sample_depth,
            )
            if adjusted_start_x is None:
                return None
            if adjusted_start_x != start_x:
                logger.debug("🔍 %s 起点深度不足，已向内部回退 old_x=%s new_x=%s", task_name, start_x, adjusted_start_x)
            start_x = adjusted_start_x
        else:
            adjusted_end_x = _find_cut_seam_depth_supported_endpoint(
                frame=frame,
                slope=slope,
                intercept=intercept,
                endpoint_x=end_x,
                opposite_x=start_x,
                sample_radius=sample_radius,
                min_depth=min_sample_depth,
                max_depth=max_sample_depth,
            )
            if adjusted_end_x is None:
                return None
            if adjusted_end_x != end_x:
                logger.debug("🔍 %s 终点深度不足，已向内部回退 old_x=%s new_x=%s", task_name, end_x, adjusted_end_x)
            end_x = adjusted_end_x
        if end_x - start_x < 200:
            return None
        sample_radius = _cut_seam_sample_radius(start_x, end_x)

        output = frame.color.copy()
        cv2.line(output, (start_x, int(round(slope * start_x + intercept))), (end_x, int(round(slope * end_x + intercept))), (0, 255, 0), 2)
        points: list[list[float | int]] = []
        for px in np.linspace(start_x, end_x, 20):
            px_int = int(round(float(px)))
            py_int = int(round(slope * px_int + intercept))
            depth_mm = _sample_cut_seam_depth_randomized(
                frame=frame,
                px=px_int,
                py=py_int,
                sample_radius=sample_radius,
                min_depth=min_sample_depth,
                max_depth=max_sample_depth,
                sample_count=sample_count,
            )
            if depth_mm is None:
                return None
            points.append(_build_xyz_point(frame, px_int, py_int, depth_mm, angle=angle))
            cv2.circle(output, (px_int, py_int), 3, (0, 0, 255), -1)
        process_debug.show_process_image(f"{task_name}/result", output)
        return points, output

    def _detect_box_grasp_point(
        self,
        frame: CameraFrame,
        box_lr: int,
    ) -> tuple[list[float | int], np.ndarray] | None:
        """识别抓取侧边的主竖线，并在下端投影处给出抓取点。"""
        mask = np.where((frame.depth > 400) & (frame.depth < 600), 255, 0).astype(np.uint8)
        masked = cv2.bitwise_and(frame.color, frame.color, mask=mask)
        height, width = frame.depth.shape
        add_x = 150
        add_y = 250
        add_lr_x = 200
        # 左右抓取使用同一 ROI，差异只体现在候选竖线排序方向。
        roi_min_x = int(width / 2 - add_x)
        roi_max_x = int(width / 2 + add_x + add_lr_x)
        roi_min_y = int(height / 2 - add_y)
        roi_max_y = int(height / 2 + add_y)
        roi = masked[roi_min_y:roi_max_y, roi_min_x:roi_max_x]
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((10, 10), np.uint8))
        roi = cv2.GaussianBlur(roi, (3, 3), 0)
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 20, 80)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        process_debug.show_process_image("boxGraspPoint/edges", edges)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            int(roi.shape[0] / 4),
            minLineLength=int(roi.shape[0] / 3),
            maxLineGap=roi.shape[0] - 1,
        )
        if lines is None:
            return None

        best: tuple[int, float, tuple[int, int, int, int]] | None = None
        for line in lines:
            x1, y1, x2, y2 = [int(value) for value in line[0]]
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(angle) <= 70:
                continue
            x_intersection = _line_x_at_y(x1, y1, x2, y2, float(roi.shape[0] - 1))
            if x_intersection is None:
                continue
            if box_lr == 0:
                score = int(round(x_intersection))
                if best is None or score < best[0]:
                    best = (score, angle, (x1, y1, x2, y2))
            else:
                score = int(round(x_intersection))
                if best is None or score > best[0]:
                    best = (score, angle, (x1, y1, x2, y2))
        if best is None:
            return None

        line_x, raw_angle, (x1, y1, x2, y2) = best
        px = roi_min_x + line_x
        py = roi_max_y - 1
        depth_mm = _median_depth(frame, px, py, radius=30, min_depth=400, max_depth=620)
        if depth_mm is None:
            return None
        grip_angle = round((-90.0 - raw_angle) if raw_angle < 0 else (90.0 - raw_angle), 1)
        output = frame.color.copy()
        cv2.rectangle(output, (roi_min_x, roi_min_y), (roi_max_x, roi_max_y), (0, 255, 0), 2)
        cv2.line(output, (roi_min_x + x1, roi_min_y + y1), (roi_min_x + x2, roi_min_y + y2), (255, 0, 0), 2)
        cv2.circle(output, (px, py), 5, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"a={grip_angle:.1f}",
            (px + 10, max(py - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("boxGraspPoint/result", output)
        return _build_xyz_point(frame, px, py, depth_mm, angle=grip_angle), output

    def _detect_box_flip_page(
        self,
        frame: CameraFrame,
        box_length: int,
        box_width: int,
        flip_direction: int,
        sort_rule: int,
    ) -> tuple[dict[str, object], np.ndarray] | None:
        """按旧几何关系估计翻页点，并用 fy 模型避开纱锭区域。"""
        page_depth = 800
        # page_depth = _median_depth(
        #     frame,
        #     frame.color.shape[1] // 2,
        #     frame.color.shape[0] // 2,
        #     radius=120,
        #     min_depth=600,
        #     max_depth=1100,
        # )
        if page_depth is None:
            return None
        output = frame.color.copy()
        center = self._estimate_flip_center(frame, page_depth=page_depth)
        sheets_in_place, area_lr, area_tb, d_to_pix_10mm, centers = self._estimate_flip_layout(
            frame=frame,
            output=output,
            page_depth=page_depth,
            center=center,
            box_length=box_length,
            box_width=box_width,
        )
        state_centers = _build_flip_state_centers(
            center=center,
            box_length=box_length,
            box_width=box_width,
            d_to_pix_10mm=d_to_pix_10mm,
        )
        obstacle_boxes = self._detect_flip_obstacle_boxes(frame)
        sheets_in_place = _apply_flip_state_fallback_from_obstacles(
            sheets_in_place=sheets_in_place,
            obstacle_boxes=obstacle_boxes,
            center=center,
            box_length=box_length,
            box_width=box_width,
            d_to_pix_10mm=d_to_pix_10mm,
            image_shape=frame.depth.shape,
        )
        active_sides = _active_flip_sides(sheets_in_place)
        point_delta = max(int(round(d_to_pix_10mm * 10)), 20)
        seam_center = np.array(center, dtype=np.int32)
        payload = {
            "sheetsInPlace": sheets_in_place,
            "forcedPageState": 0,
            "sortRule": sort_rule,
            "flipDirection": flip_direction,
            "top": self._build_flip_side_points(
                frame,
                seam_center,
                page_depth=page_depth,
                horizontal=True,
                delta=point_delta,
            ),
            "bottom": self._build_flip_side_points(
                frame,
                seam_center,
                page_depth=page_depth,
                horizontal=True,
                delta=point_delta,
            ),
            "left": self._build_flip_side_points(
                frame,
                np.array(centers["left"], dtype=np.int32),
                page_depth=page_depth,
                horizontal=False,
                delta=point_delta,
            ),
            "right": self._build_flip_side_points(
                frame,
                np.array(centers["right"], dtype=np.int32),
                page_depth=page_depth,
                horizontal=False,
                delta=point_delta,
            ),
        }
        payload = self._refine_flip_payload_with_lines(
            frame=frame,
            payload=payload,
            area_lr=area_lr,
            area_tb=area_tb,
            d_to_pix_10mm=d_to_pix_10mm,
            box_length=box_length,
            box_width=box_width,
            sheets_in_place=sheets_in_place,
            active_sides=active_sides,
        )
        payload = self._refine_flip_payload_with_detector(
            frame=frame,
            payload=payload,
            page_depth=page_depth,
            d_to_pix_10mm=d_to_pix_10mm,
            box_width=box_width,
            obstacle_boxes=obstacle_boxes,
            active_sides=active_sides,
        )
        payload = _sort_active_flip_payload_points(
            frame=frame,
            payload=payload,
            active_sides=active_sides,
            obstacle_boxes=obstacle_boxes,
            page_depth=page_depth,
        )
        logger.debug("🔍 boxFlipPage sheets_in_place=%s", payload["sheetsInPlace"])
        logger.debug("🔍 boxFlipPage active_sides=%s obstacle_count=%s", sorted(active_sides), len(obstacle_boxes))
        cv2.rectangle(output, area_lr[0], area_lr[1], (60, 180, 255), 1)
        cv2.rectangle(output, area_tb[0], area_tb[1], (255, 160, 60), 1)
        cv2.putText(
            output,
            "TB-AREA",
            (area_tb[0][0] + 4, max(area_tb[0][1] - 6, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 160, 60),
            1,
            cv2.LINE_AA,
        )
        state_roi_colors = {
            "top": (0, 215, 255),
            "bottom": (0, 120, 255),
            "left": (255, 220, 80),
            "right": (255, 120, 80),
        }
        fy_regions = _build_flip_state_fallback_regions(
            center=center,
            box_length=box_length,
            box_width=box_width,
            d_to_pix_10mm=d_to_pix_10mm,
            image_shape=frame.depth.shape,
        )
        for side_name, side_label in (("top", "T"), ("bottom", "B"), ("left", "L"), ("right", "R")):
            roi = _build_flip_state_roi(
                center=state_centers[side_name],
                axis=side_name,
                d_to_pix_10mm=d_to_pix_10mm,
                image_shape=frame.depth.shape,
            )
            side_in_place = int(sheets_in_place.get(side_name, 0)) == 1
            if side_in_place:
                _fill_rect(output, roi, state_roi_colors[side_name])
            roi_thickness = 2 if side_in_place else 1
            cv2.rectangle(output, roi[0], roi[1], state_roi_colors[side_name], roi_thickness)
            fy_region = fy_regions[side_name]
            cv2.rectangle(output, fy_region[0], fy_region[1], state_roi_colors[side_name], 1)
            cv2.putText(
                output,
                f"{side_label}-FY",
                (fy_region[0][0] + 4, min(fy_region[1][1] + 16, frame.depth.shape[0] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                state_roi_colors[side_name],
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                f"{side_label}-ROI",
                (roi[0][0] + 4, max(roi[0][1] - 6, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                state_roi_colors[side_name],
                1,
                cv2.LINE_AA,
            )
        for name, side_points in (
            ("T", payload["top"]),
            ("B", payload["bottom"]),
            ("L", payload["left"]),
            ("R", payload["right"]),
        ):
            side_name = {"T": "top", "B": "bottom", "L": "left", "R": "right"}[name]
            if side_name not in active_sides:
                continue
            highlight_index = 0 if side_name in active_sides else min(2, len(side_points) - 1)
            for index, side_point in enumerate(side_points):
                cv2.circle(
                    output,
                    (int(side_point[3]), int(side_point[4])),
                    5 if index == highlight_index else 3,
                    (0, 0, 255) if index == highlight_index else (0, 180, 255),
                    -1,
                )
            highlight_point = side_points[highlight_index]
            cv2.putText(
                output,
                name,
                (int(highlight_point[3]) + 6, max(int(highlight_point[4]) - 6, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            output,
            f"dir={flip_direction} rule={sort_rule} size={box_length}x{box_width}",
            (40, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("boxFlipPage/result", output)
        return payload, output

    def _estimate_flip_center(self, frame: CameraFrame, page_depth: float) -> tuple[int, int]:
        """按旧逻辑使用投影中心作为翻页估算基准。"""
        return int(round(frame.intrinsics.ppx)), int(round(frame.intrinsics.ppy))

    def _estimate_flip_layout(
        self,
        frame: CameraFrame,
        output: np.ndarray,
        page_depth: float,
        center: tuple[int, int],
        box_length: int,
        box_width: int,
    ) -> tuple[dict[str, int], tuple[tuple[int, int], tuple[int, int]], tuple[tuple[int, int], tuple[int, int]], float, dict[str, tuple[int, int]]]:
        """按旧 `sheetsInPlace` 几何关系估计四侧中心与搜索区域。"""
        d_to_pix_100mm = _project_length_to_pixels(frame, 100.0, page_depth)
        d_to_pix_10mm = max(d_to_pix_100mm / 10.0, 1.0)
        center_x, center_y = center
        mid_top = (center_x, int(round(center_y - box_width / 2 * d_to_pix_100mm / 100.0)))
        mid_bottom = (center_x, int(round(center_y + box_width / 2 * d_to_pix_100mm / 100.0)))
        mid_left = (int(round(center_x - box_length / 2 * d_to_pix_100mm / 100.0)), center_y)
        mid_right = (int(round(center_x + box_length / 2 * d_to_pix_100mm / 100.0)), center_y)

        flip_top = self._side_has_sheet(frame, mid_top, axis="top", page_depth=page_depth, d_to_pix_10mm=d_to_pix_10mm)
        flip_bottom = self._side_has_sheet(frame, mid_bottom, axis="bottom", page_depth=page_depth, d_to_pix_10mm=d_to_pix_10mm)
        flip_left = self._side_has_sheet(frame, mid_left, axis="left", page_depth=page_depth, d_to_pix_10mm=d_to_pix_10mm)
        flip_right = self._side_has_sheet(frame, mid_right, axis="right", page_depth=page_depth, d_to_pix_10mm=d_to_pix_10mm)

        cv2.line(output, mid_top, mid_bottom, (90, 210, 255), 1)
        cv2.line(output, mid_left, mid_right, (90, 210, 255), 1)
        cv2.rectangle(output, mid_left, mid_right, (255, 255, 0), 1)

        add_x = abs(int((mid_right[0] - mid_left[0]) / 6))
        add_y = abs(int((mid_top[1] - mid_bottom[1]) / 6))
        area_lr = (
            (mid_left[0] + add_x, mid_top[1] + add_y),
            (mid_right[0] - add_x, mid_bottom[1] - add_y),
        )
        area_tb = (
            (mid_left[0] + add_x * 2, mid_top[1] + add_y),
            (mid_right[0] - add_x * 2, mid_bottom[1] - add_y),
        )
        inner_offset_x = int(round(abs(box_length - box_width) / 2 * d_to_pix_10mm / 10.0))
        centers = {
            "top": mid_top,
            "bottom": mid_bottom,
            "left": (center_x - inner_offset_x, center_y),
            "right": (center_x + inner_offset_x, center_y),
        }
        board = 0
        if flip_top and flip_bottom:
            board = self._detect_flip_board_state(
                frame=frame,
                page_depth=page_depth,
                d_to_pix_10mm=d_to_pix_10mm,
            )
        sheets_in_place = {
            "top": int(flip_top),
            "bottom": int(flip_bottom),
            "left": int(flip_left),
            "right": int(flip_right),
            "board": board,
        }
        return sheets_in_place, area_lr, area_tb, d_to_pix_10mm, centers

    def _side_has_sheet(
        self,
        frame: CameraFrame,
        center: tuple[int, int],
        axis: str,
        page_depth: float,
        d_to_pix_10mm: float,
    ) -> bool:
        """沿旧规则在四侧小区域里判断页片是否在位。"""
        roi = _build_flip_state_roi(
            center=center,
            axis=axis,
            d_to_pix_10mm=d_to_pix_10mm,
            image_shape=frame.depth.shape,
        )
        min_depth = max(page_depth - 200, 1)
        max_depth = page_depth + 130
        if _count_region_valid_depth_points(frame, roi, min_depth=min_depth, max_depth=max_depth) <= 600:
            return False
        mean_depth, std_depth = _region_depth_stats(frame, roi, min_depth=min_depth, max_depth=max_depth)
        if mean_depth is not None:
            return True
        return std_depth is not None and std_depth > (8.0 if axis in {"left", "right"} else 5.0)

    def _detect_flip_board_state(
        self,
        frame: CameraFrame,
        page_depth: float,
        d_to_pix_10mm: float,
    ) -> int:
        """按旧版思路用中心 ROI 深度标准差判断是否存在隔板。"""
        center_x = int(round(frame.intrinsics.ppx))
        center_y = int(round(frame.intrinsics.ppy))
        half_width = max(int(round(d_to_pix_10mm * 5)), 1)
        half_height = max(int(round(d_to_pix_10mm * 7.5)), 1)
        min_x = max(center_x - half_width, 0)
        max_x = min(center_x + half_width + 1, frame.depth.shape[1])
        min_y = max(center_y - half_height, 0)
        max_y = min(center_y + half_height + 1, frame.depth.shape[0])
        roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
        valid = roi[
            (roi >= max(page_depth - 200.0, 1.0))
            & (roi <= page_depth + 600.0)
        ]
        if valid.size < 2:
            logger.debug("🔍 boxFlipPage board_std=invalid")
            return 0
        std = float(np.std(valid, ddof=1))
        logger.debug("🔍 boxFlipPage board_std=%.2f", std)
        return int(std <= 7.0)

    def _refine_flip_payload_with_detector(
        self,
        frame: CameraFrame,
        payload: dict[str, object],
        page_depth: float,
        d_to_pix_10mm: float,
        box_width: int,
        obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
        active_sides: set[str],
    ) -> dict[str, object]:
        """用 fy 模型检测纱锭投影，尽量把左右翻页点移到空区。"""
        if not obstacle_boxes:
            return payload
        center_y = int(round(frame.intrinsics.ppy))
        y_min = max(int(round(center_y - (box_width - 50) / 20.0 * d_to_pix_10mm)), 0)
        y_max = min(int(round(center_y + (box_width - 50) / 20.0 * d_to_pix_10mm)), frame.depth.shape[0] - 1)
        search_width = max(int(round(d_to_pix_10mm * 3)), 6)
        for side_name, direction in (("left", 1), ("right", -1)):
            if side_name not in active_sides:
                continue
            side_points = payload[side_name]
            if not isinstance(side_points, list) or len(side_points) < 3:
                continue
            center_point = side_points[2]
            center_px = int(center_point[3])
            search_region = (
                (center_px, y_min),
                (center_px + search_width, y_max),
            ) if direction == 1 else (
                (center_px - search_width, y_min),
                (center_px, y_max),
            )
            refined_py = self._find_clear_region_center_y(
                search_region=search_region,
                obstacle_boxes=obstacle_boxes,
                target_y=int(center_point[4]),
                min_gap=max(int(round(d_to_pix_10mm * 2)), 8),
            )
            if refined_py is None:
                continue
            refined_points = _build_vertical_flip_points_on_line(
                frame=frame,
                line=(
                    int(side_points[0][3]),
                    int(side_points[0][4]),
                    int(side_points[1][3]),
                    int(side_points[1][4]),
                ),
                center_py=refined_py,
                d_to_pix_10mm=d_to_pix_10mm,
                side=side_name,
            )
            if refined_points is not None:
                payload[side_name] = refined_points
        return payload

    def _refine_flip_payload_with_lines(
        self,
        frame: CameraFrame,
        payload: dict[str, object],
        area_lr: tuple[tuple[int, int], tuple[int, int]],
        area_tb: tuple[tuple[int, int], tuple[int, int]],
        d_to_pix_10mm: float,
        box_length: int,
        box_width: int,
        sheets_in_place: dict[str, int],
        active_sides: set[str],
    ) -> dict[str, object]:
        """只对未翻页页片用页片线修正对应方向点位。"""
        if "left" in active_sides and sheets_in_place.get("left", 1) == 0:
            left_points = self._detect_vertical_flip_points(
                frame=frame,
                area=area_lr,
                d_to_pix_10mm=d_to_pix_10mm,
                box_length=box_length,
                box_width=box_width,
                side="left",
            )
            if left_points is not None:
                payload["left"] = left_points
        if "right" in active_sides and sheets_in_place.get("right", 1) == 0:
            right_points = self._detect_vertical_flip_points(
                frame=frame,
                area=area_lr,
                d_to_pix_10mm=d_to_pix_10mm,
                box_length=box_length,
                box_width=box_width,
                side="right",
            )
            if right_points is not None:
                payload["right"] = right_points
        if "top" in active_sides and sheets_in_place.get("top", 1) == 0:
            top_points = self._detect_horizontal_flip_points(
                frame=frame,
                area=area_tb,
                d_to_pix_10mm=d_to_pix_10mm,
                side="top",
            )
            if top_points is not None:
                payload["top"] = top_points
        if "bottom" in active_sides and sheets_in_place.get("bottom", 1) == 0:
            bottom_points = self._detect_horizontal_flip_points(
                frame=frame,
                area=area_tb,
                d_to_pix_10mm=d_to_pix_10mm,
                side="bottom",
            )
            if bottom_points is not None:
                payload["bottom"] = bottom_points
        return payload

    def _detect_flip_obstacle_boxes(
        self,
        frame: CameraFrame,
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """统一提取 fy 模型障碍框，供翻页点避障与排序复用。"""
        if self._flip_avoid_detector is None:
            return []
        detections = self._flip_avoid_detector.detect(frame.color, mode="all")
        return [
            ((det.x, det.y), (det.x + det.w, det.y + det.h))
            for det in detections
        ]

    def _detect_vertical_flip_points(
        self,
        frame: CameraFrame,
        area: tuple[tuple[int, int], tuple[int, int]],
        d_to_pix_10mm: float,
        box_length: int,
        box_width: int,
        side: str,
    ) -> list[list[float | int]] | None:
        """在左右翻页搜索区里找竖向页片线，生成上下两端和中心点。"""
        roi, min_x, min_y = _extract_roi(frame.color, area)
        if roi.size == 0:
            return None
        roi_h, roi_w = roi.shape[:2]
        add_x = int(round(abs(box_length - box_width) / 2 * d_to_pix_10mm / 10.0))
        expected_x = roi_w / 2 - add_x if side == "left" else roi_w / 2 + add_x
        lines = _detect_hough_lines(roi, orientation="vertical", min_length=max(int(roi_h * 0.55), 1))
        if not lines:
            return None
        center_roi_y = roi_h // 2
        candidate = _select_vertical_flip_line_with_depth(
            frame=frame,
            lines=lines,
            min_x=min_x,
            min_y=min_y,
            roi_w=roi_w,
            center_roi_y=center_roi_y,
            expected_x=expected_x,
            d_to_pix_10mm=d_to_pix_10mm,
            side=side,
        )
        if candidate is None:
            return None
        x1, y1, x2, y2 = candidate
        return _build_vertical_flip_points_on_line(
            frame=frame,
            line=(x1 + min_x, y1 + min_y, x2 + min_x, y2 + min_y),
            center_py=center_roi_y + min_y,
            d_to_pix_10mm=d_to_pix_10mm,
            side=side,
        )

    def _detect_horizontal_flip_points(
        self,
        frame: CameraFrame,
        area: tuple[tuple[int, int], tuple[int, int]],
        d_to_pix_10mm: float,
        side: str,
    ) -> list[list[float | int]] | None:
        """在上下翻页搜索区里按旧版规则找页片线，生成左右两端和中心点。"""
        roi, min_x, min_y = _extract_roi(frame.color, area)
        if roi.size == 0:
            return None
        roi_h, roi_w = roi.shape[:2]
        lines = _detect_hough_lines(roi, orientation="horizontal", min_length=max(int(roi_w * 0.45), 1))
        if not lines:
            return None
        center_roi_x = roi_w // 2
        center_window = max(int(round(d_to_pix_10mm * 4)), 1)
        candidates: list[tuple[int, tuple[int, int, int, int], float, float]] = []
        for x1, y1, x2, y2 in lines:
            center_roi_y = _line_y_at_x(x1, y1, x2, y2, float(center_roi_x))
            if center_roi_y is None:
                continue
            if abs(center_roi_y - roi_h / 2) > center_window:
                continue
            center_px = center_roi_x + min_x
            center_py = int(round(center_roi_y)) + min_y
            top_depth, bottom_depth, top_std, bottom_std = _sample_horizontal_flip_signature(
                frame=frame,
                px=center_px,
                py=center_py,
                d_to_pix_10mm=d_to_pix_10mm,
            )
            if top_depth is None or bottom_depth is None or top_std is None or bottom_std is None:
                continue
            if min(top_std, bottom_std) > 8.0:
                continue
            if side == "top":
                if bottom_depth - top_depth < 5.0:
                    continue
            elif top_depth - bottom_depth < 5.0:
                continue
            candidates.append((center_py, (x1, y1, x2, y2), top_depth, bottom_depth))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=side == "bottom")
        center_py, (x1, y1, x2, y2), top_depth, bottom_depth = candidates[0]
        center_px = center_roi_x + min_x
        add_x = int(round(d_to_pix_10mm * 10))
        left_px = max(center_px - add_x, 0)
        right_px = min(center_px + add_x, frame.color.shape[1] - 1)
        left_py = _line_y_at_x(x1 + min_x, y1 + min_y, x2 + min_x, y2 + min_y, float(left_px))
        right_py = _line_y_at_x(x1 + min_x, y1 + min_y, x2 + min_x, y2 + min_y, float(right_px))
        if left_py is None or right_py is None:
            return None
        left_py = int(round(left_py))
        right_py = int(round(right_py))
        left_depth = _sample_horizontal_flip_endpoint_depth(
            frame=frame,
            px=left_px,
            py=left_py,
            d_to_pix_10mm=d_to_pix_10mm,
            side=side,
        )
        right_depth = _sample_horizontal_flip_endpoint_depth(
            frame=frame,
            px=right_px,
            py=right_py,
            d_to_pix_10mm=d_to_pix_10mm,
            side=side,
        )
        center_depth = top_depth if side == "top" else bottom_depth
        if left_depth is None or right_depth is None or center_depth is None:
            return None
        return [
            _build_xyz_point(frame, left_px, left_py, left_depth),
            _build_xyz_point(frame, right_px, right_py, right_depth),
            _build_xyz_point(frame, center_px, center_py, center_depth),
        ]

    def _find_clear_region_center_y(
        self,
        search_region: tuple[tuple[int, int], tuple[int, int]],
        obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
        target_y: int,
        min_gap: int,
    ) -> int | None:
        """把障碍框投影到 Y 轴，找离目标最近的连续空区。"""
        (_, min_y), (_, max_y) = search_region
        if max_y <= min_y:
            return None
        projection = np.ones(max_y - min_y + 1, dtype=np.uint8)
        for (min_box, max_box) in obstacle_boxes:
            if not _rectangles_intersect(search_region, (min_box, max_box)):
                continue
            start = max(min_box[1], min_y)
            end = min(max_box[1], max_y)
            projection[start - min_y:end - min_y + 1] = 0
        best_center: int | None = None
        best_distance = float("inf")
        gap_start: int | None = None
        for index, value in enumerate(projection):
            if value == 1 and gap_start is None:
                gap_start = index
                continue
            if value == 0 and gap_start is not None:
                gap_length = index - gap_start
                if gap_length >= min_gap:
                    center_y = min_y + (gap_start + index - 1) // 2
                    distance = abs(center_y - target_y)
                    if distance < best_distance:
                        best_distance = distance
                        best_center = center_y
                gap_start = None
        if gap_start is not None:
            gap_length = len(projection) - gap_start
            if gap_length >= min_gap:
                return min_y + (gap_start + len(projection) - 1) // 2
        return best_center

    def _build_flip_side_points(
        self,
        frame: CameraFrame,
        center: np.ndarray,
        page_depth: float,
        horizontal: bool,
        delta: int,
    ) -> list[list[float | int]]:
        """围绕一个翻页中心构造三点，兼容旧协议的三点表达习惯。"""
        cx = int(center[0])
        cy = int(center[1])
        offsets = [(-delta, 0), (delta, 0), (0, 0)] if horizontal else [(0, -delta), (0, delta), (0, 0)]
        points: list[list[float | int]] = []
        for dx, dy in offsets:
            px = int(np.clip(cx + dx, 0, frame.color.shape[1] - 1))
            py = int(np.clip(cy + dy, 0, frame.color.shape[0] - 1))
            depth_mm = _median_depth(
                frame,
                px,
                py,
                radius=35,
                min_depth=max(page_depth - 120, 1),
                max_depth=page_depth + 180,
            )
            if depth_mm is None:
                depth_mm = page_depth
            points.append(_build_xyz_point(frame, px, py, float(depth_mm)))
        return points


def _median_depth(
    frame: CameraFrame,
    px: int,
    py: int,
    radius: int,
    min_depth: float,
    max_depth: float,
) -> float | None:
    """用局部中位数替代单点深度，降低孔洞和噪声影响。"""
    min_x = max(px - radius, 0)
    max_x = min(px + radius + 1, frame.depth.shape[1])
    min_y = max(py - radius, 0)
    max_y = min(py + radius + 1, frame.depth.shape[0])
    roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
    valid = roi[(roi > min_depth) & (roi < max_depth)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _build_xyz_point(
    frame: CameraFrame,
    px: int,
    py: int,
    depth_mm: float,
    angle: float | None = None,
) -> list[float | int]:
    """统一构造带像素坐标的点位输出。"""
    x, y, z = pixel_to_xyz(px=px, py=py, depth_mm=depth_mm, intrinsics=frame.intrinsics)
    point: list[float | int] = [round(x, 1), round(y, 1), round(z, 1), px, py]
    if angle is not None:
        point.append(angle)
    return point


def _sample_box_corner_depth_point(
    frame: CameraFrame,
    px: int,
    py: int,
    center: np.ndarray,
    radius: int,
    min_depth: float,
    max_depth: float,
) -> tuple[int, int, float] | None:
    """角点深度缺失时，向纸箱内部小步回退，避免边缘空洞导致整次识别失败。"""
    depth_mm = _median_depth(frame, px, py, radius=radius, min_depth=min_depth, max_depth=max_depth)
    if depth_mm is not None:
        return px, py, depth_mm

    direction = center.astype(np.float32) - np.array([px, py], dtype=np.float32)
    distance = float(np.hypot(direction[0], direction[1]))
    if distance <= 1.0:
        return None
    unit_direction = direction / distance
    for step in (12.0, 24.0, 36.0, 48.0, 60.0):
        sample_px = int(round(px + unit_direction[0] * step))
        sample_py = int(round(py + unit_direction[1] * step))
        depth_mm = _median_depth(
            frame,
            sample_px,
            sample_py,
            radius=radius,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        if depth_mm is not None:
            return sample_px, sample_py, depth_mm
    return None


def _active_flip_sides(sheets_in_place: dict[str, int]) -> set[str]:
    """按旧版优先级返回当前仍需计算翻页点的侧别。"""
    top_bottom_sides = {
        side_name
        for side_name in ("top", "bottom")
        if int(sheets_in_place.get(side_name, 1)) == 0
    }
    if top_bottom_sides:
        return top_bottom_sides
    return {
        side_name
        for side_name in ("left", "right")
        if int(sheets_in_place.get(side_name, 1)) == 0
    }


def _sort_active_flip_payload_points(
    frame: CameraFrame,
    payload: dict[str, object],
    active_sides: set[str],
    obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
    page_depth: float,
) -> dict[str, object]:
    """只对未翻页侧重排候选点，把最优点放到第一个。"""
    for side_name in active_sides:
        side_points = payload.get(side_name)
        if not isinstance(side_points, list) or len(side_points) < 2:
            continue
        payload[side_name] = _sort_flip_points_by_priority(
            frame=frame,
            side_name=side_name,
            points=side_points,
            obstacle_boxes=obstacle_boxes,
            page_depth=page_depth,
        )
    return payload


def _sort_flip_points_by_priority(
    frame: CameraFrame,
    side_name: str,
    points: list[list[float | int]],
    obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
    page_depth: float,
) -> list[list[float | int]]:
    """候选翻页点先避障，再按两侧深度差和局部高度稳定性排序。"""
    scored_points = []
    for index, point in enumerate(points):
        metrics = _collect_flip_point_priority_metrics(
            frame=frame,
            side_name=side_name,
            point=point,
            obstacle_boxes=obstacle_boxes,
            page_depth=page_depth,
        )
        logger.debug(
            "🔍 boxFlipPage side=%s candidate_index=%s pixel=(%s,%s) blocked=%s "
            "depth_delta=%.3f left_depth=%s right_depth=%s stability=%.3f sort_key=%s",
            side_name,
            index,
            int(point[3]),
            int(point[4]),
            metrics["blocked"],
            float(metrics["depth_delta"]),
            _format_optional_float(metrics["left_depth"]),
            _format_optional_float(metrics["right_depth"]),
            float(metrics["stability"]),
            metrics["sort_key"],
        )
        scored_points.append((metrics["sort_key"], index, point))
    scored_points.sort(key=lambda item: (item[0], item[1]))
    logger.debug(
        "🔍 boxFlipPage side=%s sorted_order=%s",
        side_name,
        [f"{index}->{(int(point[3]), int(point[4]))}" for _, index, point in scored_points],
    )
    return [point for _, _, point in scored_points]


def _flip_point_priority_key(
    frame: CameraFrame,
    side_name: str,
    point: list[float | int],
    obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
    page_depth: float,
) -> tuple[int, float, float]:
    """生成翻页候选点排序键。"""
    metrics = _collect_flip_point_priority_metrics(
        frame=frame,
        side_name=side_name,
        point=point,
        obstacle_boxes=obstacle_boxes,
        page_depth=page_depth,
    )
    return metrics["sort_key"]


def _collect_flip_point_priority_metrics(
    frame: CameraFrame,
    side_name: str,
    point: list[float | int],
    obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
    page_depth: float,
) -> dict[str, object]:
    """收集翻页候选点排序所需的全部指标，便于复用与排障。"""
    px = int(point[3])
    py = int(point[4])
    blocked = int(_point_hits_obstacle_region(px, py, obstacle_boxes))
    depth_delta, left_depth, right_depth = _flip_point_side_depth_delta(
        frame=frame,
        side_name=side_name,
        px=px,
        py=py,
        page_depth=page_depth,
    )
    stability = _local_depth_stability(
        frame=frame,
        px=px,
        py=py,
        page_depth=page_depth,
    )
    return {
        "blocked": blocked,
        "depth_delta": depth_delta,
        "left_depth": left_depth,
        "right_depth": right_depth,
        "stability": stability,
        "sort_key": (blocked, -depth_delta, stability),
    }


def _flip_point_side_depth_delta(
    frame: CameraFrame,
    side_name: str,
    px: int,
    py: int,
    page_depth: float,
) -> tuple[float, float | None, float | None]:
    """计算候选翻页点两侧 15*30mm 区域的深度差，差值越大说明边界越明显。"""
    if side_name not in {"left", "right"}:
        return 0.0, None, None
    depth_mm = max(float(page_depth), 1.0)
    half_width = max(int(round(_project_length_to_pixels(frame, 15.0, depth_mm) / 2.0)), 1)
    half_height = max(int(round(_project_length_to_pixels(frame, 30.0, depth_mm) / 2.0)), 1)
    offset = max(half_width + 2, 2)
    left_roi = (
        (px - offset - half_width, py - half_height),
        (px - offset + half_width, py + half_height),
    )
    right_roi = (
        (px + offset - half_width, py - half_height),
        (px + offset + half_width, py + half_height),
    )
    left_depth, _ = _region_depth_stats(
        frame=frame,
        roi=left_roi,
        min_depth=max(depth_mm - 220.0, 1.0),
        max_depth=depth_mm + 600.0,
    )
    right_depth, _ = _region_depth_stats(
        frame=frame,
        roi=right_roi,
        min_depth=max(depth_mm - 220.0, 1.0),
        max_depth=depth_mm + 600.0,
    )
    if left_depth is None or right_depth is None:
        return 0.0, left_depth, right_depth
    return abs(float(left_depth - right_depth)), left_depth, right_depth


def _format_optional_float(value: object) -> str:
    """统一格式化可选浮点数，便于日志排查空值。"""
    if value is None:
        return "None"
    return f"{float(value):.3f}"


def _point_hits_obstacle_region(
    px: int,
    py: int,
    obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
    margin: int = 12,
) -> bool:
    """判断候选点是否落在障碍框附近。"""
    for (min_box, max_box) in obstacle_boxes:
        if (
            min_box[0] - margin <= px <= max_box[0] + margin
            and min_box[1] - margin <= py <= max_box[1] + margin
        ):
            return True
    return False


def _local_depth_stability(
    frame: CameraFrame,
    px: int,
    py: int,
    page_depth: float,
    radius: int = 18,
) -> float:
    """用局部深度标准差衡量高度稳定性，值越小越稳定。"""
    min_x = max(px - radius, 0)
    max_x = min(px + radius + 1, frame.depth.shape[1])
    min_y = max(py - radius, 0)
    max_y = min(py + radius + 1, frame.depth.shape[0])
    roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
    valid = roi[
        (roi > max(page_depth - 160.0, 1.0))
        & (roi < page_depth + 200.0)
    ]
    if valid.size < 9:
        return float("inf")
    return float(np.std(valid))


def _order_box_points(points: np.ndarray) -> np.ndarray:
    """把矩形四点规范成左上、右上、右下、左下顺序。"""
    points = np.asarray(points, dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    top_left = points[np.argmin(sums)]
    bottom_right = points[np.argmax(sums)]
    top_right = points[np.argmin(diffs)]
    bottom_left = points[np.argmax(diffs)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def _build_box_locate_depth_mask(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """按纸箱主深度做二次切片，尽量把托盘边缘从纸箱轮廓中拆出去。"""
    coarse_mask = np.where((depth > 400) & (depth < 900), 255, 0).astype(np.uint8)
    coarse_mask = cv2.morphologyEx(
        coarse_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18, 8)),
    )
    coarse_mask = cv2.morphologyEx(
        coarse_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (45, 45)),
    )
    coarse_values = depth[(coarse_mask > 0) & (depth > 0)]
    if coarse_values.size == 0:
        return coarse_mask, None

    dominant_depth = int(np.median(coarse_values))
    best_mask = coarse_mask
    best_contour = _largest_external_contour(coarse_mask)
    best_score = float("inf")
    best_area = cv2.contourArea(best_contour) if best_contour is not None else 0.0
    for window in (20, 25, 30, 40, 50):
        sliced_mask = np.where(
            (depth >= dominant_depth - window) & (depth <= dominant_depth + window),
            255,
            0,
        ).astype(np.uint8)
        sliced_mask = cv2.morphologyEx(
            sliced_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18, 8)),
        )
        sliced_mask = cv2.morphologyEx(
            sliced_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
        )
        contour = _largest_external_contour(sliced_mask)
        if contour is None:
            continue
        area = cv2.contourArea(contour)
        if area < 5000:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        # 更紧致的切片更不容易把左侧立边和底部托盘重新并回来。
        score = float(width + height - area / 10000.0)
        if best_contour is None or score < best_score:
            best_mask = sliced_mask
            best_contour = contour
            best_score = score
            best_area = area

    logger.debug(
        "🔍 boxLocate dominant_depth=%s best_contour_area=%.1f coarse_valid_count=%s",
        dominant_depth,
        best_area,
        coarse_values.size,
    )
    return best_mask, best_contour


def _largest_external_contour(mask: np.ndarray) -> np.ndarray | None:
    """返回掩膜中的最大外轮廓，供 boxLocate 深度筛选复用。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _refine_box_corners_from_contour(contour: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """基于轮廓点分别拟合四条边，并用交点重算四个角点。"""
    contour_points = contour.reshape(-1, 2).astype(np.float32)
    if contour_points.shape[0] < 40:
        return None

    refined_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    box = _order_box_points(box)
    for index in range(4):
        start = box[index]
        end = box[(index + 1) % 4]
        edge_points = _collect_edge_points(contour_points, start, end)
        line = _fit_line_from_points(edge_points)
        if line is None:
            return None
        refined_edges.append(line)

    if not _box_locate_edge_angles_are_consistent(refined_edges):
        return None

    refined_points: list[tuple[int, int]] = []
    for index in range(4):
        line_a = refined_edges[index]
        line_b = refined_edges[(index + 3) % 4]
        intersection = _calculate_line_intersection(line_a[0], line_a[1], line_b[0], line_b[1])
        if intersection is None:
            return None
        refined_points.append(intersection)
    return _order_box_points(np.asarray(refined_points, dtype=np.float32))


def _refine_box_corners_from_rgb_lines(color_image: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """当轮廓边线角度不一致时，用 RGB 直线把异常边拉回更可信的位置。"""
    if color_image.size == 0:
        return None
    box = _order_box_points(box)
    height, width = color_image.shape[:2]

    top_roi = _box_locate_edge_search_roi(box[0], box[1], width, height, grow_x=120, grow_y=36)
    right_roi = _box_locate_edge_search_roi(box[1], box[2], width, height, grow_x=96, grow_y=120)
    bottom_roi = _box_locate_edge_search_roi(box[3], box[2], width, height, grow_x=120, grow_y=36)
    left_roi = _box_locate_edge_search_roi(box[0], box[3], width, height, grow_x=96, grow_y=120)

    top_line = _detect_box_locate_rgb_edge_line(color_image, top_roi, orientation="horizontal")
    right_line = _detect_box_locate_rgb_edge_line(color_image, right_roi, orientation="vertical")
    bottom_line = _detect_box_locate_rgb_edge_line(color_image, bottom_roi, orientation="horizontal")
    left_line = _detect_box_locate_rgb_edge_line(color_image, left_roi, orientation="vertical")
    if top_line is None or right_line is None or bottom_line is None or left_line is None:
        return None

    if not _box_locate_edge_angles_are_consistent([top_line, right_line, bottom_line, left_line]):
        return None

    refined_points: list[tuple[int, int]] = []
    refined_lines = [top_line, right_line, bottom_line, left_line]
    for index in range(4):
        intersection = _calculate_line_intersection(
            refined_lines[index][0],
            refined_lines[index][1],
            refined_lines[(index + 3) % 4][0],
            refined_lines[(index + 3) % 4][1],
        )
        if intersection is None:
            return None
        refined_points.append(intersection)
    return _order_box_points(np.asarray(refined_points, dtype=np.float32))


def _box_locate_rgb_line_refine_is_reasonable(
    base_box: np.ndarray,
    rgb_line_box: np.ndarray,
    max_delta_x: float = 24.0,
    max_delta_y: float = 18.0,
) -> bool:
    """RGB 直线救援若相对 depth 轮廓跳变过大，多半是吸到了托盘或背景边。"""
    deltas = np.abs(np.asarray(rgb_line_box, dtype=np.float32) - np.asarray(base_box, dtype=np.float32))
    return float(np.max(deltas[:, 0])) <= max_delta_x and float(np.max(deltas[:, 1])) <= max_delta_y


def _box_locate_rgb_edge_refine_is_reasonable(
    base_box: np.ndarray,
    rgb_edge_box: np.ndarray,
    max_expand_px: float = 8.0,
    max_shrink_px: float = 1.0,
) -> bool:
    """RGB 边缘精修只允许极小幅内收，主要用于微调到更贴边的位置。"""
    base_box = np.asarray(base_box, dtype=np.float32)
    rgb_edge_box = np.asarray(rgb_edge_box, dtype=np.float32)
    deltas = rgb_edge_box - base_box
    # 左上角向右/向下、右下角向左/向上都属于内收；这里只允许 1px 量级。
    shrink_checks = (
        deltas[0][0] > max_shrink_px,
        deltas[1][0] < -max_shrink_px,
        deltas[2][0] < -max_shrink_px,
        deltas[3][0] > max_shrink_px,
        deltas[0][1] > max_shrink_px,
        deltas[1][1] > max_shrink_px,
        deltas[2][1] < -max_shrink_px,
        deltas[3][1] < -max_shrink_px,
    )
    if any(shrink_checks):
        return False
    return float(np.max(np.abs(deltas))) <= max_expand_px


def _box_locate_edge_angles_are_consistent(
    refined_edges: list[tuple[tuple[int, int], tuple[int, int]]],
    max_parallel_gap_deg: float = 3.0,
) -> bool:
    """boxLocate 四条边若对边角度差过大，则说明拟合进了错误边缘。"""
    if len(refined_edges) != 4:
        return False
    angles = [
        math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
        for start, end in refined_edges
    ]
    horizontal_gap = abs(angles[0] - angles[2])
    vertical_gap = abs(abs(angles[1]) - abs(angles[3]))
    return horizontal_gap <= max_parallel_gap_deg and vertical_gap <= max_parallel_gap_deg


def _box_locate_edge_search_roi(
    start: np.ndarray,
    end: np.ndarray,
    image_width: int,
    image_height: int,
    grow_x: int,
    grow_y: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """围绕候选边扩一块 ROI，给 RGB 边线救援使用。"""
    min_x = int(max(min(start[0], end[0]) - grow_x, 0))
    max_x = int(min(max(start[0], end[0]) + grow_x, image_width - 1))
    min_y = int(max(min(start[1], end[1]) - grow_y, 0))
    max_y = int(min(max(start[1], end[1]) + grow_y, image_height - 1))
    return (min_x, min_y), (max_x, max_y)


def _detect_box_locate_rgb_edge_line(
    color_image: np.ndarray,
    roi: tuple[tuple[int, int], tuple[int, int]],
    orientation: str,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """在 boxLocate 候选边附近找最稳定的 RGB 主线。"""
    crop, offset_x, offset_y = _extract_roi(color_image, roi)
    if crop.size == 0:
        return None
    min_length = max(int(min(crop.shape[:2]) * 0.6), 40)
    lines = _detect_hough_lines(crop, orientation=orientation, min_length=min_length)
    if not lines:
        return None
    best = max(lines, key=lambda line: _box_locate_rgb_edge_line_score(line, orientation))
    return (
        (best[0] + offset_x, best[1] + offset_y),
        (best[2] + offset_x, best[3] + offset_y),
    )


def _box_locate_rgb_edge_line_score(line: tuple[int, int, int, int], orientation: str) -> float:
    """优先选择角度更接近理想方向的长线，避免斜边或托盘边抢占结果。"""
    x1, y1, x2, y2 = line
    length = math.hypot(x2 - x1, y2 - y1)
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    if orientation == "vertical":
        angle_error = abs(abs(angle) - 90.0)
    else:
        angle_error = abs(angle)
    return length - angle_error * 40.0


def _merge_box_locate_rgb_refine(base_box: np.ndarray, rgb_box: np.ndarray) -> np.ndarray:
    """深度轮廓主导，RGB 只按角点方向提供有限的边缘补偿。"""
    base_box = np.asarray(base_box, dtype=np.float32)
    rgb_box = np.asarray(rgb_box, dtype=np.float32)
    merged = base_box.copy()
    for index in range(4):
        delta_x = float(np.clip(rgb_box[index][0] - base_box[index][0], -4.0, 4.0))
        delta_y = float(rgb_box[index][1] - base_box[index][1])
        if index in (0, 1):
            delta_y = float(np.clip(delta_y, -8.0, 0.0))
        else:
            delta_y = float(np.clip(delta_y, 0.0, 12.0))
        merged[index][0] = base_box[index][0] + delta_x
        merged[index][1] = base_box[index][1] + delta_y
    if _box_locate_rgb_merge_shrinks_too_much(base_box, merged):
        return base_box
    return merged


def _box_locate_rgb_merge_shrinks_too_much(base_box: np.ndarray, merged_box: np.ndarray) -> bool:
    """若 RGB 融合让外框相对 depth 轮廓明显内收，则拒绝这次融合。"""
    base_box = np.asarray(base_box, dtype=np.float32)
    merged_box = np.asarray(merged_box, dtype=np.float32)
    return (
        merged_box[0][0] - base_box[0][0] < -12.0
        or merged_box[3][0] - base_box[3][0] < -12.0
        or merged_box[1][0] - base_box[1][0] > 12.0
        or merged_box[2][0] - base_box[2][0] > 12.0
        or merged_box[0][1] - base_box[0][1] < -12.0
        or merged_box[1][1] - base_box[1][1] < -12.0
        or merged_box[2][1] - base_box[2][1] > 12.0
        or merged_box[3][1] - base_box[3][1] > 12.0
    )


def _collect_edge_points(
    contour_points: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    """提取靠近单条边界的轮廓点，给直线拟合提供更稳定的样本。"""
    direction = np.asarray(end, dtype=np.float32) - np.asarray(start, dtype=np.float32)
    length = float(np.hypot(direction[0], direction[1]))
    if length <= 1.0:
        return contour_points
    unit_direction = direction / length
    unit_normal = np.array([-unit_direction[1], unit_direction[0]], dtype=np.float32)
    relative = contour_points - np.asarray(start, dtype=np.float32)
    along = relative @ unit_direction
    across = relative @ unit_normal
    band_width = max(length * 0.04, 8.0)
    margin = max(length * 0.12, 10.0)
    mask = (along >= -margin) & (along <= length + margin) & (np.abs(across) <= band_width)
    edge_points = contour_points[mask]
    if edge_points.shape[0] >= 8:
        return edge_points
    return contour_points


def _fit_line_from_points(points: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """用轮廓点拟合直线，返回适合求交的两点形式。"""
    if points.shape[0] < 2:
        return None
    if points.shape[0] == 2:
        p1 = points[0]
        p2 = points[1]
    else:
        vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        line_length = max(float(np.ptp(points[:, 0]) + np.ptp(points[:, 1])), 100.0)
        p1 = np.array([x0 - vx * line_length, y0 - vy * line_length], dtype=np.float32)
        p2 = np.array([x0 + vx * line_length, y0 + vy * line_length], dtype=np.float32)
    return (int(round(float(p1[0]))), int(round(float(p1[1])))), (int(round(float(p2[0]))), int(round(float(p2[1]))))


def _refine_box_corners_from_image_edges(color_image: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """沿旋转矩形四条边的法线方向搜索 RGB 强边缘，修正深度掩膜外扩。"""
    if color_image.size == 0:
        return None
    box = _order_box_points(box)
    gray = cv2.GaussianBlur(cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    center = box.mean(axis=0)

    refined_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for index in range(4):
        start = box[index]
        end = box[(index + 1) % 4]
        refined_edge = _refine_rotated_box_edge_from_image_gradient(
            grad_x=grad_x,
            grad_y=grad_y,
            start=start,
            end=end,
            center=center,
        )
        if refined_edge is None:
            return None
        refined_edges.append(refined_edge)

    refined_points: list[tuple[int, int]] = []
    for index in range(4):
        intersection = _calculate_line_intersection(
            refined_edges[index][0],
            refined_edges[index][1],
            refined_edges[(index + 3) % 4][0],
            refined_edges[(index + 3) % 4][1],
        )
        if intersection is None:
            return None
        refined_points.append(intersection)
    return _order_box_points(np.asarray(refined_points, dtype=np.float32))


def _refine_rotated_box_edge_from_image_gradient(
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    center: np.ndarray,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """沿边法线搜索最强梯度带，把单条旋转边平移到真实视觉边界。"""
    direction = np.asarray(end, dtype=np.float32) - np.asarray(start, dtype=np.float32)
    length = float(np.hypot(direction[0], direction[1]))
    if length <= 20.0:
        return None
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    midpoint = (np.asarray(start, dtype=np.float32) + np.asarray(end, dtype=np.float32)) / 2.0
    if float(np.dot(center - midpoint, normal)) < 0.0:
        normal = -normal

    sample_count = int(np.clip(length / 10.0, 24, 120))
    along_margin = min(max(length * 0.12, 18.0), length * 0.3)
    along_values = np.linspace(along_margin, max(length - along_margin, along_margin), sample_count).astype(np.float32)
    offset_values = np.arange(-12.0, 61.0, 2.0, dtype=np.float32)

    base_points = np.asarray(start, dtype=np.float32)[None, :] + along_values[:, None] * tangent[None, :]
    sample_x = base_points[:, 0:1] + offset_values[None, :] * normal[0]
    sample_y = base_points[:, 1:2] + offset_values[None, :] * normal[1]

    map_x = sample_x.astype(np.float32)
    map_y = sample_y.astype(np.float32)
    sampled_grad_x = cv2.remap(grad_x, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    sampled_grad_y = cv2.remap(grad_y, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    directional_response = np.abs(sampled_grad_x * normal[0] + sampled_grad_y * normal[1])
    if directional_response.size == 0:
        return None

    best_offset = float(offset_values[int(np.argmax(directional_response.mean(axis=0)))])
    shifted_start = np.asarray(start, dtype=np.float32) + normal * best_offset
    shifted_end = np.asarray(end, dtype=np.float32) + normal * best_offset
    return (
        (int(round(float(shifted_start[0]))), int(round(float(shifted_start[1])))),
        (int(round(float(shifted_end[0]))), int(round(float(shifted_end[1])))),
    )


def _line_x_at_y(x1: int, y1: int, x2: int, y2: int, target_y: float) -> float | None:
    """给定直线两点，计算其在指定 y 上的 x。"""
    if y2 == y1:
        return float((x1 + x2) / 2)
    return float(x1 + (target_y - y1) * (x2 - x1) / (y2 - y1))


def _line_y_at_x(x1: int, y1: int, x2: int, y2: int, target_x: float) -> float | None:
    """给定直线两点，计算其在指定 x 上的 y。"""
    if x2 == x1:
        return float((y1 + y2) / 2)
    return float(y1 + (target_x - x1) * (y2 - y1) / (x2 - x1))


def _project_length_to_pixels(frame: CameraFrame, length_mm: float, depth_mm: float) -> float:
    """把毫米长度投影成像素长度。"""
    if depth_mm <= 0:
        return length_mm
    return length_mm * frame.intrinsics.fx / depth_mm


def _extract_roi(
    image: np.ndarray,
    roi: tuple[tuple[int, int], tuple[int, int]],
) -> tuple[np.ndarray, int, int]:
    """裁出指定 ROI，并返回左上角偏移。"""
    (min_x, min_y), (max_x, max_y) = _normalize_roi(roi, image.shape[1], image.shape[0])
    return image[min_y:max_y, min_x:max_x], min_x, min_y


def _calculate_line_intersection(
    segment1_start: tuple[int, int],
    segment1_end: tuple[int, int],
    segment2_start: tuple[int, int],
    segment2_end: tuple[int, int],
) -> tuple[int, int] | None:
    """计算两条直线的交点，沿用旧版切缝端点修正的求交方式。"""
    segment1_vector = np.array(segment1_end, dtype=np.float32) - np.array(segment1_start, dtype=np.float32)
    segment2_vector = np.array(segment2_end, dtype=np.float32) - np.array(segment2_start, dtype=np.float32)
    coefficient_matrix = np.column_stack((segment1_vector, -segment2_vector))
    if np.linalg.det(coefficient_matrix) == 0:
        return None
    parameter = np.linalg.solve(
        coefficient_matrix,
        np.array(segment2_start, dtype=np.float32) - np.array(segment1_start, dtype=np.float32),
    )
    intersection = np.array(segment1_start, dtype=np.float32) + parameter[0] * segment1_vector
    return int(round(float(intersection[0]))), int(round(float(intersection[1])))


def _detect_hough_lines(
    roi: np.ndarray,
    orientation: str,
    min_length: int,
) -> list[tuple[int, int, int, int]]:
    """检测 ROI 内的水平或垂直主线。"""
    enhanced = cv2.convertScaleAbs(roi, alpha=1.8)
    blurred = cv2.GaussianBlur(enhanced, (7, 7), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 20, 80)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        max(int(min(roi.shape[:2]) * 0.3), 1),
        minLineLength=max(min_length, 1),
        maxLineGap=max(int(min(roi.shape[:2]) / 3), 1),
    )
    if lines is None:
        return []
    filtered: list[tuple[int, int, int, int]] = []
    for line in lines:
        x1, y1, x2, y2 = [int(value) for value in line[0]]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if orientation == "vertical" and abs(abs(angle) - 90) <= 8:
            filtered.append((x1, y1, x2, y2))
        if orientation == "horizontal" and abs(angle) <= 12:
            filtered.append((x1, y1, x2, y2))
    return filtered


def _select_cut_seam_line_with_anchor(
    lines: np.ndarray,
    edges_full: np.ndarray,
    roi_min_y: int,
    roi_mid_y: float,
    image_width: int,
    box_lr: int,
    color_image: np.ndarray | None = None,
) -> tuple[int, int, int, int] | None:
    """选择切缝主线，综合长度、中心位置、端点锚点和 RGB 暗缝证据。"""
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    dark_score_image = _build_cut_seam_dark_score_image(color_image)
    for line in lines:
        x1, y1, x2, y2 = [int(value) for value in line[0]]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(angle) > 25:
            continue
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        length = math.hypot(x2 - x1, y2 - y1)
        center_penalty = abs(((y1 + y2) / 2) - roi_mid_y) * 4
        global_line = (x1, y1 + roi_min_y, x2, y2 + roi_min_y)
        score = length - center_penalty
        if box_lr == 1:
            anchor_score = _score_cut_seam_endpoint_anchor(
                edges=edges_full,
                line=global_line,
                prefer_left=False,
                image_width=image_width,
            )
            score += anchor_score
        elif box_lr == 0:
            anchor_score = _score_cut_seam_endpoint_anchor(
                edges=edges_full,
                line=global_line,
                prefer_left=True,
                image_width=image_width,
            )
            score += anchor_score
        else:
            anchor_score = 0.0
        if anchor_score > 0.0:
            score += _score_cut_seam_dark_line(dark_score_image, global_line)
        candidates.append((score, global_line))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _build_cut_seam_dark_score_image(color_image: np.ndarray | None) -> np.ndarray | None:
    """生成用于暗缝评分的亮度图。"""
    if color_image is None or color_image.size == 0:
        return None
    if color_image.ndim == 3:
        value_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)[:, :, 2]
    else:
        value_image = color_image.astype(np.uint8, copy=False)
    # CLAHE 只用于候选评分，降低局部高光和纸板阴影对暗缝对比的影响。
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(value_image)


def _score_cut_seam_dark_line(value_image: np.ndarray | None, line: tuple[int, int, int, int]) -> float:
    """根据 RGB 沿线暗度和上下邻域对比，判断候选线是否像真实切缝。"""
    if value_image is None or value_image.size == 0:
        return 0.0
    height, width = value_image.shape[:2]
    x1, y1, x2, y2 = line
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return 0.0

    # 约 4 像素取一个样本，限制上下界是为了兼顾长线稳定性和单帧计算量。
    sample_count = int(np.clip(length / 4.0, 80, 240))
    xs = np.linspace(x1, x2, sample_count)
    ys = np.linspace(y1, y2, sample_count)
    contrasts: list[float] = []
    dark_count = 0
    for px, py in zip(xs, ys):
        x = int(round(float(px)))
        y = int(round(float(py)))
        # 上下 5~10 像素避开线宽本身，取两侧纸板/胶带作为局部背景。
        if not (1 <= x < width - 1 and 10 <= y < height - 10):
            continue
        center = float(np.median(value_image[y - 1 : y + 2, x - 1 : x + 2]))
        above = float(np.median(value_image[y - 10 : y - 5, x - 1 : x + 2]))
        below = float(np.median(value_image[y + 5 : y + 11, x - 1 : x + 2]))
        two_side_contrast = min(max(0.0, above - center), max(0.0, below - center))
        contrasts.append(two_side_contrast)
        if center <= 135.0 and two_side_contrast >= 18.0:
            dark_count += 1
    if not contrasts:
        return 0.0

    contrast_mean = float(np.mean(contrasts))
    dark_ratio = dark_count / len(contrasts)
    return min(350.0, contrast_mean * 4.0 + dark_ratio * 300.0)


def _score_cut_seam_endpoint_anchor(
    edges: np.ndarray,
    line: tuple[int, int, int, int],
    prefer_left: bool,
    image_width: int,
) -> float:
    """按端点附近竖向边缘交点评分，避免更长的胶带边缘压过真实端点。"""
    x1, y1, x2, y2 = line
    endpoint_x = x1 if prefer_left else x2
    endpoint_y = y1 if prefer_left else y2
    if prefer_left:
        if endpoint_x > image_width * 0.45:
            return -500.0
    elif endpoint_x < image_width * 0.55:
        return -500.0

    anchor_x = _find_cut_seam_endpoint_anchor_x(
        edges=edges,
        endpoint_x=endpoint_x,
        endpoint_y=endpoint_y,
    )
    if anchor_x is None:
        return -250.0
    endpoint_error = abs(endpoint_x - anchor_x)
    side_bonus = (image_width - anchor_x) * 0.05 if prefer_left else anchor_x * 0.05
    return 700.0 - endpoint_error * 8.0 + side_bonus


def _find_cut_seam_endpoint_anchor_x(
    edges: np.ndarray,
    endpoint_x: int,
    endpoint_y: int,
) -> int | None:
    """在候选端点附近寻找竖向结构的 x 坐标作为端点锚点。"""
    height, width = edges.shape[:2]
    half_width = 150
    min_x = max(endpoint_x - half_width, 0)
    max_x = min(endpoint_x + half_width + 1, width)
    min_y = max(endpoint_y - 220, 0)
    max_y = min(endpoint_y + 221, height)
    if max_x - min_x < 3 or max_y - min_y < 20:
        return None
    roi = edges[min_y:max_y, min_x:max_x]
    lines = cv2.HoughLinesP(
        roi,
        1,
        np.pi / 180,
        max(int(roi.shape[0] / 5), 10),
        minLineLength=max(int(roi.shape[0] / 5), 20),
        maxLineGap=max(int(roi.shape[0] / 3), 20),
    )
    if lines is None:
        return None

    best_x: int | None = None
    best_score = float("-inf")
    for line in lines:
        x1, y1, x2, y2 = [int(value) for value in line[0]]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(abs(angle) - 90.0) > 15.0:
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        x_mid = int(round((x1 + x2) / 2)) + min_x
        score = length - abs(x_mid - endpoint_x) * 0.5
        if score > best_score:
            best_score = score
            best_x = x_mid
    return best_x


def _fit_cut_seam_line_ransac(
    edges: np.ndarray,
    seed_line: tuple[int, int, int, int],
    start_x: int,
    end_x: int,
) -> tuple[float, float] | None:
    """在候选线附近用 RANSAC 拟合最终切缝线，降低局部离群边缘影响。"""
    x1, y1, x2, y2 = seed_line
    if end_x <= start_x or x2 == x1:
        return None
    seed_slope = (y2 - y1) / (x2 - x1)
    seed_intercept = y1 - seed_slope * x1
    min_x = max(min(start_x, end_x), 0)
    max_x = min(max(start_x, end_x), edges.shape[1] - 1)
    ys, xs = np.nonzero(edges[:, min_x : max_x + 1])
    if xs.size < 8:
        return None
    xs = xs.astype(np.float32) + min_x
    ys = ys.astype(np.float32)
    expected_y = seed_slope * xs + seed_intercept
    nearby_mask = np.abs(ys - expected_y) <= 12.0
    xs = xs[nearby_mask]
    ys = ys[nearby_mask]
    if xs.size < 8:
        return None

    best_mask: np.ndarray | None = None
    best_count = 0
    rng = random.Random(7)
    indices = list(range(xs.size))
    iterations = min(120, max(xs.size * 2, 20))
    for _ in range(iterations):
        idx1, idx2 = rng.sample(indices, 2)
        if xs[idx1] == xs[idx2]:
            continue
        slope = float((ys[idx2] - ys[idx1]) / (xs[idx2] - xs[idx1]))
        if abs(math.degrees(math.atan(slope))) > 25.0:
            continue
        intercept = float(ys[idx1] - slope * xs[idx1])
        distances = np.abs(ys - (slope * xs + intercept))
        inlier_mask = distances <= 3.0
        inlier_count = int(np.count_nonzero(inlier_mask))
        if inlier_count > best_count:
            best_count = inlier_count
            best_mask = inlier_mask
    if best_mask is None or best_count < 8:
        return None

    fit_x = xs[best_mask]
    fit_y = ys[best_mask]
    slope, intercept = np.polyfit(fit_x, fit_y, 1)
    return float(slope), float(intercept)


def _refine_cut_seam_endpoint_with_vertical_edges(
    edges: np.ndarray,
    start_x: int,
    line_angle: float,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    seam_y: int,
    prefer_left: bool,
) -> tuple[int, int] | None:
    """在候选端点附近按旧版思路查找上下竖线交点，修正切缝端点。"""
    strip_half_width = 100
    height, width = edges.shape[:2]
    seam_y = int(np.clip(seam_y, 0, height - 1))
    min_x = max(start_x - strip_half_width, 0)
    max_x = min(start_x + strip_half_width, width)
    if max_x - min_x < 2 or seam_y <= 0 or seam_y >= height:
        return None

    top_x = _find_cut_seam_vertical_intersection(
        edges=edges[0:seam_y, min_x:max_x],
        x_offset=min_x,
        y_offset=0,
        line_angle=line_angle,
        seam_start=(x1, y1),
        seam_end=(x2, y2),
    )
    bottom_x = _find_cut_seam_vertical_intersection(
        edges=edges[seam_y:height, min_x:max_x],
        x_offset=min_x,
        y_offset=seam_y,
        line_angle=line_angle,
        seam_start=(x1, y1),
        seam_end=(x2, y2),
    )
    if top_x is None or bottom_x is None:
        return None

    refined_x = min(top_x, bottom_x) if prefer_left else max(top_x, bottom_x)
    refined_y = _line_y_at_x(x1, y1, x2, y2, float(refined_x))
    if refined_y is None:
        return None
    return refined_x, int(round(refined_y))


def _find_cut_seam_vertical_intersection(
    edges: np.ndarray,
    x_offset: int,
    y_offset: int,
    line_angle: float,
    seam_start: tuple[int, int],
    seam_end: tuple[int, int],
) -> int | None:
    """在局部竖向边缘里找最长候选线，并返回与切缝主线的交点 x。"""
    if edges.size == 0:
        return None
    strip_height = edges.shape[0]
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        max(int(strip_height / 4), 1),
        minLineLength=0,
        maxLineGap=max(strip_height, 1),
    )
    if lines is None:
        return None

    best_line: tuple[int, int, int, int] | None = None
    best_length = 0.0
    for line in lines:
        tx1, ty1, tx2, ty2 = [int(value) for value in line[0]]
        candidate_angle = math.degrees(math.atan2(ty2 - ty1, tx2 - tx1))
        if abs(abs(candidate_angle - line_angle) - 90.0) > 10.0:
            continue
        length = math.hypot(tx2 - tx1, ty2 - ty1)
        if length > best_length:
            best_length = length
            best_line = (tx1, ty1, tx2, ty2)
    if best_line is None:
        return None

    intersection = _calculate_line_intersection(
        (best_line[0] + x_offset, best_line[1] + y_offset),
        (best_line[2] + x_offset, best_line[3] + y_offset),
        seam_start,
        seam_end,
    )
    if intersection is None:
        return None
    return int(intersection[0])


def _select_vertical_flip_line_with_depth(
    frame: CameraFrame,
    lines: list[tuple[int, int, int, int]],
    min_x: int,
    min_y: int,
    roi_w: int,
    center_roi_y: int,
    expected_x: float,
    d_to_pix_10mm: float,
    side: str,
) -> tuple[int, int, int, int] | None:
    """按旧版左右翻页逻辑，用线两侧高度差筛选真实页片边线。"""
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    diff_h = 3.0
    for x1, y1, x2, y2 in lines:
        center_roi_x = _line_x_at_y(x1, y1, x2, y2, float(center_roi_y))
        if center_roi_x is None:
            continue
        if abs(center_roi_x - expected_x) > d_to_pix_10mm * 3:
            continue
        if side == "left":
            if center_roi_x >= roi_w / 2 - d_to_pix_10mm * 3 or center_roi_x <= d_to_pix_10mm:
                continue
        else:
            if center_roi_x <= roi_w / 2 + d_to_pix_10mm * 3 or center_roi_x >= roi_w - d_to_pix_10mm:
                continue

        center_px = int(round(center_roi_x + min_x))
        center_py = int(round(center_roi_y + min_y))
        left_depth, right_depth, left_std, right_std = _sample_vertical_flip_signature(
            frame=frame,
            px=center_px,
            py=center_py,
            d_to_pix_10mm=d_to_pix_10mm,
        )
        if left_depth is None or right_depth is None or left_std is None or right_std is None:
            continue
        if min(left_std, right_std) > 9.0:
            continue
        if side == "left":
            if right_depth - left_depth <= diff_h:
                continue
        elif left_depth - right_depth <= diff_h:
            continue

        length = math.hypot(x2 - x1, y2 - y1)
        score = abs(center_roi_x - expected_x) - length * 0.02
        candidates.append((score, (x1, y1, x2, y2)))

    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _build_vertical_flip_points_on_line(
    frame: CameraFrame,
    line: tuple[int, int, int, int],
    center_py: int,
    d_to_pix_10mm: float,
    side: str,
) -> list[list[float | int]] | None:
    """沿已识别页片边线生成上下端点和中心点，避免回退成固定竖直点。"""
    x1, y1, x2, y2 = line
    add_y = int(round(d_to_pix_10mm * 10))
    top_py = max(center_py - add_y, 0)
    bottom_py = min(center_py + add_y, frame.color.shape[0] - 1)
    top_px = _line_x_at_y(x1, y1, x2, y2, float(top_py))
    center_px = _line_x_at_y(x1, y1, x2, y2, float(center_py))
    bottom_px = _line_x_at_y(x1, y1, x2, y2, float(bottom_py))
    if top_px is None or center_px is None or bottom_px is None:
        return None

    point_specs = [
        (int(round(top_px)), top_py),
        (int(round(bottom_px)), bottom_py),
        (int(round(center_px)), center_py),
    ]
    points: list[list[float | int]] = []
    for px, py in point_specs:
        depth_mm = _sample_vertical_flip_side_depth(
            frame=frame,
            px=px,
            py=py,
            d_to_pix_10mm=d_to_pix_10mm,
            side=side,
        )
        if depth_mm is None:
            depth_mm = _median_depth(frame, px, py, radius=30, min_depth=600, max_depth=1300)
        if depth_mm is None:
            return None
        points.append(_build_xyz_point(frame, px, py, depth_mm))
    return points


def _sample_vertical_flip_signature(
    frame: CameraFrame,
    px: int,
    py: int,
    d_to_pix_10mm: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """复刻旧版左右页片线判别，在候选线左右两侧取深度特征。"""
    left_depth, left_std = _region_depth_stats(
        frame,
        (
            (int(px - d_to_pix_10mm * 2), int(py - d_to_pix_10mm * 7)),
            (int(px - d_to_pix_10mm * 0.5), int(py + d_to_pix_10mm * 7)),
        ),
        min_depth=600.0,
        max_depth=1400.0,
    )
    right_depth, right_std = _region_depth_stats(
        frame,
        (
            (int(px + d_to_pix_10mm * 0.5), int(py - d_to_pix_10mm * 7)),
            (int(px + d_to_pix_10mm * 2), int(py + d_to_pix_10mm * 7)),
        ),
        min_depth=600.0,
        max_depth=1400.0,
    )
    return left_depth, right_depth, left_std, right_std


def _sample_vertical_flip_side_depth(
    frame: CameraFrame,
    px: int,
    py: int,
    d_to_pix_10mm: float,
    side: str,
) -> float | None:
    """按页片方向只从页片一侧取深度，减少取到箱内背景的概率。"""
    half_height = int(round(d_to_pix_10mm * 2))
    if side == "left":
        roi = (
            (int(px - d_to_pix_10mm * 2), py - half_height),
            (int(px - d_to_pix_10mm * 0.5), py + half_height),
        )
    else:
        roi = (
            (int(px + d_to_pix_10mm * 0.5), py - half_height),
            (int(px + d_to_pix_10mm * 2), py + half_height),
        )
    depth_mm, _ = _region_depth_stats(frame, roi, min_depth=600.0, max_depth=1300.0)
    return depth_mm


def _sample_horizontal_flip_signature(
    frame: CameraFrame,
    px: int,
    py: int,
    d_to_pix_10mm: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """复刻旧版上下翻页判线特征，比较候选线两侧的高度差与稳定性。"""
    half_width = max(int(round(d_to_pix_10mm * 5)), 1)
    half_height = max(int(round(d_to_pix_10mm * 0.8)), 1)
    offset_y = max(int(round(d_to_pix_10mm)), 1)
    top_roi = (
        (px - half_width, py - offset_y - half_height),
        (px + half_width, py - offset_y + half_height),
    )
    bottom_roi = (
        (px - half_width, py + offset_y - half_height),
        (px + half_width, py + offset_y + half_height),
    )
    top_depth, top_std = _region_depth_stats(frame, top_roi, min_depth=600.0, max_depth=1400.0)
    bottom_depth, bottom_std = _region_depth_stats(frame, bottom_roi, min_depth=600.0, max_depth=1400.0)
    return top_depth, bottom_depth, top_std, bottom_std


def _sample_horizontal_flip_endpoint_depth(
    frame: CameraFrame,
    px: int,
    py: int,
    d_to_pix_10mm: float,
    side: str,
) -> float | None:
    """按旧版上下方向分别取端点附近 ROI 深度，避免取到页片另一侧。"""
    half_width = max(int(round(d_to_pix_10mm * 2)), 1)
    far_offset = max(int(round(d_to_pix_10mm * 2)), 1)
    near_offset = max(int(round(d_to_pix_10mm * 0.5)), 1)
    if side == "top":
        roi = (
            (px - half_width, py - far_offset),
            (px + half_width, py - near_offset),
        )
    else:
        roi = (
            (px - half_width, py + near_offset),
            (px + half_width, py + far_offset),
        )
    depth_mm, _ = _region_depth_stats(frame, roi, min_depth=600.0, max_depth=1300.0)
    return depth_mm


def _build_flip_state_centers(
    center: tuple[int, int],
    box_length: int,
    box_width: int,
    d_to_pix_10mm: float,
) -> dict[str, tuple[int, int]]:
    """统一生成四侧页片状态判定中心，保证结果图与真实判定 ROI 一致。"""
    center_x, center_y = center
    d_to_pix_100mm = d_to_pix_10mm * 10.0
    return {
        "top": (center_x, int(round(center_y - box_width / 2 * d_to_pix_100mm / 100.0))),
        "bottom": (center_x, int(round(center_y + box_width / 2 * d_to_pix_100mm / 100.0))),
        "left": (int(round(center_x - box_length / 2 * d_to_pix_100mm / 100.0)), center_y),
        "right": (int(round(center_x + box_length / 2 * d_to_pix_100mm / 100.0)), center_y),
    }


def _build_flip_state_roi(
    center: tuple[int, int],
    axis: str,
    d_to_pix_10mm: float,
    image_shape: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """统一构造四侧翻页状态判断 ROI，保证判断和结果图展示一致。"""
    px, py = center
    image_height, image_width = image_shape
    if axis == "top":
        roi = (
            (int(px - d_to_pix_10mm * 15), int(py - d_to_pix_10mm * 8)),
            (int(px + d_to_pix_10mm * 15), int(py - d_to_pix_10mm * 4)),
        )
    elif axis == "bottom":
        roi = (
            (int(px - d_to_pix_10mm * 20), int(py + d_to_pix_10mm * 3)),
            (int(px + d_to_pix_10mm * 20), int(py + d_to_pix_10mm * 8)),
        )
    elif axis == "left":
        roi = (
            (int(px - d_to_pix_10mm * 8), int(py - d_to_pix_10mm * 10)),
            (int(px - d_to_pix_10mm * 4), int(py + d_to_pix_10mm * 10)),
        )
    else:
        roi = (
            (int(px + d_to_pix_10mm * 4), int(py - d_to_pix_10mm * 10)),
            (int(px + d_to_pix_10mm * 8), int(py + d_to_pix_10mm * 10)),
    )
    return _normalize_roi(roi, image_width, image_height)


def _build_flip_state_fallback_regions(
    center: tuple[int, int],
    box_length: int,
    box_width: int,
    d_to_pix_10mm: float,
    image_shape: tuple[int, int],
) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    """按纸箱几何构造四侧页片兜底区域，供 fy 障碍框纠偏复用。"""
    center_x, center_y = center
    d_to_pix_100mm = d_to_pix_10mm * 10.0
    half_length_px = box_length / 2 * d_to_pix_100mm / 100.0
    half_width_px = box_width / 2 * d_to_pix_100mm / 100.0
    left_x = int(round(center_x - half_length_px))
    right_x = int(round(center_x + half_length_px))
    top_y = int(round(center_y - half_width_px))
    bottom_y = int(round(center_y + half_width_px))
    half_page_width_px = max(int(round(box_width / 2 * d_to_pix_100mm / 100.0)), 1)
    horizontal_inner_shrink_px = int(round(d_to_pix_10mm * 2.0))
    vertical_inner_shrink_px = int(round(d_to_pix_10mm * 3.0))
    return {
        "top": _normalize_roi(((left_x, top_y), (right_x, center_y - horizontal_inner_shrink_px)), image_shape[1], image_shape[0]),
        "bottom": _normalize_roi(((left_x, center_y + horizontal_inner_shrink_px), (right_x, bottom_y)), image_shape[1], image_shape[0]),
        "left": _normalize_roi(((left_x, top_y), (left_x + half_page_width_px - vertical_inner_shrink_px, bottom_y)), image_shape[1], image_shape[0]),
        "right": _normalize_roi(((right_x - half_page_width_px + vertical_inner_shrink_px, top_y), (right_x, bottom_y)), image_shape[1], image_shape[0]),
    }


def _fill_rect(
    image: np.ndarray,
    roi: tuple[tuple[int, int], tuple[int, int]],
    color: tuple[int, int, int],
    alpha: float = 0.35,
) -> None:
    """用半透明色填充矩形内部，便于结果图直接区分在位页片。"""
    (x1, y1), (x2, y2) = roi
    if x2 - x1 <= 2 or y2 - y1 <= 2:
        return
    fill_region = image[y1 + 1:y2, x1 + 1:x2]
    overlay = np.full_like(fill_region, color, dtype=np.uint8)
    image[y1 + 1:y2, x1 + 1:x2] = cv2.addWeighted(overlay, alpha, fill_region, 1.0 - alpha, 0.0)


def _apply_flip_state_fallback_from_obstacles(
    sheets_in_place: dict[str, int],
    obstacle_boxes: list[tuple[tuple[int, int], tuple[int, int]]],
    center: tuple[int, int],
    box_length: int,
    box_width: int,
    d_to_pix_10mm: float,
    image_shape: tuple[int, int],
) -> dict[str, int]:
    """仅在侧边当前判为未翻页时，用 fy 障碍框把状态兜底纠正为已翻页。"""
    corrected = dict(sheets_in_place)
    if not obstacle_boxes:
        return corrected
    fallback_regions = _build_flip_state_fallback_regions(
        center=center,
        box_length=box_length,
        box_width=box_width,
        d_to_pix_10mm=d_to_pix_10mm,
        image_shape=image_shape,
    )
    for side_name, region in fallback_regions.items():
        if int(corrected.get(side_name, 0)) != 0:
            continue
        if any(_rectangles_intersect(region, obstacle_box) for obstacle_box in obstacle_boxes):
            corrected[side_name] = 1
    return corrected


def _region_depth_stats(
    frame: CameraFrame,
    roi: tuple[tuple[int, int], tuple[int, int]],
    min_depth: float,
    max_depth: float,
) -> tuple[float | None, float | None]:
    """返回 ROI 深度均值与标准差，兼容旧代码按分位截断的统计方式。"""
    (x1, y1), (x2, y2) = _normalize_roi(roi, frame.depth.shape[1], frame.depth.shape[0])
    if x2 <= x1 or y2 <= y1:
        return None, None
    depth_roi = frame.depth[y1:y2, x1:x2].astype(np.float32)
    valid = depth_roi[(depth_roi > min_depth) & (depth_roi < max_depth)]
    if valid.size == 0:
        return None, None
    sorted_depths = np.sort(valid)
    start_index = int(sorted_depths.size * 0.10)
    end_index = int(sorted_depths.size * 0.30)
    clipped = sorted_depths[start_index:end_index] if end_index > start_index else sorted_depths
    if clipped.size == 0:
        return None, None
    return float(np.mean(clipped)), float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0


def _cut_seam_sample_radius(start_x: int, end_x: int) -> int:
    """按切缝长度计算单个采样点的局部深度半径。"""
    if end_x == start_x:
        return 40
    return max(int(min(abs(end_x - start_x) / 19 / 4, 100)), 40)


def _find_cut_seam_depth_supported_endpoint(
    frame: CameraFrame,
    slope: float,
    intercept: float,
    endpoint_x: int,
    opposite_x: int,
    sample_radius: int,
    min_depth: float,
    max_depth: float,
) -> int | None:
    """端点落入深度空洞时，沿切缝向纸箱内部寻找可稳定采样的位置。"""
    direction = 1 if opposite_x >= endpoint_x else -1
    width = frame.depth.shape[1]
    endpoint_x = int(np.clip(endpoint_x, 0, width - 1))
    opposite_x = int(np.clip(opposite_x, 0, width - 1))
    if endpoint_x == opposite_x:
        return endpoint_x if _has_cut_seam_depth_support(
            frame=frame,
            px=endpoint_x,
            py=int(round(slope * endpoint_x + intercept)),
            sample_radius=sample_radius,
            min_depth=min_depth,
            max_depth=max_depth,
        ) else None

    # 端点修正可能贴到破损胶带或纸箱外侧，按小步长回退能保留尽量长的有效切缝。
    step = max(sample_radius // 4, 8)
    for candidate_x in range(endpoint_x, opposite_x + direction, direction * step):
        candidate_x = int(np.clip(candidate_x, 0, width - 1))
        candidate_y = int(round(slope * candidate_x + intercept))
        if _has_cut_seam_depth_support(
            frame=frame,
            px=candidate_x,
            py=candidate_y,
            sample_radius=sample_radius,
            min_depth=min_depth,
            max_depth=max_depth,
        ):
            return candidate_x
    if _has_cut_seam_depth_support(
        frame=frame,
        px=opposite_x,
        py=int(round(slope * opposite_x + intercept)),
        sample_radius=sample_radius,
        min_depth=min_depth,
        max_depth=max_depth,
    ):
        return opposite_x
    return None


def _has_cut_seam_depth_support(
    frame: CameraFrame,
    px: int,
    py: int,
    sample_radius: int,
    min_depth: float,
    max_depth: float,
) -> bool:
    """判断采样点附近是否有足够纸箱深度，避免端点落在深度空洞上。"""
    width = frame.depth.shape[1]
    height = frame.depth.shape[0]
    if not (0 <= px < width and 0 <= py < height):
        return False
    x1 = max(px - sample_radius, 0)
    x2 = min(px + sample_radius + 1, width)
    y1 = max(py - sample_radius, 0)
    y2 = min(py + sample_radius + 1, height)
    if x2 <= x1 or y2 <= y1:
        return False
    depth_roi = frame.depth[y1:y2, x1:x2]
    valid_count = int(np.count_nonzero((depth_roi > min_depth) & (depth_roi < max_depth)))
    # 随机采样最终要求有效点超过 1/4；这里提高到 35%，避免端点刚越过门槛后仍不稳定。
    min_valid_ratio = 0.35
    return valid_count / depth_roi.size >= min_valid_ratio


def _sample_cut_seam_depth_randomized(
    frame: CameraFrame,
    px: int,
    py: int,
    sample_radius: int,
    min_depth: float,
    max_depth: float,
    sample_count: int = 150,
) -> float | None:
    """按旧版思路在采样点附近随机取深度，再用中段均值抑制孔洞和离群值。"""
    valid_depths: list[float] = []
    width = frame.depth.shape[1]
    height = frame.depth.shape[0]
    for _ in range(sample_count):
        bias_x = random.randint(-sample_radius, sample_radius)
        bias_y = random.randint(-sample_radius, sample_radius)
        sample_x = int(np.clip(px + bias_x, 0, width - 1))
        sample_y = int(np.clip(py + bias_y, 0, height - 1))
        depth_mm = float(frame.depth[sample_y, sample_x])
        if max_depth > depth_mm > min_depth:
            valid_depths.append(depth_mm)
    if len(valid_depths) <= sample_count / 4:
        return None

    sorted_depths = np.sort(np.asarray(valid_depths, dtype=np.float32))
    center_index = sorted_depths.size // 2
    half_window = max(sorted_depths.size // 4, 1)
    filtered = sorted_depths[
        max(center_index - half_window, 0):min(center_index + half_window, sorted_depths.size)
    ]
    if filtered.size == 0:
        filtered = sorted_depths
    return float(np.mean(filtered))


def _count_region_valid_depth_points(
    frame: CameraFrame,
    roi: tuple[tuple[int, int], tuple[int, int]],
    min_depth: float,
    max_depth: float,
) -> int:
    """统计 ROI 内落在目标深度范围的有效点数，用于过滤点云过少的误判。"""
    (x1, y1), (x2, y2) = _normalize_roi(roi, frame.depth.shape[1], frame.depth.shape[0])
    if x2 <= x1 or y2 <= y1:
        return 0
    depth_roi = frame.depth[y1:y2, x1:x2].astype(np.float32)
    return int(np.count_nonzero((depth_roi > min_depth) & (depth_roi < max_depth)))


def _normalize_roi(
    roi: tuple[tuple[int, int], tuple[int, int]],
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """把 ROI 规范到图像范围内。"""
    (x1, y1), (x2, y2) = roi
    min_x = max(min(x1, x2), 0)
    max_x = min(max(x1, x2), width)
    min_y = max(min(y1, y2), 0)
    max_y = min(max(y1, y2), height)
    return (min_x, min_y), (max_x, max_y)


def _rectangles_intersect(
    rect_a: tuple[tuple[int, int], tuple[int, int]],
    rect_b: tuple[tuple[int, int], tuple[int, int]],
) -> bool:
    """判断两个矩形是否相交。"""
    (ax1, ay1), (ax2, ay2) = rect_a
    (bx1, by1), (bx2, by2) = rect_b
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _now_text() -> str:
    """返回识别完成时间字符串。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format_elapsed_seconds(elapsed_seconds: float) -> float:
    """耗时保留毫秒精度，避免极快任务显示成 0。"""
    return max(round(elapsed_seconds, 3), 0.001)


def _frame_debug_summary(frame: CameraFrame | None) -> str:
    """返回最后一帧概要，失败日志可据此判断是否取到了有效图像。"""
    if frame is None:
        return "none"
    color_shape = tuple(frame.color.shape) if frame.color is not None else None
    depth_shape = tuple(frame.depth.shape) if frame.depth is not None else None
    return f"color_shape={color_shape},depth_shape={depth_shape},depth_dtype={frame.depth.dtype}"


@lru_cache(maxsize=1)
def _load_flip_detector() -> YoloOnnxDetector | None:
    """加载翻页避障模型，缺失时允许继续走几何路径。"""
    model_path = Path(__file__).resolve().parents[2] / "config" / "fy.onnx"
    try:
        return YoloOnnxDetector(model_path=model_path, aspect_ratio_min=None)
    except Exception as exc:  # pragma: no cover - 环境或模型缺失时保留深度回退
        logger.warning("⚠️ 翻页 YOLO 模型加载失败 path=%s reason=%s", model_path, exc)
        return None
