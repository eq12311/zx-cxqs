"""高度、托盘和放置位识别逻辑。"""

from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Callable

import cv2
import numpy as np

from config.log import logger
from unboxing_vision.camera.frame import CameraFrame, CameraIntrinsics, pixel_to_xyz

from . import process_debug
from .recognition_stability import RecognitionStabilityTracker
from .qrcode import QrCodeRecognizer, select_best_candidate
from .result import QrCandidate, RecognitionResult

PLACEMENT_ADD_D_MM = 30
PLACEMENT_WIDTH_MM = 1050
PLACEMENT_LEFT_HEIGHT_MM = 800
PLACEMENT_RIGHT_HEIGHT_MM = 700
PLACEMENT_DEPTH_MM = 1300
PLACEMENT_HALF_LEFT_CENTER_X_MM = 25
PLACEMENT_HALF_RIGHT_CENTER_X_MM = -25
PLACEMENT_DEFAULT_LR = 1
PLACEMENT_CENTER_Y_MM = -20
PLACEMENT_REGION_COLOR = (0, 255, 255)
PLACEMENT_OCCUPIED_CONTOUR_COLOR = (72, 92, 228)
PLACEMENT_EMPTY_VOLUME_COLOR = (255, 255, 180)
PLACEMENT_CENTER_POINT_COLOR = (255, 0, 255)
DEFAULT_HEIGHT_AREA_LENGTH_MM = 1050
DEFAULT_HEIGHT_AREA_WIDTH_MM = 700
PALLET_DOUBLE_QR_RADIUS_MM = 520.0


class LayoutRecognizer:
    """处理高度、托盘和纱锭放置位识别。"""

    def __init__(self, qr_recognizer: QrCodeRecognizer | None = None) -> None:
        self._qr_recognizer = qr_recognizer if qr_recognizer is not None else QrCodeRecognizer()

    def recognize_height(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        area_length: int = DEFAULT_HEIGHT_AREA_LENGTH_MM,
        area_width: int = DEFAULT_HEIGHT_AREA_WIDTH_MM,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别指定区域的高度。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="height",
            handler=lambda frame: self._detect_height(
                frame,
                area_length=area_length,
                area_width=area_width,
            ),
            fail_message="未检测到有效高度",
        )

    def recognize_pallet(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        qr_id: int = 0,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别托盘中心和角度。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="pallet",
            handler=lambda frame: self._detect_pallet(frame, qr_id=qr_id),
            fail_message="未检测到托盘",
        )

    def recognize_yarn_spindle_placement(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        diameter: int,
        spindle_height: int,
        placement_lr: int = PLACEMENT_DEFAULT_LR,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别可用放置位。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="yarnSpindlePlacement",
            handler=lambda frame: self._detect_yarn_spindle_placement(
                frame,
                diameter=diameter,
                spindle_height=spindle_height,
                placement_lr=placement_lr,
            ),
            fail_message="未检测到可用放置位",
        )

    def build_location_grid(
        self,
        intrinsics: CameraIntrinsics,
        diameter: int,
        add_d: int,
        width_mm: int,
        height_mm: int,
        depth_mm: int,
        center_x_mm: int = 0,
        center_y_mm: int = 0,
    ) -> list[dict[str, int]]:
        """按旧逻辑生成放置位网格和像素投影。"""
        spacing = diameter + add_d
        width_count = (width_mm + add_d) // spacing
        height_count = (height_mm + add_d) // spacing
        start_x_mm = center_x_mm - int(spacing * width_count / 2) + int(spacing / 2)
        start_y_mm = center_y_mm - int(spacing * height_count / 2) + int(spacing / 2)
        pixel_size = max(int(round(spacing * intrinsics.fx / depth_mm)), 12)

        grid: list[dict[str, int]] = []
        for row in range(height_count):
            for col in range(width_count):
                x_mm = start_x_mm + col * spacing
                y_mm = start_y_mm + row * spacing
                px = int(round(x_mm * intrinsics.fx / depth_mm + intrinsics.ppx))
                py = int(round(y_mm * intrinsics.fy / depth_mm + intrinsics.ppy))
                grid.append(
                    {
                        "x": x_mm,
                        "y": y_mm,
                        "z": depth_mm,
                        "px": px,
                        "py": py,
                        "pixel_size": pixel_size,
                    }
                )
        return grid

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
        """统一执行多帧识别。"""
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
                point=progress.merged_point,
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
        """统一构造失败结果。"""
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

    def _detect_height(
        self,
        frame: CameraFrame,
        area_length: int,
        area_width: int,
    ) -> tuple[dict[str, float], np.ndarray] | None:
        """按指定长宽区域计算 5%-10% 分位区间的平均高度。"""
        reference_depth = _estimate_height_reference_depth(frame.depth)
        if reference_depth is None:
            return None
        min_x, min_y, max_x, max_y = _build_height_roi(
            frame=frame,
            area_length=area_length,
            area_width=area_width,
            reference_depth=reference_depth,
        )
        roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
        valid = roi[(roi > 250) & (roi < 2000)]
        if valid.size == 0:
            return None
        sorted_depths = np.sort(valid, axis=None)
        start_index = int(sorted_depths.size * 0.05)
        end_index = int(sorted_depths.size * 0.10)
        if end_index <= start_index:
            start_index = 0
            end_index = min(sorted_depths.size, max(1, math.ceil(sorted_depths.size * 0.10)))
        # 跳过最低 5% 的尖噪声，保留较浅区域的稳定高度估计。
        depth_window = sorted_depths[start_index:end_index]
        if depth_window.size == 0:
            return None
        depth_mm = float(np.mean(depth_window))
        logger.info(
            "🔍 height areaLength=%s areaWidth=%s referenceDepth=%.1f roi=(%s,%s,%s,%s) depth_window_count=%s height_mm=%.1f",
            area_length,
            area_width,
            reference_depth,
            min_x,
            min_y,
            max_x,
            max_y,
            depth_window.size,
            depth_mm,
        )
        output = frame.color.copy()
        cv2.rectangle(output, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)
        cv2.putText(
            output,
            f"height={depth_mm:.1f}mm area={area_length}x{area_width}",
            (40, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("height/roi", output)
        return {"height": round(depth_mm, 1)}, output

    def _detect_pallet(
        self,
        frame: CameraFrame,
        qr_id: int,
    ) -> tuple[dict[str, float | int], np.ndarray] | None:
        """使用两个二维码中心连线识别托盘，旧单码边线算法仅保留不再调用。"""
        candidates = self._qr_recognizer.detect_frame(frame)
        qr_pair = _select_pallet_qr_pair(candidates, expected_id=qr_id)
        if qr_pair is None:
            logger.warning(
                "⚠️ pallet 未命中两个有效二维码候选 qr_id=%s candidate_count=%s",
                qr_id,
                len(candidates),
            )
            return None
        logger.info(
            "🔍 pallet 命中双二维码候选 qr_ids=(%s,%s) centers=((%s,%s),(%s,%s))",
            qr_pair[0].qr_id,
            qr_pair[1].qr_id,
            qr_pair[0].px,
            qr_pair[0].py,
            qr_pair[1].px,
            qr_pair[1].py,
        )
        return self._detect_pallet_from_qr_pair(frame, qr_pair)

    def _select_pallet_qr_candidate(self, frame: CameraFrame, qr_id: int) -> QrCandidate | None:
        """选择托盘任务使用的二维码候选。"""
        return select_best_candidate(self._qr_recognizer.detect_frame(frame), expected_id=qr_id)

    def _detect_pallet_from_qr_pair(
        self,
        frame: CameraFrame,
        qr_pair: tuple[QrCandidate, QrCandidate],
    ) -> tuple[dict[str, float | int], np.ndarray] | None:
        """用两个二维码中心连线方向推算托盘中心。"""
        left, right = qr_pair
        mid_x_mm = (float(left.xyz[0]) + float(right.xyz[0])) / 2.0
        mid_y_mm = (float(left.xyz[1]) + float(right.xyz[1])) / 2.0
        mid_z_mm = (float(left.xyz[2]) + float(right.xyz[2])) / 2.0
        angle = math.degrees(
            math.atan2(
                float(right.xyz[1]) - float(left.xyz[1]),
                float(right.xyz[0]) - float(left.xyz[0]),
            )
        )
        if abs(angle) > 90:
            angle -= math.copysign(180.0, angle)
        center_x_mm, center_y_mm = _to_pallet_center(
            x_mm=mid_x_mm,
            y_mm=mid_y_mm,
            angle_deg=angle,
            radius_mm=PALLET_DOUBLE_QR_RADIUS_MM,
        )
        center_px, center_py = _xyz_to_pixel(
            x_mm=center_x_mm,
            y_mm=center_y_mm,
            z_mm=mid_z_mm,
            intrinsics=frame.intrinsics,
        )
        mid_px = int(round((left.px + right.px) / 2))
        mid_py = int(round((left.py + right.py) / 2))
        output = frame.color.copy()
        for candidate in qr_pair:
            if candidate.corners is not None:
                points = candidate.corners.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(output, [points], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.circle(output, (candidate.px, candidate.py), 5, (0, 255, 0), -1)
        cv2.line(output, (left.px, left.py), (right.px, right.py), (0, 255, 255), 2)
        cv2.circle(output, (mid_px, mid_py), 4, (0, 165, 255), -1)
        cv2.circle(output, (center_px, center_py), 5, (255, 255, 0), -1)
        cv2.putText(
            output,
            f"angle={angle:.1f}",
            (mid_px + 10, max(mid_py - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("pallet/doubleQr", output)
        return {
            "x": round(center_x_mm, 1),
            "y": round(center_y_mm, 1),
            "z": round(mid_z_mm, 1),
            "angle": round(angle, 1),
            "px": center_px,
            "py": center_py,
        }, output

    def _detect_pallet_from_qr_candidate(
        self,
        frame: CameraFrame,
        candidate: QrCandidate,
    ) -> tuple[dict[str, float | int], np.ndarray] | None:
        """复用旧 0x99 思路：二维码定位后，基于边线方向推算托盘中心。"""
        qr_depth = float(candidate.xyz[2])
        if qr_depth <= 0:
            return None
        mask = np.zeros(frame.depth.shape, dtype=np.uint8)
        mask[(frame.depth >= qr_depth - 300) & (frame.depth <= qr_depth + 300)] = 255
        _, binary = cv2.threshold(mask, 25, 255, cv2.THRESH_BINARY)
        edge = cv2.Canny(binary, 50, 70)
        edge = cv2.dilate(edge, np.ones((3, 3), dtype=np.uint8), iterations=1)
        edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        roi_width = 300
        roi_height = min(100, candidate.py)
        min_x = max(candidate.px - roi_width, 0)
        max_x = min(candidate.px + roi_width, frame.color.shape[1])
        min_y = max(candidate.py - roi_height, 0)
        max_y = min(candidate.py + roi_height, frame.color.shape[0])
        roi_edge = edge[min_y:max_y, min_x:max_x]
        process_debug.show_process_image("pallet/edge", roi_edge)
        lines = cv2.HoughLinesP(
            roi_edge,
            1,
            np.pi / 180,
            max(roi_width // 2, 1),
            minLineLength=0,
            maxLineGap=max(roi_width * 2, 1),
        )
        if lines is None:
            return None
        x1, y1, x2, y2 = max(
            (tuple(int(value) for value in line[0]) for line in lines),
            key=lambda item: math.hypot(item[2] - item[0], item[3] - item[1]),
        )
        angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
        if abs(angle) > 90:
            angle -= math.copysign(180.0, angle)
        center_x_mm, center_y_mm = _to_pallet_center(
            x_mm=candidate.xyz[0],
            y_mm=candidate.xyz[1],
            angle_deg=angle,
            radius_mm=500.0,
        )
        center_px, center_py = _xyz_to_pixel(
            x_mm=center_x_mm,
            y_mm=center_y_mm,
            z_mm=qr_depth,
            intrinsics=frame.intrinsics,
        )
        output = frame.color.copy()
        cv2.line(output, (x1 + min_x, y1 + min_y), (x2 + min_x, y2 + min_y), (0, 255, 255), 2)
        cv2.circle(output, (candidate.px, candidate.py), 5, (0, 255, 0), -1)
        cv2.circle(output, (center_px, center_py), 5, (255, 255, 0), -1)
        cv2.putText(
            output,
            f"angle={angle:.1f}",
            (candidate.px + 10, max(candidate.py - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("pallet/qrGuided", output)
        return {
            "x": round(center_x_mm, 1),
            "y": round(center_y_mm, 1),
            "z": round(qr_depth, 1),
            "angle": round(angle, 1),
            "px": center_px,
            "py": center_py,
        }, output

    def _detect_pallet_from_depth_mask(self, frame: CameraFrame) -> tuple[dict[str, float | int], np.ndarray] | None:
        """按旧 0x89 思路回退为深度阈值和最小外接矩形识别。"""
        mask = np.where((frame.depth > 1100) & (frame.depth < 1670), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 10)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50)))
        mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
        process_debug.show_process_image("pallet/depthMask", mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 10000:
            return None

        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect).astype(np.int32)
        px = int(round(rect[0][0]))
        py = int(round(rect[0][1]))
        angle = float(round(rect[2], 1))
        x_mm, y_mm, _ = pixel_to_xyz(px=px, py=py, depth_mm=1600.0, intrinsics=frame.intrinsics)
        output = frame.color.copy()
        cv2.polylines(output, [box], True, (0, 255, 255), 2)
        cv2.circle(output, (px, py), 5, (255, 255, 0), -1)
        process_debug.show_process_image("pallet/depthResult", output)
        return {
            "x": round(x_mm, 1),
            "y": round(y_mm, 1),
            "z": 1600.0,
            "angle": angle,
            "px": px,
            "py": py,
        }, output

    def _detect_yarn_spindle_placement(
        self,
        frame: CameraFrame,
        diameter: int,
        spindle_height: int,
        placement_lr: int,
    ) -> tuple[dict[str, object], np.ndarray] | None:
        """用投影网格和局部深度统计识别空位。"""
        center_x_mm = _resolve_placement_center_x_mm(placement_lr)
        width_mm, height_mm = _resolve_placement_region_size_mm(placement_lr)
        grid = self.build_location_grid(
            intrinsics=frame.intrinsics,
            diameter=diameter,
            add_d=PLACEMENT_ADD_D_MM,
            width_mm=width_mm,
            height_mm=height_mm,
            depth_mm=PLACEMENT_DEPTH_MM,
            center_x_mm=center_x_mm,
            center_y_mm=PLACEMENT_CENTER_Y_MM,
        )
        if not grid:
            return None

        output = frame.color.copy()
        empty_points = []
        region_bounds = _build_placement_region_bounds(
            intrinsics=frame.intrinsics,
            width_mm=width_mm,
            height_mm=height_mm,
            depth_mm=PLACEMENT_DEPTH_MM,
            center_x_mm=center_x_mm,
            center_y_mm=PLACEMENT_CENTER_Y_MM,
            image_shape=frame.depth.shape,
        )
        occupied_mask = _build_placement_occupied_mask(
            frame.depth,
            min_depth=PLACEMENT_DEPTH_MM - spindle_height - 150,
            max_depth=PLACEMENT_DEPTH_MM - 80,
            region_bounds=region_bounds,
        )
        min_occupied_area = max(int(math.pi * (max(grid[0]["pixel_size"] // 3, 8) ** 2) * 0.25), 40)
        for cell in grid:
            radius = max(cell["pixel_size"] // 3, 8)
            min_x = max(cell["px"] - radius, 0)
            max_x = min(cell["px"] + radius + 1, frame.depth.shape[1])
            min_y = max(cell["py"] - radius, 0)
            max_y = min(cell["py"] + radius + 1, frame.depth.shape[0])
            roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
            occupied_count = int(
                np.count_nonzero(
                    (roi > PLACEMENT_DEPTH_MM - spindle_height - 150)
                    & (roi < PLACEMENT_DEPTH_MM - 80)
                )
            )
            if occupied_count < max(roi.size // 8, 10):
                empty_points.append(
                    [
                        float(cell["x"]),
                        float(cell["y"]),
                        float(cell["z"]),
                        cell["px"],
                        cell["py"],
                    ]
                )
                _draw_placement_empty_volume(
                    output,
                    cell=cell,
                    top_depth_mm=max(cell["z"] - spindle_height, 1),
                    color=PLACEMENT_EMPTY_VOLUME_COLOR,
                    intrinsics=frame.intrinsics,
                    half_size_px=radius,
                )
            else:
                _draw_placement_empty_volume(
                    output,
                    cell=cell,
                    top_depth_mm=max(cell["z"] - spindle_height, 1),
                    color=PLACEMENT_OCCUPIED_CONTOUR_COLOR,
                    intrinsics=frame.intrinsics,
                    half_size_px=radius,
                )
        occupied_contours = _count_placement_occupied_contours(
            occupied_mask=occupied_mask,
            min_area=min_occupied_area,
        )
        cv2.rectangle(
            output,
            (region_bounds[0], region_bounds[1]),
            (region_bounds[2], region_bounds[3]),
            PLACEMENT_REGION_COLOR,
            2,
        )
        _draw_placement_center_points(output, grid)
        logger.info(
            "🔍 yarnSpindlePlacement empty_count=%s total_count=%s occupied_contours=%s area=(%s,%s) center=(%s,%s) region=(%s,%s,%s,%s)",
            len(empty_points),
            len(grid),
            occupied_contours,
            width_mm,
            height_mm,
            center_x_mm,
            PLACEMENT_CENTER_Y_MM,
            region_bounds[0],
            region_bounds[1],
            region_bounds[2],
            region_bounds[3],
        )
        process_debug.show_process_image("yarnSpindlePlacement/occupiedMask", occupied_mask)
        process_debug.show_process_image("yarnSpindlePlacement/grid", output)
        return {
            "diameter": diameter,
            "spindleHeight": spindle_height,
            "spindlesCnt": len(empty_points),
            "points": empty_points,
        }, output


def _now_text() -> str:
    """返回识别完成时间字符串。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format_elapsed_seconds(elapsed_seconds: float) -> float:
    """耗时保留毫秒精度。"""
    return max(round(elapsed_seconds, 3), 0.001)


def _frame_debug_summary(frame: CameraFrame | None) -> str:
    """返回最后一帧概要，失败日志可据此判断是否取到了有效图像。"""
    if frame is None:
        return "none"
    color_shape = tuple(frame.color.shape) if frame.color is not None else None
    depth_shape = tuple(frame.depth.shape) if frame.depth is not None else None
    depth_dtype = frame.depth.dtype if frame.depth is not None else None
    return f"color_shape={color_shape},depth_shape={depth_shape},depth_dtype={depth_dtype}"


def _select_pallet_qr_pair(
    candidates: list[QrCandidate],
    expected_id: int,
) -> tuple[QrCandidate, QrCandidate] | None:
    """选择托盘双二维码；从左到右排序用于固定角度方向。"""
    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate.xyz[2] > 0 and (expected_id == 0 or candidate.qr_id == expected_id)
    ]
    if len(valid_candidates) < 2:
        return None
    valid_candidates.sort(key=lambda candidate: (-candidate.area, candidate.px, candidate.py))
    pair = sorted(valid_candidates[:2], key=lambda candidate: (candidate.px, candidate.py))
    return pair[0], pair[1]


def _to_pallet_center(x_mm: float, y_mm: float, angle_deg: float, radius_mm: float) -> tuple[float, float]:
    """按旧 0x99 规则，用二维码点和边线方向推算托盘中心。"""
    angle = angle_deg + 90.0
    return (
        x_mm + radius_mm * math.cos(math.radians(angle)),
        y_mm + radius_mm * math.sin(math.radians(angle)),
    )


def _xyz_to_pixel(x_mm: float, y_mm: float, z_mm: float, intrinsics: CameraIntrinsics) -> tuple[int, int]:
    """把相机坐标点反投影回像素坐标。"""
    if z_mm == 0:
        return int(round(intrinsics.ppx)), int(round(intrinsics.ppy))
    px = int(round(x_mm * intrinsics.fx / z_mm + intrinsics.ppx))
    py = int(round(y_mm * intrinsics.fy / z_mm + intrinsics.ppy))
    return px, py


def _estimate_height_reference_depth(depth: np.ndarray) -> float | None:
    """使用主点附近的有效深度中位数估计投影距离。"""
    height, width = depth.shape
    min_x = int(width * 0.4)
    max_x = int(width * 0.6)
    min_y = int(height * 0.4)
    max_y = int(height * 0.6)
    roi = depth[min_y:max_y, min_x:max_x].astype(np.float32)
    valid = roi[(roi > 250) & (roi < 2000)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _build_height_roi(
    frame: CameraFrame,
    area_length: int,
    area_width: int,
    reference_depth: float,
) -> tuple[int, int, int, int]:
    """把物理长宽投影到像素，构造以主点为中心的高度识别区域。"""
    width = frame.depth.shape[1]
    height = frame.depth.shape[0]
    center_x = int(round(np.clip(frame.intrinsics.ppx, 0, width - 1)))
    center_y = int(round(np.clip(frame.intrinsics.ppy, 0, height - 1)))
    roi_width_px = _project_mm_to_pixels(area_length, frame.intrinsics.fx, reference_depth)
    roi_height_px = _project_mm_to_pixels(area_width, frame.intrinsics.fy, reference_depth)
    half_width = max(roi_width_px // 2, 1)
    half_height = max(roi_height_px // 2, 1)

    min_x = max(center_x - half_width, 0)
    max_x = min(center_x + half_width, width)
    min_y = max(center_y - half_height, 0)
    max_y = min(center_y + half_height, height)

    if max_x <= min_x:
        max_x = min(min_x + 1, width)
    if max_y <= min_y:
        max_y = min(min_y + 1, height)
    return min_x, min_y, max_x, max_y


def _project_mm_to_pixels(size_mm: int, focal_length: float, depth_mm: float) -> int:
    """根据深度和焦距估算指定物理尺寸在图像中的像素跨度。"""
    safe_size_mm = max(int(size_mm), 1)
    if depth_mm <= 0:
        return safe_size_mm
    return max(int(round(safe_size_mm * focal_length / depth_mm)), 1)


def _resolve_placement_center_x_mm(placement_lr: int) -> int:
    """根据左右半区参数返回放置位区域中心 x。"""
    if int(placement_lr) == 0:
        return PLACEMENT_HALF_LEFT_CENTER_X_MM
    return PLACEMENT_HALF_RIGHT_CENTER_X_MM


def _resolve_placement_region_size_mm(placement_lr: int) -> tuple[int, int]:
    """根据左右半区参数返回放置位检测区域长宽。"""
    if int(placement_lr) == 0:
        return PLACEMENT_WIDTH_MM, PLACEMENT_LEFT_HEIGHT_MM
    return PLACEMENT_WIDTH_MM, PLACEMENT_RIGHT_HEIGHT_MM


def _build_placement_region_bounds(
    intrinsics: CameraIntrinsics,
    width_mm: int,
    height_mm: int,
    depth_mm: int,
    center_x_mm: int,
    center_y_mm: int,
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """根据设定区域参数直接投影整体检测区域。"""
    image_height, image_width = image_shape
    half_width_mm = width_mm / 2.0
    half_height_mm = height_mm / 2.0
    corners = [
        _xyz_to_pixel(center_x_mm - half_width_mm, center_y_mm - half_height_mm, depth_mm, intrinsics),
        _xyz_to_pixel(center_x_mm + half_width_mm, center_y_mm - half_height_mm, depth_mm, intrinsics),
        _xyz_to_pixel(center_x_mm + half_width_mm, center_y_mm + half_height_mm, depth_mm, intrinsics),
        _xyz_to_pixel(center_x_mm - half_width_mm, center_y_mm + half_height_mm, depth_mm, intrinsics),
    ]
    min_x = min(point[0] for point in corners)
    min_y = min(point[1] for point in corners)
    max_x = max(point[0] for point in corners)
    max_y = max(point[1] for point in corners)
    return (
        max(min_x, 0),
        max(min_y, 0),
        min(max_x, image_width - 1),
        min(max_y, image_height - 1),
    )


def _build_placement_occupied_mask(
    depth: np.ndarray,
    min_depth: int,
    max_depth: int,
    region_bounds: tuple[int, int, int, int],
) -> np.ndarray:
    """按深度阈值提取放置区内的已占位纱锭区域。"""
    mask = np.zeros(depth.shape, dtype=np.uint8)
    min_x, min_y, max_x, max_y = region_bounds
    roi = depth[min_y:max_y + 1, min_x:max_x + 1]
    if roi.size == 0:
        return mask
    roi_mask = np.where((roi > min_depth) & (roi < max_depth), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)
    mask[min_y:max_y + 1, min_x:max_x + 1] = roi_mask
    return mask


def _count_placement_occupied_contours(
    occupied_mask: np.ndarray,
    min_area: int,
) -> int:
    """统计有效占位轮廓数量，供日志排障使用。"""
    contours, _ = cv2.findContours(occupied_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(1 for contour in contours if cv2.contourArea(contour) >= min_area)


def _draw_placement_empty_volume(
    output: np.ndarray,
    cell: dict[str, int],
    top_depth_mm: int,
    color: tuple[int, int, int],
    intrinsics: CameraIntrinsics,
    half_size_px: int,
) -> None:
    """把空位绘制成浅色虚线立体框。"""
    bottom_box = np.array(
        [
            (cell["px"] - half_size_px, cell["py"] - half_size_px),
            (cell["px"] + half_size_px, cell["py"] - half_size_px),
            (cell["px"] + half_size_px, cell["py"] + half_size_px),
            (cell["px"] - half_size_px, cell["py"] + half_size_px),
        ],
        dtype=np.int32,
    )
    top_box = np.array(
        [
            _project_pixel_between_depths(
                px=int(point[0]),
                py=int(point[1]),
                from_depth_mm=float(cell["z"]),
                to_depth_mm=float(top_depth_mm),
                intrinsics=intrinsics,
            )
            for point in bottom_box
        ],
        dtype=np.int32,
    )
    _draw_dashed_polyline(output, top_box, color=color, thickness=1)
    _draw_dashed_polyline(output, bottom_box, color=color, thickness=1)
    for top_point, bottom_point in zip(top_box, bottom_box):
        _draw_dashed_line(
            output,
            tuple(int(value) for value in top_point),
            tuple(int(value) for value in bottom_point),
            color=color,
            thickness=1,
        )


def _draw_placement_center_points(output: np.ndarray, grid: list[dict[str, int]]) -> None:
    """绘制每个放置位置的中心点。"""
    for cell in grid:
        cv2.circle(
            output,
            (cell["px"], cell["py"]),
            3,
            PLACEMENT_CENTER_POINT_COLOR,
            -1,
        )


def _project_pixel_between_depths(
    px: int,
    py: int,
    from_depth_mm: float,
    to_depth_mm: float,
    intrinsics: CameraIntrinsics,
) -> tuple[int, int]:
    """把某个像素点从一个深度面投影到另一个深度面。"""
    x_mm, y_mm, _ = pixel_to_xyz(px=px, py=py, depth_mm=from_depth_mm, intrinsics=intrinsics)
    return _xyz_to_pixel(x_mm=x_mm, y_mm=y_mm, z_mm=to_depth_mm, intrinsics=intrinsics)


def _draw_dashed_polyline(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """绘制闭合虚线多边形。"""
    if len(points) < 2:
        return
    for index in range(len(points)):
        start = tuple(int(value) for value in points[index])
        end = tuple(int(value) for value in points[(index + 1) % len(points)])
        _draw_dashed_line(image, start, end, color=color, thickness=thickness)


def _draw_dashed_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash_length: int = 6,
    gap_length: int = 4,
) -> None:
    """绘制简单虚线段。"""
    start_point = np.array(start, dtype=np.float32)
    end_point = np.array(end, dtype=np.float32)
    direction = end_point - start_point
    distance = float(np.linalg.norm(direction))
    if distance <= 0:
        return
    unit = direction / distance
    step = dash_length + gap_length
    progress = 0.0
    while progress < distance:
        dash_start = start_point + unit * progress
        dash_end = start_point + unit * min(progress + dash_length, distance)
        cv2.line(
            image,
            (int(round(dash_start[0])), int(round(dash_start[1]))),
            (int(round(dash_end[0])), int(round(dash_end[1]))),
            color,
            thickness,
        )
        progress += step
