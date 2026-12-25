"""纱锭识别逻辑。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time
from datetime import datetime
from typing import Callable

import cv2
import numpy as np

from config.log import logger
from config.settings import DebugSettings
from unboxing_vision.camera.frame import CameraFrame, pixel_to_xyz

from . import process_debug
from .recognition_stability import RecognitionStabilityTracker
from .onnx_detector import YoloDetection, YoloOnnxDetector
from .result import RecognitionResult

GLOBAL_SPINDLE_ROI_MIN_X = 260
GLOBAL_SPINDLE_ROI_MAX_X = 1020
GLOBAL_SPINDLE_ROI_MIN_Y = 160
GLOBAL_SPINDLE_ROI_MAX_Y = 560
GLOBAL_SPINDLE_DEFAULT_BOX_LENGTH_MM = 670
GLOBAL_SPINDLE_DEFAULT_BOX_WIDTH_MM = 440
GLOBAL_SPINDLE_INFER_DEPTH_MARGIN_MM = 80.0
GLOBAL_SPINDLE_SPACING_TOLERANCE_PX = 1.0
SINGLE_SPINDLE_FALLEN_Z_THRESHOLD_MM = 540.0


class YarnRecognizer:
    """全局纱锭与单个纱锭识别器。"""

    def __init__(
        self,
        global_detector: YoloOnnxDetector | None = None,
        single_detector: YoloOnnxDetector | None = None,
        debug_settings: DebugSettings | None = None,
    ) -> None:
        self._global_detector = global_detector if global_detector is not None else _load_best_detector()
        self._single_detector = single_detector if single_detector is not None else self._global_detector
        self._debug_settings = debug_settings or DebugSettings()

    def recognize_global_yarn_spindle(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        diameter: int,
        inner_d: int,
        spindles_count: int,
        box_length: int = GLOBAL_SPINDLE_DEFAULT_BOX_LENGTH_MM,
        box_width: int = GLOBAL_SPINDLE_DEFAULT_BOX_WIDTH_MM,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别全局纱锭中心点。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="globalYarnSpindle",
            handler=lambda frame: self._detect_global_yarn_spindle(
                frame,
                diameter=diameter,
                inner_d=inner_d,
                spindles_count=spindles_count,
                box_length=box_length,
                box_width=box_width,
            ),
            fail_message="未检测到全局纱锭",
        )

    def recognize_single_yarn_spindle(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        diameter: int,
        inner_d: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """识别单个纱锭中心点。"""
        return self._recognize(
            frame_provider=frame_provider,
            timeout_seconds=timeout_seconds,
            max_frames=max_frames,
            stable_tolerance_mm=stable_tolerance_mm,
            task_name="singleYarnSpindle",
            handler=lambda frame: self._detect_single_yarn_spindle(
                frame,
                diameter=diameter,
                inner_d=inner_d,
            ),
            fail_message="未检测到单个纱锭",
        )

    def _recognize(
        self,
        frame_provider: Callable[[], CameraFrame | None] | None,
        timeout_seconds: float,
        max_frames: int,
        stable_tolerance_mm: float,
        task_name: str,
        handler: Callable[[CameraFrame], tuple[object, np.ndarray] | tuple[object, np.ndarray, int, str] | None],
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
            point, result_image = detected[:2]
            if len(detected) >= 4:
                fault_code = int(detected[2])
                fault_message = str(detected[3])
                return RecognitionResult(
                    result="fail",
                    code=fault_code,
                    point=point,
                    recognized_at=_now_text(),
                    elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
                    result_image=result_image,
                    raw_color=frame.color.copy(),
                    raw_depth=frame.depth.copy(),
                    message=fault_message,
                )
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

    def _detect_global_yarn_spindle(
        self,
        frame: CameraFrame,
        diameter: int,
        inner_d: int,
        spindles_count: int,
        box_length: int,
        box_width: int,
    ) -> tuple[dict[str, object], np.ndarray] | None:
        """先按目标数量评估 YOLO 结果，再按规则决定是否用霍夫圆补缺。"""
        if spindles_count <= 0:
            return None
        reference_depth = _reference_depth(frame, min_depth=700, max_depth=980, default_depth=860.0)
        merge_distance_px = max(_project_radius_pixels(frame, inner_d, reference_depth), 8)
        yolo_candidates = self._detect_global_yarn_spindle_yolo_candidates(
            frame,
            inner_d=inner_d,
            reference_depth=reference_depth,
        )
        process_debug.show_process_image(
            "globalYarnSpindle/yolo",
            _draw_spindle_candidates_preview(frame.color, yolo_candidates, highlight_pixels={(px, py) for px, py, _ in yolo_candidates}),
        )
        if self._global_detector is None:
            hough_candidates = self._detect_global_yarn_spindle_hough_candidates(frame, diameter=diameter, inner_d=inner_d)
            logger.info(
                "🔍 globalYarnSpindle YOLO unavailable, fallback_hough_count=%s expected=%s",
                len(hough_candidates),
                spindles_count,
            )
            process_debug.show_process_image(
                "globalYarnSpindle/hough",
                _draw_spindle_candidates_preview(frame.color, hough_candidates),
            )
            if len(hough_candidates) != spindles_count:
                return None
            return self._build_global_yarn_result(
                frame=frame,
                diameter=diameter,
                inner_d=inner_d,
                box_length=box_length,
                box_width=box_width,
                candidates=hough_candidates,
                yolo_pixels=set(),
            )

        yolo_count = len(yolo_candidates)
        logger.info(
            "🔍 globalYarnSpindle yolo_count=%s expected=%s",
            yolo_count,
            spindles_count,
        )
        if yolo_count == spindles_count:
            return self._build_global_yarn_result(
                frame=frame,
                diameter=diameter,
                inner_d=inner_d,
                box_length=box_length,
                box_width=box_width,
                candidates=yolo_candidates,
                yolo_pixels={(px, py) for px, py, _ in yolo_candidates},
            )

        shortage = spindles_count - yolo_count
        if shortage <= 0 or shortage > 2:
            logger.warning(
                "⚠️ globalYarnSpindle 数量不匹配 yolo_count=%s expected=%s shortage=%s",
                yolo_count,
                spindles_count,
                shortage,
            )
            return None

        hough_candidates = self._detect_global_yarn_spindle_hough_candidates(frame, diameter=diameter, inner_d=inner_d)
        process_debug.show_process_image(
            "globalYarnSpindle/hough",
            _draw_spindle_candidates_preview(frame.color, hough_candidates),
        )
        inferred_candidates: list[tuple[int, int, int]] = []
        merged_candidates = _merge_spindle_candidates(
            primary=yolo_candidates,
            supplemental=hough_candidates,
            merge_distance_px=merge_distance_px,
            limit=spindles_count,
        )
        logger.info(
            "🔍 globalYarnSpindle shortage=%s hough_count=%s merged_count=%s",
            shortage,
            len(hough_candidates),
            len(merged_candidates),
        )
        if len(merged_candidates) != spindles_count:
            inferred_candidates = _infer_missing_global_spindle_candidates(
                frame=frame,
                candidates=merged_candidates,
                diameter=diameter,
                inner_d=inner_d,
                expected_count=spindles_count,
                reference_depth=reference_depth,
            )
            if inferred_candidates:
                logger.info(
                    "🔍 globalYarnSpindle inferred_count=%s merged_count=%s expected=%s",
                    len(inferred_candidates),
                    len(merged_candidates) + len(inferred_candidates),
                    spindles_count,
                )
                merged_candidates = sorted(merged_candidates + inferred_candidates, key=lambda item: (item[1], item[0]))
        process_debug.show_process_image(
            "globalYarnSpindle/merged",
            _draw_spindle_candidates_preview(
                frame.color,
                merged_candidates,
                highlight_pixels={(px, py) for px, py, _ in yolo_candidates},
                inferred_pixels={(px, py) for px, py, _ in inferred_candidates} if len(merged_candidates) > len(yolo_candidates) else set(),
            ),
        )
        if len(merged_candidates) != spindles_count:
            return None
        return self._build_global_yarn_result(
            frame=frame,
            diameter=diameter,
            inner_d=inner_d,
            box_length=box_length,
            box_width=box_width,
            candidates=merged_candidates,
            yolo_pixels={(px, py) for px, py, _ in yolo_candidates},
        )

    def _detect_single_yarn_spindle(
        self,
        frame: CameraFrame,
        diameter: int,
        inner_d: int,
    ) -> tuple[list[float | int], np.ndarray] | tuple[list[float | int], np.ndarray, int, str] | None:
        """优先用 YOLO 检测单个纱锭，失败后回退霍夫圆。"""
        yolo_detected = self._detect_single_yarn_spindle_with_yolo(
            frame,
            diameter=diameter,
            inner_d=inner_d,
        )
        if yolo_detected is not None:
            logger.info("🔍 singleYarnSpindle 使用 YOLO 结果")
            return yolo_detected

        reference_depth = _reference_depth(frame, min_depth=380, max_depth=640, default_depth=500.0)
        projected_radius = max(_project_radius_pixels(frame, diameter, reference_depth), 12)
        min_radius = max(projected_radius - 10, 12)
        max_radius = max(projected_radius + 10, min_radius + 1)
        min_distance = max(projected_radius * 2, 80)
        v_channel, equalized_gray = _build_single_spindle_hough_inputs(frame.color)
        circles = _run_single_spindle_hough(
            v_channel,
            min_distance=min_distance,
            min_radius=min_radius,
            max_radius=max_radius,
        )
        source_name = "V"
        if circles is None:
            circles = _run_single_spindle_hough(
                equalized_gray,
                min_distance=min_distance,
                min_radius=min_radius,
                max_radius=max_radius,
            )
            source_name = "equalized"
        if circles is None:
            return None

        candidate = _select_single_spindle_hough_candidate(circles[0], frame.color.shape)
        if candidate is None:
            return None
        px, py, radius = candidate
        depth_mm = _median_depth(frame, px, py, radius=30, min_depth=380, max_depth=640)
        if depth_mm is None:
            return None

        output = frame.color.copy()
        cv2.circle(output, (px, py), int(round(radius)), (0, 255, 0), 2)
        cv2.circle(output, (px, py), 4, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"d={diameter} inner={inner_d}",
            (px + 12, max(py - 12, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("singleYarnSpindle/hough", output)
        logger.info(
            "🔍 singleYarnSpindle 使用霍夫圆回退 source=%s reference_depth=%.1f radius_range=(%s,%s)",
            source_name,
            reference_depth,
            min_radius,
            max_radius,
        )
        point = _build_xyz_point(frame, px, py, depth_mm)
        if depth_mm > SINGLE_SPINDLE_FALLEN_Z_THRESHOLD_MM:
            fallen_output = _draw_single_spindle_fallen_result(
                output,
                point=point,
                threshold_mm=SINGLE_SPINDLE_FALLEN_Z_THRESHOLD_MM,
            )
            message = f"纱锭倒伏：霍夫圆回退结果 Z={depth_mm:.1f}mm，大于阈值550.0mm"
            logger.warning(
                "⚠️ singleYarnSpindle 霍夫圆回退判定倒伏 code=1002 z=%.1f threshold=%.1f",
                depth_mm,
                SINGLE_SPINDLE_FALLEN_Z_THRESHOLD_MM,
            )
            return point, fallen_output, 1002, message
        return point, output


    def _detect_global_yarn_spindle_yolo_candidates(
        self,
        frame: CameraFrame,
        inner_d: int,
        reference_depth: float,
    ) -> list[tuple[int, int, int]]:
        """用旧模型检测纱锭外圆候选，并先做像素级去重。"""
        if self._global_detector is None:
            return []
        roi_min_x, roi_max_x, roi_min_y, roi_max_y = 200, 1050, 80, 680
        roi = frame.color[roi_min_y:roi_max_y, roi_min_x:roi_max_x]
        detections = self._global_detector.detect(roi, mode="all")
        inner_radius_px = max(_project_radius_pixels(frame, inner_d, reference_depth), 8)
        selected_points: list[tuple[int, int, int]] = []
        for detection in detections:
            px = roi_min_x + detection.center_x
            py = roi_min_y + detection.center_y
            if px < GLOBAL_SPINDLE_ROI_MIN_X or px > GLOBAL_SPINDLE_ROI_MAX_X or py < GLOBAL_SPINDLE_ROI_MIN_Y or py > GLOBAL_SPINDLE_ROI_MAX_Y:
                continue
            radius = max(detection.radius, 12)
            if any(np.hypot(px - item[0], py - item[1]) <= inner_radius_px for item in selected_points):
                continue
            selected_points.append((px, py, radius))
        return _drop_debug_global_spindle_candidate(
            sorted(selected_points, key=lambda item: (item[1], item[0])),
            spindle_index=self._debug_settings.force_missing_global_spindle_index,
            source_name="yolo",
        )

    def _detect_global_yarn_spindle_hough_candidates(
        self,
        frame: CameraFrame,
        diameter: int,
        inner_d: int,
    ) -> list[tuple[int, int, int]]:
        """用霍夫圆检测纱锭候选，供数量补缺时使用。"""
        gray = cv2.cvtColor(frame.color, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 2)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            1.2,
            140,
            param1=120,
            param2=22,
            minRadius=80,
            maxRadius=140,
        )
        if circles is None:
            return []
        reference_depth = _reference_depth(frame, min_depth=700, max_depth=980, default_depth=860.0)
        merge_distance_px = max(_project_radius_pixels(frame, inner_d, reference_depth), 8)
        selected: list[tuple[int, int, int]] = []
        for x, y, radius in np.round(circles[0], 1):
            px = int(round(float(x)))
            py = int(round(float(y)))
            pr = int(round(float(radius)))
            if px < GLOBAL_SPINDLE_ROI_MIN_X or px > GLOBAL_SPINDLE_ROI_MAX_X or py < GLOBAL_SPINDLE_ROI_MIN_Y or py > GLOBAL_SPINDLE_ROI_MAX_Y:
                continue
            if any(np.hypot(px - item[0], py - item[1]) <= merge_distance_px for item in selected):
                continue
            selected.append((px, py, pr))
        return _drop_debug_global_spindle_candidate(
            sorted(selected, key=lambda item: (item[1], item[0])),
            spindle_index=self._debug_settings.force_missing_global_spindle_index,
            source_name="hough",
        )

    def _build_global_yarn_result(
        self,
        frame: CameraFrame,
        diameter: int,
        inner_d: int,
        box_length: int,
        box_width: int,
        candidates: list[tuple[int, int, int]],
        yolo_pixels: set[tuple[int, int]],
    ) -> tuple[dict[str, object], np.ndarray] | None:
        """把最终候选构造成协议结果，并统一绘制结果图。"""
        output = frame.color.copy()
        records: list[tuple[list[float | int], tuple[int, int, int], tuple[int, int, int]]] = []
        for px, py, radius in candidates:
            depth_mm = _median_depth(frame, px, py, radius=max(radius // 2, 20), min_depth=700, max_depth=980)
            if depth_mm is None:
                return None
            color = (0, 255, 0) if (px, py) in yolo_pixels else (255, 180, 0)
            records.append((_build_xyz_point(frame, px, py, depth_mm), (px, py, radius), color))
        sorted_records = _sort_global_spindle_records(
            records,
            diameter=diameter,
            box_length=box_length,
            box_width=box_width,
        )
        points = [record[0] for record in sorted_records]
        for index, (point, candidate, color) in enumerate(sorted_records, start=1):
            px, py, radius = candidate
            cv2.circle(output, (px, py), radius, color, 2)
            cv2.circle(output, (px, py), 3, (0, 0, 255), -1)
            cv2.putText(
                output,
                str(index),
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
        process_debug.show_process_image("globalYarnSpindle/result", output)
        return {
            "diameter": diameter,
            "innerD": inner_d,
            "spindlesCnt": len(points),
            "points": points,
        }, output

    def _detect_single_yarn_spindle_with_yolo(
        self,
        frame: CameraFrame,
        diameter: int,
        inner_d: int,
    ) -> tuple[list[float | int], np.ndarray] | tuple[list[float | int], np.ndarray, int, str] | None:
        """用旧模型优先锁定单个纱锭中心。"""
        if self._single_detector is None:
            return None
        detections = self._single_detector.detect(frame.color, mode="mid")
        if not detections:
            return None
        detection = detections[0]
        px = detection.center_x
        py = detection.center_y
        depth_mm = _median_depth(
            frame,
            px,
            py,
            radius=max(detection.radius // 2, 20),
            min_depth=380,
            max_depth=640,
        )
        if depth_mm is None:
            return None
        output = frame.color.copy()
        cv2.circle(output, (px, py), max(detection.radius, 12), (0, 255, 0), 2)
        cv2.circle(output, (px, py), 4, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"d={diameter} inner={inner_d}",
            (px + 12, max(py - 12, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        process_debug.show_process_image("singleYarnSpindle/yolo", output)
        return _build_xyz_point(frame, px, py, depth_mm), output


def _draw_single_spindle_fallen_result(
    image: np.ndarray,
    point: list[float | int],
    threshold_mm: float,
) -> np.ndarray:
    """绘制霍夫圆回退触发的倒伏结果。"""
    output = image.copy()
    px = int(point[3])
    py = int(point[4])
    cv2.circle(output, (px, py), 12, (0, 0, 255), 3, cv2.LINE_AA)
    overlay = output.copy()
    cv2.rectangle(overlay, (12, 12), (440, 104), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, output, 0.28, 0.0, output)
    cv2.rectangle(output, (12, 12), (440, 104), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(output, "FALLEN  CODE=1002", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(output, f"Z={float(point[2]):.1f}mm  threshold={threshold_mm:.1f}mm", (28, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return output


def _median_depth(
    frame: CameraFrame,
    px: int,
    py: int,
    radius: int,
    min_depth: float,
    max_depth: float,
) -> float | None:
    """读取局部中位深度，减少孔洞与高光干扰。"""
    min_x = max(px - radius, 0)
    max_x = min(px + radius + 1, frame.depth.shape[1])
    min_y = max(py - radius, 0)
    max_y = min(py + radius + 1, frame.depth.shape[0])
    roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
    valid = roi[(roi > min_depth) & (roi < max_depth)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _build_xyz_point(frame: CameraFrame, px: int, py: int, depth_mm: float) -> list[float | int]:
    """统一构造带像素坐标的点位。"""
    x, y, z = pixel_to_xyz(px=px, py=py, depth_mm=depth_mm, intrinsics=frame.intrinsics)
    return [round(x, 1), round(y, 1), round(z, 1), px, py]


def _reference_depth(frame: CameraFrame, min_depth: float, max_depth: float, default_depth: float) -> float:
    """从整帧有效深度估算当前目标平面的大致距离。"""
    valid = frame.depth.astype(np.float32)
    valid = valid[(valid > min_depth) & (valid < max_depth)]
    if valid.size == 0:
        return default_depth
    return float(np.median(valid))


def _project_radius_pixels(frame: CameraFrame, diameter_mm: int, depth_mm: float) -> int:
    """把毫米直径投影成像素半径，复用旧逻辑里的几何筛选尺度。"""
    if depth_mm <= 0:
        return max(int(round(diameter_mm / 4)), 1)
    return max(int(round(diameter_mm * frame.intrinsics.fx / depth_mm / 2.0)), 1)


def _project_length_pixels(frame: CameraFrame, length_mm: int, depth_mm: float) -> int:
    """把毫米长度投影成像素距离，用于中心距约束。"""
    if depth_mm <= 0:
        return max(int(round(length_mm / 2)), 1)
    return max(int(round(length_mm * frame.intrinsics.fx / depth_mm)), 1)


def _build_single_spindle_hough_inputs(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """构造更接近旧版的单个纱锭霍夫输入：V 通道优先，灰度均衡兜底。"""
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    _, _, value_channel = cv2.split(hsv)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    return value_channel, equalized


def _run_single_spindle_hough(
    image: np.ndarray,
    min_distance: int,
    min_radius: int,
    max_radius: int,
) -> np.ndarray | None:
    """执行单个纱锭霍夫圆检测，参数保持当前版本，仅替换输入和半径范围。"""
    return cv2.HoughCircles(
        image,
        cv2.HOUGH_GRADIENT,
        1.2,
        min_distance,
        param1=120,
        param2=20,
        minRadius=min_radius,
        maxRadius=max_radius,
    )


def _select_single_spindle_hough_candidate(
    circles: np.ndarray,
    image_shape: tuple[int, int, int],
) -> tuple[int, int, float] | None:
    """从霍夫圆候选里挑选最接近图像中心的一个。"""
    center_x = image_shape[1] / 2
    center_y = image_shape[0] / 2
    best_circle: tuple[int, int, float] | None = None
    best_distance = float("inf")
    for x, y, radius in np.round(circles, 1):
        if x < 180 or x > 1100 or y < 80 or y > 640:
            continue
        distance = abs(float(x) - center_x) + abs(float(y) - center_y)
        if distance >= best_distance:
            continue
        best_distance = distance
        best_circle = (int(round(float(x))), int(round(float(y))), float(radius))
    return best_circle


def _merge_spindle_candidates(
    primary: list[tuple[int, int, int]],
    supplemental: list[tuple[int, int, int]],
    merge_distance_px: int,
    limit: int,
) -> list[tuple[int, int, int]]:
    """按像素距离融合两组候选，同一纱锭优先保留主结果。"""
    merged = list(primary)
    for px, py, radius in supplemental:
        if len(merged) >= limit:
            break
        if any(np.hypot(px - item[0], py - item[1]) <= merge_distance_px for item in merged):
            continue
        merged.append((px, py, radius))
    return sorted(merged, key=lambda item: (item[1], item[0]))


def _sort_global_spindle_records(
    records: list[tuple[list[float | int], tuple[int, int, int], tuple[int, int, int]]],
    diameter: int,
    box_length: int,
    box_width: int,
) -> list[tuple[list[float | int], tuple[int, int, int], tuple[int, int, int]]]:
    """按中间区后置规则重排全局纱锭输出顺序。"""
    middle_half_x_mm = max(float(diameter) / 2.0, 0.0)
    box_half_x_mm = max(float(box_length) / 2.0, 0.0)
    box_half_y_mm = max(float(box_width) / 2.0, 0.0)
    outer_records: list[tuple[list[float | int], tuple[int, int, int], tuple[int, int, int]]] = []
    middle_records: list[tuple[list[float | int], tuple[int, int, int], tuple[int, int, int]]] = []
    for record in records:
        point = record[0]
        x_mm = abs(float(point[0]))
        y_mm = abs(float(point[1]))
        in_box_range = x_mm <= box_half_x_mm and y_mm <= box_half_y_mm
        if in_box_range and x_mm <= middle_half_x_mm:
            middle_records.append(record)
        else:
            outer_records.append(record)
    sort_key = lambda item: (int(item[0][4]), int(item[0][3]))
    return sorted(outer_records, key=sort_key) + sorted(middle_records, key=sort_key)


def _drop_debug_global_spindle_candidate(
    candidates: list[tuple[int, int, int]],
    spindle_index: int,
    source_name: str,
) -> list[tuple[int, int, int]]:
    """按 1-based 编号剔除指定纱锭，仅供全局纱锭调试补点时使用。"""
    if spindle_index <= 0:
        return candidates
    if spindle_index > len(candidates):
        logger.info(
            "🔍 globalYarnSpindle debug skip source=%s spindle_index=%s candidate_count=%s",
            source_name,
            spindle_index,
            len(candidates),
        )
        return candidates
    dropped_candidate = candidates[spindle_index - 1]
    logger.info(
        "🔍 globalYarnSpindle debug drop source=%s spindle_index=%s candidate=%s",
        source_name,
        spindle_index,
        dropped_candidate,
    )
    return [item for index, item in enumerate(candidates, start=1) if index != spindle_index]


def _infer_missing_global_spindle_candidates(
    frame: CameraFrame,
    candidates: list[tuple[int, int, int]],
    diameter: int,
    inner_d: int,
    expected_count: int,
    reference_depth: float,
) -> list[tuple[int, int, int]]:
    """在 6 个纱锭的固定布局下，按 2x3 对称排布推理缺失位置。"""
    shortage = expected_count - len(candidates)
    if expected_count != 6 or shortage <= 0 or shortage > 2 or len(candidates) < 4:
        return []

    inner_radius_px = max(_project_radius_pixels(frame, inner_d, reference_depth), 8)
    min_spacing_px = _project_length_pixels(frame, max(diameter - 10, 1), reference_depth)
    target_spacing_px = _project_length_pixels(frame, max(diameter, 1), reference_depth)
    cluster_gap_px = max(inner_radius_px * 2, 40)
    row_groups = _cluster_axis_values([py for _, py, _ in candidates], max_gap=cluster_gap_px)
    col_groups = _cluster_axis_values([px for px, _, _ in candidates], max_gap=cluster_gap_px)
    if len(row_groups) != 2 or len(col_groups) not in (2, 3):
        logger.warning(
            "⚠️ globalYarnSpindle 补点失败 reason=grid_cluster_invalid row_groups=%s col_groups=%s",
            len(row_groups),
            len(col_groups),
        )
        return []

    row_centers = [int(round(float(np.mean(group)))) for group in row_groups]
    radius = int(round(float(np.median([item[2] for item in candidates]))))
    reference_depths = [
        depth_mm
        for px, py, _ in candidates
        if (depth_mm := _mean_depth_in_square(frame, px, py, half_size=inner_radius_px, min_depth=700, max_depth=980)) is not None
    ]
    if not reference_depths:
        return []
    baseline_depth = float(np.mean(reference_depths))

    best_candidates: list[tuple[int, int, int]] = []
    best_score = float("inf")
    inferred_preview_pixels: set[tuple[int, int]] = set()
    for template_columns in _build_global_spindle_column_templates(col_groups):
        template_points = [(column_x, row_y) for row_y in row_centers for column_x in template_columns]
        matched_template_indexes, match_score = _match_spindles_to_template(
            candidates=candidates,
            template_points=template_points,
            max_distance_px=max(cluster_gap_px * 2.5, 90),
        )
        if matched_template_indexes is None:
            continue
        missing_pixels = [
            template_points[index]
            for index in range(len(template_points))
            if index not in matched_template_indexes
        ]
        if len(missing_pixels) != shortage:
            continue

        inferred: list[tuple[int, int, int]] = []
        occupied_pixels = [(item_px, item_py) for item_px, item_py, _ in candidates]
        for px, py in missing_pixels:
            adjusted_pixel = _adjust_inferred_spindle_pixel(
                candidate=(px, py),
                occupied_pixels=occupied_pixels,
                min_spacing_px=min_spacing_px,
                target_spacing_px=target_spacing_px,
            )
            if adjusted_pixel is None:
                logger.info("🔍 globalYarnSpindle 推理点间距修正失败 px=%s py=%s", px, py)
                inferred = []
                break
            adjusted_px, adjusted_py = adjusted_pixel
            if (adjusted_px, adjusted_py) != (px, py):
                logger.info(
                    "🔍 globalYarnSpindle 推理点已修正 from=(%s,%s) to=(%s,%s)",
                    px,
                    py,
                    adjusted_px,
                    adjusted_py,
                )
            depth_mm = _mean_depth_in_square(
                frame,
                adjusted_px,
                adjusted_py,
                half_size=inner_radius_px,
                min_depth=700,
                max_depth=980,
            )
            if depth_mm is None:
                logger.info("🔍 globalYarnSpindle 推理点无有效深度 px=%s py=%s", adjusted_px, adjusted_py)
                inferred = []
                break
            if depth_mm > baseline_depth + GLOBAL_SPINDLE_INFER_DEPTH_MARGIN_MM:
                logger.info(
                    "🔍 globalYarnSpindle 推理点深度过大 px=%s py=%s mean_depth=%.1f baseline=%.1f",
                    adjusted_px,
                    adjusted_py,
                    depth_mm,
                    baseline_depth,
                )
                inferred = []
                break
            inferred.append((adjusted_px, adjusted_py, radius))
            occupied_pixels.append((adjusted_px, adjusted_py))
        if len(inferred) != shortage:
            continue

        score = match_score + abs(float(np.mean(template_columns)) - (GLOBAL_SPINDLE_ROI_MIN_X + GLOBAL_SPINDLE_ROI_MAX_X) / 2.0)
        if score >= best_score:
            continue
        best_score = score
        best_candidates = inferred
        inferred_preview_pixels = {(px, py) for px, py, _ in inferred}

    if best_candidates:
        process_debug.show_process_image(
            "globalYarnSpindle/inferred",
            _draw_spindle_candidates_preview(
                frame.color,
                candidates + best_candidates,
                inferred_pixels=inferred_preview_pixels,
            ),
        )
    return best_candidates


def _cluster_axis_values(values: list[int], max_gap: int) -> list[list[int]]:
    """把同一行或同一列的近邻坐标聚成一组。"""
    if not values:
        return []
    sorted_values = sorted(values)
    groups: list[list[int]] = [[sorted_values[0]]]
    for value in sorted_values[1:]:
        if abs(value - groups[-1][-1]) <= max_gap:
            groups[-1].append(value)
            continue
        groups.append([value])
    return groups


def _build_global_spindle_column_templates(col_groups: list[list[int]]) -> list[list[int]]:
    """根据现有列中心，生成 2x3 布局可能的三列模板。"""
    col_centers = [int(round(float(np.mean(group)))) for group in col_groups]
    if len(col_centers) == 3:
        return [col_centers]
    if len(col_centers) != 2:
        return []
    left_x, right_x = sorted(col_centers)
    gap = right_x - left_x
    if gap <= 0:
        return []
    templates = [
        [left_x - gap, left_x, right_x],
        [left_x, int(round((left_x + right_x) / 2.0)), right_x],
        [left_x, right_x, right_x + gap],
    ]
    valid_templates: list[list[int]] = []
    for columns in templates:
        if columns[0] < GLOBAL_SPINDLE_ROI_MIN_X or columns[2] > GLOBAL_SPINDLE_ROI_MAX_X:
            continue
        valid_templates.append(columns)
    return valid_templates


def _match_spindles_to_template(
    candidates: list[tuple[int, int, int]],
    template_points: list[tuple[int, int]],
    max_distance_px: float,
) -> tuple[set[int] | None, float]:
    """把现有候选贪心匹配到 2x3 模板格点，确认缺的是哪个格子。"""
    pair_distances: list[tuple[float, int, int]] = []
    for candidate_index, (px, py, _) in enumerate(candidates):
        for template_index, (template_x, template_y) in enumerate(template_points):
            distance = float(np.hypot(px - template_x, py - template_y))
            if distance > max_distance_px:
                continue
            pair_distances.append((distance, candidate_index, template_index))
    pair_distances.sort(key=lambda item: item[0])
    matched_candidates: set[int] = set()
    matched_templates: set[int] = set()
    total_distance = 0.0
    for distance, candidate_index, template_index in pair_distances:
        if candidate_index in matched_candidates or template_index in matched_templates:
            continue
        matched_candidates.add(candidate_index)
        matched_templates.add(template_index)
        total_distance += distance
    if len(matched_candidates) != len(candidates):
        return None, float("inf")
    return matched_templates, total_distance


def _mean_depth_in_square(
    frame: CameraFrame,
    px: int,
    py: int,
    half_size: int,
    min_depth: float,
    max_depth: float,
) -> float | None:
    """读取正方形区域的平均深度，用来确认推理点下方是否真有纱锭。"""
    min_x = max(px - half_size, 0)
    max_x = min(px + half_size + 1, frame.depth.shape[1])
    min_y = max(py - half_size, 0)
    max_y = min(py + half_size + 1, frame.depth.shape[0])
    roi = frame.depth[min_y:max_y, min_x:max_x].astype(np.float32)
    valid = roi[(roi > min_depth) & (roi < max_depth)]
    if valid.size == 0:
        return None
    return float(np.mean(valid))


def _adjust_inferred_spindle_pixel(
    candidate: tuple[int, int],
    occupied_pixels: list[tuple[int, int]],
    min_spacing_px: int,
    target_spacing_px: int,
) -> tuple[int, int] | None:
    """若推理点离已有纱锭过近，则沿远离方向平移到目标中心距。"""
    if not occupied_pixels:
        return candidate

    original_x, original_y = candidate
    current_x = float(candidate[0])
    current_y = float(candidate[1])
    roi_center_x = (GLOBAL_SPINDLE_ROI_MIN_X + GLOBAL_SPINDLE_ROI_MAX_X) / 2.0
    adjusted = False
    tightened = False
    for _ in range(8):
        moved = False
        for other_x, other_y in occupied_pixels:
            delta_x = current_x - other_x
            delta_y = current_y - other_y
            distance = float(np.hypot(delta_x, delta_y))
            if adjusted:
                if distance >= target_spacing_px:
                    continue
            elif distance > min_spacing_px:
                continue
            adjusted = True
            before_x = current_x
            before_y = current_y
            if distance < 1e-6:
                delta_x = 1.0 if current_x >= roi_center_x else -1.0
                delta_y = 0.0
                distance = 1.0
            scale = max(target_spacing_px - distance, 0.0) / distance
            current_x += delta_x * scale
            current_y += delta_y * scale
            current_x = min(max(current_x, GLOBAL_SPINDLE_ROI_MIN_X), GLOBAL_SPINDLE_ROI_MAX_X)
            current_y = min(max(current_y, GLOBAL_SPINDLE_ROI_MIN_Y), GLOBAL_SPINDLE_ROI_MAX_Y)
            moved = True
            logger.info(
                "🔍 infer spacing adjust from=(%.1f,%.1f) to=(%.1f,%.1f) blocker=(%s,%s) distance=%.1f min=%s target=%s",
                before_x,
                before_y,
                current_x,
                current_y,
                other_x,
                other_y,
                distance,
                min_spacing_px,
                target_spacing_px,
            )
        if not moved:
            break

    nearest_other_x = 0
    nearest_other_y = 0
    nearest_distance = float("inf")
    for other_x, other_y in occupied_pixels:
        distance = float(np.hypot(current_x - other_x, current_y - other_y))
        if distance >= nearest_distance:
            continue
        nearest_distance = distance
        nearest_other_x = other_x
        nearest_other_y = other_y
    if nearest_distance > target_spacing_px:
        before_x = current_x
        before_y = current_y
        delta_x = current_x - nearest_other_x
        delta_y = current_y - nearest_other_y
        if nearest_distance > 1e-6:
            scale = target_spacing_px / nearest_distance
            current_x = nearest_other_x + delta_x * scale
            current_y = nearest_other_y + delta_y * scale
            current_x = min(max(current_x, GLOBAL_SPINDLE_ROI_MIN_X), GLOBAL_SPINDLE_ROI_MAX_X)
            current_y = min(max(current_y, GLOBAL_SPINDLE_ROI_MIN_Y), GLOBAL_SPINDLE_ROI_MAX_Y)
            tightened = True
            logger.info(
                "🔍 infer spacing tighten from=(%.1f,%.1f) to=(%.1f,%.1f) anchor=(%s,%s) distance=%.1f target=%s",
                before_x,
                before_y,
                current_x,
                current_y,
                nearest_other_x,
                nearest_other_y,
                nearest_distance,
                target_spacing_px,
            )

    adjusted_pixel = (int(round(current_x)), int(round(current_y)))
    required_spacing_px = target_spacing_px if adjusted or tightened else min_spacing_px
    for other_x, other_y in occupied_pixels:
        final_distance = float(np.hypot(adjusted_pixel[0] - other_x, adjusted_pixel[1] - other_y))
        if final_distance + GLOBAL_SPINDLE_SPACING_TOLERANCE_PX < required_spacing_px:
            logger.info(
                "🔍 infer spacing reject original=(%s,%s) adjusted=(%s,%s) blocker=(%s,%s) final_distance=%.1f required=%s",
                original_x,
                original_y,
                adjusted_pixel[0],
                adjusted_pixel[1],
                other_x,
                other_y,
                final_distance,
                required_spacing_px,
            )
            return None
    if adjusted or tightened:
        logger.info(
            "🔍 infer spacing accepted original=(%s,%s) adjusted=(%s,%s) required=%s",
            original_x,
            original_y,
            adjusted_pixel[0],
            adjusted_pixel[1],
            required_spacing_px,
        )
    return adjusted_pixel


@lru_cache(maxsize=1)
def _load_best_detector() -> YoloOnnxDetector | None:
    """按用户提供的模型路径加载纱锭 YOLO 检测器。"""
    model_path = Path(__file__).resolve().parents[2] / "config" / "best0518.onnx"
    try:
        return YoloOnnxDetector(model_path=model_path, aspect_ratio_min=0.85)
    except Exception as exc:  # pragma: no cover - 环境或模型缺失时保留传统回退能力
        logger.warning("⚠️ 纱锭 YOLO 模型加载失败 path=%s reason=%s", model_path, exc)
        return None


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


def _draw_spindle_candidates_preview(
    image: np.ndarray,
    candidates: list[tuple[int, int, int]],
    highlight_pixels: set[tuple[int, int]] | None = None,
    inferred_pixels: set[tuple[int, int]] | None = None,
) -> np.ndarray:
    """绘制纱锭候选，区分主结果与补充结果，方便排查数量补缺。"""
    highlight_pixels = highlight_pixels or set()
    inferred_pixels = inferred_pixels or set()
    output = image.copy()
    for index, (px, py, radius) in enumerate(candidates, start=1):
        if (px, py) in inferred_pixels:
            color = (188, 140, 255)
            source_tag = "I"
        elif (px, py) in highlight_pixels:
            color = (0, 255, 0)
            source_tag = "Y"
        else:
            color = (255, 180, 0)
            source_tag = "H"
        cv2.circle(output, (px, py), max(radius, 12), color, 2)
        cv2.circle(output, (px, py), 3, (0, 0, 255), -1)
        label = f"{source_tag}{index}"
        text_x = px + 8
        text_y = py - 8
        (text_width, text_height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2,
        )
        cv2.rectangle(
            output,
            (text_x - 3, text_y - text_height - 4),
            (text_x + text_width + 3, text_y + 4),
            (32, 37, 43),
            -1,
        )
        cv2.putText(
            output,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return output
