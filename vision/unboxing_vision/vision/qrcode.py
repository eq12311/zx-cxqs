"""二维码识别逻辑。"""

from __future__ import annotations

from collections import defaultdict
import time
from datetime import datetime
from typing import Callable, Iterable

import cv2
import numpy as np

from config.log import logger
from unboxing_vision.camera.frame import CameraFrame, pixel_to_xyz

from . import process_debug
from .recognition_stability import RecognitionStabilityTracker
from .result import QrCandidate, RecognitionResult

APRILTAG_FALLBACK_SCALES = (1.5, 2.0, 3.0)


def select_best_candidate(candidates: Iterable[QrCandidate], expected_id: int) -> QrCandidate | None:
    """从候选中选择结果；qrID=0 时返回第一个深度有效结果。"""
    if expected_id == 0:
        for candidate in candidates:
            if candidate.xyz[2] > 0:
                return candidate
        return None

    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate.qr_id == expected_id and candidate.xyz[2] > 0
    ]
    if not valid_candidates:
        return None
    return max(valid_candidates, key=lambda candidate: candidate.area)


class QrCodeRecognizer:
    """AprilTag 36h11 二维码识别器。"""

    def __init__(self) -> None:
        dictionary_id = cv2.aruco.DICT_APRILTAG_36h11
        self._dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        if hasattr(cv2.aruco, "DetectorParameters_create"):
            self._parameters = cv2.aruco.DetectorParameters_create()
        else:
            self._parameters = cv2.aruco.DetectorParameters()

    def recognize(
        self,
        frame_provider: Callable[[], CameraFrame | None],
        expected_id: int,
        timeout_seconds: float,
        max_frames: int,
        stable_tolerance_mm: float = 20.0,
    ) -> RecognitionResult:
        """在限定时间和帧数内多帧识别并等待稳定结果。"""
        logger.info(
            "🚀 qrCode 开始识别 expected_id=%s timeout=%.2f max_frames=%s stable_tolerance_mm=%.1f",
            expected_id,
            timeout_seconds,
            max_frames,
            stable_tolerance_mm,
        )
        start_time = time.monotonic()
        all_candidates: list[QrCandidate] = []
        last_frame: CameraFrame | None = None
        processed_frame_ids: set[int] = set()
        frame_count = 0
        none_frame_count = 0
        duplicate_frame_count = 0
        last_fail_reason = "not_started"
        stable_tracker = RecognitionStabilityTracker(task_name="qrCode", tolerance_mm=stable_tolerance_mm)
        stable_fail_message = "二维码结果波动超过阈值，未满足连续2次稳定识别"

        while frame_count < max_frames and time.monotonic() - start_time <= timeout_seconds:
            try:
                frame = frame_provider()
            except Exception as exc:
                logger.error(
                    "❌ qrCode 取帧异常 expected_id=%s frame_count=%s elapsed_seconds=%.3f "
                    "reason=frame_provider_exception error=%s",
                    expected_id,
                    frame_count,
                    _format_elapsed_seconds(time.monotonic() - start_time),
                    exc,
                    exc_info=True,
                )
                raise
            if frame is None:
                none_frame_count += 1
                last_fail_reason = "frame_provider_returned_none"
                time.sleep(0.03)
                continue
            frame_id = id(frame)
            if frame_id in processed_frame_ids:
                duplicate_frame_count += 1
                last_fail_reason = "duplicate_frame_ignored"
                time.sleep(0.01)
                continue
            processed_frame_ids.add(frame_id)
            last_frame = frame
            frame_count += 1
            try:
                frame_candidates = self.detect_frame(frame)
            except Exception as exc:
                logger.error(
                    "❌ qrCode 单帧检测异常 expected_id=%s frame_count=%s frame=%s reason=detect_frame_exception error=%s",
                    expected_id,
                    frame_count,
                    _frame_debug_summary(frame),
                    exc,
                    exc_info=True,
                )
                raise
            process_debug.show_process_image(
                "qrCode/candidates",
                _draw_candidates_preview(frame.color, frame_candidates),
            )
            logger.debug(
                "🔍 qrCode frame=%s candidate_count=%s expected_id=%s",
                frame_count,
                len(frame_candidates),
                expected_id,
            )
            all_candidates.extend(frame_candidates)
            best_candidate = select_best_candidate(frame_candidates, expected_id=expected_id)
            if best_candidate is None:
                last_fail_reason = "no_qr_candidates" if not frame_candidates else "no_valid_qr_candidate"
                continue
            progress = stable_tracker.push(_candidate_to_output_point(best_candidate))
            if progress.restarted:
                last_fail_reason = "stability_restarted"
                logger.info(
                    "🔍 qrCode 坐标偏差超阈值 qr_id=%s tolerance_mm=%.1f，已丢弃前序结果并重新累计",
                    best_candidate.qr_id,
                    stable_tolerance_mm,
                )
            else:
                logger.debug(
                    "🔍 qrCode 稳定累计 qr_id=%s accepted=%s/2",
                    best_candidate.qr_id,
                    progress.accepted_count,
                )
            if not progress.stable:
                last_fail_reason = "waiting_for_stability"
                continue
            result = self._build_success_result(
                point=progress.merged_point,
                frame=frame,
                start_time=start_time,
                corners=best_candidate.corners,
            )
            process_debug.show_process_image("qrCode/result", result.result_image)
            logger.info(
                "✅ qrCode 识别成功 qr_id=%s frame_count=%s stable_success_count=%s",
                result.point[0],
                frame_count,
                progress.accepted_count,
            )
            return result

        result_image = last_frame.color.copy() if last_frame is not None else None
        if stable_tracker.accepted_count > 0:
            result = RecognitionResult(
                result="fail",
                code=1001,
                point=[expected_id, 0, 0, 0, 0, 0],
                recognized_at=_now_text(),
                elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
                result_image=result_image,
                raw_color=last_frame.color.copy() if last_frame is not None else None,
                raw_depth=last_frame.depth.copy() if last_frame is not None else None,
                message=stable_fail_message,
            )
            process_debug.show_process_image("qrCode/fail", result.result_image)
            logger.warning(
                "⚠️ qrCode 识别失败 expected_id=%s stop_reason=%s frame_count=%s none_frame_count=%s "
                "duplicate_frame_count=%s candidate_count=%s stable_success_count=%s elapsed_seconds=%.3f "
                "last_fail_reason=%s frame=%s message=%s",
                expected_id,
                _recognize_stop_reason(frame_count, max_frames),
                frame_count,
                none_frame_count,
                duplicate_frame_count,
                len(all_candidates),
                stable_tracker.accepted_count,
                _format_elapsed_seconds(time.monotonic() - start_time),
                last_fail_reason,
                _frame_debug_summary(last_frame),
                result.message,
            )
            return result
        if all_candidates:
            result = RecognitionResult(
                result="fail",
                code=1002,
                point=[expected_id, 0, 0, 0, 0, 0],
                recognized_at=_now_text(),
                elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
                result_image=result_image,
                raw_color=last_frame.color.copy() if last_frame is not None else None,
                raw_depth=last_frame.depth.copy() if last_frame is not None else None,
                message="二维码深度无效" if expected_id == 0 else "二维码 ID 不匹配或深度无效",
            )
            process_debug.show_process_image("qrCode/fail", result.result_image)
            logger.warning(
                "⚠️ qrCode 识别失败 expected_id=%s stop_reason=%s frame_count=%s none_frame_count=%s "
                "duplicate_frame_count=%s candidate_count=%s stable_success_count=%s elapsed_seconds=%.3f "
                "last_fail_reason=%s frame=%s message=%s",
                expected_id,
                _recognize_stop_reason(frame_count, max_frames),
                frame_count,
                none_frame_count,
                duplicate_frame_count,
                len(all_candidates),
                stable_tracker.accepted_count,
                _format_elapsed_seconds(time.monotonic() - start_time),
                last_fail_reason,
                _frame_debug_summary(last_frame),
                result.message,
            )
            return result
        result = RecognitionResult(
            result="fail",
            code=1001,
            point=[expected_id, 0, 0, 0, 0, 0],
            recognized_at=_now_text(),
            elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
            result_image=result_image,
            raw_color=last_frame.color.copy() if last_frame is not None else None,
            raw_depth=last_frame.depth.copy() if last_frame is not None else None,
            message="二维码识别超时或超过最大帧数",
        )
        process_debug.show_process_image("qrCode/fail", result.result_image)
        logger.warning(
            "⚠️ qrCode 识别失败 expected_id=%s stop_reason=%s frame_count=%s none_frame_count=%s "
            "duplicate_frame_count=%s candidate_count=%s stable_success_count=%s elapsed_seconds=%.3f "
            "last_fail_reason=%s frame=%s message=%s",
            expected_id,
            _recognize_stop_reason(frame_count, max_frames),
            frame_count,
            none_frame_count,
            duplicate_frame_count,
            len(all_candidates),
            stable_tracker.accepted_count,
            _format_elapsed_seconds(time.monotonic() - start_time),
            last_fail_reason,
            _frame_debug_summary(last_frame),
            result.message,
        )
        return result

    def _build_success_result(
        self,
        point: list[float | int],
        frame: CameraFrame | None,
        start_time: float,
        corners: np.ndarray | None = None,
    ) -> RecognitionResult:
        """按稳定后的输出点位构造成功结果。"""
        candidate = _point_to_candidate(point, corners=corners)
        result_image = self.draw_result(frame.color, candidate) if frame is not None else None
        return RecognitionResult(
            result="pass",
            code=0,
            point=list(point),
            recognized_at=_now_text(),
            elapsed_seconds=_format_elapsed_seconds(time.monotonic() - start_time),
            result_image=result_image,
            raw_color=frame.color.copy() if frame is not None else None,
            raw_depth=frame.depth.copy() if frame is not None else None,
            message="识别成功",
        )

    def detect_frame(self, frame: CameraFrame) -> list[QrCandidate]:
        """识别单帧 AprilTag 候选。"""
        gray = cv2.cvtColor(frame.color, cv2.COLOR_BGR2GRAY)
        detected = self._detect_markers(gray, frame, scale=1.0)
        if detected:
            return detected
        for scale in APRILTAG_FALLBACK_SCALES:
            resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            detected = self._detect_markers(resized, frame, scale=scale)
            if detected:
                logger.debug(
                    "🔍 qrCode 原图未命中，放大重试成功 scale=%.1f candidate_count=%s",
                    scale,
                    len(detected),
                )
                return detected
        return []

    def draw_result(self, image: np.ndarray, candidate: QrCandidate) -> np.ndarray:
        """绘制二维码识别结果图。"""
        output = image.copy()
        if candidate.corners is not None:
            points = candidate.corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(output, [points], isClosed=True, color=(0, 255, 0), thickness=2)
        cv2.circle(output, (candidate.px, candidate.py), 5, (0, 0, 255), -1)
        text = f"id={candidate.qr_id} xyz=({candidate.xyz[0]:.1f},{candidate.xyz[1]:.1f},{candidate.xyz[2]:.1f})"
        cv2.putText(
            output,
            text,
            (max(candidate.px - 120, 0), max(candidate.py - 12, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return output

    @staticmethod
    def _depth_at(frame: CameraFrame, px: int, py: int) -> float:
        """读取像素深度并换算为毫米。"""
        if py < 0 or py >= frame.depth.shape[0] or px < 0 or px >= frame.depth.shape[1]:
            return 0.0
        raw_depth = float(frame.depth[py, px])
        return raw_depth * frame.depth_scale * 1000.0

    def _detect_markers(self, image: np.ndarray, frame: CameraFrame, scale: float) -> list[QrCandidate]:
        """执行单次 ArUco 检测，并把缩放后的角点映射回原图坐标。"""
        corners, ids, _ = cv2.aruco.detectMarkers(image, self._dictionary, parameters=self._parameters)
        if ids is None:
            return []

        candidates: list[QrCandidate] = []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            points = marker_corners.reshape(4, 2) / scale
            center = points.mean(axis=0)
            px = int(round(float(center[0])))
            py = int(round(float(center[1])))
            depth_mm = self._depth_at(frame, px, py)
            xyz = pixel_to_xyz(px=px, py=py, depth_mm=depth_mm, intrinsics=frame.intrinsics)
            area = float(cv2.contourArea(points.astype(np.float32)))
            candidates.append(
                QrCandidate(
                    qr_id=int(marker_id),
                    px=px,
                    py=py,
                    xyz=xyz,
                    area=area,
                    corners=points,
                )
            )
        return candidates


def _now_text() -> str:
    """返回当前识别完成时间，用于 CSV 记录。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format_elapsed_seconds(elapsed_seconds: float) -> float:
    """耗时保留毫秒精度，避免快速识别被四舍五入成 0 秒。"""
    return max(round(elapsed_seconds, 3), 0.001)


def _recognize_stop_reason(frame_count: int, max_frames: int) -> str:
    """返回循环停止原因，便于区分超时和帧数耗尽。"""
    return "max_frames_reached" if frame_count >= max_frames else "timeout"


def _frame_debug_summary(frame: CameraFrame | None) -> str:
    """返回最后一帧概要，失败日志可据此判断是否取到了有效图像。"""
    if frame is None:
        return "none"
    color_shape = tuple(frame.color.shape) if frame.color is not None else None
    depth_shape = tuple(frame.depth.shape) if frame.depth is not None else None
    depth_dtype = frame.depth.dtype if frame.depth is not None else None
    return f"color_shape={color_shape},depth_shape={depth_shape},depth_dtype={depth_dtype}"


def _format_xyz_for_output(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    """对外输出坐标只保留 0.1 mm，减少日志和协议里的无效噪声。"""
    return (round(xyz[0], 1), round(xyz[1], 1), round(xyz[2], 1))


def _candidate_to_output_point(candidate: QrCandidate) -> list[float | int]:
    """把二维码候选转换为协议输出点位。"""
    return [
        candidate.qr_id,
        *_format_xyz_for_output(candidate.xyz),
        candidate.px,
        candidate.py,
    ]


def _point_to_candidate(point: list[float | int], corners: np.ndarray | None = None) -> QrCandidate:
    """把稳定输出点位反组装成绘图所需的候选对象。"""
    return QrCandidate(
        qr_id=int(point[0]),
        px=int(point[4]),
        py=int(point[5]),
        xyz=(float(point[1]), float(point[2]), float(point[3])),
        area=0.0,
        corners=corners,
    )


def _average_candidate(candidates: list[QrCandidate]) -> QrCandidate:
    """对多帧成功候选做均值，减少单帧抖动。"""
    count = len(candidates)
    if count == 0:
        raise ValueError("candidates is empty")
    avg_px = int(round(sum(candidate.px for candidate in candidates) / count))
    avg_py = int(round(sum(candidate.py for candidate in candidates) / count))
    avg_xyz = (
        sum(candidate.xyz[0] for candidate in candidates) / count,
        sum(candidate.xyz[1] for candidate in candidates) / count,
        sum(candidate.xyz[2] for candidate in candidates) / count,
    )
    avg_area = sum(candidate.area for candidate in candidates) / count
    first = candidates[0]
    return QrCandidate(
        qr_id=first.qr_id,
        px=avg_px,
        py=avg_py,
        xyz=avg_xyz,
        area=avg_area,
        corners=first.corners,
    )


def _draw_candidates_preview(image: np.ndarray, candidates: list[QrCandidate]) -> np.ndarray:
    """绘制当前帧的二维码候选，便于现场观察检测与深度有效性。"""
    output = image.copy()
    for candidate in candidates:
        if candidate.corners is not None:
            points = candidate.corners.astype(np.int32).reshape((-1, 1, 2))
            color = (0, 255, 0) if candidate.xyz[2] > 0 else (0, 165, 255)
            cv2.polylines(output, [points], isClosed=True, color=color, thickness=2)
        cv2.circle(output, (candidate.px, candidate.py), 4, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"id={candidate.qr_id} z={candidate.xyz[2]:.1f}",
            (max(candidate.px - 60, 0), max(candidate.py - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return output
