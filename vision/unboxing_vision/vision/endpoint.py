"""相机识别任务端点。"""

from __future__ import annotations

import time
from typing import Any, Callable

from config.log import logger
from config.settings import DebugSettings, RecognitionSettings, StorageSettings
from unboxing_vision.camera.device import D435CameraDevice
from unboxing_vision.storage.result_store import ResultStore

from .box_recognition import BoxRecognizer
from .layout_recognition import LayoutRecognizer
from .qrcode import QrCodeRecognizer
from .result import RecognitionResult
from .result_overlay import draw_result_xyz_overlay
from .yarn_recognition import YarnRecognizer


class CameraRecognitionEndpoint:
    """把单台相机包装为可被路由器调用的识别端点。"""

    def __init__(
        self,
        camera: D435CameraDevice,
        recognizer: QrCodeRecognizer,
        recognition_settings: RecognitionSettings,
        storage_settings: StorageSettings,
        debug_settings: DebugSettings | None = None,
        box_recognizer: BoxRecognizer | None = None,
        yarn_recognizer: YarnRecognizer | None = None,
        layout_recognizer: LayoutRecognizer | None = None,
    ) -> None:
        self._camera = camera
        self._recognizer = recognizer
        self._recognition_settings = recognition_settings
        self._storage_settings = storage_settings
        self._debug_settings = debug_settings or DebugSettings()
        self._store = ResultStore(root=storage_settings_path(storage_settings))
        self._task_handlers: dict[str, Callable[[dict[str, Any]], RecognitionResult]] = {
            "qrCode": self._handle_qrcode_task,
        }
        if box_recognizer is not None:
            self._register_box_handlers(box_recognizer)
        if yarn_recognizer is not None:
            self._register_yarn_handlers(yarn_recognizer)
        if layout_recognizer is not None:
            self._register_layout_handlers(layout_recognizer)

    @property
    def online(self) -> bool:
        """返回相机在线状态。"""
        return self._camera.online

    @property
    def busy(self) -> bool:
        """返回识别忙碌状态。"""
        return self._camera.busy

    def register_task_handler(
        self,
        task_type: str,
        handler: Callable[[dict[str, Any]], RecognitionResult],
    ) -> None:
        """注册新的任务处理器，便于后续扩展其他识别功能。"""
        self._task_handlers[task_type] = handler

    def resolve_frame_provider(self, task: dict[str, Any]) -> Callable[[], Any]:
        """测试模式注入样图时优先使用任务自带 frame provider。"""
        provider = task.get("_frame_provider")
        if callable(provider):
            return provider
        return self._camera.latest_frame

    def handle_task(self, task: dict[str, Any]) -> dict[str, Any]:
        """处理上位机下发的单个任务。"""
        task_type = str(task.get("type", ""))
        handler = self._task_handlers.get(task_type)
        if handler is None:
            logger.warning("⚠️ 不支持的识别类型 type=%s", task_type)
            return {"result": "fail", "code": 1004, "point": [0, 0, 0, 0, 0, 0]}

        task_num = str(task.get("taskNum", "manual"))
        received_monotonic = _task_received_monotonic(task)
        self._camera.busy = True
        try:
            result = handler(task)
            elapsed_seconds = _format_elapsed_seconds(time.monotonic() - received_monotonic)
            result_image = self._build_output_result_image(task_type, result)
            self._store.append_result(
                dev=self._camera.dev,
                task_num=task_num,
                result=result.result,
                code=result.code,
                point=result.point,
                recognized_at=result.recognized_at,
                elapsed_seconds=elapsed_seconds,
                result_image=result_image if self._storage_settings.save_result_image else None,
                raw_color=result.raw_color if self._storage_settings.save_raw_color else None,
                raw_depth=result.raw_depth if self._storage_settings.save_raw_depth else None,
            )
            logger.info(
                "✅ 识别完成 dev=%s taskNum=%s result=%s code=%s point=%s elapsed_seconds=%.3f message=%s",
                self._camera.dev,
                task_num,
                result.result,
                result.code,
                result.point,
                elapsed_seconds,
                result.message,
            )
            return {
                "result": result.result,
                "code": result.code,
                "point": result.point,
                "elapsed_seconds": elapsed_seconds,
                "result_image": result_image,
                "message": result.message,
            }
        finally:
            self._camera.busy = False

    def _build_output_result_image(self, task_type: str, result: RecognitionResult) -> Any:
        """按运行期开关决定是否为结果图叠加 XYZ 坐标。"""
        if result.result != "pass":
            return result.result_image
        if not self._debug_settings.show_result_xyz_on_image:
            return result.result_image
        return draw_result_xyz_overlay(result.result_image, task_type=task_type, point=result.point)

    def _handle_qrcode_task(self, task: dict[str, Any]) -> RecognitionResult:
        """处理二维码识别任务。"""
        task_payload = task.get("task", {})
        expected_id = int(task_payload.get("qrID", 0))
        return self._recognizer.recognize(
            frame_provider=self.resolve_frame_provider(task),
            expected_id=expected_id,
            timeout_seconds=self._recognition_settings.timeout_seconds,
            max_frames=self._recognition_settings.max_frames,
            stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
        )

    def _register_box_handlers(self, box_recognizer: BoxRecognizer) -> None:
        """把纸箱系任务注册进当前 endpoint。"""
        self.register_task_handler(
            "boxLocate",
            lambda task: box_recognizer.recognize_box_locate(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "boxCenterSeamLocate",
            lambda task: box_recognizer.recognize_box_center_seam(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "boxLeftCutSeam",
            lambda task: box_recognizer.recognize_box_cut_seam(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                box_lr=int(task.get("task", {}).get("boxLR", 0)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "boxRightCutSeam",
            lambda task: box_recognizer.recognize_box_cut_seam(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                box_lr=int(task.get("task", {}).get("boxLR", 1)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "boxGraspPoint",
            lambda task: box_recognizer.recognize_box_grasp_point(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                box_lr=int(task.get("task", {}).get("boxLR",0)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "boxFlipPage",
            lambda task: box_recognizer.recognize_box_flip_page(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                box_length=int(task.get("task", {}).get("boxLength", 620)),
                box_width=int(task.get("task", {}).get("boxWidth", 400)),
                flip_direction=int(task.get("task", {}).get("flipDirection", 1)),
                sort_rule=int(task.get("task", {}).get("sortRule", 1)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )

    def _register_yarn_handlers(self, yarn_recognizer: YarnRecognizer) -> None:
        """把纱锭系任务注册进当前 endpoint。"""
        self.register_task_handler(
            "globalYarnSpindle",
            lambda task: yarn_recognizer.recognize_global_yarn_spindle(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                diameter=int(task.get("task", {}).get("diameter", 200)),
                inner_d=int(task.get("task", {}).get("innerD", 80)),
                spindles_count=int(task.get("task", {}).get("spindlesCnt", 6)),
                box_length=int(task.get("task", {}).get("boxLength", 670)),
                box_width=int(task.get("task", {}).get("boxWidth", 440)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "singleYarnSpindle",
            lambda task: yarn_recognizer.recognize_single_yarn_spindle(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                diameter=int(task.get("task", {}).get("diameter", 200)),
                inner_d=int(task.get("task", {}).get("innerD", 80)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )

    def _register_layout_handlers(self, layout_recognizer: LayoutRecognizer) -> None:
        """把高度、托盘和放置位任务注册进当前 endpoint。"""
        self.register_task_handler(
            "height",
            lambda task: layout_recognizer.recognize_height(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                area_length=int(task.get("task", {}).get("areaLength", 1000)),
                area_width=int(task.get("task", {}).get("areaWidth", 720)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "pallet",
            lambda task: layout_recognizer.recognize_pallet(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                qr_id=int(task.get("task", {}).get("qrID", 0)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )
        self.register_task_handler(
            "yarnSpindlePlacement",
            lambda task: layout_recognizer.recognize_yarn_spindle_placement(
                frame_provider=self.resolve_frame_provider(task),
                timeout_seconds=self._recognition_settings.timeout_seconds,
                max_frames=self._recognition_settings.max_frames,
                diameter=int(task.get("task", {}).get("diameter", 200)),
                spindle_height=int(task.get("task", {}).get("spindleHeight", 400)),
                placement_lr=int(task.get("task", {}).get("placementLR", 1)),
                region_width_mm=int(task.get("task", {}).get("regionWidth", 0)),
                region_height_mm=int(task.get("task", {}).get("regionHeight", 0)),
                add_d_mm=int(task.get("task", {}).get("addD", 0)),
                center_x_mm=int(task.get("task", {}).get("centerX", 0)),
                center_y_mm=int(task.get("task", {}).get("centerY", 0)),
                stable_tolerance_mm=self._recognition_settings.stable_coordinate_tolerance_mm,
            ),
        )


def storage_settings_path(settings: StorageSettings):
    """把保存根目录统一放在 storage root 下。"""
    from pathlib import Path

    return Path(settings.root)


def _task_received_monotonic(task: dict[str, Any]) -> float:
    """读取任务接收时刻，缺省时用当前时间兼容内部直接调用。"""
    value = task.get("_received_monotonic")
    if isinstance(value, (int, float)):
        return float(value)
    return time.monotonic()


def _format_elapsed_seconds(elapsed_seconds: float) -> float:
    """耗时统一按秒记录到毫秒，避免快速任务显示为 0。"""
    return max(round(elapsed_seconds, 3), 0.001)
