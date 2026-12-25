"""GUI 控制器。"""

from __future__ import annotations

import time
from datetime import datetime
from itertools import count
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QImage

from config.log import logger
from config.settings import AppSettings, SampleIntrinsicsSettings, save_settings
from unboxing_vision.camera.frame import CameraIntrinsics, pixel_to_xyz
from unboxing_vision.camera.manager import CameraManager
from unboxing_vision.image_io import write_image
from unboxing_vision.vision import process_debug
from unboxing_vision.vision.sample_frames import build_sample_frame_provider, find_sample_frame_pairs
from unboxing_vision.vision.router import VisionTaskRouter
from unboxing_vision.vision.task_types import get_test_task_definition

from .main_window import MainWindow

_TEST_TASK_COUNTER = count(1)


class MainController(QObject):
    """连接 GUI 与后台服务。"""

    def __init__(
        self,
        window: MainWindow,
        settings: AppSettings,
        camera_manager: CameraManager,
        router: VisionTaskRouter,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._settings = settings
        self._camera_manager = camera_manager
        self._router = router
        self._latest_result_images: dict[str, np.ndarray] = {}
        self._displayed_result_task_type = ""
        self._last_preview_error_log = 0.0
        self._test_dev = ""
        self._test_task_type = "qrCode"
        self._test_source_mode = "sample"
        self._sample_intrinsics = _to_camera_intrinsics(settings.debug.sample_intrinsics)
        self._test_worker: RecognitionWorker | None = None

        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.refresh_frames)

        self._test_timer = QTimer(self)
        self._test_timer.setInterval(500)
        self._test_timer.timeout.connect(self._run_continuous_test_once)

        self._connect_signals()
        self._window.set_devices(list(self._camera_manager.devices.keys()))
        self._window.set_settings_values(
            tcp_host=settings.tcp.host,
            tcp_port=settings.tcp.port,
            timeout_seconds=int(settings.recognition.timeout_seconds),
            max_frames=settings.recognition.max_frames,
            stable_coordinate_tolerance_mm=int(settings.recognition.stable_coordinate_tolerance_mm),
            save_result_image=settings.storage.save_result_image,
            save_raw_color=settings.storage.save_raw_color,
            save_raw_depth=settings.storage.save_raw_depth,
            show_result_xyz_on_image=settings.debug.show_result_xyz_on_image,
            show_process_image=settings.debug.show_process_image,
        )

    def start(self) -> None:
        """启动 GUI 刷新。"""
        self._timer.start()

    def stop(self) -> None:
        """停止 GUI 刷新和测试任务。"""
        self._timer.stop()
        self._test_timer.stop()
        if self._test_worker is not None and self._test_worker.isRunning():
            self._test_worker.wait(5000)

    @Slot()
    def refresh_frames(self) -> None:
        """刷新实时图像。"""
        dev = self._window.current_dev()
        camera = self._camera_manager.get(dev)
        frame = camera.latest_frame() if camera is not None else None
        self._window.update_frame_rate(camera.frame_fps if camera is not None else 0.0)
        if frame is None:
            self._window.set_stream_state("相机离线" if camera is None else "等待帧")
            self._window.color_view.set_image(None, "RGB 实时图\n相机离线或暂无帧")
            self._window.depth_view.set_image(None, "Depth 实时图\n相机离线或暂无帧")
            self._refresh_result_view()
            return

        self._window.set_stream_state("在线")
        try:
            color_image = _bgr_to_qimage(frame.color, max_size=(640, 360))
            depth_image = _depth_to_qimage(frame.depth, max_size=(640, 360))
        except (MemoryError, cv2.error) as exc:
            now = time.monotonic()
            if now - self._last_preview_error_log >= 5.0:
                logger.warning("Live preview conversion failed; skipping frame error=%s", exc)
                self._last_preview_error_log = now
            return
        self._window.color_view.set_image(
            color_image,
            "RGB 实时图",
            source_size=(frame.color.shape[1], frame.color.shape[0]),
        )
        self._window.depth_view.set_image(
            depth_image,
            "Depth 实时图",
            source_size=(frame.depth.shape[1], frame.depth.shape[0]),
        )
        self._refresh_result_view()

    @Slot(str)
    def run_test(self, dev: str) -> None:
        """启动连续测试模式。"""
        self._test_dev = dev
        self._test_task_type = self._window.current_task_type()
        self._test_source_mode = self._window.current_test_source_mode()
        self._test_timer.start()
        self._window.set_test_running(True)
        self._window.append_log(
            f"{datetime.now():%H:%M:%S} 开始连续识别 dev={dev} type={self._test_task_type} source={self._test_source_mode}"
        )
        self._log_test_source_mode()
        self._run_continuous_test_once()

    @Slot()
    def stop_test(self) -> None:
        """停止连续测试模式。"""
        self._test_timer.stop()
        self._window.set_test_running(False)
        self._window.append_log(f"{datetime.now():%H:%M:%S} 停止连续识别")

    @Slot()
    def save_current_frame(self) -> None:
        """一键保存当前 RGB 和 depth。"""
        dev = self._window.current_dev()
        camera = self._camera_manager.get(dev)
        frame = camera.latest_frame() if camera is not None else None
        if frame is None:
            self._window.append_log("当前无相机帧可保存")
            return
        root = Path(self._settings.storage.root) / datetime.now().strftime("%Y-%m-%d") / "manual"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%H%M%S")
        write_image(root / f"{dev}_{stamp}_rgb.jpg", frame.color)
        write_image(root / f"{dev}_{stamp}_depth.png", frame.depth)
        self._window.append_log(f"已保存当前帧: {root}")

    @Slot(int, int)
    def show_pixel_coordinate(self, px: int, py: int) -> None:
        """显示点击像素的 RGB 坐标和空间坐标。"""
        dev = self._window.current_dev()
        camera = self._camera_manager.get(dev)
        frame = camera.latest_frame() if camera is not None else None
        if frame is None or py >= frame.depth.shape[0] or px >= frame.depth.shape[1]:
            self._window.update_coordinate(f"px={px}, py={py}, x=-, y=-, z=-")
            return
        depth_mm = float(frame.depth[py, px]) * frame.depth_scale * 1000.0
        x, y, z = pixel_to_xyz(px=px, py=py, depth_mm=depth_mm, intrinsics=frame.intrinsics)
        self._window.update_coordinate(f"px={px}, py={py}, x={x:.1f}, y={y:.1f}, z={z:.1f}")

    @Slot()
    def save_settings(self) -> None:
        """保存设置页参数，并让运行期识别参数立即生效。"""
        values = self._window.settings_values()
        self._settings.tcp.host = str(values["tcp_host"]) or self._settings.tcp.host
        self._settings.tcp.port = int(values["tcp_port"])
        self._settings.recognition.timeout_seconds = float(values["timeout_seconds"])
        self._settings.recognition.max_frames = int(values["max_frames"])
        self._settings.recognition.stable_coordinate_tolerance_mm = float(values["stable_coordinate_tolerance_mm"])
        self._settings.storage.save_result_image = bool(values["save_result_image"])
        self._settings.storage.save_raw_color = bool(values["save_raw_color"])
        self._settings.storage.save_raw_depth = bool(values["save_raw_depth"])
        self._settings.debug.show_result_xyz_on_image = bool(values["show_result_xyz_on_image"])
        self._settings.debug.show_process_image = bool(values["show_process_image"])
        process_debug.set_show_process_image_enabled(self._settings.debug.show_process_image)
        path = save_settings(self._settings)
        self._window.append_log(f"设置已保存: {path}")

    @Slot()
    def clear_process_windows(self) -> None:
        """手动清空当前所有过程图窗口，方便重新观察下一轮识别。"""
        process_debug.close_process_windows()
        self._window.append_log(f"{datetime.now():%H:%M:%S} 已清空过程图窗口")

    @Slot()
    def _run_continuous_test_once(self) -> None:
        """模拟上位机下发一次测试模式识别任务。"""
        if self._test_worker is not None and self._test_worker.isRunning():
            return
        dev = self._test_dev or self._window.current_dev()
        if not dev:
            self.stop_test()
            return
        if self._settings.debug.sync_test_recognition:
            result = dispatch_test_task(
                dev,
                self._test_task_type,
                self._router,
                source_mode=self._test_source_mode,
                sample_intrinsics=self._sample_intrinsics,
            )
            self._handle_test_result(dev, self._test_task_type, result)
            return
        self._test_worker = RecognitionWorker(
            dev=dev,
            task_type=self._test_task_type,
            source_mode=self._test_source_mode,
            sample_intrinsics=self._sample_intrinsics,
            router=self._router,
            parent=self,
        )
        self._test_worker.result_ready.connect(self._handle_test_result)
        self._test_worker.finished.connect(self._clear_test_worker)
        self._test_worker.start()

    @Slot(str, str, object)
    def _handle_test_result(self, dev: str, task_type: str, result: dict[str, object]) -> None:
        """处理测试识别线程返回结果。"""
        image = result.get("result_image")
        if isinstance(image, np.ndarray):
            self._latest_result_images[task_type] = image
            self._window.set_result_image(task_type, _bgr_to_qimage(image))
            self._displayed_result_task_type = task_type
        self._window.switch_result_tab(task_type)
        log_recognition_result(dev, result)
        self._window.append_log(f"{datetime.now():%H:%M:%S} dev={dev} {format_result_for_log(result)}")

    @Slot()
    def _clear_test_worker(self) -> None:
        """释放已结束的测试识别线程引用。"""
        if self._test_worker is not None:
            self._test_worker.deleteLater()
            self._test_worker = None

    def _connect_signals(self) -> None:
        """连接 GUI 信号到控制器。"""
        self._window.test_requested.connect(self.run_test)
        self._window.stop_test_requested.connect(self.stop_test)
        self._window.save_frame_requested.connect(self.save_current_frame)
        self._window.clear_process_windows_requested.connect(self.clear_process_windows)
        self._window.settings_save_requested.connect(self.save_settings)
        self._window.exit_requested.connect(self._window.close)
        self._window.pixel_requested.connect(self.show_pixel_coordinate)

    def _refresh_result_view(self) -> None:
        """按当前结果页签刷新对应任务的最后一张识别结果图。"""
        task_type = self._window.current_result_task_type()
        if not task_type or task_type == self._displayed_result_task_type:
            return
        image = self._latest_result_images.get(task_type)
        if image is None:
            self._window.show_result_placeholder(task_type)
            self._displayed_result_task_type = task_type
            return
        try:
            self._window.set_result_image(task_type, _bgr_to_qimage(image))
            self._displayed_result_task_type = task_type
        except (MemoryError, cv2.error) as exc:
            logger.warning("Result image conversion failed task=%s error=%s", task_type, exc)

    def _log_test_source_mode(self) -> None:
        """把当前测试模式的数据来源写入 GUI log。"""
        if self._test_source_mode == "live":
            self._window.append_log(f"{datetime.now():%H:%M:%S} 测试图像来源: 实时图像")
            return

        definition = get_test_task_definition(self._test_task_type)
        if find_sample_frame_pairs(definition.sample_prefix, root=Path("img")):
            self._window.append_log(
                f"{datetime.now():%H:%M:%S} 测试图像来源: 样图 prefix={definition.sample_prefix}"
            )
            return

        logger.warning(
            "⚠️ 测试模式未找到样图 type=%s prefix=%s，已回退实时图像",
            self._test_task_type,
            definition.sample_prefix,
        )
        self._window.append_log(
            f"{datetime.now():%H:%M:%S} 测试图像来源: 未找到样图，已回退实时图像"
        )


class RecognitionWorker(QThread):
    """在后台线程执行一次测试识别，避免阻塞 GUI 主线程。"""

    result_ready = Signal(str, str, object)

    def __init__(
        self,
        dev: str,
        task_type: str,
        source_mode: str,
        sample_intrinsics: CameraIntrinsics,
        router: VisionTaskRouter,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._dev = dev
        self._task_type = task_type
        self._source_mode = source_mode
        self._sample_intrinsics = sample_intrinsics
        self._router = router

    def run(self) -> None:
        """执行一次模拟上位机识别任务。"""
        result = dispatch_test_task(
            self._dev,
            self._task_type,
            self._router,
            source_mode=self._source_mode,
            sample_intrinsics=self._sample_intrinsics,
        )
        self.result_ready.emit(self._dev, self._task_type, result)


def _bgr_to_qimage(image: np.ndarray, max_size: tuple[int, int] | None = None) -> QImage:
    """把 OpenCV BGR 图像转换为 Qt 图像。"""
    source = _resize_preview(image, max_size) if max_size is not None else image
    rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    bytes_per_line = channels * width
    return QImage(rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).copy()


def _depth_to_qimage(depth: np.ndarray, max_size: tuple[int, int] | None = None) -> QImage:
    """把 depth 图转为便于观察的伪彩色图。"""
    if depth.size == 0:
        return QImage()
    source = _resize_preview(depth, max_size) if max_size is not None else depth
    normalized = cv2.normalize(source, None, 0, 255, cv2.NORM_MINMAX)
    color = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_JET)
    return _bgr_to_qimage(color)


def _resize_preview(image: np.ndarray, max_size: tuple[int, int]) -> np.ndarray:
    if image.size == 0:
        return image
    max_width, max_height = max_size
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale >= 1.0:
        return image
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def format_result_for_log(result: dict[str, object]) -> str:
    """格式化识别结果日志，过滤图像等不可读大对象。"""
    fields = []
    for key in ("result", "code", "point", "elapsed_seconds", "message"):
        if key in result:
            fields.append(f"{key}={result[key]}")
    return " ".join(fields)


def log_recognition_result(dev: str, result: dict[str, object]) -> None:
    """把 GUI 识别结果同步写入系统日志。"""
    logger.info("✅ 识别结果 dev=%s %s", dev, format_result_for_log(result))


def dispatch_test_qrcode_task(dev: str, router: VisionTaskRouter) -> dict[str, object]:
    """构造测试模式二维码任务并分发。"""
    return dispatch_test_task(dev=dev, task_type="qrCode", router=router)


def dispatch_test_task(
    dev: str,
    task_type: str,
    router: VisionTaskRouter,
    sample_root: Path = Path("img"),
    source_mode: str = "sample",
    sample_intrinsics: CameraIntrinsics | None = None,
) -> dict[str, object]:
    """构造测试模式任务并按任务类型注入默认参数。"""
    definition = get_test_task_definition(task_type)
    task_num = f"{task_type}{datetime.now().strftime('%Y%m%d%H%M%S')}{next(_TEST_TASK_COUNTER):06d}"
    task = {
        "eid": "VISUAL",
        "dev": dev,
        "type": task_type,
        "taskNum": task_num,
        "task": dict(definition.task_payload),
        "sendTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "_received_monotonic": time.monotonic(),
    }
    if source_mode == "sample":
        frame_provider = build_sample_frame_provider(
            prefix=definition.sample_prefix,
            root=sample_root,
            intrinsics=sample_intrinsics,
        )
        if frame_provider is not None:
            task["_frame_provider"] = frame_provider
    return router.dispatch(task)


def _to_camera_intrinsics(settings: SampleIntrinsicsSettings) -> CameraIntrinsics:
    """把配置中的测试模式样图内参转换为运行期对象。"""
    return CameraIntrinsics(
        width=settings.width,
        height=settings.height,
        fx=settings.fx,
        fy=settings.fy,
        ppx=settings.ppx,
        ppy=settings.ppy,
    )
