"""D435 相机采集服务。"""

from __future__ import annotations

from collections import deque
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from config.log import logger
from config.settings import CameraSettings

from .frame import CameraFrame, CameraIntrinsics


class D435CameraDevice:
    """D435 后台采集线程，只保留最新对齐帧。"""

    def __init__(self, settings: CameraSettings, reconnect_interval_seconds: float = 3.0) -> None:
        self.settings = settings
        self.dev = settings.dev
        self._reconnect_interval_seconds = reconnect_interval_seconds
        self._frame_lock = threading.Lock()
        self._latest_frame: CameraFrame | None = None
        self._online = False
        self._busy = False
        self._frame_rate = FrameRateMeter()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def online(self) -> bool:
        """返回相机在线状态。"""
        return self._online

    @property
    def busy(self) -> bool:
        """返回相机任务忙碌状态。"""
        return self._busy

    @property
    def frame_fps(self) -> float:
        """返回最近采集帧率。"""
        return self._frame_rate.fps

    @busy.setter
    def busy(self, value: bool) -> None:
        self._busy = value

    def start(self) -> None:
        """启动采集线程。"""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.dev}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止采集线程。"""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def latest_frame(self) -> CameraFrame | None:
        """读取最新帧；旧帧在采集时已被覆盖丢弃。"""
        with self._frame_lock:
            return self._latest_frame

    def _run(self) -> None:
        """自动连接相机并在异常后重连。"""
        while not self._stop_event.is_set():
            pipeline: Any | None = None
            try:
                pipeline, align, depth_scale = self._open_pipeline()
                self._online = True
                logger.info("✅ 相机已连接 dev=%s", self.dev)
                while not self._stop_event.is_set():
                    self._capture_once(pipeline, align, depth_scale)
            except Exception as exc:
                self._online = False
                logger.warning("⚠️ 相机采集异常 dev=%s error=%s", self.dev, exc)
                time.sleep(self._reconnect_interval_seconds)
            finally:
                self._online = False
                if pipeline is not None:
                    try:
                        pipeline.stop()
                    except Exception as exc:
                        logger.debug("🔍 停止相机 pipeline 异常 dev=%s error=%s", self.dev, exc)

    def _open_pipeline(self) -> tuple[Any, Any, float]:
        """打开 RealSense pipeline。

        延迟导入 `pyrealsense2`，使无硬件或驱动异常时程序仍可启动 GUI。
        """
        import pyrealsense2 as rs

        available_serials = list_connected_realsense_serials(rs)
        validate_serial_match_requirement(self.settings, available_serials)

        pipeline = rs.pipeline()
        config = rs.config()
        if self.settings.serial:
            config.enable_device(self.settings.serial)
        config.enable_stream(
            rs.stream.color,
            self.settings.color_width,
            self.settings.color_height,
            rs.format.bgr8,
            self.settings.fps,
        )
        config.enable_stream(
            rs.stream.depth,
            self.settings.color_width,
            self.settings.color_height,
            rs.format.z16,
            self.settings.fps,
        )
        profile = pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
        align = rs.align(rs.stream.color)
        return pipeline, align, depth_scale

    def _capture_once(self, pipeline: Any, align: Any, depth_scale: float) -> None:
        """采集并保存一帧 RGB 对齐 depth。"""
        frames = pipeline.wait_for_frames(5000)
        aligned_frames = align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return

        color = np.asanyarray(color_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).copy()
        video_profile = color_frame.profile.as_video_stream_profile()
        intr = video_profile.intrinsics
        intrinsics = CameraIntrinsics(
            width=int(intr.width),
            height=int(intr.height),
            fx=float(intr.fx),
            fy=float(intr.fy),
            ppx=float(intr.ppx),
            ppy=float(intr.ppy),
        )
        frame = CameraFrame(color=color, depth=depth, intrinsics=intrinsics, depth_scale=depth_scale)
        with self._frame_lock:
            self._latest_frame = frame
        self._frame_rate.record(time.monotonic())


@dataclass
class FrameRateMeter:
    """基于最近帧时间估算实际采集 FPS。"""

    max_samples: int = 30
    _timestamps: deque[float] = field(default_factory=deque)

    def record(self, timestamp: float) -> None:
        """记录一帧采集完成时间。"""
        self._timestamps.append(timestamp)
        while len(self._timestamps) > self.max_samples:
            self._timestamps.popleft()

    @property
    def fps(self) -> float:
        """返回最近采集帧率。"""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return round((len(self._timestamps) - 1) / elapsed, 1)


def list_connected_realsense_serials(rs_module: Any) -> list[str]:
    """枚举当前连接的 RealSense 设备 SN。"""
    context = rs_module.context()
    serials: list[str] = []
    for device in context.query_devices():
        serials.append(str(device.get_info(rs_module.camera_info.serial_number)))
    return serials


def validate_serial_match_requirement(settings: CameraSettings, available_serials: list[str]) -> None:
    """校验相机 SN 匹配要求。

    :raises RuntimeError: 开启 SN 匹配但未配置 SN，或当前设备列表中不存在该 SN。
    """
    if not settings.require_serial_match:
        return
    if not settings.serial:
        raise RuntimeError(f"dev={settings.dev} 已开启 SN 匹配，但未配置相机 SN")
    if settings.serial not in available_serials:
        raise RuntimeError(
            f"dev={settings.dev} 未找到匹配相机 SN={settings.serial}，当前可用 SN={available_serials}"
        )
