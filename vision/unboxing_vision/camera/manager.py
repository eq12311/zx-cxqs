"""多相机管理。"""

from __future__ import annotations

from config.settings import AppSettings

from .device import D435CameraDevice


class CameraManager:
    """管理多台相机采集线程。"""

    def __init__(self, settings: AppSettings) -> None:
        self.devices = {
            camera_settings.dev: D435CameraDevice(
                camera_settings,
                reconnect_interval_seconds=settings.tcp.reconnect_interval_seconds,
            )
            for camera_settings in settings.cameras
        }

    def start_all(self) -> None:
        """启动全部相机线程。"""
        for device in self.devices.values():
            device.start()

    def stop_all(self) -> None:
        """停止全部相机线程。"""
        for device in self.devices.values():
            device.stop()

    def get(self, dev: str) -> D435CameraDevice | None:
        """按设备号获取相机。"""
        return self.devices.get(dev)

