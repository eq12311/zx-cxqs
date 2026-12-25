"""应用运行时装配。"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from config.log import logger
from config.settings import AppSettings, load_settings, save_settings
from unboxing_vision.camera.manager import CameraManager
from unboxing_vision.communication.tcp_client import TcpVisionClient
from unboxing_vision.gui.controller import MainController
from unboxing_vision.gui.main_window import MainWindow
from unboxing_vision.storage.cleanup import cleanup_old_daily_folders
from unboxing_vision.vision.box_recognition import BoxRecognizer
from unboxing_vision.vision.endpoint import CameraRecognitionEndpoint
from unboxing_vision.vision.layout_recognition import LayoutRecognizer
from unboxing_vision.vision import process_debug
from unboxing_vision.vision.qrcode import QrCodeRecognizer
from unboxing_vision.vision.router import VisionTaskRouter
from unboxing_vision.vision.yarn_recognition import YarnRecognizer

try:
    from qfluentwidgets import Theme, setTheme, setThemeColor
except Exception:  # pragma: no cover - 缺少 Fluent 依赖时继续保留基础界面可用
    Theme = None
    setTheme = None
    setThemeColor = None


class VisionApplication:
    """负责组装并管理应用生命周期。"""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.camera_manager = CameraManager(settings)
        recognizer = QrCodeRecognizer()
        box_recognizer = BoxRecognizer()
        yarn_recognizer = YarnRecognizer(debug_settings=settings.debug)
        layout_recognizer = LayoutRecognizer()
        endpoints = {
            dev: CameraRecognitionEndpoint(
                camera=device,
                recognizer=recognizer,
                recognition_settings=settings.recognition,
                storage_settings=settings.storage,
                debug_settings=settings.debug,
                box_recognizer=box_recognizer,
                yarn_recognizer=yarn_recognizer,
                layout_recognizer=layout_recognizer,
            )
            for dev, device in self.camera_manager.devices.items()
        }
        self.router = VisionTaskRouter(endpoints)
        self.tcp_client = TcpVisionClient(
            settings.tcp,
            self.router,
            heartbeat_devs=list(self.camera_manager.devices.keys()),
            camera_online_provider=self._camera_online_states,
        )
        self.window = MainWindow()
        self.controller = MainController(self.window, settings, self.camera_manager, self.router)
        self._last_cleanup_day: date | None = None
        self._cleanup_timer = QTimer()
        self._cleanup_timer.setInterval(60 * 60 * 1000)
        self._cleanup_timer.timeout.connect(self.run_daily_cleanup)

    def start(self) -> None:
        """启动后台服务和 GUI 刷新。"""
        logger.info("🚀 启动拆箱取纱视觉识别程序")
        process_debug.set_show_process_image_enabled(self.settings.debug.show_process_image)
        self.run_daily_cleanup()
        self.camera_manager.start_all()
        self.tcp_client.start()
        self.controller.start()
        self._cleanup_timer.start()
        self.window.show()

    def run_daily_cleanup(self) -> None:
        """启动时和跨天后每天最多清理一次历史目录。"""
        today = date.today()
        if self._last_cleanup_day == today:
            return
        removed = cleanup_old_daily_folders(
            Path(self.settings.storage.root),
            today=today,
            retention_days=self.settings.storage.retention_days,
        )
        self._last_cleanup_day = today
        if removed:
            logger.info("✅ 已清理历史目录 count=%s", len(removed))

    def _camera_online_states(self) -> dict[str, bool]:
        """返回当前相机在线状态，供 TCP 主动上报状态变化。"""
        return {
            dev: bool(device.online)
            for dev, device in self.camera_manager.devices.items()
        }

    def stop(self) -> None:
        """停止后台服务。"""
        logger.info("✅ 正在退出拆箱取纱视觉识别程序")
        self._cleanup_timer.stop()
        self.controller.stop()
        self.tcp_client.stop()
        self.camera_manager.stop_all()
        process_debug.close_process_windows()


def run() -> int:
    """启动 PySide6 应用。"""
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    _load_qss(app)
    settings_path = Path("config/settings.json")
    settings = load_settings(settings_path)
    if not settings_path.exists():
        save_settings(settings, settings_path)

    runtime = VisionApplication(settings)
    app.aboutToQuit.connect(runtime.stop)
    runtime.start()
    return app.exec()


def _load_qss(app: QApplication) -> None:
    """加载 GUI 样式。"""
    if setTheme is not None and Theme is not None:
        setTheme(Theme.DARK)
    if setThemeColor is not None:
        # 统一 Fluent 控件强调色，避免导航和强调控件与石墨灰主题割裂。
        setThemeColor(QColor("#73828d"))
    qss_path = Path(__file__).resolve().parents[1] / "gui" / "styles" / "main.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
