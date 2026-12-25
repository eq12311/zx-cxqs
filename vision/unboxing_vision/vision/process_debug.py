"""统一管理识别过程图调试显示。"""

from __future__ import annotations

import time
from threading import Lock

import cv2
import numpy as np

from config.log import logger

_SHOW_PROCESS_IMAGE_ENABLED = False
_WINDOW_LOCK = Lock()
_CLOSE_PROCESS_WINDOWS_REQUESTED = False
_SUPPRESS_PROCESS_IMAGE_SECONDS = 0.2
_SUPPRESS_PROCESS_IMAGE_UNTIL = 0.0


def set_show_process_image_enabled(enabled: bool) -> None:
    """更新全局过程图显示开关。"""
    global _SHOW_PROCESS_IMAGE_ENABLED
    enabled = bool(enabled)
    _SHOW_PROCESS_IMAGE_ENABLED = enabled
    if not enabled:
        close_process_windows()


def is_process_image_enabled() -> bool:
    """Return whether intermediate images are currently displayed."""
    return _SHOW_PROCESS_IMAGE_ENABLED


def show_process_image(window_name: str, image: np.ndarray | None) -> None:
    """按开关状态显示识别过程图。"""
    with _WINDOW_LOCK:
        if _consume_close_request_locked():
            return
        if not _SHOW_PROCESS_IMAGE_ENABLED or image is None or image.size == 0:
            return
        if time.monotonic() < _SUPPRESS_PROCESS_IMAGE_UNTIL:
            return
        cv2.imshow(window_name, image)
        cv2.waitKey(1)


def close_process_windows() -> None:
    """请求关闭所有识别过程图窗口，避免 GUI 线程被 OpenCV 阻塞。"""
    global _CLOSE_PROCESS_WINDOWS_REQUESTED, _SUPPRESS_PROCESS_IMAGE_UNTIL
    with _WINDOW_LOCK:
        _CLOSE_PROCESS_WINDOWS_REQUESTED = True
        # 清理后短暂抑制重绘，避免连续识别立刻把窗口重新弹出。
        _SUPPRESS_PROCESS_IMAGE_UNTIL = time.monotonic() + _SUPPRESS_PROCESS_IMAGE_SECONDS


def _consume_close_request_locked() -> bool:
    """在过程图刷新线程中消费窗口清理请求。"""
    global _CLOSE_PROCESS_WINDOWS_REQUESTED, _SUPPRESS_PROCESS_IMAGE_UNTIL
    if not _CLOSE_PROCESS_WINDOWS_REQUESTED:
        return False
    _CLOSE_PROCESS_WINDOWS_REQUESTED = False
    try:
        cv2.destroyAllWindows()
    except Exception as exc:  # pragma: no cover - 无图形环境时允许忽略销毁异常
        logger.debug("🔍 关闭识别过程图窗口失败 reason=%s", exc)
    _SUPPRESS_PROCESS_IMAGE_UNTIL = time.monotonic() + _SUPPRESS_PROCESS_IMAGE_SECONDS
    return True
