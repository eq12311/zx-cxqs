"""多相机视觉任务路由。"""

from __future__ import annotations

from typing import Any, Protocol

from config.log import logger


class CameraTaskEndpoint(Protocol):
    """可执行视觉任务的相机端点接口。"""

    online: bool
    busy: bool

    def handle_task(self, task: dict[str, Any]) -> dict[str, Any]:
        """处理单个视觉任务并返回协议结果。"""


class VisionTaskRouter:
    """根据任务中的 `dev` 字段分发到对应相机。"""

    def __init__(self, cameras: dict[str, CameraTaskEndpoint]) -> None:
        self._cameras = cameras

    def dispatch(self, task: dict[str, Any]) -> dict[str, Any]:
        """分发任务到指定相机，异常状态按协议返回错误码。"""
        dev = str(task.get("dev", ""))
        camera = self._cameras.get(dev)
        if camera is None:
            logger.warning("⚠️ 未找到任务指定相机 dev=%s", dev)
            return {"code": 9003}
        if not camera.online:
            logger.warning("⚠️ 相机离线 dev=%s", dev)
            return {"code": 9002}
        if camera.busy:
            logger.warning("⚠️ 相机忙碌 dev=%s", dev)
            return {"code": 9001}
        return camera.handle_task(task)

