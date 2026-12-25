"""上位机 TCP client。"""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime
from typing import Any, Callable

from config.log import logger
from config.settings import TcpSettings
from unboxing_vision.communication.protocol import (
    JsonStreamDecoder,
    build_ack_message,
    build_heartbeat,
    build_status_report,
    build_task_feedback,
    encode_message,
)
from unboxing_vision.vision.router import VisionTaskRouter


class TcpVisionClient:
    """连接上位机服务端并处理识别指令。"""

    def __init__(
        self,
        settings: TcpSettings,
        router: VisionTaskRouter,
        heartbeat_devs: list[str] | None = None,
        camera_online_provider: Callable[[], dict[str, bool]] | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._router = router
        self._heartbeat_devs = heartbeat_devs or ["DC1"]
        self._camera_online_provider = camera_online_provider
        self._last_camera_online: dict[str, bool] = {}
        self._status_callback = status_callback
        self._decoder = JsonStreamDecoder()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket_lock = threading.Lock()
        self._socket: socket.socket | None = None

    def start(self) -> None:
        """启动 TCP 后台线程。"""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="tcp-client", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止 TCP 后台线程。"""
        self._stop_event.set()
        self._close_socket()
        if self._thread:
            self._thread.join(timeout=2.0)

    def send(self, message: dict[str, Any]) -> bool:
        """发送一条 JSON 消息。"""
        with self._socket_lock:
            sock = self._socket
            if sock is None:
                return False
        try:
            sock.sendall(encode_message(message))
            return True
        except OSError as exc:
            logger.warning("⚠️ TCP 发送失败 error=%s", exc)
            self._close_socket()
            return False

    def _run(self) -> None:
        """循环连接上位机，断线后按配置重连。"""
        while not self._stop_event.is_set():
            try:
                self._connect_and_receive()
            except OSError as exc:
                logger.warning("⚠️ TCP 连接异常 host=%s port=%s error=%s", self._settings.host, self._settings.port, exc)
                self._emit_status("TCP 未连接，等待重连")
                time.sleep(self._settings.reconnect_interval_seconds)
            finally:
                self._close_socket()

    def _connect_and_receive(self) -> None:
        """建立连接并持续接收上位机任务。"""
        with socket.create_connection((self._settings.host, self._settings.port), timeout=3.0) as sock:
            sock.settimeout(1.0)
            with self._socket_lock:
                self._socket = sock
            logger.info("✅ TCP 已连接 host=%s port=%s", self._settings.host, self._settings.port)
            self._emit_status("TCP 已连接")
            last_heartbeat = 0.0

            while not self._stop_event.is_set():
                if time.monotonic() - last_heartbeat >= self._settings.heartbeat_interval_seconds:
                    for dev in self._heartbeat_devs:
                        self.send(build_heartbeat(dev=dev, now=_now_text()))
                    last_heartbeat = time.monotonic()
                self._report_camera_status_changes()
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    raise OSError("server closed")
                for message in self._decoder.feed(chunk):
                    self._handle_message(message)

    def _handle_message(self, message: dict[str, Any]) -> None:
        """处理上位机下发 JSON 指令。"""
        if "task" not in message:
            logger.warning("⚠️ 非任务消息 type=%s", message.get("type"))
            return
        task_type = str(message.get("type", ""))
        task_num = str(message.get("taskNum", ""))
        command_content = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        logger.info("📥 收到上位机指令 type=%s taskNum=%s content=%s", task_type, task_num, command_content)
        message["_received_monotonic"] = time.monotonic()
        self.send(build_ack_message(task_num=task_num, result=True, now=_now_text()))

        result = self._router.dispatch(message)
        feedback = build_task_feedback(
            task_type=task_type,
            dev=str(message.get("dev", "")),
            task_num=task_num,
            result=str(result.get("result", "fail")),
            point=result.get("point", [0, 0, 0, 0, 0, 0]),
            code=int(result.get("code", 1001)),
            now=_now_text(),
        )
        self.send(feedback)

    def _report_camera_status_changes(self) -> None:
        """相机在线状态变化时主动上报，避免周期性刷报文。

        触发条件：
        - 首次采集到该设备状态：按当前状态上报一次，确保上位机拿到初始状态。
        - 在线 → 离线：上报 code=9002。
        - 离线 → 在线（重连恢复）：上报 code=0。
        - 状态未变化：跳过。
        """
        if self._camera_online_provider is None:
            return
        states = self._camera_online_provider()
        for dev, online in states.items():
            first_seen = dev not in self._last_camera_online
            # 首次见到时用当前值兜底，避免误判为状态变化
            previous_online = self._last_camera_online.get(dev, online)
            self._last_camera_online[dev] = online
            if not first_seen and online == previous_online:
                continue
            code = 0 if online else 9002
            now = _now_text()
            task_num = f"StatusReport{_task_time_suffix(now)}"
            self.send(build_status_report(dev=dev, task_num=task_num, code=code, now=now))

    def _close_socket(self) -> None:
        """关闭当前 socket。"""
        with self._socket_lock:
            sock = self._socket
            self._socket = None
        if sock is None:
            return
        try:
            sock.close()
        except OSError as exc:
            logger.debug("🔍 TCP socket 关闭异常 error=%s", exc)

    def _emit_status(self, text: str) -> None:
        """通知 GUI 或调用方当前 TCP 状态。"""
        if self._status_callback is not None:
            self._status_callback(text)


def _now_text() -> str:
    """返回协议要求的时间字符串。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _task_time_suffix(now: str) -> str:
    """把协议时间转换成 taskNum 后缀，沿用现有任务编号时间格式。"""
    return now.replace("-", "").replace(":", "").replace(" ", "")
