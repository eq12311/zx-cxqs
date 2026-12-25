"""上位机与视觉通信协议工具。"""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Any


class JsonStreamDecoder:
    """从 TCP 字节流中连续解析 JSON 对象。

    协议表没有定义固定分隔符，因此解析器保留未完成片段，并使用
    `json.JSONDecoder.raw_decode` 兼容换行分隔和连续 JSON 粘包。
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._decoder = json.JSONDecoder()

    def feed(self, chunk: bytes | str) -> list[dict[str, Any]]:
        """追加一段 TCP 数据并返回已完整解析的 JSON 对象列表。"""
        if isinstance(chunk, bytes):
            self._buffer += chunk.decode("utf-8")
        else:
            self._buffer += chunk

        messages: list[dict[str, Any]] = []
        while True:
            self._buffer = self._buffer.lstrip()
            if not self._buffer:
                break
            try:
                value, index = self._decoder.raw_decode(self._buffer)
            except JSONDecodeError:
                break
            if isinstance(value, dict):
                messages.append(value)
            self._buffer = self._buffer[index:]
        return messages


def build_ack_message(task_num: str, result: bool, now: str, code: int | None = None) -> dict[str, Any]:
    """构造任务接收 ACK。

    :param task_num: 上位机下发的任务编号。
    :param result: 是否接收成功。
    :param now: ACK 时间，格式由调用方统一生成。
    :param code: 接收失败时的异常码。
    :return: 符合协议的 ACK 字典。
    """
    message: dict[str, Any] = {"result": result, "taskNum": task_num}
    if result:
        message["time"] = now
    else:
        message["code"] = code if code is not None else 1004
    return message


def build_qrcode_feedback(
    dev: str,
    task_num: str,
    result: str,
    point: list[float | int],
    code: int,
    now: str,
) -> dict[str, Any]:
    """构造二维码识别反馈。"""
    return build_task_feedback(
        task_type="qrCode",
        dev=dev,
        task_num=task_num,
        result=result,
        point=point,
        code=code,
        now=now,
    )


def build_task_feedback(
    task_type: str,
    dev: str,
    task_num: str,
    result: str,
    point: Any,
    code: int,
    now: str,
) -> dict[str, Any]:
    """构造通用识别反馈，反馈类型随任务类型自动派生。"""
    return {
        "eid": "VISUAL",
        "dev": dev,
        "type": f"{task_type}Feedback",
        "taskNum": task_num,
        "data": {
            "result": result,
            "point": point,
            "code": code,
        },
        "sendTime": now,
    }


def build_status_report(dev: str, task_num: str, code: int, now: str) -> dict[str, Any]:
    """构造状态上报消息。"""
    return {
        "eid": "VISUAL",
        "dev": dev,
        "type": "StatusReport",
        "taskNum": task_num,
        "data": {"code": code},
        "sendTime": now,
    }


def build_heartbeat(dev: str, now: str) -> dict[str, Any]:
    """构造心跳消息。"""
    return {
        "eid": "VISUAL",
        "dev": dev,
        "type": "heartbeat",
        "sendTime": now,
    }


def encode_message(message: dict[str, Any]) -> bytes:
    """编码 JSON 消息，末尾追加换行便于对端按行调试。"""
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
