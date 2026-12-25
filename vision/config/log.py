"""统一日志入口。"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path


def _build_logger() -> logging.Logger:
    """创建项目统一 logger，避免各模块自行配置日志格式。"""
    log_dir = Path("data") / date.today().isoformat() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    project_logger = logging.getLogger("unboxing_vision")
    project_logger.setLevel(logging.DEBUG)
    project_logger.propagate = False

    if project_logger.handlers:
        return project_logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    project_logger.addHandler(file_handler)
    project_logger.addHandler(console_handler)
    return project_logger


logger = _build_logger()
