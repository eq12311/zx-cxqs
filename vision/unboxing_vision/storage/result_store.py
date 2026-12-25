"""识别结果保存。"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from config.log import logger
from unboxing_vision.image_io import write_image


@dataclass(frozen=True)
class ResultStore:
    """按天保存识别结果和结果图。"""

    root: Path
    _csv_header = ["dev", "task_num", "result", "code", "point", "recognized_at", "elapsed_seconds"]

    def append_result(
        self,
        dev: str,
        task_num: str,
        result: str,
        code: int,
        point: Any,
        recognized_at: str = "",
        elapsed_seconds: float = 0.0,
        result_image: np.ndarray | None = None,
        raw_color: np.ndarray | None = None,
        raw_depth: np.ndarray | None = None,
        today: date | None = None,
    ) -> Path:
        """追加一条识别结果，并按需保存结果图。"""
        current_day = today or date.today()
        day_dir = self.root / current_day.isoformat()
        day_dir.mkdir(parents=True, exist_ok=True)
        csv_path = day_dir / "results.csv"

        self._ensure_csv_header(csv_path)

        with csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [dev, task_num, result, code, json.dumps(point, ensure_ascii=False), recognized_at, elapsed_seconds]
            )

        image_name = self._build_image_name(task_num=task_num, recognized_at=recognized_at)
        if result_image is not None:
            image_dir = day_dir / "result_images"
            write_image(image_dir / image_name, result_image)

        raw_image_base_name = self._build_raw_image_base_name(task_num=task_num, recognized_at=recognized_at)
        if raw_color is not None:
            raw_dir = day_dir / "raw_color"
            write_image(raw_dir / f"{raw_image_base_name}_raw.jpg", raw_color)

        if raw_depth is not None:
            raw_dir = day_dir / "raw_depth"
            write_image(raw_dir / f"{raw_image_base_name}_depth.png", raw_depth)

        return csv_path

    def _build_image_name(self, task_num: str, recognized_at: str, suffix: str = ".png") -> str:
        """优先使用识别完成时刻生成文件名，避免程序重启后同任务号覆盖历史图片。"""
        return f"{self._build_raw_image_base_name(task_num=task_num, recognized_at=recognized_at)}{suffix}"

    def _build_raw_image_base_name(self, task_num: str, recognized_at: str) -> str:
        """生成 RGB/depth 共用文件名前缀，保证两类原图可稳定配对。"""
        try:
            stamp = datetime.strptime(recognized_at, "%Y-%m-%d %H:%M:%S").strftime("%H%M%S")
        except ValueError:
            stamp = datetime.now().strftime("%H%M%S")
        return f"{task_num}_{stamp}"

    def _ensure_csv_header(self, csv_path: Path) -> None:
        """保证 CSV 使用当前字段顺序，兼容旧文件升级。"""
        if not csv_path.exists():
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(self._csv_header)
            return

        rows = self._read_existing_rows(csv_path)

        if not rows:
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(self._csv_header)
            return

        if rows[0] == self._csv_header:
            return

        upgraded_rows = [self._csv_header]
        for row in rows[1:]:
            if not row:
                continue
            if len(row) >= 7:
                upgraded_rows.append(row[:7])
            else:
                upgraded_rows.append(row + ["", ""])

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerows(upgraded_rows)

    def _read_existing_rows(self, csv_path: Path) -> list[list[str]]:
        """读取既有 CSV，并在发现 NUL 字节时优先自愈，避免历史坏文件拖垮识别线程。"""
        content = csv_path.read_text(encoding="utf-8")
        if "\x00" in content:
            logger.warning("⚠️ 结果 CSV 存在 NUL 字节，已尝试自动清洗 path=%s", csv_path)
            content = content.replace("\x00", "")
        return list(csv.reader(io.StringIO(content)))
