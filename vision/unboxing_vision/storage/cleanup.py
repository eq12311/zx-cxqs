"""历史保存目录清理。"""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path


def cleanup_old_daily_folders(root: Path, today: date | None = None, retention_days: int = 5) -> list[Path]:
    """清理超过保留天数的日期目录。

    只处理名称为 `YYYY-MM-DD` 的目录，避免误删手工分析文件或配置目录。
    """
    current_day = today or date.today()
    removed: list[Path] = []
    if not root.exists():
        return removed

    for child in root.iterdir():
        if not child.is_dir():
            continue
        try:
            folder_day = date.fromisoformat(child.name)
        except ValueError:
            continue
        if (current_day - folder_day).days > retention_days:
            shutil.rmtree(child)
            removed.append(child)
    return removed

