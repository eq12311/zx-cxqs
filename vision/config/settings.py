"""应用配置。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TcpSettings:
    """TCP client 配置。"""

    host: str = "127.0.0.1"
    port: int = 9000
    reconnect_interval_seconds: float = 3.0
    heartbeat_interval_seconds: float = 5.0


@dataclass
class CameraSettings:
    """单台 D435 相机配置。"""

    dev: str
    serial: str = ""
    require_serial_match: bool = True
    color_width: int = 1280
    color_height: int = 720
    fps: int = 5


@dataclass
class RecognitionSettings:
    """识别参数配置。"""

    timeout_seconds: float = 3.0
    max_frames: int = 20
    stable_coordinate_tolerance_mm: float = 20.0


@dataclass
class StorageSettings:
    """保存与清理配置。"""

    root: str = "data"
    save_result_image: bool = True
    save_raw_color: bool = False
    save_raw_depth: bool = False
    retention_days: int = 5


@dataclass
class DebugSettings:
    """调试辅助配置。"""

    sync_test_recognition: bool = False
    show_process_image: bool = False
    show_result_xyz_on_image: bool = True
    force_missing_global_spindle_index: int = 0
    sample_intrinsics: "SampleIntrinsicsSettings" = field(default_factory=lambda: SampleIntrinsicsSettings())


@dataclass
class SampleIntrinsicsSettings:
    """测试模式样图固定内参。"""

    width: int = 1280
    height: int = 720
    fx: float = 914.903
    fy: float = 914.828
    ppx: float = 643.427
    ppy: float = 368.882


@dataclass
class AppSettings:
    """应用总配置。"""

    tcp: TcpSettings = field(default_factory=TcpSettings)
    cameras: list[CameraSettings] = field(default_factory=lambda: [CameraSettings(dev="DC1")])
    recognition: RecognitionSettings = field(default_factory=RecognitionSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    debug: DebugSettings = field(default_factory=DebugSettings)


def load_settings(path: Path = Path("config/settings.json")) -> AppSettings:
    """读取配置文件；不存在时返回默认配置。"""
    if not path.exists():
        return AppSettings()

    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    debug_raw = raw.get("debug", {})
    return AppSettings(
        tcp=TcpSettings(**raw.get("tcp", {})),
        cameras=[CameraSettings(**item) for item in raw.get("cameras", [{"dev": "DC1"}])],
        recognition=RecognitionSettings(**raw.get("recognition", {})),
        storage=StorageSettings(**raw.get("storage", {})),
        debug=DebugSettings(
            sync_test_recognition=bool(debug_raw.get("sync_test_recognition", False)),
            show_process_image=bool(debug_raw.get("show_process_image", False)),
            show_result_xyz_on_image=bool(debug_raw.get("show_result_xyz_on_image", True)),
            force_missing_global_spindle_index=int(debug_raw.get("force_missing_global_spindle_index", 0)),
            sample_intrinsics=SampleIntrinsicsSettings(**debug_raw.get("sample_intrinsics", {})),
        ),
    )


def save_settings(settings: AppSettings, path: Path = Path("config/settings.json")) -> Path:
    """保存配置到 JSON 文件，供现场参数调整后复用。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = asdict(settings)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    return path
