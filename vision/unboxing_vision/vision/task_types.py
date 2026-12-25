"""测试模式任务定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TestTaskDefinition:
    """描述一个测试模式任务的默认参数与样图前缀。"""

    task_type: str
    display_name: str
    sample_prefix: str
    task_payload: dict[str, Any]


_TEST_TASK_DEFINITIONS = {
    "qrCode": TestTaskDefinition(
        task_type="qrCode",
        display_name="二维码识别",
        sample_prefix="0x8E",
        task_payload={"qrID": 0},
    ),
    "boxLocate": TestTaskDefinition(
        task_type="boxLocate",
        display_name="纸箱定位",
        sample_prefix="0x82",
        task_payload={},
    ),
    "boxCenterSeamLocate": TestTaskDefinition(
        task_type="boxCenterSeamLocate",
        display_name="纸箱中缝定位",
        sample_prefix="0x83",
        task_payload={},
    ),
    "boxLeftCutSeam": TestTaskDefinition(
        task_type="boxLeftCutSeam",
        display_name="纸箱左切缝识别",
        sample_prefix="boxLeftCutSeam",
        task_payload={"boxLR": 0},
    ),
    "boxRightCutSeam": TestTaskDefinition(
        task_type="boxRightCutSeam",
        display_name="纸箱右切缝识别",
        sample_prefix="boxRightCutSeam",
        task_payload={"boxLR": 1},
    ),
    "boxFlipPage": TestTaskDefinition(
        task_type="boxFlipPage",
        display_name="纸箱翻页识别",
        sample_prefix="0x8C",
        task_payload={"boxLength": 670, "boxWidth": 440, "flipDirection": 1, "sortRule": 1},
    ),
    "boxGraspPoint": TestTaskDefinition(
        task_type="boxGraspPoint",
        display_name="纸箱抓取点识别",
        sample_prefix="0x8D",
        task_payload={},
    ),
    "globalYarnSpindle": TestTaskDefinition(
        task_type="globalYarnSpindle",
        display_name="全局纱锭识别",
        sample_prefix="0x85",
        task_payload={"diameter": 200, "innerD": 80, "spindlesCnt": 6, "boxLength": 670, "boxWidth": 440},
    ),
    "singleYarnSpindle": TestTaskDefinition(
        task_type="singleYarnSpindle",
        display_name="单个纱锭识别",
        sample_prefix="0x86",
        task_payload={"diameter": 200, "innerD": 80},
    ),
    "height": TestTaskDefinition(
        task_type="height",
        display_name="高度识别",
        sample_prefix="0x98",
        task_payload={"areaLength": 1000, "areaWidth": 720},
    ),
    "pallet": TestTaskDefinition(
        task_type="pallet",
        display_name="托盘识别",
        sample_prefix="0x99",
        task_payload={},
    ),
    "yarnSpindlePlacement": TestTaskDefinition(
        task_type="yarnSpindlePlacement",
        display_name="纱锭放置位置识别",
        sample_prefix="0x8B",
        task_payload={"diameter": 215, "spindleHeight": 290, "placementLR": 1},
    ),
}


def get_test_task_definition(task_type: str) -> TestTaskDefinition:
    """按任务类型返回测试模式定义。"""
    definition = _TEST_TASK_DEFINITIONS.get(task_type)
    if definition is None:
        raise KeyError(f"Unsupported task type: {task_type}")
    return definition


def iter_test_task_definitions() -> list[TestTaskDefinition]:
    """返回所有测试模式任务定义，供 GUI 下拉框使用。"""
    return list(_TEST_TASK_DEFINITIONS.values())
