"""轻量 YOLO ONNX 检测封装。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime
except Exception:  # pragma: no cover - 运行环境缺少 onnxruntime 时允许识别器走传统回退
    onnxruntime = None


@dataclass(frozen=True)
class YoloDetection:
    """单个 YOLO 检测框。"""

    x: int
    y: int
    w: int
    h: int
    score: float
    class_id: int = 0

    @property
    def center_x(self) -> int:
        """返回检测框中心 x。"""
        return int(round(self.x + self.w / 2))

    @property
    def center_y(self) -> int:
        """返回检测框中心 y。"""
        return int(round(self.y + self.h / 2))

    @property
    def radius(self) -> int:
        """返回近似圆半径，兼容旧纱锭模型的圆心表达。"""
        return int(round((self.w + self.h) / 4))


class YoloOnnxDetector:
    """兼容旧模型输出格式的 YOLO ONNX 检测器。"""

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        aspect_ratio_min: float | None = None,
    ) -> None:
        if onnxruntime is None:
            raise RuntimeError("onnxruntime is not installed")
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(path)
        self._session = onnxruntime.InferenceSession(str(path))
        self._input_name = self._session.get_inputs()[0].name
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._aspect_ratio_min = aspect_ratio_min

    def detect(self, image: np.ndarray, mode: str = "all") -> list[YoloDetection]:
        """执行检测；`mid` 模式只保留最靠近中心的一个候选。"""
        if image.size == 0:
            return []
        input_tensor, scale, x_offset, y_offset = self._prepare_input(image)
        raw_output = self._session.run(None, {self._input_name: input_tensor})[0]
        detections = self._parse_output(
            raw_output=raw_output,
            image_width=image.shape[1],
            image_height=image.shape[0],
            scale=scale,
            x_offset=x_offset,
            y_offset=y_offset,
        )
        if mode != "mid" or not detections:
            return detections
        center_x = image.shape[1] / 2
        center_y = image.shape[0] / 2
        best = min(
            detections,
            key=lambda det: abs(det.center_x - center_x) + abs(det.center_y - center_y),
        )
        return [best]

    def _prepare_input(self, image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """按旧模型习惯执行 RGB 转换、缩放和填充。"""
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if height >= width:
            scale = 640.0 / height
            resized = cv2.resize(rgb, (max(1, int(round(width * scale))), 640))
        else:
            scale = 640.0 / width
            resized = cv2.resize(rgb, (640, max(1, int(round(height * scale)))))
        canvas = np.zeros((640, 640, 3), dtype=np.uint8)
        canvas[:] = (255, 0, 0)
        x_offset = (640 - resized.shape[1]) // 2
        y_offset = (640 - resized.shape[0]) // 2
        canvas[y_offset:y_offset + resized.shape[0], x_offset:x_offset + resized.shape[1]] = resized
        normalized = canvas.astype(np.float32) / 255.0
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw, axis=0), scale, x_offset, y_offset

    def _parse_output(
        self,
        raw_output: np.ndarray,
        image_width: int,
        image_height: int,
        scale: float,
        x_offset: int,
        y_offset: int,
    ) -> list[YoloDetection]:
        """把模型输出恢复为原图坐标系检测框。"""
        output = np.squeeze(raw_output)
        if output.ndim != 2:
            return []
        if output.shape[0] <= output.shape[1] and output.shape[0] <= 16:
            output = output.transpose((1, 0))
        elif output.shape[1] < 5:
            output = output.transpose((1, 0))

        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        for row in output:
            if row.shape[0] < 5:
                continue
            class_scores = row[4:]
            if class_scores.size == 0:
                continue
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < self._conf_threshold:
                continue
            x_center, y_center, width, height = [float(value) for value in row[:4]]
            x_min = (x_center - width / 2 - x_offset) / scale
            y_min = (y_center - height / 2 - y_offset) / scale
            box_width = width / scale
            box_height = height / scale
            x = max(0, min(int(round(x_min)), image_width - 1))
            y = max(0, min(int(round(y_min)), image_height - 1))
            w = max(1, min(int(round(box_width)), image_width - x))
            h = max(1, min(int(round(box_height)), image_height - y))
            if self._aspect_ratio_min is not None:
                ratio = min(w, h) / max(w, h)
                if ratio < self._aspect_ratio_min:
                    continue
            boxes.append([x, y, w, h])
            scores.append(score)
            class_ids.append(class_id)
        if not boxes:
            return []

        kept = cv2.dnn.NMSBoxes(boxes, scores, self._conf_threshold, self._iou_threshold)
        if len(kept) == 0:
            return []
        kept_indices = [int(index[0] if isinstance(index, (tuple, list, np.ndarray)) else index) for index in kept]
        return [
            YoloDetection(
                x=boxes[index][0],
                y=boxes[index][1],
                w=boxes[index][2],
                h=boxes[index][3],
                score=scores[index],
                class_id=class_ids[index],
            )
            for index in kept_indices
        ]
