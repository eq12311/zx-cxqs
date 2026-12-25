"""GUI 自定义控件。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPaintEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget


class ImageView(QLabel):
    """可点击取像素坐标的图像显示控件。"""

    pixel_clicked = Signal(int, int)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_size: tuple[int, int] | None = None
        self._source_image: QImage | None = None
        self._show_center_guides = False
        self.setText(title)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setScaledContents(False)
        self.setObjectName("ImageView")

    def set_center_guides_visible(self, visible: bool) -> None:
        """设置是否显示图像中心辅助线。"""
        self._show_center_guides = visible
        self.update()

    def center_guides_visible(self) -> bool:
        """返回图像中心辅助线开关状态。"""
        return self._show_center_guides

    def set_image(
        self,
        image: QImage | None,
        title: str = "",
        source_size: tuple[int, int] | None = None,
    ) -> None:
        """显示图像；传入 None 时显示占位文本。"""
        if image is None:
            self._source_size = None
            self._source_image = None
            self.setPixmap(QPixmap())
            self.setText(title)
            self.update()
            return
        self._source_size = source_size or (image.width(), image.height())
        self._source_image = image
        self._refresh_scaled_pixmap()
        self.setText("")
        self.update()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()

    def _refresh_scaled_pixmap(self) -> None:
        """根据当前控件尺寸重新生成显示图，保证全屏后实时图同步放大。"""
        if self._source_image is None or self.width() <= 0 or self.height() <= 0:
            return
        pixmap = QPixmap.fromImage(self._source_image)
        self.setPixmap(
            pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        """在图像预览区叠加辅助线，不影响原有点击映射。"""
        super().paintEvent(event)
        pixmap = self.pixmap()
        if not self._show_center_guides or pixmap is None or pixmap.isNull():
            return
        x_offset = (self.width() - pixmap.width()) / 2
        y_offset = (self.height() - pixmap.height()) / 2
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        pen = QPen(QColor(124, 138, 149, 196))
        pen.setWidth(1)
        painter.setPen(pen)
        center_x = x_offset + pixmap.width() / 2
        center_y = y_offset + pixmap.height() / 2
        painter.drawLine(int(round(center_x)), int(round(y_offset)), int(round(center_x)), int(round(y_offset + pixmap.height())))
        painter.drawLine(int(round(x_offset)), int(round(center_y)), int(round(x_offset + pixmap.width())), int(round(center_y)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """把控件点击位置映射回原始图像坐标。"""
        if self._source_size is None or self.pixmap() is None:
            return
        point = self._map_to_source(event.position().toPoint())
        if point is not None:
            self.pixel_clicked.emit(point.x(), point.y())

    def _map_to_source(self, point: QPoint) -> QPoint | None:
        """计算缩放留边后的原图坐标。"""
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull() or self._source_size is None:
            return None
        x_offset = (self.width() - pixmap.width()) / 2
        y_offset = (self.height() - pixmap.height()) / 2
        x = point.x() - x_offset
        y = point.y() - y_offset
        if x < 0 or y < 0 or x >= pixmap.width() or y >= pixmap.height():
            return None
        source_width, source_height = self._source_size
        source_x = int(round(x * source_width / pixmap.width()))
        source_y = int(round(y * source_height / pixmap.height()))
        return QPoint(
            max(0, min(source_x, source_width - 1)),
            max(0, min(source_y, source_height - 1)),
        )
