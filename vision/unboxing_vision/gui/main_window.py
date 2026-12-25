"""主窗口视图。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .widgets import ImageView
from unboxing_vision.vision.task_types import iter_test_task_definitions

try:
    from qfluentwidgets import (
        BodyLabel,
        CaptionLabel,
        CardWidget,
        CheckBox,
        ComboBox,
        FluentIcon,
        FluentWindow,
        LineEdit,
        NavigationItemPosition,
        PrimaryPushButton,
        PushButton,
        RadioButton,
        SpinBox,
        StrongBodyLabel,
        SubtitleLabel,
        TextEdit,
    )
    WindowBase = FluentWindow
    _HAS_FLUENT_WINDOW = True
except Exception:  # pragma: no cover - 缺少依赖时回退基础控件，避免界面直接无法启动
    from PySide6.QtWidgets import (
        QCheckBox as CheckBox,
        QComboBox as ComboBox,
        QLineEdit as LineEdit,
        QPushButton as PrimaryPushButton,
        QPushButton as PushButton,
        QRadioButton as RadioButton,
        QSpinBox as SpinBox,
        QTextEdit as TextEdit,
    )

    BodyLabel = QLabel
    CaptionLabel = QLabel
    StrongBodyLabel = QLabel
    SubtitleLabel = QLabel
    FluentIcon = None
    NavigationItemPosition = None
    WindowBase = QMainWindow
    _HAS_FLUENT_WINDOW = False

    class CardWidget(QFrame):
        """缺少 Fluent 依赖时的轻量卡片回退。"""

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setFrameShape(QFrame.Shape.NoFrame)


class MainWindow(WindowBase):
    """拆箱取纱视觉识别主窗口。"""

    test_requested = Signal(str)
    stop_test_requested = Signal()
    save_frame_requested = Signal()
    clear_process_windows_requested = Signal()
    settings_save_requested = Signal()
    exit_requested = Signal()
    pixel_requested = Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("拆箱取纱视觉识别")
        self.resize(1440, 860)
        self.monitor_page: QWidget | None = None
        self.settings_page: QWidget | None = None
        self.header_card: CardWidget | None = None
        self.control_card: CardWidget | None = None
        self.status_card: CardWidget | None = None
        self.result_card: CardWidget | None = None
        self.rgb_card: CardWidget | None = None
        self.depth_card: CardWidget | None = None
        self.log_card: CardWidget | None = None
        self.result_group_tabs = QTabWidget()
        self.result_group_tabs.setObjectName("ResultGroupTabs")
        self.result_group_tabs.setDocumentMode(True)
        self.result_group_tabs.tabBar().setDrawBase(False)
        self.result_group_tabs.tabBar().setExpanding(False)
        self.result_tabs = self._create_result_tab_widget("ResultTabs")
        self.color_view = ImageView("RGB 实时图")
        self.color_view.set_center_guides_visible(True)
        self.depth_view = ImageView("Depth 实时图")
        self.log_view = TextEdit()
        self.log_view.setObjectName("ConsoleLogView")
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(self.log_view.LineWrapMode.NoWrap)
        self.log_view.setUndoRedoEnabled(False)
        self.stream_state_label = BodyLabel("等待帧")
        self.test_state_label = BodyLabel("待机")
        self.source_state_label = BodyLabel("样图")
        self.frame_rate_label = BodyLabel("0.0 FPS")
        self.coordinate_label = BodyLabel("px=-, py=-, x=-, y=-, z=-")
        for label in (
            self.stream_state_label,
            self.test_state_label,
            self.source_state_label,
            self.frame_rate_label,
            self.coordinate_label,
        ):
            label.setObjectName("StatusMetricValue")
        self.frame_rate_label.setObjectName("StatusMetricValueMono")
        self.coordinate_label.setObjectName("StatusMetricValueMono")
        self.dev_combo = ComboBox()
        self.dev_combo.setObjectName("CompactControlCombo")
        self.dev_combo.setMaximumHeight(30)
        self.task_combo = ComboBox()
        self.task_combo.setObjectName("CompactControlCombo")
        self.task_combo.setMaximumHeight(30)
        self.sample_source_radio = RadioButton("样图")
        self.live_source_radio = RadioButton("实时图像")
        self.test_button = PrimaryPushButton("开始测试")
        self.test_button.setObjectName("TestToggleButton")
        self.test_button.setProperty("running", False)
        self._test_button_base_style_sheet = self.test_button.styleSheet()
        self.save_button = PushButton("保存当前帧")
        self.clear_process_windows_button = PushButton("清空过程图")
        self.save_settings_button = PrimaryPushButton("保存设置")
        self.exit_button = PushButton("退出系统")
        self.save_result_image = CheckBox("保存结果图")
        self.save_result_image.setChecked(True)
        self.save_raw_color = CheckBox("保存原 RGB")
        self.save_raw_depth = CheckBox("保存原 Depth")
        self.show_result_xyz_on_image = CheckBox("结果图显示 XYZ 坐标")
        self.show_result_xyz_on_image.setChecked(True)
        self.show_process_image = CheckBox("显示识别过程图")
        self.tcp_host_input = LineEdit()
        self.tcp_port_spin = SpinBox()
        self.timeout_spin = SpinBox()
        self.max_frames_spin = SpinBox()
        self.stable_tolerance_spin = SpinBox()
        self._result_views: dict[str, ImageView] = {}
        self._result_tab_titles: dict[str, str] = {}
        self._result_task_order: list[str] = []
        self._result_group_widgets: dict[str, QTabWidget] = {}
        self._result_task_groups: dict[str, str] = {}
        self.status_metrics_grid: QGridLayout | None = None
        self._init_ui()
        self._connect_signals()

    def set_devices(self, devices: list[str]) -> None:
        """设置可选相机编号。"""
        self.dev_combo.clear()
        self.dev_combo.addItems(devices)

    def append_log(self, text: str) -> None:
        """追加 GUI 识别日志。"""
        self.log_view.append(text)

    def update_coordinate(self, text: str) -> None:
        """更新点击坐标展示。"""
        self.coordinate_label.setText(text)

    def update_frame_rate(self, fps: float) -> None:
        """更新当前相机图像帧率。"""
        self.frame_rate_label.setText(f"{fps:.1f} FPS")

    def set_stream_state(self, text: str) -> None:
        """更新实时采集链路状态。"""
        self.stream_state_label.setText(text)

    def set_test_running(self, running: bool) -> None:
        """更新测试模式按钮状态。"""
        self.test_button.setText("停止测试" if running else "开始测试")
        self.test_button.setProperty("running", running)
        self.test_button.setStyleSheet(
            self._test_button_running_style_sheet()
            if running
            else self._test_button_base_style_sheet
        )
        self.test_button.style().unpolish(self.test_button)
        self.test_button.style().polish(self.test_button)
        self.test_button.update()
        self.test_state_label.setText("连续测试中" if running else "待机")

    def _test_button_running_style_sheet(self) -> str:
        """返回运行中测试按钮的局部覆盖样式。"""
        active_style = """
PrimaryPushButton#TestToggleButton, QPushButton#TestToggleButton {
    color: #fffdf9;
    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
        stop: 0 #ff9c57,
        stop: 0.55 #f17334,
        stop: 1 #d24c1f);
    border: 2px solid #ffd089;
    border-radius: 10px;
    font-weight: 800;
}
PrimaryPushButton#TestToggleButton:hover, QPushButton#TestToggleButton:hover {
    color: #fffdf9;
    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
        stop: 0 #ffab68,
        stop: 0.55 #fa7e3c,
        stop: 1 #de5524);
    border: 2px solid #ffe0aa;
}
PrimaryPushButton#TestToggleButton:pressed, QPushButton#TestToggleButton:pressed {
    color: #fffaf6;
    background: #bf451d;
    border: 2px solid #ffc777;
}
"""
        if self._test_button_base_style_sheet:
            return f"{self._test_button_base_style_sheet}\n{active_style}"
        return active_style

    def set_settings_values(
        self,
        tcp_host: str,
        tcp_port: int,
        timeout_seconds: int,
        max_frames: int,
        stable_coordinate_tolerance_mm: int,
        save_result_image: bool,
        save_raw_color: bool,
        save_raw_depth: bool,
        show_result_xyz_on_image: bool,
        show_process_image: bool,
    ) -> None:
        """把当前配置显示到设置页。"""
        self.tcp_host_input.setText(tcp_host)
        self.tcp_port_spin.setValue(tcp_port)
        self.timeout_spin.setValue(timeout_seconds)
        self.max_frames_spin.setValue(max_frames)
        self.stable_tolerance_spin.setValue(stable_coordinate_tolerance_mm)
        self.save_result_image.setChecked(save_result_image)
        self.save_raw_color.setChecked(save_raw_color)
        self.save_raw_depth.setChecked(save_raw_depth)
        self.show_result_xyz_on_image.setChecked(show_result_xyz_on_image)
        self.show_process_image.setChecked(show_process_image)

    def settings_values(self) -> dict[str, int | str | bool]:
        """读取设置页当前值。"""
        return {
            "tcp_host": self.tcp_host_input.text().strip(),
            "tcp_port": self.tcp_port_spin.value(),
            "timeout_seconds": self.timeout_spin.value(),
            "max_frames": self.max_frames_spin.value(),
            "stable_coordinate_tolerance_mm": self.stable_tolerance_spin.value(),
            "save_result_image": self.save_result_image.isChecked(),
            "save_raw_color": self.save_raw_color.isChecked(),
            "save_raw_depth": self.save_raw_depth.isChecked(),
            "show_result_xyz_on_image": self.show_result_xyz_on_image.isChecked(),
            "show_process_image": self.show_process_image.isChecked(),
        }

    def _init_ui(self) -> None:
        """初始化布局。"""
        self.monitor_page = self._build_monitor_page()
        self.settings_page = self._build_settings_page()
        if _HAS_FLUENT_WINDOW and hasattr(self, "addSubInterface"):
            self.monitor_page.setObjectName("monitorPage")
            self.settings_page.setObjectName("settingsPage")
            self.addSubInterface(self.monitor_page, FluentIcon.HOME, "监控")
            self.addSubInterface(self.settings_page, FluentIcon.SETTING, "设置")
            self.navigationInterface.setReturnButtonVisible(False)
            self.navigationInterface.setExpandWidth(190)
            if hasattr(self, "setMicaEffectEnabled"):
                self.setMicaEffectEnabled(False)
            return

        tabs = QTabWidget(self)
        tabs.addTab(self.monitor_page, "监控")
        tabs.addTab(self.settings_page, "设置")
        self.setCentralWidget(tabs)

    def _build_monitor_page(self) -> QWidget:
        """构建监控页。"""
        page = QWidget(self)
        root = QVBoxLayout(page)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self._build_result_tabs()
        self.control_card = self._create_control_card(page)
        self.status_card = self._create_status_card(page)
        self.result_card = self._create_result_card(page)
        self.rgb_card = self._create_preview_card("RGB 实时图", self.color_view, "RgbCard", page)
        self.depth_card = self._create_preview_card("Depth 实时图", self.depth_view, "DepthCard", page)
        self.log_card = self._create_log_card(page)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(10)
        left_column = QVBoxLayout()
        left_column.setSpacing(8)
        left_column.addWidget(self.control_card)
        left_column.addWidget(self.status_card)
        left_column.addWidget(self.rgb_card, stretch=1)
        left_column.addWidget(self.depth_card, stretch=1)

        right_column = QVBoxLayout()
        right_column.setSpacing(10)
        right_column.addWidget(self.result_card, stretch=5)
        right_column.addWidget(self.log_card, stretch=2)

        content_layout.addLayout(left_column, stretch=6)
        content_layout.addLayout(right_column, stretch=20)
        root.addLayout(content_layout, stretch=1)
        return page

    def _build_result_tabs(self) -> None:
        """为每个测试任务创建分组后的识别结果页签。"""
        if self.result_group_tabs.count() > 0:
            return
        grouped_definitions = {
            "纸箱": [],
            "纱锭": [],
            "托盘": [],
            "其他": [],
        }
        for definition in iter_test_task_definitions():
            group_name = self._result_group_name_for(definition.task_type)
            grouped_definitions[group_name].append(definition)
            self._result_task_groups[definition.task_type] = group_name
            self._result_task_order.append(definition.task_type)

        for group_name, definitions in grouped_definitions.items():
            if not definitions:
                continue
            tab_widget = self._create_result_tab_widget(f"ResultTabs_{group_name}")
            self._result_group_widgets[group_name] = tab_widget
            group_page = QWidget(self)
            group_layout = QVBoxLayout(group_page)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setSpacing(0)
            group_layout.addWidget(tab_widget)
            self.result_group_tabs.addTab(group_page, group_name)
            for definition in definitions:
                view = ImageView(f"{definition.display_name}\n等待识别")
                self._result_views[definition.task_type] = view
                self._result_tab_titles[definition.task_type] = definition.display_name
                tab_widget.addTab(view, definition.display_name)

        first_group = next(iter(self._result_group_widgets.values()), None)
        if first_group is not None:
            self.result_tabs = first_group

    def _create_result_tab_widget(self, object_name: str) -> QTabWidget:
        """创建统一样式的结果标签页控件。"""
        tab_widget = QTabWidget()
        tab_widget.setObjectName(object_name)
        tab_widget.setProperty("class", "ResultTaskTabs")
        tab_widget.setDocumentMode(True)
        tab_widget.setUsesScrollButtons(True)
        tab_widget.tabBar().setDrawBase(False)
        tab_widget.tabBar().setExpanding(False)
        tab_widget.tabBar().setElideMode(Qt.TextElideMode.ElideRight)
        return tab_widget

    @staticmethod
    def _result_group_name_for(task_type: str) -> str:
        """按任务类型返回结果标签分组名称。"""
        if task_type.startswith("box"):
            return "纸箱"
        if "YarnSpindle" in task_type or task_type == "yarnSpindlePlacement":
            return "纱锭"
        if task_type == "pallet":
            return "托盘"
        return "其他"

    def result_group_names(self) -> list[str]:
        """返回结果分组顺序。"""
        return [self.result_group_tabs.tabText(index) for index in range(self.result_group_tabs.count())]

    def result_group_task_types(self, group_name: str) -> list[str]:
        """返回某个结果分组下的任务顺序。"""
        return [
            task_type
            for task_type in self.result_tab_task_types()
            if self._result_task_groups.get(task_type) == group_name
        ]

    def result_tab_count(self) -> int:
        """返回全部结果任务页签总数。"""
        return len(self._result_views)

    def _result_tab_widget_for_task(self, task_type: str) -> QTabWidget:
        """按任务类型返回所属分组页签控件。"""
        group_name = self._result_task_groups[task_type]
        return self._result_group_widgets[group_name]

    def _current_result_tab_widget(self) -> QTabWidget | None:
        """返回当前选中的分组页签控件。"""
        index = self.result_group_tabs.currentIndex()
        if index < 0:
            return None
        group_name = self.result_group_tabs.tabText(index)
        return self._result_group_widgets.get(group_name)

    def _sync_result_tab_reference(self) -> None:
        """兼容旧调用方，始终把 result_tabs 指向当前分组页签。"""
        current_widget = self._current_result_tab_widget()
        if current_widget is not None:
            self.result_tabs = current_widget

    def _on_result_group_changed(self, _: int) -> None:
        """切换结果分组时同步当前内层页签引用。"""
        self._sync_result_tab_reference()

    def _on_result_task_tab_changed(self, _: int) -> None:
        """切换任务页签时同步当前内层页签引用。"""
        self._sync_result_tab_reference()

    def _build_settings_page(self) -> QWidget:
        """构建设置页。"""
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget(scroll)
        layout = QVBoxLayout(page)
        self.tcp_port_spin.setRange(1, 65535)
        self.tcp_port_spin.setValue(9000)
        self.timeout_spin.setRange(1, 60)
        self.timeout_spin.setValue(3)
        self.max_frames_spin.setRange(1, 300)
        self.max_frames_spin.setValue(20)
        self.stable_tolerance_spin.setRange(1, 200)
        self.stable_tolerance_spin.setValue(20)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)
        layout.addWidget(self._create_settings_card("TCP 连接", [
            ("上位机 IP", self.tcp_host_input),
            ("上位机端口", self.tcp_port_spin),
        ], page))
        layout.addWidget(self._create_settings_card("识别参数", [
            ("识别超时 秒", self.timeout_spin),
            ("最大识别帧数", self.max_frames_spin),
            ("稳定阈值 mm", self.stable_tolerance_spin),
        ], page))
        layout.addWidget(self._create_settings_card("保存策略", [
            ("", self.save_result_image),
            ("", self.save_raw_color),
            ("", self.save_raw_depth),
        ], page))
        layout.addWidget(self._create_settings_card("调试辅助", [
            ("", self.show_result_xyz_on_image),
            ("", self.show_process_image),
        ], page))
        layout.addWidget(self.save_settings_button)
        layout.addWidget(CaptionLabel("TCP 地址修改保存后需重启程序才会重新连接。"))
        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _create_header_card(self, parent: QWidget) -> CardWidget:
        """创建顶部状态条卡片。"""
        card = CardWidget(parent)
        card.setObjectName("HeaderCard")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(18, 10, 18, 10)
        layout.setSpacing(10)
        title_column = QVBoxLayout()
        title_column.setSpacing(0)
        title = SubtitleLabel("拆箱取纱视觉工作站")
        title.setObjectName("PageTitle")
        subtitle = CaptionLabel("Vision Control Console")
        subtitle.setObjectName("PageSubtitle")
        title_column.addWidget(title)
        title_column.addWidget(subtitle)
        layout.addLayout(title_column)
        layout.addStretch(1)
        layout.addWidget(self._create_badge("多相机模式", "StatusBadgeInfo"))
        layout.addWidget(self._create_badge("测试模式可用", "StatusBadgeSuccess"))
        return card

    def _create_control_card(self, parent: QWidget) -> CardWidget:
        """创建测试控制卡片。"""
        card = CardWidget(parent)
        card.setObjectName("ControlCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(5)
        layout.addWidget(self._create_panel_title("测试控制"))
        source_mode_widget = QWidget(card)
        source_mode_widget.setObjectName("SourceModeBar")
        source_mode_layout = QHBoxLayout(source_mode_widget)
        source_mode_layout.setContentsMargins(8, 3, 8, 3)
        source_mode_layout.setSpacing(8)
        source_mode_layout.addWidget(self.sample_source_radio)
        source_mode_layout.addWidget(self.live_source_radio)
        source_mode_layout.addStretch(1)
        self.sample_source_radio.setChecked(True)
        for definition in iter_test_task_definitions():
            self._add_task_combo_item(definition.display_name, definition.task_type)
        form = QFormLayout()
        form.setLabelAlignment(self.frame_rate_label.alignment())
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(5)
        form.addRow("相机", self.dev_combo)
        form.addRow("测试模式", self.task_combo)
        form.addRow("图像来源", source_mode_widget)
        layout.addLayout(form)
        button_row = QHBoxLayout()
        button_row.setSpacing(6)
        button_row.addWidget(self.test_button)
        button_row.addWidget(self.save_button)
        button_row.addWidget(self.clear_process_windows_button)
        button_row.addWidget(self.exit_button)
        layout.addLayout(button_row)
        return card

    def _create_status_card(self, parent: QWidget) -> CardWidget:
        """创建运行状态卡片。"""
        card = CardWidget(parent)
        card.setObjectName("StatusCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(2)
        layout.addWidget(self._create_panel_title("运行状态"))
        grid_widget = QWidget(card)
        grid_widget.setObjectName("StatusMetricsGrid")
        self.status_metrics_grid = QGridLayout(grid_widget)
        self.status_metrics_grid.setContentsMargins(0, 0, 0, 0)
        self.status_metrics_grid.setHorizontalSpacing(6)
        self.status_metrics_grid.setVerticalSpacing(4)
        metric_widgets = [
            self._create_status_metric("采集链路", self.stream_state_label, compact=True),
            self._create_status_metric("测试任务", self.test_state_label, compact=True),
            self._create_status_metric("图像来源", self.source_state_label, compact=True),
            self._create_status_metric("帧率", self.frame_rate_label, compact=True),
        ]
        for index, metric_widget in enumerate(metric_widgets):
            self.status_metrics_grid.addWidget(metric_widget, index // 2, index % 2)
        self.status_metrics_grid.addWidget(
            self._create_status_metric("坐标", self.coordinate_label, compact=True),
            2,
            0,
            1,
            2,
        )
        layout.addWidget(grid_widget)
        return card

    def _create_result_card(self, parent: QWidget) -> CardWidget:
        """创建识别结果主卡片。"""
        card = CardWidget(parent)
        card.setObjectName("ResultCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title_row = QHBoxLayout()
        title_row.addWidget(self._create_panel_title("识别结果"))
        title_row.addStretch(1)
        title_row.addWidget(self._create_panel_hint("按任务保留最后一次结果图"))
        layout.addLayout(title_row)
        layout.addWidget(self.result_group_tabs, stretch=1)
        return card

    def _create_preview_card(
        self,
        title: str,
        view: ImageView,
        object_name: str,
        parent: QWidget,
    ) -> CardWidget:
        """创建实时图预览卡片。"""
        card = CardWidget(parent)
        card.setObjectName(object_name)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(4)
        layout.addWidget(self._create_panel_title(title))
        layout.addWidget(view, stretch=1)
        return card

    def _create_log_card(self, parent: QWidget) -> CardWidget:
        """创建日志卡片。"""
        card = CardWidget(parent)
        card.setObjectName("LogCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)
        title_row = QHBoxLayout()
        title_row.addWidget(self._create_panel_title("运行日志"))
        title_row.addStretch(1)
        console_badge = CaptionLabel("vision console")
        console_badge.setObjectName("ConsoleBadge")
        title_row.addWidget(console_badge)
        layout.addLayout(title_row)
        layout.addWidget(self.log_view, stretch=1)
        return card

    def _create_settings_card(
        self,
        title: str,
        rows: list[tuple[str, QWidget]],
        parent: QWidget,
    ) -> CardWidget:
        """创建设置页分组卡片。"""
        card = CardWidget(parent)
        card.setObjectName("SettingsCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(self._create_panel_title(title))
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)
        for label, widget in rows:
            if label:
                form.addRow(label, widget)
            else:
                form.addRow(widget)
        layout.addLayout(form)
        return card

    def _create_badge(self, text: str, object_name: str) -> QLabel:
        """创建顶部状态徽章。"""
        badge = QLabel(text)
        badge.setObjectName(object_name)
        return badge

    def _create_status_metric(self, title: str, value_label: QWidget, compact: bool = False) -> QWidget:
        """创建状态信息条。"""
        widget = QWidget(self)
        widget.setObjectName("StatusMetricRow")
        layout = QVBoxLayout(widget)
        if compact:
            layout.setContentsMargins(6, 2, 6, 2)
            layout.setSpacing(0)
        else:
            layout.setContentsMargins(10, 8, 10, 8)
            layout.setSpacing(1)
        caption = CaptionLabel(title)
        caption.setObjectName("StatusMetricTitle")
        layout.addWidget(caption)
        layout.addWidget(value_label)
        return widget

    def _create_panel_title(self, text: str) -> QLabel:
        """创建统一风格的卡片标题。"""
        label = StrongBodyLabel(text)
        label.setObjectName("PanelTitle")
        return label

    def _create_panel_hint(self, text: str) -> QLabel:
        """创建统一风格的卡片辅助文案。"""
        label = CaptionLabel(text)
        label.setObjectName("PanelHint")
        return label

    def _add_task_combo_item(self, text: str, task_type: str) -> None:
        """兼容 Qt 和 Fluent ComboBox 的任务项添加方式。"""
        try:
            self.task_combo.addItem(text, None, task_type)
        except TypeError:
            self.task_combo.addItem(text, task_type)

    def _connect_signals(self) -> None:
        """连接视图信号。"""
        for widget in (
            self.test_button,
            self.save_button,
            self.clear_process_windows_button,
            self.exit_button,
            self.save_settings_button,
            self.sample_source_radio,
            self.live_source_radio,
            self.dev_combo,
            self.task_combo,
        ):
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
        self.result_group_tabs.tabBar().setCursor(Qt.CursorShape.PointingHandCursor)
        for tab_widget in self._result_group_widgets.values():
            tab_widget.tabBar().setCursor(Qt.CursorShape.PointingHandCursor)
            tab_widget.currentChanged.connect(self._on_result_task_tab_changed)
        self.test_button.clicked.connect(self._emit_test_toggle)
        self.save_button.clicked.connect(self.save_frame_requested.emit)
        self.clear_process_windows_button.clicked.connect(self.clear_process_windows_requested.emit)
        self.save_settings_button.clicked.connect(self.settings_save_requested.emit)
        self.exit_button.clicked.connect(self.exit_requested.emit)
        self.color_view.pixel_clicked.connect(self.pixel_requested.emit)
        self.sample_source_radio.toggled.connect(self._sync_source_status)
        self.live_source_radio.toggled.connect(self._sync_source_status)
        self.result_group_tabs.currentChanged.connect(self._on_result_group_changed)

    def current_dev(self) -> str:
        """返回当前选择的相机编号。"""
        return self.dev_combo.currentText()

    def current_task_type(self) -> str:
        """返回当前选择的测试任务类型。"""
        return str(self.task_combo.currentData())

    def current_test_source_mode(self) -> str:
        """返回当前测试模式图像来源。"""
        return "live" if self.live_source_radio.isChecked() else "sample"

    def current_result_task_type(self) -> str:
        """返回当前结果页签对应的任务类型。"""
        current_tab_widget = self._current_result_tab_widget()
        if current_tab_widget is None:
            return ""
        current_group = self.result_group_tabs.tabText(self.result_group_tabs.currentIndex())
        task_types = self.result_group_task_types(current_group)
        index = current_tab_widget.currentIndex()
        if index < 0 or index >= len(task_types):
            return ""
        return task_types[index]

    def result_tab_task_types(self) -> list[str]:
        """返回结果页签对应的任务类型顺序。"""
        return list(self._result_task_order)

    def result_view_for(self, task_type: str) -> ImageView:
        """按任务类型返回对应结果图控件。"""
        return self._result_views[task_type]

    def set_result_image(self, task_type: str, image: QImage) -> None:
        """更新某个识别任务页签中的结果图。"""
        self._result_views[task_type].set_image(image, self._result_tab_titles[task_type])

    def show_result_placeholder(self, task_type: str) -> None:
        """显示某个识别任务尚无结果时的占位文本。"""
        self._result_views[task_type].set_image(
            None,
            f"{self._result_tab_titles[task_type]}\n等待识别",
        )

    def switch_result_tab(self, task_type: str) -> None:
        """切换到指定任务的结果页签。"""
        if task_type not in self._result_task_groups:
            return
        group_name = self._result_task_groups[task_type]
        if group_name in self.result_group_names():
            self.result_group_tabs.setCurrentIndex(self.result_group_names().index(group_name))
        tab_widget = self._result_tab_widget_for_task(task_type)
        group_task_types = self.result_group_task_types(group_name)
        tab_widget.setCurrentIndex(group_task_types.index(task_type))
        self._sync_result_tab_reference()

    def _emit_test_toggle(self) -> None:
        """根据按钮状态发出开始或停止测试信号。"""
        if self.test_button.text() == "停止测试":
            self.stop_test_requested.emit()
        else:
            self.test_requested.emit(self.current_dev())

    def _sync_source_status(self, _: bool = False) -> None:
        """同步测试模式当前选择的图像来源状态。"""
        self.source_state_label.setText("实时图像" if self.live_source_radio.isChecked() else "样图")
