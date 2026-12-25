# 拆箱取纱视觉识别程序

## 功能范围

- 视觉程序作为 TCP client 主动连接上位机服务端。
- 支持上位机下发识别任务，并按 `type` + `dev` 分派到对应相机和处理器。
- 支持多台 D435 相机独立采集线程，RGB 与 depth 对齐到 RGB，只保留最新帧。
- 二维码识别使用 `cv2.aruco.DICT_APRILTAG_36h11`，多帧识别后选取最优解。
- 纸箱系首批支持 `boxLocate`、`boxCenterSeamLocate`、`boxLeftCutSeam`、`boxRightCutSeam`、`boxFlipPage`、`boxGraspPoint`。
- 纱锭系当前支持 `globalYarnSpindle`、`singleYarnSpindle`。
- 布局系当前支持 `height`、`pallet`、`yarnSpindlePlacement`。
- 支持识别超时、超帧数、二维码 ID 错误、相机离线、相机忙碌和未知相机异常。
- 按天保存 log、csv、识别结果图，可配置保存原 RGB 和原 depth PNG。
- 启动时判断并每天最多清理一次超过保留天数的历史日期目录。
- GUI 显示大尺寸识别结果图，小尺寸同大小 RGB/depth 实时图，支持点击取点、连续测试模式、保存当前帧和设置页。
- GUI 测试模式支持按任务类型自动读取 `img/0xNN_raw__*.jpg` 或 `img/0xNN_img__*.jpg`，并匹配对应 depth PNG 作为离线样图。

## 启动

若希望启用工业控制台风格的 Fluent 主题，建议先安装：

```powershell
& 'D:\ProgramData\Anaconda3\envs\orbenv\python.exe' -m pip install PySide6-Fluent-Widgets
```

```powershell
& 'D:\ProgramData\Anaconda3\envs\orbenv\python.exe' -m unboxing_vision
```

首次启动会生成默认配置：

```text
config/settings.json
```

## 程序结构图

```text
┌────────────────────┐
│ 上位机 TCP Server  │
└─────────┬──────────┘
          │ JSON 指令 / ACK / 识别反馈
          ▼
┌────────────────────────────┐
│ communication              │
│ TcpVisionClient            │
│ JsonStreamDecoder          │
│ protocol builder           │
└─────────┬──────────────────┘
          │ qrCode / box / yarn tasks
          ▼
┌────────────────────────────┐
│ vision                     │
│ VisionTaskRouter           │
│ 按 dev 路由到相机端点       │
└─────────┬──────────────────┘
          │ DC1 / DC2 / ...
          ▼
┌────────────────────────────┐
│ CameraRecognitionEndpoint  │
│ 调用识别器 + 保存结果       │
└─────────┬──────────────────┘
          │ latest frame
          ▼
┌────────────────────────────┐
│ camera                     │
│ CameraManager              │
│ D435CameraDevice           │
│ RGB/depth 对齐 + 最新帧     │
└─────────┬──────────────────┘
          │ CameraFrame
          ▼
┌────────────────────────────┐
│ QrCodeRecognizer           │
│ BoxRecognizer              │
│ YarnRecognizer             │
│ LayoutRecognizer           │
│ 多帧识别 / 几何检测 / 画图   │
└─────────┬──────────────────┘
          │ RecognitionResult
          ▼
┌────────────────────────────┐
│ storage + GUI + TCP反馈     │
│ csv / 图片 / log / 界面显示 │
└────────────────────────────┘
```

## 目录结构

```text
项目根目录
├─ README.md
├─ config
│  ├─ settings.json          # 运行配置
│  ├─ settings.py            # 配置数据结构
│  └─ log.py                 # 统一 logger
├─ unboxing_vision
│  ├─ __main__.py            # 程序入口：python -m unboxing_vision
│  ├─ app
│  │  └─ runtime.py          # 应用装配与生命周期
│  ├─ camera
│  │  ├─ device.py           # D435 采集线程、SN 匹配、FPS
│  │  ├─ frame.py            # CameraFrame、内参、xyz 计算
│  │  └─ manager.py          # 多相机管理
│  ├─ communication
│  │  ├─ protocol.py         # JSON 协议构造/解析
│  │  └─ tcp_client.py       # TCP client、重连、收发
│  ├─ gui
│  │  ├─ main_window.py      # PySide6 主窗口
│  │  ├─ controller.py       # GUI 控制器、测试模式
│  │  ├─ widgets.py          # 图像显示控件
│  │  └─ styles/main.qss     # 样式
│  ├─ storage
│  │  ├─ result_store.py     # csv / 图片保存
│  │  └─ cleanup.py          # 历史目录清理
│  └─ vision
│     ├─ box_recognition.py  # 纸箱系识别
│     ├─ endpoint.py         # 单相机识别任务端点
│     ├─ layout_recognition.py # 高度/托盘/放置位识别
│     ├─ qrcode.py           # 二维码识别
│     ├─ result.py           # 识别结果数据结构
│     ├─ router.py           # 多相机任务路由
│     ├─ sample_frames.py    # 按旧指令前缀读取样图
│     ├─ task_types.py       # 测试模式任务定义
│     └─ yarn_recognition.py # 纱锭系识别
└─ tests                     # 单元测试
```

## 运行流程

```text
python -m unboxing_vision
        │
        ▼
unboxing_vision.__main__
        │
        ▼
app.runtime.run()
        │
        ├─ 加载 config/settings.json
        ├─ 初始化 QApplication
        ├─ 创建 VisionApplication
        │   ├─ CameraManager
        │   ├─ QrCodeRecognizer
        │   ├─ BoxRecognizer
        │   ├─ YarnRecognizer
        │   ├─ CameraRecognitionEndpoint
        │   ├─ VisionTaskRouter
        │   ├─ TcpVisionClient
        │   ├─ MainWindow
        │   └─ MainController
        │
        ├─ 启动历史文件清理
        ├─ 启动所有相机线程
        ├─ 启动 TCP client 重连线程
        ├─ 启动 GUI 刷新定时器
        └─ 显示主窗口
```

### 上位机识别流程

```text
上位机发送 qrCode / box JSON
        │
        ▼
TcpVisionClient._handle_message()
        │
        ├─ 发送 ACK
        ├─ 记录任务接收时刻
        ├─ 读取 type 并构造对应反馈类型
        │
        ▼
VisionTaskRouter.dispatch()
        │
        ├─ dev 不存在 → 9003
        ├─ 相机离线 → 9002
        ├─ 相机忙碌 → 9001
        └─ 正常 → CameraRecognitionEndpoint.handle_task()
                    │
                    ▼
            根据 task.type 选择处理器
                    │
                    ├─ qrCode → 读取 task.task.qrID
                    ├─ boxLocate / boxCenterSeamLocate → 无额外参数
                    ├─ boxLeftCutSeam / boxRightCutSeam → 读取 task.task.boxLR
                    ├─ boxFlipPage → 读取 boxLength / boxWidth / flipDirection / sortRule
                    ├─ boxGraspPoint → 读取 task.task.boxLR
                    ├─ globalYarnSpindle → 读取 diameter / innerD
                    ├─ singleYarnSpindle → 读取 diameter / innerD
                    ├─ height / pallet → 无额外参数
                    └─ yarnSpindlePlacement → 读取 diameter / spindleHeight
                    │
                    ▼
            QrCodeRecognizer / BoxRecognizer
            / YarnRecognizer / LayoutRecognizer
                    │
                    ├─ 获取相机最新帧或测试模式样图帧
                    ├─ 已处理帧跳过
                    ├─ 二维码走 AprilTag 36h11
                    ├─ 纸箱系走深度阈值 + 几何/直线检测
                    ├─ 纱锭系走霍夫圆检测
                    ├─ 布局系走中心深度统计 / 托盘轮廓 / 投影网格
                    ├─ 统一计算 px/py 与 xyz
                    ├─ 普通任务成功 → code=0
                    ├─ boxFlipPage / 布局系 / 纱锭系
                    │  返回结构化 `point` JSON
                    └─ 失败 → code=1001 / 1002
                    │
                    ▼
            ResultStore 保存 csv / 图片
                    │
                    ▼
            TcpVisionClient 构造对应的 `xxxFeedback`
        │
        ▼
        发送给上位机
```

### GUI 测试模式流程

```text
点击“开始测试”
        │
        ▼
MainController.run_test()
        │
        ├─ 读取当前测试任务类型
        ├─ 读取图像来源：样图 / 实时图像
        │
        ▼
每 500ms 触发一次 _run_continuous_test_once()
        │
        ├─ debug.sync_test_recognition=true
        │     └─ 主线程同步识别，方便 VSCode 断点
        │
        └─ debug.sync_test_recognition=false
              └─ RecognitionWorker(QThread) 后台识别
        │
        ▼
dispatch_test_task()
        │
        ├─ 样图模式：优先注入离线样图 provider
        └─ 实时图像模式：不注入样图，直接走相机最新帧
        │
        ▼
VisionTaskRouter.dispatch()
        │
        ▼
识别 / 保存 / GUI 显示 / 写 log
```

GUI 测试模式是本地模拟任务，不会把结果反馈给上位机；只有上位机通过 TCP 下发的真实任务才会发送对应的 `xxxFeedback`。

测试模式支持两种图像来源：

- `样图`：按任务类型从 `img` 目录读取离线样图；找不到样图时回退到相机实时帧。
- `实时图像`：始终直接读取相机最新帧，不注入样图 provider。

样图模式会按任务类型读取 `img` 目录下的样图：

- 兼容旧命名 `0xNN_raw__*.jpg + *_depth.png`
- 兼容新命名 `0xNN_img__*.jpg` / `0xNN_img__*_ori.jpg + *_depth.png`

- `boxLocate` → `0x82_*`
- `boxCenterSeamLocate` → `0x83_*`
- `boxLeftCutSeam` / `boxRightCutSeam` → `0x84_*`
- `boxFlipPage` → `0x8C_*`
- `boxGraspPoint` → `0x8D_*`
- `globalYarnSpindle` → `0x85_*`
- `singleYarnSpindle` → `0x86_*`
- `pallet` → `0x99_*`
- `yarnSpindlePlacement` → `0x8B_*`
- `qrCode` → `0x8E_*`
- `height` → `0x98_*`

## 配置要点

- `tcp.host` / `tcp.port`：上位机服务端地址。
- `cameras`：相机列表，`dev` 对应协议中的相机编号，`serial` 指定 D435 序列号。
- `cameras[].require_serial_match`：是否必须匹配 `serial` 后才连接相机，默认 `true`。
- `recognition.timeout_seconds`：单次识别超时时间。
- `recognition.max_frames`：单次识别最大处理帧数。
- `storage.save_raw_color` / `storage.save_raw_depth`：是否保存原 RGB / 原 depth PNG。
- `storage.retention_days`：历史日期目录保留天数，默认 5 天。
- `debug.sync_test_recognition`：测试模式是否同步执行识别；调试断点时可设为 `true`，正常运行建议为 `false`。
- `debug.sample_intrinsics`：测试模式在“样图”来源下使用的固定 RGB 内参；实时图像和真实 TCP 任务仍使用相机实际读取到的内参。

## 验证

```powershell
& 'D:\ProgramData\Anaconda3\envs\orbenv\python.exe' -m pytest -v
& 'D:\ProgramData\Anaconda3\envs\orbenv\python.exe' -m compileall unboxing_vision config
```

## 当前限制

- 当前已完成 `qrCode`、纸箱系首批任务、纱锭系 `globalYarnSpindle / singleYarnSpindle`，以及布局系 `height / pallet / yarnSpindlePlacement`。
- `boxFlipPage` 当前优先保证结构化结果和测试模式闭环，细节策略与旧程序仍可能存在差异。
- `globalYarnSpindle / singleYarnSpindle` 当前基于霍夫圆检测与样图闭环，后续仍建议结合现场数据继续调参数。
- `yarnSpindlePlacement` 当前按现场参数使用 `x=1000mm`、`y=720mm`、`z≈1300mm` 的放置网格；`img/0x8B` 新样图已可直接用于测试模式。
- `pallet` 和 `yarnSpindlePlacement` 当前已兼容新补的 `img` 命名样图；`height` 的 `0x98` 深度样图仍待补充。
- `pallet` 当前已能读取 `0x99` 样图，但该任务在新现场图上的轮廓阈值仍建议继续校准。
- 未连接真实 D435 时，相机线程会保持离线并自动重连。
- TCP 协议表未明确消息分隔符，当前实现使用流式 JSON 解析，兼容换行分隔和连续 JSON。
