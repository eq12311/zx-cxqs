# 众鑫拆箱取纱项目（zx-cxqs）

众鑫项目「拆箱取纱」的机械臂控制程序与视觉识别程序源码汇总仓库。

## 目录结构

- `robot/`：拆箱取纱机械臂控制程序（RCS 联调版，来源 `拆箱取纱与RCS联调（20261225联动版本）(1).rar` 内的主目录）。
  - 入口/主程序：`robot.py`
  - 动作与驱动：`ActionSingle*.py`、`ScaraDriver.py`、`SetLink.py`、`params.yaml`、`config.py`、`PLC.py`、`WVop.py`、`Management.py` 等
  - RCS 联调：`RCS.py`、`RCSnew.py`、`upperConnectROS.py` 等
  - 辅助/测试：`calib_test.py`、`calib_test_arm2.py`、`gripper_stroke_test.py`、`motion_v6_test.py` 等
  - 文档：`Debug CS3 Recognition Failure.md`、`报警系统说明文档.md`、`自动测试测序.md`、`修改切缝版本.md`、`拆箱取纱RCS通信协议.doc` 等
  - `src11.19/`、`对比/`、`新建文件夹/` 为原压缩包中保留的历史代码/对照副本，最新开发以 `robot/` 根目录文件为准（`robot.py` 等）。
- `vision/`：拆箱取纱视觉识别程序（来源 `拆箱取纱Visul.rar` 内 `ZX_CXQS_Visul`）。
  - 主程序包：`vision/unboxing_vision/`
    - `app/runtime.py`：运行入口
    - `camera/`：D435 多相机采集、RGB/depth 对齐
    - `vision/`：纸箱定位/中缝/切缝/翻页/抓取点、二维码、纱锭、布局识别等
    - `communication/`：与上位机的 TCP JSON 通信
    - `gui/`：PySide6 界面
    - `storage/`：结果保存与清理
  - 启动脚本：`vision/start.py`、`vision/start_gui.bat`
  - 配置与模型：`vision/config/`（含 `best0518.onnx`、`fy.onnx`、`settings.json` 等）
  - 通信协议：`众鑫拆箱取纱上位机与视觉通信协议json版本V0.1D(20260521).xlsx`
  - 使用说明：`vision/README.md`

## 运行

### 机械臂程序（机器人端 Linux/ROS 环境）

```bash
cd robot
python3 robot.py
```

依赖与参数见 `robot/requirements.txt`、`robot/params.yaml`、`robot/config.py`；现场按原工程路径放到机器人 `amr_robot` 对应源码目录并按原方式启动。

### 视觉程序（Windows / Python 3 + PySide6）

```powershell
pip install -r .\robot\requirements.txt  # 仅机器人端依赖参考；视觉端按 vision/README.md 环境安装
& 'D:\ProgramData\Anaconda3\envs\orbenv\python.exe' -m unboxing_vision
```

当前目录需在 `vision/` 下（或设置 `PYTHONPATH`），首次启动会在 `vision/config/settings.json` 生成默认配置。

## 本次上传范围说明

- 已上传：两份压缩包中的**程序源码、运行必需配置文件与 ONNX 模型、协议文档、项目说明文档**。
- 未上传（为避免仓库过大与混入运行数据）：
  - 机械臂包中的 `.git`（原仓库历史）、`.vs`、`__pycache__`、`*.pyc`、`logs/`、`rcsLogs/`、`*.log`、备份 zip 等；
  - 视觉包中的 `data/`（运行采集图片/日志约 1.1GB）、`.vs`、`__pycache__`、`*.pyc`、`.pytest_cache`、历史版本 zip/rar 备份（均保留在原压缩包中）。
- 保留的模型文件：`vision/config/best0518.onnx`（约 42.6MB）、`vision/config/fy.onnx`（约 11.6MB）。
