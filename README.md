# 基于视觉与双 IMU 融合的装载机定位、路径规划与导航控制

本项目整理了装载机从**相机标定、视觉感知、双 IMU 采集与定位，到路径规划、车辆控制、运行记录**的程序链路。包含两套视觉方案：**YOLO 关键点＋CV 白条特征的四姿态识别**，以及**只输出 YOLO 关键点和地面位置的轻量方案**。

**版本说明：**这是 2026-12-08 从本地工程整理的源码与模型归档。`navigation/` 以本地完整导航目录为基线；后续 8771、NPU 和石堆接近实验另存于 `archives/`，没有自动混合覆盖。尚未通过 SSH 与树莓派当前程序核对，不能视作实车最新版本或已完成整车验收的发布版。原始实车日志、训练照片、视频、虚拟环境和编译缓存不在仓库中。

## 1. 先看整个流程

```mermaid
flowchart TD
    A[相机内参：焦距、主点、畸变] --> B[四角 ArUco 外参：相机到 WORLD]
    B --> C[原始相机图像]
    C --> D1[方案 A：YOLO 16 点 + CV 白条 + 四姿态分类]
    C --> D2[方案 B：YOLO 16 点，无姿态分类]
    D1 --> E[关键点、车身参考点、石堆位置、有效性]
    D2 --> E
    I1[前后 IMU406] --> I2[F103 采集与无线发送]
    I2 --> I3[树莓派接收、解码、时间对齐、航向基准]
    E --> F[定位：视觉位置 / 视觉初始化 + 双 IMU]
    I3 --> F
    F --> G[目标选择、车辆几何、场地边界]
    G --> H[Hybrid A* 路径规划]
    H --> J[MPC 跟踪与转向反馈]
    J --> K[G431 USB CDC + MCP4728 四路输出]
    K --> L[行驶、转向、铲臂、铲斗]
    L --> C
    L --> I1
    F --> M[数据时效、心跳、故障停车]
    M --> J
    J --> N[运行日志、每 5 秒 system_health、程序版本]
```

图表示模块关系。两版视觉是可选方案，不应同时争用同一个相机。当前 `navigation/vision/` 接入方案 B；方案 A 保留为独立识别程序，不能只替换一个文件就认为姿态控制已接通。

## 2. 目录与阅读顺序

| 顺序 | 目录 / 入口 | 作用 |
|---|---|---|
| ① | [`calibration/intrinsics/`](calibration/intrinsics/) | 棋盘格采集与相机内参 |
| ② | [`calibration/extrinsics/calibrate_overhead.py`](calibration/extrinsics/calibrate_overhead.py) | 地面 ArUco 标记、相机外参与地面映射 |
| ③A | [`vision/cv_pose/stone_loader_world.py`](vision/cv_pose/stone_loader_world.py) | 关键点＋CV 特征＋四姿态，以及石堆识别 |
| ③B | [`vision/keypoints_only/stone_loader_world_no_cv.py`](vision/keypoints_only/stone_loader_world_no_cv.py) | ONNX 推理，关键点与地面位置，不输出姿态 |
| ④ | [`imu/`](imu/) / [`firmware/imu_f103/`](firmware/imu_f103/) | 历史 IMU 接收、监视与 F103 发射固件 |
| ⑤ | [`navigation/localization/`](navigation/localization/) | SPI 接收、时间对齐、航向参考、ESKF / 后车体里程计 |
| ⑥ | [`navigation/artic_nav/`](navigation/artic_nav/) | 车辆几何、Hybrid A*、MPC、转向反馈 |
| ⑦ | [`navigation/core.py`](navigation/core.py)、[`mission.py`](navigation/mission.py)、[`stone_task.py`](navigation/stone_task.py) | 状态编排、目标任务、实车控制循环 |
| ⑧ | [`navigation/g431/`](navigation/g431/) / [`firmware/g431_usb_dac/`](firmware/g431_usb_dac/) | 串口协议、执行器固件 |
| ⑨ | [`navigation/server.py`](navigation/server.py)、[`page.html`](navigation/page.html) | 浏览器联调入口 |
| ⑩ | [`navigation/system_health.py`](navigation/system_health.py) | 服务全生命周期状态记录 |
| 辅助 | [`simulation/`](simulation/)、[`tools/g431_pc_tester/`](tools/g431_pc_tester/) | 仿真与独立控制器测试工具 |
| 追溯 | [`docs/SOURCES.md`](docs/SOURCES.md)、[`archives/`](archives/) | 本地来源、历史变体与整理边界 |

各子目录旧 README 是对应阶段的历史记录，其中可能保留原机器路径和当时的验证结论；本页与 `docs/` 说明本次仓库组织方式。

## 3. 相机：先内参，再外参

### 内参

使用 `calibration/intrinsics/` 中的采集、标定程序，得到相机矩阵与畸变系数。先检查脚本中的棋盘格尺寸、方格边长、相机编号和保存路径。采集脚本是原现场工具，不能假设其默认路径适合新电脑。

### 外参

固定相机位置、焦距和拍摄分辨率，在地面摆放四个 ArUco 标记，并输入真实中心间距离。标定工具使用各标记角点求外参，保存 NPZ 和 JSON；地面单应矩阵把去畸变像素投影到 `Z=0` 平面。

```bash
cd calibration/extrinsics
python calibrate_overhead.py --layout-only
python calibrate_overhead.py --help
```

详细操作、按键和误差门限见[外参说明](calibration/extrinsics/README.md)。Windows 示例为 `--camera 1 --backend msmf`；Linux 应按设备选择受支持后端，不能照搬 Windows 的 MSMF / DirectShow。

**必须匹配实际分辨率。**旧标定工具附带内参的说明为 1280×720，而当前视觉程序使用的历史外参属于另一成像配置，视觉文档要求 1920×1080。不能将这两份文件直接混用。仓库里的 NPZ 用于复现旧配置；更换相机、镜头、分辨率或安装位置后需重新标定并在视觉入口指定新外参。

WORLD 坐标、关键点投影和导航参考点的区别见[坐标与接口](docs/COORDINATES_AND_INTERFACES.md)。关键点落在车身上时得到的是向地面的投影，不是三维重建。

## 4. 两版视觉怎样选择

| 项目 | A：CV＋YOLO | B：仅 YOLO 关键点 |
|---|---|---|
| 检测 | 16 点 YOLO Pose＋石堆 YOLO | 两个 ONNX 模型 |
| 四姿态 | 关键点几何、白条形状与随机森林 | 不输出，忽略原模型姿态类别 |
| 类别 | 低位装载、低位卸载、高位装载、高位卸载 | `state=null`、`class_id=null` |
| 输出位置 | 11/12 点各自地面投影后的中点 | 相同定义 |
| 运行依赖 | OpenCV、PyTorch、Ultralytics、scikit-learn | ONNX Runtime、NumPy、Pillow；视频用 FFmpeg |
| 用途 | 需要铲斗工作姿态的视觉验证 | 不依赖姿态分类的导航位置输入 |

方案 A 的集成入口使用 `PoseRefiner(..., mode="replace")`；独立后处理工具默认 `compare`，只记录候选，不自动覆盖 YOLO 类别。不要把这两个入口的默认行为混淆。

先用图片检查识别，示例命令中的路径需替换成自己的原始照片：

```bash
# 在仓库根目录，方案 B
python vision/keypoints_only/stone_loader_world_no_cv.py --source /path/to/frame.jpg --no-display --max-frames 1

# 方案 A，指定本次相机外参
python vision/cv_pose/stone_loader_world.py --source /path/to/frame.jpg --calibration /path/to/extrinsics.npz --no-display --max-frames 1
```

模型随仓库保存。A 的分类器与 YOLO 权重有哈希绑定；换关键点权重后应重新验证或训练分类器，不能只改文件名绕过检查。分类器只能加载可信来源的本地 joblib 文件。

## 5. 双 IMU、时间对齐与定位

前后车体各安装一只 IMU406。F103 采集两路串口数据并通过无线链路发送；接收端负责校验、传感器身份、序号、过期与重启处理。仓库保留历史 USB 接收工具，以及导航中的树莓派 SPI 接收实现。

```bash
cd navigation
# 纯离线列出尚未配置的融合参数，不打开硬件
python -m localization.cli

# 以下命令仅在接线和无线参数匹配的树莓派上使用
python -m localization.receiver --gpiochip 0 --log /path/to/new_raw.jsonl
```

SPI 接收端默认向 `127.0.0.1:8766/api/raw` 提供原始数据，历史航向参考接口为 `127.0.0.1:8765/api/state`。只允许一个进程占用同一无线设备；具体使用哪个数据源，检查 `navigation/config/` 和实际服务配置。

定位实现包含两种路径：

- **持续视觉位置＋双 IMU 航向**：服务器的 `--vision-xy` 选项。
- **视觉初始化＋双 IMU 定位框架**：包含 ESKF、安装姿态、时钟对齐和后车体位移推算代码；`localization_framework.json` 仍有待标定的 `null` 参数。存在代码不代表全部参数已完成现场标定。

需要核对的内容包括：前后 IMU 身份、安装旋转矩阵、WORLD 航向基准、铰接零位、偏置、测量时间、单位与正负号。对齐相机、IMU、规划、心跳和停车事件时使用同一树莓派单调时钟。

## 6. 路径规划、导航与执行

导航将视觉参考点转换到车辆铰接轴，结合车身航向、铰接状态、车辆几何、场地边界与目标条件进行规划。Hybrid A* 生成路径，MPC 与转向反馈产生控制量，经 `g431/transport.py` 和 `protocol.py` 发送给执行控制器。

G431 USB CDC 固件通过 MCP4728 输出四路控制量：行驶、转向、铲臂、铲斗。协议含 `STOP`、`STATUS`、`ARM`、`SET`；固件保留通信超时回中与故障状态处理。接线、通道正负和构建要求见[G431 说明](firmware/g431_usb_dac/使用说明.md)。所附电压和车辆几何是历史参数，不能作为其他车辆的通用值。

联调顺序：先检查模型与坐标，再检查 IMU 状态，随后在静止条件连接控制器并核对回中，最后才在页面显式选择实车模式、设置目标并启动。`--no-camera` 只适合软件检查，不可替代实车视觉。

```bash
cd navigation
# 软件页面检查：无相机，默认模拟模式
python server.py --host 127.0.0.1 --port 8770 --no-camera

# 树莓派视觉位置＋双 IMU 模式；需先完成设备与参数核对
python server.py --host 127.0.0.1 --port 8770 --vision-xy
```

服务器打印本次带临时 key 的页面地址。默认仅绑定本机的上述命令可用于初次检查；局域网访问需自行配置绑定地址和访问方式。不要公开提交 `runtime.json` 或含 key 的访问链接。

**姿态依赖限制：**当前导航视觉不输出四姿态。涉及姿态确认的铲装任务不能因此宣称已端到端可用；应明确选用的任务分支，并完成方案 A 输出与任务接口的接入验证。

## 7. 环境与部署

建议将标定/CV 与导航分别放入虚拟环境，避免 OpenCV、PyTorch 和推理库混装。仓库提供按用途拆分的依赖列表；版本范围是安装起点，不是对所有平台的复现保证。

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/navigation.txt
# 标定：requirements/calibration.txt
# CV 姿态：requirements/cv_pose.txt
```

树莓派视频输入需要系统 FFmpeg，SPI 模式需要 `spidev`、`lgpio` 和对应设备权限。模型未默认启用 NPU；`archives/npu_stage/` 是后续适配快照，其依赖与产物需独立核验。部署步骤和已有服务模板限制见[部署说明](docs/DEPLOYMENT.md)。

## 8. 运行流程
```bash

# 航向标定，车辆正方向朝向+X方向
cd /home/admin/projects/loader-live-navigation-pi-20261121 && /home/admin/stone_env/bin/python -m localization.heading_reference --confirm-y-plus

# 复制生成的链接至浏览器打开
bash ~/projects/loader-vision-xy-single-frame/open-pi-18871.sh
```

## 9. 每轮运行必须留什么

```text
navigation/runs/<run_id>/
├── navigation/timing.jsonl   # system_health 与诊断事件
├── system_health_version.json
└── program_snapshot/        # 本轮源码与配置快照
```

从导航服务启动到关闭，后台每 5 秒写入一次 `system_health`，覆盖待机、控制器连接、规划、运行和故障复查。记录整机 CPU（0–100%）、导航/视觉进程 CPU（单核 100%）及 PID、温度、ARM 实测频率、系统报告频率、降频与欠压状态，同时保留 UTC、单调时间和采样间隔。不可用指标为 `null`，采样和写盘独立于控制循环。

每次台架或实车验证都要确认当轮日志存在该事件，并保留原始日志与程序版本。仓库忽略运行目录以免误上传录像或访问状态，但这不表示可以删除现场原始记录。日志检查示例见[部署说明](docs/DEPLOYMENT.md)。

## 10. 验证与版本边界

本次整理只进行离线检查，不启动相机、串口、GPIO 或车辆。实际结果见[整理验证记录](docs/VALIDATION.md)。仿真、历史测试报告和软件测试不等同于本次实车验收。

逐文件来源与哈希见 [`docs/source_manifest.json`](docs/source_manifest.json)。档案目录包含后续实验的源文件或局部快照，必须核对对应基线后才能合入主程序。未擅自为整仓库声明统一开源许可证；第三方代码遵循各自原许可证，详见[第三方说明](THIRD_PARTY_NOTICES.md)。
