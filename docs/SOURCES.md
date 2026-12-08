# 源码来源与整理规则

整理日期：2026-12-08。以下路径以原本地项目“车”为根目录。

| 仓库位置 | 本地来源 |
|---|---|
| `navigation/` | `work/loader-live-navigation-pi-20261121/` |
| `navigation/system_health.py` | `work/npu-adaptation-20261130/system_health.py` |
| `calibration/extrinsics/` | `overhead_update/` |
| `calibration/intrinsics/` | 根目录棋盘格采集、标定脚本与内参 |
| `vision/cv_pose/` | `stone_loader_pose_update/stone_loader_world.py` 与 `identify_delivery/白条姿态识别_v2/` |
| `vision/cv_pose/vendor/yolov5/` | 本地导航视觉目录保存的 YOLOv5 依赖源码 |
| `vision/keypoints_only/` | `yolo_no_opencv/` |
| `imu/` | `work/imu_rate_sources/` 的接收、监视、配置与文档 |
| `firmware/imu_f103/` | `work/imu_rate_upgrade_20261118/` 的完整固件、CMSIS 与构建脚本 |
| `firmware/g431_usb_dac/` | `G431_USB_CDC_Integrated/` |
| `simulation/` | `articulated-car-navigation-sim/` |
| `archives/` | 原 `work/` 中相应同名实验目录；不是完整安装包 |

本次只做必要的可搬迁整理：CV 入口的模型、分类器、YOLOv5 与默认外参改为仓库相对路径；独立姿态工具的默认权重改为相对路径；主导航接入已有后台系统状态记录器，并将 YAML 配置加入运行版本快照。没有重训模型，也没有调整路径规划和运动控制算法。

`source_manifest.json` 记录原文件相对路径、原始 SHA-256、整理后 SHA-256、大小和是否修改。新编写的根 README、部署说明、依赖列表和验证工具不属于原程序复制清单。

`archives/ring8771/` 保留环形/石堆规划版本；`npu_stage/` 保留 NPU 适配；其余目录保存心跳、取消规划、串口恢复、回中、接近延迟和石堆目标实验。不要按文件修改时间将它们依次覆盖到主程序：各实验可能来自不同基线。

没有 SSH 核对，因此本仓库不声称与树莓派在运行版本一致。旧文档中原机器路径、测试日期和局部结论均作为历史上下文保留。
