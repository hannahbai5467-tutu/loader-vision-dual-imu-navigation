# 石堆 + 装载机定位（无 OpenCV 运行依赖）

入口：`stone_loader_world_no_cv.py`。两套 `.onnx` 是从现有石堆 YOLOv5 权重和用户提供的 `best(1).pt` 转换得到的。运行时仅使用 ONNX Runtime、NumPy、Pillow，以及摄像头/视频输入所需的 FFmpeg；不导入 `cv2`、`torch` 或 `ultralytics`。Windows 已附带 `ffmpeg.exe`，Linux 上需要系统 FFmpeg。

新权重是 16 点 YOLO Pose，原始类别为 `low_load`、`low_unload`、`high_load`、`high_unload`。本程序只取各类别最高分进行装载机检测，**不输出铲斗/装载姿态**；`loaders[*].state` 与 `class_id` 为 `null`。保留 16 个关键点、八对中点、11/12 点地面投影中点作为装载机位置、石堆框中心位置、逐帧原子写入的 JSON、标注预览及图片/视频/相机输入。JSON schema 版本仍为 1，默认输出移到独立目录，避免覆盖旧程序的实时输出。

## 安装与运行

Windows 用 Python 3.10+ 安装依赖：

```powershell
python -m pip install numpy pillow onnxruntime
python .\stone_loader_world_no_cv.py --source "E:\path\to\image.jpg" --no-display --save-preview .\preview.jpg
python .\stone_loader_world_no_cv.py --source 0
```

相机序号由 FFmpeg DirectShow 列表决定；如果列表顺序与旧程序不同，可显式指定 `--camera-name "设备名称"`。输入必须是标定所用的 1920×1080 原始图像，不能缩放或裁切。预览窗口按 `q` 或 Esc 退出。`--no-display` 适合无桌面环境；`--max-frames 1` 可检查一帧。可通过 `--source 视频文件` 处理视频。默认 JSON 为 `runs/stone_loader_world_no_cv/coordinates.json`；需要交给旧下游程序时，用 `--output` 指向原路径。

树莓派 64 位系统可在独立虚拟环境中安装 Python 包，并安装系统 FFmpeg：

```bash
sudo apt install ffmpeg python3-venv
python3 -m venv ~/identify-venv
~/identify-venv/bin/python -m pip install numpy pillow onnxruntime
~/identify-venv/bin/python stone_loader_world_no_cv.py --source 0 --no-display
```

Windows 附带的 `ffmpeg.exe` 不能在树莓派上运行；Linux 会从 PATH 查找 `ffmpeg`。树莓派实机相机/射频链路未在本次验证。ONNX Runtime 提供 Linux ARM64 Python 安装包，但请先确认树莓派系统为 64 位。

## 标定与验证范围

`extrinsics_20261118T040125_565772Z.npz` 沿用原程序的相机内参、五项镜头畸变和地面单应矩阵。地面坐标单位为米，是图像点向 `Z=0` 地面的投影，不是恢复出的三维目标位置。换相机、分辨率、固定安装位置或场地后必须重新标定。

开发机已用一张原始装载机照片和一张石堆照片分别得到有效结果，图片与视频文件读取也已检查。无 OpenCV 的地面投影与原 OpenCV 计算在 100 个像素点上的最大差异约 `1.6e-5 m`。真实相机连续采集速度和树莓派性能尚未测试。
