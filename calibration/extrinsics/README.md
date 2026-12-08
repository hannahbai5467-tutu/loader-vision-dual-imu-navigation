# 四角地面 ArUco 外参标定（已配置现场实测布局）

## USB 摄像头启动排查

Windows 默认后端改为 MSMF，不再自动切换后端；默认不强制 MJPG。后端和设备对属性的支持可能不同，见 [OpenCV 视频输入说明](https://docs.opencv.org/4.2.0/d0/da7/videoio_overview.html)。

先关闭其他占用相机的软件，用原始分辨率预览（不设置格式或分辨率、不标定、不保存）：

```powershell
python calibrate_overhead.py --camera 1 --backend msmf --preview-only
```

不是 USB 画面则依次试 `--camera 2`、`--camera 0`；不同后端的索引可能不同。MSMF 打不开可显式试 `--backend dshow` 或 `--backend any`。预览按 q 退出后再标定：

```powershell
python calibrate_overhead.py --camera 1 --backend msmf
```

终端逐项输出打开、设置宽高、读取帧的进度。驱动调用本身仍可能阻塞，日志用于定位，不代表存在驱动超时保护。设置分辨率卡住时可尝试 `--backend dshow --fourcc MJPG`。`--skip-camera-settings` 跳过设置，但正式标定仍强制检查实际帧尺寸与内参一致，不能通过拉伸图片绕过。内参必须来自该 USB 相机。

目录：`E:\rob\特征提取\overhead_calibration`。

## 直接启动

在本目录终端执行：

```powershell
python -m pip install -r requirements.txt
python calibrate_overhead.py
```

也可以用 VS Code 直接运行 `calibrate_overhead.py`。默认相机索引 0；其他相机用 `--camera 1`。内参优先读取脚本同目录 `camera_calibration.npz`，其次上一级。相机请求及实际返回分辨率必须与内参一致（当前为 1280×720）；内参必须属于同一相机、焦距和成像模式。

- **c**：用当前帧四个 ID 的全部 16 个角点计算外参。
- **s**：保存通过误差检查的候选到 `results/` 下时间戳命名的 NPZ 和 JSON。
- 鼠标点击：显示该像素对应的地面 XY。
- **q**：退出。未按 s 不保存外参。

缺失或重复目标 ID、物理上无效的位姿、RMS 重投影误差 >2 px、任一角点误差 >5 px 均拒绝。计算后如当前画面不再满足检查，候选作废，重新按 c。固定相机和镜头焦距，关闭自动对焦。

## 已录入的现场数据

标记尺寸：**黑色正方形外侧边长 100 mm = 0.1 m**（包括黑边，不包括白边）。四张同样大小、平放在同一地面，图案原始上沿朝同一方向。

第1～4张分别是 ID **0、1、2、3**，按左上、右上、右下、左下的顺时针顺序。

| 中心连线 | 实测距离 |
|---|---:|
| ID0 → ID1 | 1.950 m |
| ID1 → ID2 | 1.890 m |
| ID2 → ID3 | 1.870 m |
| ID3 → ID0 | 1.830 m |
| ID0 → ID2 | 2.638 m |
| ID1 → ID3 | 2.662 m |

这是**中心到中心**的数据，不使用此前外沿测量值。程序支持实际四边形，不强制矩形。六条距离有少量不一致，使用等权最小二乘拟合平面四边形，不静默选择某五条丢弃第六条。拟合减去实测的残差约为 -5.45、-5.33、-5.68、-5.51、+7.74、+7.80 mm。启动会打印残差并提示布局为近似值；超出 20 mm 的残差会拒绝。拟合偏差会影响最终测量精度，需用地面独立测量点验证。

只检查布局，不开相机：

```powershell
python calibrate_overhead.py --layout-only
```

更换布局可以修改脚本顶部 `SITE_DISTANCES_M`，或用 `--distances` 给出六个米数，顺序为 `01 12 23 30 02 13`。`--ids` 指定同一位置顺序的四个 ID。还支持 `--centers x0 y0 ... x3 y3` 的显式米制中心坐标（原点会移到平均中心）；矩形模式需同时提供 `--field-width` 和 `--field-length`。不要将矩形参数与现场四边形默认布局混淆。默认无需任何场地参数。

## WORLD / CAMERA 坐标约定

WORLD 原点是四个标记中心的平均值。X 平行于 ID0→ID1，Y 朝向 ID0/ID1 所在的一侧，Z 向上，右手坐标，长度单位米。

```text
                +Y
                 ↑
      ID0 ●────────────● ID1      +X →
           ╲    O       ╲
        ID3 ●───────────● ID2
```

四张标记的原始图案上沿应保持同向，但不必精确垂直于 ID0→ID1。程序从去畸变后的标记对角线交点与已知地面中心拟合初始平面映射，再估计共同图案方向，以构建全部 16 个世界角点。方向不一致明显时拒绝，细小贴放角度误差仍会影响结果。

OpenCV CAMERA 为 X 向右、Y 向下、Z 朝镜头前方。`Pc = R_world_to_camera @ Pw + t_world_to_camera`；逆变换为 `T_camera_to_world`，其平移列就是相机 WORLD 位置。保存参数中包含布局模式、六条原始距离及拟合残差、中心与角点坐标、共同标记角度、内参/畸变/图像尺寸、两个方向的变换、单应矩阵、误差、UTC 时间和坐标约定。`field_width_m` / `field_length_m` 在四边形模式仅表示拟合中心的 X/Y 包围范围，不是某条实测边长。

## 地面点转换

单应矩阵 `H_undistorted_pixel_to_world_xy` 用所有 16 个去畸变角点拟合，输入必须先经 `undistortPoints(..., P=K)`；不要直接用它乘原始像素。脚本函数已处理：

```python
import numpy as np
from calibrate_overhead import pixel_to_ground
with np.load('results/替换为实际文件名.npz', allow_pickle=False) as d:
    xy = pixel_to_ground([[640,360]], d['camera_matrix'], d['dist_coeffs'],
                         d['H_undistorted_pixel_to_world_xy'])
    print(xy)  # 米
```

**仅限 Z=0 地面点。车身上表面和抬起的铲斗不能由地面单应矩阵恢复真实 XY 或三维坐标。** 点击高处像素只会得到视线与地面的交点。保存后请点击独立已知地面点，用卷尺检查误差；重投影误差小不代表物理尺寸准确。

## 生成和打印

```powershell
python generate_floor_markers.py
```

默认 `DICT_6X6_250`、ID0/1/2/3、黑边宽 1 模块、100 mm 黑色方块、300 DPI、自动白边（每边至少一模块）。输出 `print_markers/` 中四张独立 PNG、每页一个标记的 `print_layout.pdf` 和 manifest。文件存在时拒绝覆盖，不需要重复生成；需要另存则传 `--output 新目录`。

打印选择 **100% / 实际大小**，关闭适合页面和自动缩放。量打印后的整个黑色正方形边长，不含白边；如果不是100 mm，用 `--marker-size 实测米数` 调整标定。保持白边洁白，不裁掉。生成参数支持 `--side-mm`、`--dpi`、`--margin-mm`、`--dictionary`、`--ids`。

## 安装与验证

Windows 使用支持 GUI 的 `opencv-contrib-python`、NumPy、Pillow，见 requirements.txt。不要在同一环境混装多个 OpenCV wheel，不用 headless 版。支持新 `ArucoDetector` / `generateImageMarker` 和旧 `detectMarkers` / `drawMarker` API，以及 IPPE + LM / 迭代细化。

树莓派需要桌面显示环境和可供 VideoCapture 使用的 UVC/V4L2 视频源；CSI/libcamera 需兼容视频接口。可用虚拟环境 pip 安装；无对应 wheel 时用系统包含 aruco 的 OpenCV、NumPy 和 Pillow。

```powershell
python verify_geometry.py
python verify_site_layout.py
```

前者验证原有 PnP、地面回算、误差拒绝、打印标记及保存读取；后者验证本次现场距离拟合、单位错误拒绝、共同标记方向估计、非矩形 PnP 和元数据保存。均不打开现场相机，不能代替现场精度验证。
