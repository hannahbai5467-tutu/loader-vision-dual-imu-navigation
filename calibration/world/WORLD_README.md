# 车体 / 铲斗 ArUco 原始位姿与 WORLD 参考

本次只创建 Windows 本地新文件，不连接或修改树莓派，不覆盖现有 `vehicle_direction4.py`、Marker 生成脚本或其他旧文件。

## 文件与运行

`generate_markers_world.py` 只生成三个独立 PNG；`vehicle_world_direction.py` 独立完成检测、CAMERA/WORLD 位姿、丢失计时、CSV 和离线分析。两个脚本不互相 import。它们通过同一个 `DICT_4X4_50` 字典及 ID0/ID1/ID10 对应实体 Marker。

文件放在 `E:\挖土车\marker识别`；原始 `camera_calibration.npz` 放在检测脚本旁。依赖为 Python、NumPy、包含 ArUco 的 OpenCV；Matplotlib 只供退出后绘图使用。当前 Windows 验证环境已有这些依赖，不执行安装或升级。

在该目录的终端运行：

```powershell
python generate_markers_world.py
python vehicle_world_direction.py
```

本次已生成三个新名字的 Marker 图片，因此再次执行生成器会明确拒绝覆盖。需要另一次输出时指定新目录：

```powershell
python generate_markers_world.py --output-dir markers_new_batch
```

生成的文件位于脚本同目录的 `markers`：

```text
marker_id0_vehicle.png
marker_id1_bucket.png
marker_id10_world_reference.png
```

每张 PNG 是 1600×1600 像素，黑色外框边长 1200 像素，四周各留 200 像素白边。请以打印后黑色外框的实际边长为准；默认标定尺寸是 47 mm，白边不计入 47 mm。生成器打印字典、ID、路径、像素大小，并使用排他创建保护已有图片。

无窗口采集（适用于后续树莓派 SSH）与离线分析：

```powershell
python vehicle_world_direction.py --no-display --max-frames 1800
python vehicle_world_direction.py --analyze logs/实际会话文件.csv
python vehicle_world_direction.py --analyze logs/实际会话文件.csv --no-plots
```

1800 帧不等于固定 60 秒；实际时长由采集和处理速度决定。无窗口模式使用 Ctrl+C 或 `--max-frames` 退出；实时窗口保留 q、Q、ESC。可用 `--camera-id 1` 选择其他设备；默认 0。

## 已保留的旧版数学逻辑

复用了旧 `vehicle_direction4.py` 的 pinhole 标定字段、内参和畸变处理、`DICT_4X4_50`、47 mm 黑色边框定义、四角点顺序、`SOLVEPNP_IPPE_SQUARE`、Rodrigues 旋转、CAMERA 坐标约定、独立方向、坐标轴及投影箭头检查。

Marker 局部坐标仍是：+X 沿角点 0→1，+Y 沿角点 3→0，+Z 按右手定则从印刷面向外。三维角点保持：

```text
[-half, +half, 0]
[+half, +half, 0]
[+half, -half, 0]
[-half, -half, 0]
```

ID0 和 ID1 按此前用户确认的物理方向，分别配置为 `[0, 1, 0]`，即各自 Marker 的局部 +Y，和画面朝向无关。每个 ID 使用自己的 corners/rvec/tvec；每帧重建全部当前位姿，没有前帧位姿缓存。

CAMERA：+X 向右、+Y 向下、+Z 向前。`tvec` 是 Marker 中心在 CAMERA 中的位置，单位 mm。方向由 `R_CM @ direction_marker` 后归一化得到，没有 mm 单位，不加 tvec。

新增的明确有效性处理：拒绝三维角点落在摄像头后方的 PnP 结果；同帧出现多个相同 ID 时标为 `DUPLICATE ID` 并拒绝该 ID 的位姿，防止任意覆盖。没有切换 PnP 方法、加入重投影误差阈值或平滑结果。图像箭头无法投影不会使三维位姿失效。

## 标定与摄像头

路径始终为 `Path(__file__).resolve().parent / "camera_calibration.npz"`，不写死 Windows 或 Linux 绝对路径。

严格要求 `camera_matrix`、`dist_coeffs`、`camera_model`、`image_width`、`image_height` 均存在；检查 3×3 内参、fx/fy>0、向量形状和合法畸变长度、所有参数有限、pinhole 模型、宽高为正有限整数。相对于旧版兼容行为，本版在缺少模型或尺寸时直接停止，避免无法验证标定条件。

附带的 NPZ 是此前从同一 USB 摄像头项目读取的原始副本：pinhole、1280×720，内参及畸变未改动。Windows 测试若使用另一台摄像头，需要使用那台摄像头的标定文件；仅分辨率相同不能代替相机匹配。

后端按 `sys.platform` 选择：Windows→DSHOW，Linux→V4L2，其他→CAP_ANY。指定后端打不开才回退 CAP_ANY；失败的句柄会释放。统一请求 MJPG、标定宽高、30 FPS。请求值不视为设备保证值，每帧都按 `frame.shape` 检查实际尺寸，禁止混用分辨率，也不缩放内参。

各 Marker 的黑色外框长度单独可配：

```python
MARKER_LENGTHS = {0: 47.0, 1: 47.0, 10: 47.0}
```

如果参考 Marker 打印得更大，只修改 ID10 对应的实测边长，不能让它继续假装是 47 mm。

## ID10 与 WORLD 变换

ID10 是独立世界参考：中心是 WORLD 原点，局部 +X/+Y/+Z 就是 WORLD 三轴。它不作为普通车体/铲斗目标输出。

参考 PnP 给出 WORLD→CAMERA：

```text
P_C = R_CW @ P_W + t_CW
R_CW = Rodrigues(reference_rvec)
t_CW = reference_tvec.reshape(3)
```

所以反变换为：

```text
P_W = R_CW.T @ (P_C - t_CW)
d_W = normalize(R_CW.T @ d_C)
```

位置描述一个点，含坐标原点的偏移，所以先减参考平移再逆旋转。方向只表示朝向，不受原点位置影响，因此只旋转。

每帧只调用一次 `detectMarkers`，随后分离 target 和 reference。ID10 本帧无有效 pose 时，`reference=None`，两个目标的 WORLD 数据立即不可用；CAMERA 数据仍可正常输出。即使 ID10 只丢了 0.01 秒，也没有旧参考保持。

代码解耦点：

- `estimate_marker_pose`：只做一个 Marker 的原始求解；无日志、计时、滤波。
- `get_world_reference_pose`：当前 ArUco 参考适配层，返回只含 rvec/tvec 的 `ReferencePose`。
- `camera_point_to_world` / `camera_direction_to_world`：不关心参考由 ArUco、AprilTag、特征匹配或其他物体位姿算法得到。
- `detect_frame`：只组织本帧检测与原始转换；输出 target/reference 两种角色。
- `update_tracking_state` / `SessionCsvLogger` / 离线分析函数：与 PnP 分离。

将来替换参考算法时，只需提供同一含义的 WORLD→CAMERA 外参。若未来加滤波，应在原始 CAMERA/WORLD 输出之后增加独立层，保留原始 CSV 数据；本次没有这层。

## 丢失计时与恢复

每个 ID 各有独立 `TrackingState`，只保存时间、状态和计数，不保存 rvec/tvec/position。

成功得到当前位姿时，更新 `last_seen_time = time.monotonic()` 对应的本帧采集完成时刻；缺失时的持续时间是当前单调时刻减最后一次有效位姿时刻。状态：

| 状态 | 含义 |
|---|---|
| NEVER_DETECTED | 本次启动以来从未成功得到位姿；丢失时间记 0，不虚构丢失事件。 |
| DETECTED | 当前帧有有效原始位姿。 |
| LOST_SHORT | 曾成功定位，当前缺失，持续时间 < `LOST_THRESHOLD_SEC`。 |
| LOST | 持续时间 ≥ 默认 0.5 秒。 |

成功→缺失时只增加一次 loss event；缺失→成功时只增加一次 recovery event，并打印一次恢复持续时间。连续成功不会重复打印恢复。持续时间是按采样时刻估计的间隔，包含最后一次成功到首次缺失之间的一个采样间隔；没有声称知道遮挡发生的精确物理瞬间。

PnP 失败、重复 ID 都视为无可用位姿，但和完全未发现 Marker 的状态分开记录。ID10 丢失计时只用于测量稳定性，不会授权使用旧参考。

## CSV 数据定义

每次尽早排他创建 `logs/pose_session_日期_时间_微秒.csv`，从不覆盖旧日志。默认每个成功读取且分辨率有效的处理帧一行；读取失败不是有效处理帧，不捏造该帧位姿。每 1 秒缓冲 flush，退出 close 时再完成剩余写入，不逐帧 fsync。

| 字段类别 | 定义 |
|---|---|
| timestamp_iso | 带本机时区的人工可读时间；不用于持续时间计算。 |
| elapsed_sec / frame_index | 单调时钟减本次程序启动时刻 / 从1开始的处理帧编号。 |
| idN_detected | 当前帧成功求得有效位姿为1，包含 PnP 成功这一条件。 |
| idN_marker_found | 当前帧解码出了该 ID；可为1但 detected 为0，例如 PnP 失败或重复 ID。 |
| idN_status / pose_status | 跟踪状态四选一 / 当前帧 POSE OK、NOT DETECTED、PNP FAILED、DUPLICATE ID。 |
| idN_lost_duration_sec | 该 ID 已持续无有效位姿的时间。 |
| loss/recovery/longest/cumulative counters | 每个 ID 独立的丢失次数、恢复次数、最长丢失、总帧数、有效定位帧数和解码帧数。 |
| world_available | 当前参考位姿可用为1；不表示两个目标也都可用。 |
| id0/1_cam_x/y/z_mm、cam_dx/dy/dz | 车体/铲斗的当前原始 CAMERA 中心位置与单位方向。 |
| id10_cam_x/y/z_mm、id10_rvec_x/y/z | 本帧参考中心在 CAMERA 中的位置，以及 Rodrigues 旋转向量分量（rad），不是欧拉角。 |
| id0/1_world_x/y/z_mm、world_dx/dy/dz | 使用同帧参考逆变换得到的 WORLD 原始位置与单位方向。 |
| processing_time_ms | 读帧完成后到检测、变换、状态及可视化准备/定时报告结束；不含阻塞读帧、CSV 写入和窗口刷新。 |
| instantaneous_fps | 两次连续采集完成时刻的间隔倒数，包含上一轮处理/记录/窗口以及本轮读帧影响；首帧为空。 |

当前 pose 不存在就写空字段，不复制前一帧。WORLD 不可用时所有 WORLD pose 字段为空。CSV 不记录平滑、补帧、插值或预测结果。

`LOG_EVERY_FRAME=False` 时按 `LOG_INTERVAL_SEC` 抽样记录，结束时补写最后一个实际处理帧（不重复同一帧）。累计计数与 `.session.json` 元数据仍覆盖所有处理帧；此时位姿统计只针对被记录样本，并明确报告 logged samples。

## 退出后的分析

释放摄像头→关闭 OpenCV 窗口→关闭 CSV→保存最终会话元数据→统计→绘图。Matplotlib 是离线函数中的延迟导入，实时循环不依赖它。缺少 Matplotlib 时仍保留 CSV、统计和控制台报告。

输出包括：

```text
logs/<session>.csv
logs/<session>.session.json
logs/<session>_statistics.json
logs/<session>_plots/
```

重复分析使用独立命名的报告/图目录，不覆盖先前结果。

统计对 ID0/ID1 的 CAMERA、WORLD 各轴分别给出 mean、sample standard deviation（ddof=1）、min、max、peak-to-peak。WORLD 只使用当前目标有效且 world_available=1 的有限样本；方向给出原始三分量统计及相对归一化平均方向的角度偏离（度）。方向平均相互抵消时没有可靠均值朝向，角度统计标为不可用。

检测统计包含每个 ID 的总帧数、有效定位/未定位帧数、定位率、最长连续丢失、丢失/恢复次数。最终元数据把退出时仍在进行的丢失计入最长持续时间。还报告 WORLD 可用比例、总时长、实际采集处理帧率、处理阶段计算速度；这些帧率有不同时间范围，不能混同。

每个 ID / CAMERA / WORLD 分别产生位置时间曲线、减去样本均值后的 deviation 曲线、XY/XZ 原始点云（标均值）及方向角度偏离曲线。另生成三 ID 的有效位姿状态、丢失时间及 WORLD 可用时间线。缺失值保留为 NaN 间断，不跨丢失段插值；点云不连成虚构轨迹。少于两个有效样本时跳过对应位姿图；空日志和从未检测到的 Marker 安全处理。

## 抖动和真实误差

默认没有 ground truth，只讨论数据散布、偏离均值、重复性；物体在运动时散布也包含真实运动，不能直接解释成系统抖动。建议先让相机、车体、铲斗和参考均静止采集一段数据。

默认这两个常量均为 None：

```python
EXPECTED_ID0_WORLD_POSITION_MM = None
EXPECTED_ID1_WORLD_POSITION_MM = None
```

实测得到某目标在 WORLD 中的固定真值后，才填写对应 xyz，例如 `[500.0, 300.0, 0.0]`。此后该目标 WORLD 分析才计算 measured−expected 的三轴残差、欧氏距离误差、各轴 MAE/RMSE/最大绝对误差与三维 Euclidean RMSE，并画误差曲线。另一目标未填真值时仍不生成它的误差图。没有真值的分析不会生成名称含 error 的图。

## 检查范围

验证包括真实 OpenCV 生成图的解码、已知旋转和平移的合成角点经真实 IPPE 求解、非单位/非有限方向与标定校验、非平凡 WORLD 逆变换、参考/目标消失、PnP 失败、重复 ID、独立计时与单次恢复、CSV 字段/空值/累计计数、无真值/有真值统计、缺失值图表、数据不足跳过、Windows/Linux 后端选择、失败回退和各类正常/异常退出的释放顺序。

本次没有打开真实 Windows 摄像头，也没有在树莓派运行新版本；测试数据为合成数据，不声称完成实物 WORLD 精度、帧率或长时间稳定性验收。
