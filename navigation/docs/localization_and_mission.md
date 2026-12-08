# 双 IMU ESKF 和完整作业状态机

本版直接扩展现有导航。`config/live.json`、`config/navigation.yaml`、原控制器/规划器/串口协议及原停车、恢复函数保持不变。未填写实测参数时，定位明确显示 WAITING_CONFIG，导航继续使用原视觉位置与 WORLD IMU 航向。程序不会把这些参数偷偷设为零或单位矩阵。

## 实际模块与定位数据流

`localization.receiver` 在树莓派读取 SPI 裸 nRF24：CE GPIO25（物理22），CSN SPI0.0（物理24），频道60，地址3443101001，250kbps，固定32字节。复用已核对的接收寄存器设置。只开一个接收程序；不要同时运行测速脚本。

```bash
cd /home/bai/projects/loader-live-navigation
# 树莓派部署目录不同则使用树莓派实际目录；此命令必须在接有无线模块的树莓派运行。
/usr/bin/python3 -m localization.receiver --gpiochip 0 --log raw_imu_$(date +%Y%m%d_%H%M%S).jsonl
```

接收服务默认127.0.0.1:8766/api/raw。跨设备访问需显式 `--host 0.0.0.0` 并填写导航的接收服务URL及接收主机到导航主机的时钟映射。两台设备的 monotonic 数值不能直接比较；同机才可将 receiver_to_local_offset_s 填0。MCU 时间映射是另一项独立标定。

每个有效原始包保留序号、启动ID、MCU UART接收时间、接收主机时间、三轴加速度/陀螺仪/Euler。游标批量接口一次取回全部积累的新包，慢轮询不会只留下最后一个姿态。队列溢出、CRC错误、接收服务重启可见；旧包不当成新测量。原8765姿态服务保留为回退来源；融合准备好后，FusedImuView提供同格式的前后航向、角速度、铰接角和真实采样时间。原有效性/年龄/恢复检查保持不变，未以轮询时间刷新数据年龄。

`runtime` → `SourceClock` → 视觉+静止原始数据基准 → `DualImuESKF` → `WorldPositionProvider.resolve` → 原导航 `measured()` → 原规划与控制。

数学实现采用前/后车架各15维误差状态，共30维：传感器位置、速度、车架旋转、陀螺零偏、加速度零偏。原始数据先按实测安装旋转变换。惯性传播扣除零偏、补偿重力；通过实测杆臂约束前后车架计算出的铰接轴位置相同。视觉观测仅校正实际提供的XY和两个航向，不假装观测Z。零速更新约束两个传感器速度，要求视觉运动和双IMU静止证据。停车命令本身不作为静止证据。

误差使用右扰动SO(3)，Joseph协方差更新，注入后右雅可比重置；保留跨车架协方差。按两路数据较慢的一路确定传播水位，不把单路数据伪造为同步双路数据。延迟视觉按拍摄时刻插入历史并重新传播，超过历史窗口明确拒绝。历史长度10秒和数值积分子步20毫秒是软件缓存/积分设置，不是停车限制。

数学约定参考 [Solà, Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508)。六轴惯性积分仍会漂移，不能作为无限期绝对定位。地面投影视觉航向也不等于完整三维姿态观测。

## 定位状态与启用

WAITING_CONFIG → WAITING_RAW → WAITING_REFERENCE → INITIALIZING → FUSED。
视觉暂缺时显示 INERTIAL_PREDICTION；估计不满足原IMU新鲜度时显示 VISION_FALLBACK。这里只改变定位来源，车辆是否停车仍由原规则决定。MCU重启/接收源会话变化后需重新确认时钟映射和初始基准，不沿用失效映射。

填写 `config/localization_framework.json` 中的实测项：

- 前后安装旋转、传感器到铰接轴杆臂、加速度零偏、比力正负号。
- MCU/接收机/导航机时钟映射、初始静止采样窗口。
- 初始不确定度、两路IMU噪声/偏置随机游走、视觉/铰接/零速观测噪声。
- 自动零速检测的窗口、陀螺/加速度变化和视觉移动量参数。未填写时不自动进行ZUPT。

静止平均可计算陀螺零偏；单次静止加速度均值不能直接当成加速度零偏。全部需要的参数填好后设enabled=true并重启导航。将车静止摆好，点击“静止后建立定位基准”，或通过原鉴权接口 POST `/api/localization/reference`，JSON `{"stationary_confirmed":true}`。初始XY和前后WORLD航向来自当前视觉。无须把车强制摆成+Y，但前后视觉航向必须有效。

## 作业状态机

已更新为返回本次启动位姿；不再使用Marker 2或固定倒车阶段。完整流程和树莓派终端用法见 [terminal_test_pi.md](terminal_test_pi.md)。原有石堆5cm目标、1秒直行和控制保护参数保持不变。
