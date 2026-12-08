# 部署与运行复查

## 本次交付范围

本仓库可用于离线阅读、模型推理与测试。树莓派部署之前先核对现场程序版本、相机外参、设备编号、IMU 安装参数与执行器方向。本次没有远程部署，没有烧录固件。

## 推荐顺序

1. 克隆仓库并记录 `git rev-parse HEAD`；为标定/CV 和导航建立独立虚拟环境。
2. 核对 FFmpeg 能读到原始尺寸图像，检查模型和外参路径。
3. 用图片验证两版视觉；确认关键点编号、11/12 中点和 WORLD 方向。
4. 使用 `python -m localization.cli` 查看缺失参数，再核对 IMU 数据源。SPI、GPIO 参数应依据实际接线选择。
5. 运行 `server.py --no-camera` 检查软件页面；这一步不证明传感器已连通。
6. 树莓派上启动真实感知后，检查数据时效、航向基准和定位模式；随后才通过页面连接控制器。
7. 台架验证回中、超时、心跳中断和停车，再进行实车测试。
8. 检查本轮 `system_health` 和程序版本，保存完整原始日志。

`navigation/启动联调页面.sh` 假定虚拟环境位于 `navigation/.venv/`；如果环境建在仓库根目录，直接使用该环境的 Python 调用 `navigation/server.py`。`navigation/deployment/loader-imu-spi.service` 保留了旧安装路径，安装前修改 WorkingDirectory 和 ExecStart，不要直接覆盖现有服务。

## 检查系统状态日志

在仓库根目录执行，替换实际运行目录：

```bash
python tools/check_health_log.py navigation/runs/<run_id>/navigation/timing.jsonl
```

命令核对事件及必需字段并显示采样间隔；不会访问硬件。首条 CPU 占用可能为 `null`，因为尚无前一采样窗口。非树莓派环境中的温度、ARM 频率、欠压等字段也可能为 `null`。磁盘或采样失败不会阻塞导航，但需要从日志数量和诊断中发现缺失。

每轮应保留：原始相机/IMU记录、控制和停车事件、timing.jsonl、system_health_version.json、program_snapshot 与仓库提交号。日志只保留在本地，不默认提交 Git。

## 固件

G431 工程入口：`firmware/g431_usb_dac/MDK-ARM/G431_USB_CDC_Integrated.uvprojx`。原 Flash 下载算法和预编译固件不作为本次构建验证产物提供；使用匹配器件的 Keil 支持包，并依据原说明检查链接与输出目录。

F103 工程在 `firmware/imu_f103/`，`build.py` 沿用原 Windows CubeIDE 工具链查找路径，现场环境不同需调整。所附为 2026-11-18 的构建源码，不声称就是 12 月实车 Flash 内容；程序里无线速率/分片参数须与接收端匹配。构建和下载是独立步骤，本次不执行烧录。
