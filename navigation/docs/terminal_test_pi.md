# 返程与终端测试（Ubuntu / 树莓派）

流程：石堆导航 → 原回正对准 → 低位卸载 → 原直行阶段 → 高位装载 → 规划返回出发位姿 → 高位卸载 → 完成。

不再使用Marker 2，不保留30cm偏移或独立倒车退出阶段。现有Hybrid A*自行选择前进、倒车与换向。新任务第一次成功启动前，在引擎锁内读取当前有效铰接轴WORLD位置和前车架航向，保存为本次返程目标；恢复、重规划及返程启动均不覆盖它。创建下一项任务重新采集。初始铰接角记录供诊断，返程使用原规划器的位置/航向目标接口，不新增铰接角到达限制。

## 树莓派使用

将整个 `loader-live-navigation` 项目复制到树莓派任意目录，包括config、artic_nav、g431、localization、vision、视觉模型和标定文件。不要复制Ubuntu x86虚拟环境或内置Python到ARM上使用；使用树莓派本机环境，安装原导航所需numpy、scipy、PyYAML、pyserial、Pillow、onnxruntime等依赖，以及实际视觉模块所需依赖。

终端客户端仅使用Python标准库，不依赖GUI、VMware或Windows路径。它调用同一导航服务，复用原控制器协议及保护，不能代替尚未启动的相机/IMU服务。树莓派上相机、模型、G431端口与IMU来源仍需实际可用。ESKF未填实测参数时仍不启用。

在树莓派项目目录执行（以下按已有stone_env示例）：

```bash
source /home/admin/stone_env/bin/activate
python3 terminal_test.py serve
```

已有导航服务运行则不要重复serve。另一终端进入同一项目目录：

```bash
python3 terminal_test.py status
python3 terminal_test.py watch --seconds 30 --output terminal_check.jsonl
python3 terminal_test.py shell
```

status和watch只读，不续发运动心跳、不启动任务。shell中输入：

```text
real
ports
connect /dev/ttyACM0
plan
status
start
```

端口应从ports实际输出选择，例子不保证为ttyACM0。plan只规划；status显示phase=planned且传感器/控制器就绪后再start。start记录出发位姿并执行任务，终端每0.2秒续发原心跳。不需要网页保持打开。初始位置以成功start时为准，不以程序启动时或plan时为准。

运行中输入stop停车取消，quit/Ctrl+C会在本终端启动过任务时发送停车请求；断网/强制结束仍由原心跳和硬件看门狗处理，原阈值未改。只读终端退出不打断其他控制端任务。避免多个控制端同时操作同一车辆。

`python3 terminal_test.py serve --no-camera`仅用于无硬件接口检查，不能用于实车视觉导航。跨设备客户端可用`--url`和安全复制的该服务runtime.json（内有控制密钥，不公开分享）；通常直接SSH到树莓派运行即可。
