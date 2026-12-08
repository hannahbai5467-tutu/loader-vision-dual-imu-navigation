# 本次整理验证记录

日期：2026-12-08。环境：Windows，本机 Anaconda Python。全部检查为离线软件检查，未打开相机、串口、GPIO，未烧录或运行车辆。

| 检查 | 结果 |
|---|---|
| Python 语法解析 | 273 个文件，无语法错误 |
| 原始文件来源清单 | 所有登记文件的整理后 SHA-256 匹配 |
| 姿态分类器加载与权重绑定 | 通过；CV 分类器接受随附 YOLO 权重 |
| 标定尺寸 | 视觉外参 1920×1080；标定工具附带内参 1280×720，已在 README 明确禁止混用 |
| system_health 后台采样 | 产生 2 条事件，间隔约 5.016 秒；版本信息与 YAML 配置快照存在 |
| 导航离线测试 | 55 通过，1 失败；详见下文 |

导航检查命令（在 `navigation/` 下）：

```bash
python -m pytest tests/test_eskf_math.py tests/test_localization_framework.py tests/test_spi_radio_health.py tests/test_spi_navigation.py tests/test_live.py -q
```

已知失败为 `AdapterTests.test_command_mapping_signs_limits_and_neutral_work_devices`：旧断言期望 `(375,-374,0,0)`，当前配置 `forward_axis=125` 得到 `(125,-374,0,0)`。已在原本地 `work/loader-live-navigation-pi-20261121/` 对相同测试复核，得到同一失败。本次保留历史测试和实车参数，没有为了通过断言增大前进指令。后续应由车辆参数版本决定应更新哪一项。

详细整理检查结果见 `packaging_checks.json`。本次没有重跑全部历史实验、模型精度评估、固件构建、NPU 编译或实车闭环。非 Linux 主机的硬件系统状态缺失值为 null，不能将这次采样验证当作树莓派温度或频率实测。
