# 第三方代码与模型

本仓库包含本地工程保留的 YOLOv5 源码、STM32 HAL / CMSIS / USB Device 组件、模型权重和依赖其接口的项目代码。各第三方组件的原始版权头和随附许可证保留在对应目录，适用各自条款。

- YOLOv5：`vision/cv_pose/vendor/yolov5/`，以其中 LICENSE 为准。
- STM32 HAL / CMSIS / USB Device：`firmware/g431_usb_dac/Drivers/`、`Middlewares/` 及 `firmware/imu_f103/vendor/`，以各源文件版权头和许可文件为准。
- 模型及姿态分类器：来自本地训练/交付文件，来源与哈希见 `docs/source_manifest.json`。本次没有重新训练或重新授权。

仓库没有为全部内容声明统一许可证；公开可查看不等于授予无限制再分发权。依赖库通过各自包管理器安装，未将 Python 环境或编译器打包上传。
