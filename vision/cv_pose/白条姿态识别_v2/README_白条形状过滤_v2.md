# 人工斜框校准的白条候选过滤

本版基于用户的32个完整高位斜框（高位装载16、高位卸载16），加上旧低位卸载包中可读取的12个框，共44个框。原低位卸载包缺少4张图片的标注，未将它们作为负样本。

已完成过滤后随机森林训练：原验证集上，原YOLO为142/145，原白色候选后处理为140/145，本版过滤后为142/145。本版纠正2张YOLO错误，也引入2张错误，与YOLO持平；默认保持并列对比，未自动覆盖原类别。

## 实际修改

1. 解析CVAT XML中的`rotation`，将标注框四角按图像坐标中的顺时针角度旋转。先前高位包各只有一个水平框，是导出未保留旋转框；新包已保留完整信息，不需要重标。
2. 保留原关键点引导的窄检测区域。扩大到覆盖全部人工框虽然能多找回2个候选，却会引入更多地面、车体亮斑，训练分组验证结果更差，因此不作为默认方法。
3. HSV仍先产生白色候选，随后逐个连通区域计算最小旋转矩形的长短边。长宽比不再使用水平外接框的宽高比；过细、过长或只有孤立像素的区域不计入保留白条候选面积。
4. 短边、长边按9—10点的图像距离归一化，减少车辆远近造成的误删。这个参照不是实测3D尺寸，不能完全消除透视和遮挡影响。
5. 当前人工框只覆盖铲臂主白条，过滤仅作用于铲臂。铲斗白条未收到对应形状标注，继续沿用原提取方法。

程序仍用原YOLO Pose输出关键点，未重新训练YOLO。四类姿态标签保持不变；白条为空不会直接映射到任何一种姿态。

## 初始规则与来源

参数见`tape_shape_narrow_calibration/shape_filter.json`：

- `max_aspect`：旋转长边/短边上限。本次约4.51，来自训练正例的保守包络，不是通用常数。
- `min_minor_scale`：短边/9—10图像距离下限，本次约0.0283。
- `max_major_scale`：长边/9—10图像距离上限，本次1.2。
- `min_pixels`：至少2个候选像素。
- 默认不改变原来的窄区域；可选`--roi-envelope`仅用于对照研究，会生成包含`arm_roi`字段的扩展区域配置。

最小旋转矩形边长按像素中心跨度加1估计像素支持宽度，避免单像素细线产生零短边。包络参数只由原train标注校准，原val的10个标注框未参与设阈值。

这套规则筛除的是几何异常的白色候选，不保证所有保留区域都是胶带。曝光过高既可能来自胶带，也可能来自金属，不能仅凭亮度一刀切。两张已标注图在当前HSV下仍偏暗漏检，详见校准报告。

## 当前标注范围内的检查

- 原窄区域：44个人工框中40个能匹配到候选。
- 加形状过滤：仍保留这40个，当前44框内未新增候选漏检。
- 其余4个涉及区域截断和偏暗漏检，本次形状过滤不能找回它们。

这里“匹配”指候选与人工旋转框重叠且中心位于框内，并非像素级分割准确率。人工框不是精确胶带掩膜；未给反光逐个标注，尚不能据此计算完整反光误检率。

32个高位人工框的长宽比分布有重叠：高位装载约1.27—2.92，高位卸载约1.48—2.66。长宽比用于过滤反光，四分类仍须结合几何、视角及保留的白条面积等特征。

## 复现与使用

先进入本程序目录，执行：

```powershell
python calibrate_tape_filter.py
python refeature_cached.py --out results_shape_narrow_new
python loader_pose_fusion.py train --out results_shape_narrow_new
```

`refeature_cached.py`复用第一次逐图保存的YOLO关键点，逐张核对原图SHA256后重新计算特征，不重复运行YOLO；输出目录必须是新的，不能覆盖原基线。

若要对新数据重新运行YOLO，而不是复用缓存：

```powershell
python loader_pose_fusion.py extract --shape-filter tape_shape_narrow_calibration/shape_filter.json --out results_shape_narrow_new
python loader_pose_fusion.py train --out results_shape_narrow_new
```

用已提供的过滤后分类器预览图像、视频或摄像头：

```powershell
python loader_pose_fusion.py predict --source 1 --classifier results_shape_narrow/geometry_view_tape.joblib --show
```

默认compare模式保留YOLO最终类别，同时输出后处理候选；`--mode replace`才会替换最终类别。新的过滤参数、区域和训练权重指纹已存进分类器文件，不必在运行时另外指定阈值文件。

也可以运行 `& .\preview_shape_filter.ps1 -Source 1`；图片或视频用实际路径替代1，只有运行时才会打开指定源。本次没有打开真实摄像头或连接车辆控制。

## 文件

- `tape_shape_narrow_calibration/calibration_report.json`：源ZIP指纹、44框统计、训练/验证划分、规则来源。
- `tape_shape_narrow_calibration/人工白条与候选测量.csv`：每个标注框的角度、长短边比例、尺度和过滤前后检出。
- `tape_shape_narrow_calibration/*人工框与过滤对照.jpg`：绿框为人工框，红色为保留候选，紫色为被筛除候选。颜色是诊断叠加，不是原图或人工分割标签。
- `results_shape_narrow/验证报告.md`：过滤后的四分类验证结果。
- `results/验证报告.md`：原候选方法结果，完整保留。

原train/val可能含相邻图片，且固定YOLO可能见过相关训练图。原train内部的分组交叉验证只重拟合后分类器：形状参数在整个原train上校准，不是每折独立重新校准，所以它不是完整流水线的独立测试。原val只作最终评估，未用于选择过滤阈值。

核验命令：`python -m unittest -v test_pose_fusion.py test_tape_shape_filter.py`。
