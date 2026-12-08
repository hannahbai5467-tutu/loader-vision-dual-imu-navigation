# 现有16点 YOLO Pose 的四姿态后处理

使用现有 YOLO Pose 获取关键点，Python/NumPy 计算图像几何与视角描述，OpenCV 在原始分辨率下提取局部白色候选特征，scikit-learn 随机森林输出四种姿态。不需要重新标关键点，也不需要白条分割标注。

输出类别固定：0=低位装载、1=低位卸载、2=高位装载、3=高位卸载。没有中间态或第五种姿态。默认compare模式保留YOLO最终类别，另外记录后处理候选，方便实测；只有显式指定 `--mode replace` 才由后处理覆盖最终类别。没检测到车时返回空检测列表；车的参考点不够时保留原 YOLO 类别并记录回退原因。

## 本次输入

- 无骨架原图：`E:\rob\identify\四姿态16点_最终训练与验证照片_718张.zip`
- 带骨架对照：`E:\rob\identify\四姿态16点_最终训练与验证照片_718张_带骨架.zip`
- 用户确认的模型：`E:\rob\identify\best(2)(1).pt`

两个 ZIP 都只有 JPG，无数值坐标 TXT。它们的718个路径精确对应。真实类别从目录读取，数值关键点由用户确认的现有 YOLO 模型预测。带骨架图只作点位对照，不用于提取白条或训练特征。原文件不会被修改，ZIP直接读取，无需解压。

## 已按图核对的点位含义

- 1—8：铲斗上的四组横线（1—2、3—4、5—6、7—8）。
- 9—10：车前部参考横线，用于图像尺度和前车架方向参照。
- 11—16：后车身参考，用来确定朝前的正负方向及后车身相对关系。

这些点不是一套实测铲臂转轴/端点的三维模型。程序没有直接计算真实抬臂角度、真实高度或前轴物理坐标。铲臂ROI为9—10中点到7—8中点之间的窄区域；铲斗ROI为1—8的凸包，均按实际预测点构造，不依赖预测类别。

几何特征按9—10长度归一化并旋转到前车架参照方向，削弱图像缩放和画面内旋转影响。位置、朝向、表观尺寸另外作为视角特征保留，让分类器学习条件关系；这不是严格透视校正。前后铰接关系单独进入几何特征。

## 运行

本机可使用 `C:\Users\Bai\anaconda3\python.exe`。源码使用相对导入，先进入本程序目录：

```powershell
cd "C:\Users\Bai\Documents\ChatGPT\车\loader_pose_fusion"
python loader_pose_fusion.py extract
python loader_pose_fusion.py train
```

或在 PowerShell 中运行 `& .\run_offline.ps1`。无需提升权限或更改系统执行策略。环境缺少依赖时，在自己的 Python 环境中安装 `requirements.txt`；模型文件必须已存在，程序不会自动下载模型。

特征提取可中断后继续，缓存绑定原图ZIP和权重SHA256、图像尺寸参数及特征配置。换权重或参数时指定新的输出目录，例如 `--out results_new`，防止混用不同模型产生的关键点。默认CPU、4线程、batch=8、imgsz=640，与当前权重训练信息一致。

## 单张图、视频与摄像头

```powershell
python loader_pose_fusion.py predict --source "D:\photos\frame.jpg"
python loader_pose_fusion.py predict --source "D:\videos\test.mp4" --show
python loader_pose_fusion.py predict --source 1 --show
# 仅在对比验证后，显式启用候选类别覆盖：
python loader_pose_fusion.py predict --source 1 --show --mode replace
```

摄像头编号由用户选择；只有执行相应 `predict` 命令才会打开摄像头。`q` 或 `Esc` 退出。可用 `--max-frames 100` 限制视频/摄像头帧数。输出 `prediction/preview.jpg`、`prediction/predictions.jsonl`，含原YOLO类别、最终类别、后处理候选类别、几何信息和分类来源；预览图叠加白条/关键点ROI，随机森林概率未作置信度校准。

摄像头应维持采样时的安装位置、朝向和分辨率；如果更换相机位置，需重新验证并按新视角补数据。此程序没有串口、DAC或车辆控制代码。

## 接入已有识别循环

```python
from loader_pose_fusion import PoseRefiner

# 初始化一次；classifier必须是自己生成的可信本地文件。
refiner = PoseRefiner("results/selected_classifier.joblib", weights="E:/rob/identify/best(2)(1).pt", mode="compare")

# 每帧：frame必须是尚未画框、画骨架或写文字的BGR原图。
# points为该辆车的(16,3)像素x、y、置信度，顺序与原模型一致。
# original_class为统一类别顺序0..3；若模型类别顺序不同，先显式映射。
refined, debug = refiner.refine(frame, points, original_class)
final_class_id = refined["class_id"]
candidate_class_id = refined.get("candidate_class_id", final_class_id)
```

应在绘制识别结果之前调用；不能在画过白色文字或彩色骨架的帧上测白条。多辆车时分别调用，不混用不同检测框的点位。更换YOLO权重默认会拒绝加载旧分类器，需要重新提取和训练。

## 验证输出

- `results/验证报告.md`：实际运行结果和限制。
- `results/evaluation.json`：混淆矩阵、四类/高低位/装卸准确率、按时间分组验证、选型依据。
- `results/roi_review.jpg`、`results/roi_examples/`：蓝色=铲臂ROI，绿色=铲斗ROI，红色=白色候选像素。候选像素可能包含反光，需要人工查看。
- `results/roi_review_diverse.jpg`：每类覆盖不同位置和朝向的检测示例；`results/disagreements.jpg`：两套模型的错误/分歧案例；`results/white_fraction_viewpoints.png`：卸载姿态的白色比例随朝向、位置的分布。
- `results/validation_predictions.csv`：每张原验证图片的真实标签与各方法预测。
- `results/features.csv`、`results/feature_cache.json`：可复查的逐图数值特征、原YOLO输出和原图/权重指纹。
- `results/selected_classifier.joblib`：仅使用原train训练、按train内部时间分组验证选择的版本。
- 三个候选 `.joblib`：`geometry`、`geometry_view`、`geometry_view_tape`。可用 `--classifier` 指定对比。

运行 `python analyze_results.py` 可以重新生成不同视角样例、错误案例和散点图（需要matplotlib，仅用于报告，不是实时识别依赖）。

`geometry`只用相对几何；`geometry_view`增加位置、朝向、尺度；`geometry_view_tape`再增加白色候选特征。`view_only_diagnostic`只用位置朝向，用于检查采集数据是否把姿态和位置绑定，不用于部署。

模型选择只看原train内部的三折分组验证：按连续采集时间分段（最多5分钟，间隔大于120秒另分段），每折排除距验证帧60秒以内的训练帧。原val仅在选择之后统一评估，不用于拟合和选择版本；同分选较少特征。原train与val像素完全相同的图会从train移除，矛盾重复标签会报错。

分组验证仅检验后处理模型，因为固定YOLO权重可能已看过这些帧；它不是整个流水线的独立测试。原train/val也可能含连续相邻帧，所以新拍摄的移动、转向视频仍是必要的实用验证。白条是否有帮助，以对比结果为准，不能预先保证融合优于原YOLO。

## 检查与参数

```powershell
python -m unittest -v test_pose_fusion.py
```

白色阈值、铲臂ROI宽度在 `pose_features.py` 的 `FeatureConfig` 中。默认宽松白色阈值 S≤80、V≥155，严格阈值 S≤65、V≥185，并同时提取相对亮度候选，均是初始图像参数。它们不对应任何姿态阈值；修改后必须用新输出目录重新提取和训练。

本程序使用全分辨率原图测白条，不在640输入缩略图上测。远处胶带只有少量像素时，颜色分割仍会不稳定；程序不会把没检测到白条硬编码为低位。

参考：[Ultralytics预测接口](https://docs.ultralytics.com/modes/predict/)、[OpenCV HSV范围分割](https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html)、[scikit-learn随机森林](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)、[交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html)。
