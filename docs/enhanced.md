# 木材缺陷识别增强版

本次目标是提高八分类第一名准确率，重点减少死节判成活节和树脂、活节之间的误判。原课程项目的随机初始化 Paddle 实验保留在 `experiments_paddle/`。增强版使用公开预训练权重，单独记录。

## 结果与局限

在同一批 1,370 张测试图上，原 ResNet18 答对 1,130 张，增强版答对 1,185 张。增强版纠正了 119 张原先错分的图，也将原先正确的 64 张判错。总准确率由 82.48% 提高到 **86.50%**，Macro-F1 从 0.7074 提高到 0.8321。要超过 90%，仍需净增加 49 张正确预测。

树脂判为活节从 4 张减少到 0 张，活节判为树脂仍为 1 张。死节判为活节从 58 张减少到 33 张，活节判为死节从 34 张增加到 66 张，两类节子之间的双向误判合计从 92 张增加到 99 张。**仅看死节和活节的区分，仍需改进。** 建议下一轮优先补充有清晰边缘的两类节子照片，按新木板分组，统一标注口径，并留出新来源做独立测试。

网页提示复核 237 张，包含 185 张错图中的 106 张。未提示的 1,133 张中有 1,054 张正确，准确率 93.03%，仅代表占全量 82.70% 的这一部分。活节判为死节的 66 张中有 38 张触发复核，死节判为活节的 33 张中有 19 张触发复核。

[打开错分图集](../experiments_enhanced/test/errors.html)可按误判方向筛选，查看原图以及新旧预测。图集使用项目相对路径读取本地测试图，请保留 `processed/dataset-v1/`。可运行 `python scripts/review_enhanced.py` 由已保存的预测表重新生成，过程中不会执行模型推理。

## 如何使用

在 Windows 上双击 [Start.cmd](../木材缺陷识别网页/Start.cmd)，确认模型下拉框为「DINOv2」。可直接上传单处缺陷图，或上传整板照片后点「框选缺陷」，拖框圈住一处完整缺陷。松开后确认预览中保留了缺陷边缘与周边木纹，再点「识别」。此功能需要人工指定缺陷位置。

增强版默认在本机用 CPU 处理图片。系统仍会对模糊、无缺陷或八类之外的图给出前三名。前两名相差不足 50 个百分点时，网页提示复核。此门槛由验证集确定，未触发提示也可能误判。

## 数据和选型

沿用 `processed/dataset-v1` 的 57 个训练来源组、12 个验证来源组和 12 个测试来源组，对应 6,319、1,445 和 1,370 张裁剪图。按原发布记录核对 manifest、类别映射与分组文件的 SHA-256。网络仅接收 RGB 像素。文件名、组号和标签均不用于推理。样图目录含训练图，只用于操作演示。

| 训练名称 | 结构 | 优化器 | 轮数 | 选中轮次 | 单视图验证准确率 | 四视图验证准确率 |
|---|---|---|---:|---:|---:|---:|
| transfer18 | ResNet18，160 像素 | AdamW | 14 | 10 | 85.81% | 87.20% |
| dino168 | DINOv2 ViT-S/14，168 像素 | AdamW | 12 | 9 | 86.30% | 86.71% |
| conv192 | ConvNeXt-Tiny，192 像素 | AdamW | 12 | 8 | 86.30% | 85.88% |
| detail192 | 多层特征 ResNet18，192 像素 | Nesterov SGD | 19 | 8 | 85.81% | 85.67% |
| native224 | ResNet18，原始 224 像素，只翻转和调整亮度对比度 | AdamW | 12 | 10 | 85.81% | 86.30% |
| detail_adamw | 多层特征 ResNet18，192 像素 | AdamW | 19 | 10 | 84.84% | 85.67% |

各组使用 OneCycle 学习率计划。按验证准确率 × 0.85 加 Macro-F1 × 0.15 选轮次。单视图列为训练时的混合精度验证，四视图列为保存后用 FP32 计算的原图、水平翻转、垂直翻转、双向翻转的平均分。不同组同时调整了多个参数，不能把组间差异全部归因于某一种优化器。

最终采用 `dino168` 与 `detail192` 等权融合。DINOv2 拼接整图标记和局部图块的均值，微调最后八层。改造的 ResNet18 拼接第三阶段均值和第四阶段均值、最大值，训练时辅助预测标注框的对数宽高比和尺度。辅助任务仅使用训练集标注框。训练时对少数类做温和加权，并降低部分极小框的权重。验证和测试不删除任何图片。

导出脚本比较 1、2、4 个视图，单模型、两模型按 1∶3、1∶1、3∶1 组合和三模型等权组合。考虑训练集中死节 2,002 张、活节 2,822 张，比较对死节分数不调整、增加半个或一个训练频次对数比。每组按选轮得分再扣除 0.1 × 三种重点误判数 / 验证总数。所有候选见 [selection.json](../models/enhanced/selection.json)。

部署时两路网络各自对四个视图取平均，等权合并后死节分数增加 ln(2822/2002)，再按验证集负对数似然选择温度 1.03 计算 Softmax。复核门槛按 5 个百分点递增，从 15 到 95 个百分点中选取首个在验证集保留至少一半样本、保留部分准确率至少 93% 的值。该门槛只控制提示。所有预测都纳入总体第一名准确率。

同一测试集已在旧课程项目中使用。增强版通过验证集选型后一次性评估。原始预测与分类明细见[验证集](../experiments_enhanced/valid/comparison.md)及[测试集](../experiments_enhanced/test/comparison.md)。独立采集的现场照片可能有不同的表现。

## 本机复现

本次环境为 Python 3.13、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、timm 1.0.22、NumPy 2.3.5、ONNX 1.18.0、ONNX Runtime 1.27.0。GPU 训练依赖位于本机 `artifacts/` 下的独立目录。仅使用网页时不需要安装训练依赖。

原始权重放入 `artifacts/pretrained/`。训练脚本校验 [ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth)、[DINOv2](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) 和 [ConvNeXt-Tiny](https://download.pytorch.org/models/convnext_tiny-983f1562.pth) 的文件摘要。

以下 PowerShell 命令在仓库根目录运行。复现时使用新名称以免覆盖现有结果，训练日志和检查点位于 `artifacts/enhanced/<名称>/`。在其他环境中请先安装上述依赖，移除对本机独立依赖目录的引用。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "artifacts/transfer-numpy;artifacts/torch-gpu;artifacts/transfer-tools;src"
$env:OMP_NUM_THREADS = "4"
& $py scripts/train_enhanced.py repeat_transfer18
& $py scripts/train_enhanced.py repeat_dino168 --arch dino --size 168 --batch 64 --lr 0.000045 --head-lr 0.0015 --epochs 12 --balance 0.1 --tiny-weight 0.75 --smoothing 0.01
& $py scripts/train_enhanced.py repeat_conv192 --arch convnext --size 192 --batch 64 --lr 0.00011 --head-lr 0.0015 --epochs 12 --balance 0.12 --tiny-weight 0.8 --smoothing 0.01
& $py scripts/train_enhanced.py repeat_detail192 --arch detail --size 192 --batch 96 --optimizer sgd --lr 0.012 --head-lr 0.035 --epochs 19 --balance 0.13 --tiny-weight 0.7 --smoothing 0.025 --seed 2718
& $py scripts/train_enhanced.py repeat_native224 --size 224 --aligned --batch 96 --lr 0.00017 --head-lr 0.0018 --epochs 12 --balance 0.08 --tiny-weight 1.0 --smoothing 0.02 --seed 31415
& $py scripts/train_enhanced.py repeat_detail_adamw --arch detail --size 192 --batch 96 --optimizer adamw --lr 0.00019 --head-lr 0.0012 --epochs 19 --balance 0.13 --tiny-weight 0.7 --smoothing 0.025 --seed 2718
& $py scripts/export_enhanced.py repeat_transfer18 repeat_dino168 repeat_conv192 repeat_detail192 repeat_native224 repeat_detail_adamw --output artifacts/reproduced/models/enhanced
```

已部署模型位于仓库及独立网页各自的 `models/enhanced/`，包括 `config.json` 和两份 ONNX 文件。评估脚本默认读取仓库中的部署版本，调用与网页相同的 CPU 推理函数。若需复核现有版本，可运行 `python scripts/evaluate_enhanced.py --split valid --output artifacts/valid_replay`，结果写入新目录。仅需查看测试结果时，直接查看已生成的 [逐张预测](../experiments_enhanced/test/predictions.csv)。
