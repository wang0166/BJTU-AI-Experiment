# 木材表面缺陷八分类

课程项目技术报告 · PaddlePaddle 实验版 · 2026-12-09

> 本文件为 PaddlePaddle 实验技术摘要版；教师版课程报告见 [专题研究报告_木材表面缺陷八分类.docx](专题研究报告_木材表面缺陷八分类.docx)，内部完整技术报告（13 章、14 张图及讨论）见 [report.md](report.md)。

## 摘要

本项目基于冻结的木材表面缺陷裁剪数据，对 ResNet18 和 VGG11-BN 独立训练并比较。使用 PaddlePaddle 3.3.0 从零完成两套基线、15 组受控调参和 6 次随机种子复验。按验证 Macro-F1 选型并冻结权重后，两套模型共同使用 1,370 张测试图。ResNet18 的测试准确率为 **82.48%**，Macro-F1 为 **0.7074**。VGG11-BN 的测试准确率为 **82.12%**，Macro-F1 为 **0.7506**。

## 数据与划分

任务是对 224×224 的 RGB 局部图进行八分类。数据来自公开木材表面缺陷数据集的八类子集，剪裁和来源说明见项目引用清单。冻结数据共 9,134 张。训练、验证和测试分别有 6,319、1,445、1,370 张，来自 57、12、12 个互斥的木板来源组。训练时读取固定 manifest，保留八类 ID 和验证、测试集的自然类别分布。模型选型仅使用验证指标。

[图 1 类别分布](../../experiments_paddle/figures/fig01_class_distribution.png) · [图 14 来源组交集](../../experiments_paddle/figures/fig14_source_group_overlap.png) · [数据及许可证](../references.md)

## 模型与训练

ResNet18 使用由两个 3×3 卷积组成的残差块。标准版有四个阶段，每阶段两个块，通道数为 64、128、256、512。VGG11-BN 使用五组卷积和池化，共八个 3×3 卷积，每个卷积接批归一化与 ReLU，再用全局平均池化、Dropout 和全连接层输出八类得分。

模型从随机初始化开始。在 RTX 4060 Laptop GPU 上使用 CUDA 11.8 和 AMP O1。训练 batch size 为 64，学习率采用三轮 warmup 后的 cosine 退火，最多 60 轮。验证 Macro-F1 连续 10 轮未改善时早停。基线采用 Momentum、初始学习率 0.05，以及以训练样本频数倒数计算的类别权重。调参覆盖学习率、优化器、宽度、阶段数、激活函数、数据增强、标签平滑与类别加权。

[图 2 VGG 曲线](../../experiments_paddle/figures/fig02_vgg_curves.png) · [图 3 ResNet 曲线](../../experiments_paddle/figures/fig03_resnet_curves.png) · [实验台账](../../experiments_paddle/experiment_registry.csv)

## 选型与稳定性

| 模型 | 冻结配置 | 最佳轮 | 选型验证准确率 | 选型验证 Macro-F1 | 三种子验证准确率均值 | 三种子验证 Macro-F1 均值 ± 样本标准差 |
|---|---|---:|---:|---:|---:|---:|
| ResNet18 | SGD 0.05，非加权交叉熵 | 38 | 83.04% | 0.7448 | 83.16% | 0.7370 ± 0.0150 |
| VGG11-BN | AdamW 0.001，加权交叉熵 | 53 | 82.42% | 0.7461 | 79.31% | 0.7142 ± 0.0493 |

ResNet18 的非加权交叉熵组取得该模型最高的选型分数。VGG11-BN 的 AdamW 组同时改变了优化器与学习率，因此该组结果反映的是两项共同调整。VGG 的三种子波动大于 ResNet，单次验证分数与三种子均值应分别呈现。测试使用两套原始选型运行的最佳检查点。

[图 4 验证对比](../../experiments_paddle/figures/fig04_validation_comparison.png) · [图 6 种子方差](../../experiments_paddle/figures/fig06_seed_variance.png) · [图 7 ResNet 调参](../../experiments_paddle/figures/fig07_resnet_sensitivity.png) · [图 8 VGG 调参](../../experiments_paddle/figures/fig08_vgg_sensitivity.png)

## 冻结后的测试

| 模型 | 准确率 | Macro-F1 | 参数量 | 训练耗时 | Paddle 峰值分配显存 | GPU 单图 FP32 平均推理 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | 82.48% | 0.7074 | 11,180,616 | 26.14 分钟 | 832.22 MiB | 4.62 ms |
| VGG11-BN | 82.12% | 0.7506 | 9,230,088 | 46.14 分钟 | 4,586.99 MiB | 2.83 ms |

本次测试的准确率差为 0.36 个百分点，ResNet18 略高。VGG11-BN 的 Macro-F1 高出 0.0432，表示按八类等权汇总时表现更好。推理耗时在同一 GPU 上用单张输入测得，先预热 10 次，再记录 30 次同步前向的平均值。

ResNet18 把 58 张死节图判为活节。VGG11-BN 把 58 张活节图判为带裂纹的节。缺节在测试集中只有 17 张，两个模型的该类 F1 分别为 0.3478 和 0.5283。少数类少量错误便会明显影响该类分数。错误样本图来自预测置信度最高的误分类样本，用于定位问题。Grad-CAM 在两套模型上解释同一张已评分测试图各自的预测类别。

[图 5 最终测试](../../experiments_paddle/figures/fig05_final_test_comparison.png) · [图 9 混淆矩阵](../../experiments_paddle/figures/fig09_confusion_matrix.png) · [图 10 每类指标](../../experiments_paddle/figures/fig10_per_class_metrics.png) · [图 11 效率](../../experiments_paddle/figures/fig11_efficiency.png) · [图 12 Grad-CAM](../../experiments_paddle/figures/fig12_gradcam.png) · [图 13 误分类](../../experiments_paddle/figures/fig13_error_cases.png)

成员 E 的[逐图分析章节](member_e_analysis.md)逐一说明图 1–14 的比较对象、观察、可能原因与对模型选择的影响；[抽检及图表验收记录](../member_e_acceptance.md)列出 160 张样本索引和仍需原标注方确认的样本。

## 实验边界与复现

冻结记录锁定配置、权重和数据指纹，并记录测试代码版本。团队此前看过旧框架在同一测试划分上的指标，Paddle 配置的选型始终以验证集为依据。报告中的耗时来自本机记录，可能受设备调度影响。种子稳定性统计针对验证集。完整混淆矩阵、逐张预测、配置与模型权重随实验目录一并发布。

[复现入口](../../README.md) · [冻结记录](../../experiments_paddle/final_freeze.json) · [测试证据](../../experiments_paddle/final_test) · [分析数据表](../../experiments_paddle/analysis_tables)
