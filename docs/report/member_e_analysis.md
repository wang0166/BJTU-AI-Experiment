# 成员 E：数据与模型分析章节

分析口径：冻结的 `dataset-v1`、Paddle 正式台账和已完成的一次正式测试。图 1–14 均在 `experiments_paddle/figures/`；准确率与 Macro-F1 来自同一模型、同一划分的原始结果文件。下文的“可能原因”是依据图像和记录提出的解释，不等同于额外因果实验。

## 数据质量与类别分布

类别 ID、英文名和显示名逐项核对 `class_mapping.json`、`class_statistics.csv` 与正式测试的逐类指标，8 类顺序完全一致：Crack、Dead knot、Knot missing、Knot with crack、Live Knot、Marrow、Quartzity、Resin。`Live Knot` 的大写形式沿用原始映射。

| 类别 | 训练 | 验证 | 测试 | 合计 |
|---|---:|---:|---:|---:|
| Crack | 378 | 81 | 54 | 513 |
| Dead knot | 2,002 | 438 | 473 | 2,913 |
| Knot missing | 81 | 20 | 17 | 118 |
| Knot with crack | 352 | 76 | 96 | 524 |
| Live Knot | 2,822 | 650 | 575 | 4,047 |
| Marrow | 130 | 46 | 30 | 206 |
| Quartzity | 127 | 23 | 15 | 165 |
| Resin | 427 | 111 | 110 | 648 |
| **合计** | **6,319** | **1,445** | **1,370** | **9,134** |

Knot missing、Quartzity、Marrow 的训练样本分别只有 81、127、130 张。可在训练侧比较类别加权交叉熵和适度增强，以验证 Macro-F1 与逐类召回率决定是否采用；验证和测试集保留自然分布。现有受控实验表明类别加权并非对每个模型都更好：ResNet18 最终选中非加权交叉熵，因此不能仅按类别频数预先决定最终策略。

抽检图集见 [样本索引与每类图集](../figures/member_e_spotcheck/sample_index.csv)：每类 20 张，共 160 张，覆盖 69 个来源组；每格左侧为冻结裁剪图，右侧为原始图像局部，红框为原检测标注。图集包含原有记录的 20 个问题样本：6 个带邻近缺陷但可保留，7 个极小框需记录，7 个语义难辨样本仍待原标注方复核。图集检查未发现新的成批路径错配或类别 ID 错配；从小图无法独立判定所有缺陷语义，因此不把待复核样本写成“已确认正确”，也不改动冻结数据。具体图像边界与名单见 [抽检验收记录](../member_e_acceptance.md)。

## 两模型基线对照

下表直接读取 `resnet18_baseline/result.json` 与 `vgg_baseline/result.json`，用于 B/C 的基线比较；验证指标均来自同一冻结划分。

| 基线 | 验证 Accuracy | 验证 Macro-F1 | 参数量 | 训练耗时 | Paddle 峰值分配显存 |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 0.7439 | 0.6482 | 11,180,616 | 16.50 分钟 | 832 MiB |
| VGG11-BN | 0.7405 | 0.6755 | 9,230,088 | 23.11 分钟 | 4,552 MiB |

ResNet18 基线准确率略高，VGG 基线 Macro-F1 较高。VGG 参数更少而训练时峰值分配显存更高，说明只看参数量不足以预测本次训练资源；两次训练的早停轮数不同，训练耗时不能直接当作单轮吞吐量比较。两模型输入、数据划分和随机初始化政策一致，但基线增强中的饱和度抖动幅度不同，因此不把所有差异都归因于网络结构。

### 图 1：八类分布与三集合分布

[查看图 1](../../experiments_paddle/figures/fig01_class_distribution.png)。**比较**：全量和训练、验证、测试的八类数量。**观察**：Live Knot 与 Dead knot 共 6,960 张，占 76.2%；Knot missing 仅 118 张。**可能原因**：原始缺陷出现频率与有效框数量差异较大。**影响**：报告同时呈现 Accuracy、Macro-F1 与少数类逐类指标，训练侧比较类别权重，不能只看总体准确率。

### 图 2：VGG11-BN 训练与验证曲线

[查看图 2](../../experiments_paddle/figures/fig02_vgg_curves.png)。**比较**：`vgg_baseline` 与最终 `vgg_t03_adamw` 的训练/验证损失和 Accuracy。**观察**：最终配置在第 53 轮取得最佳验证 Macro-F1 0.7461，验证 Accuracy 0.8242；基线最佳轮为第 23 轮，Macro-F1 0.6755。最终配置后期训练损失继续下降，验证损失约在 0.52 附近。**可能原因**：AdamW 与学习率 0.001 的组合更适合此配置，但两项同时改变，无法单独归因给优化器。**影响**：使用验证 Macro-F1 对应的最佳检查点，而非最后一轮；后续若研究单一因素，需要拆分这组组合实验。

### 图 3：ResNet18 训练与验证曲线

[查看图 3](../../experiments_paddle/figures/fig03_resnet_curves.png)。**比较**：`resnet18_baseline` 与最终 `d_r18_unweighted_ce` 的训练/验证损失和 Accuracy。**观察**：最终配置第 38 轮验证 Macro-F1 达 0.7448；到第 48 轮训练损失降至 0.1458、验证损失升至 0.5749。**可能原因**：后期训练集拟合继续加强，而验证泛化未同步改善。**影响**：保留验证最优检查点并使用早停；不把最后一轮模型当成正式结果。

### 图 4：两个最终配置的验证轨迹

[查看图 4](../../experiments_paddle/figures/fig04_validation_comparison.png)。**比较**：两种冻结配置逐轮验证 Accuracy 与 Macro-F1。**观察**：选型轮 ResNet18 为 0.8304/0.7448，VGG11-BN 为 0.8242/0.7461。**可能原因**：不同类别的错误分布使 Accuracy 与等权类别汇总不完全同向。**影响**：维持预先声明的 Macro-F1 选型规则，报告同时显示 Accuracy。

### 图 5：冻结后测试对比

[查看图 5](../../experiments_paddle/figures/fig05_final_test_comparison.png)。**比较**：两套冻结权重在相同的 1,370 张测试裁剪图上的指标。**观察**：ResNet18 Accuracy 0.8248，高于 VGG11-BN 的 0.8212；VGG11-BN Macro-F1 0.7506，高于 ResNet18 的 0.7074。**可能原因**：少数类的 F1 对宏平均贡献与多数类相同，而对总体准确率贡献较小。**影响**：分别陈述两种模型的优势，不按测试结果重新选型。

### 图 6：三种子稳定性

[查看图 6](../../experiments_paddle/figures/fig06_seed_variance.png)。**比较**：每种最佳配置的三次独立验证复验。**观察**：ResNet18 Macro-F1 均值 0.7370、样本标准差 0.0150；VGG11-BN 为 0.7142 ± 0.0493。**可能原因**：VGG 配置对随机初始化或样本顺序更敏感，但三次样本不足以定位具体来源。**影响**：报告原始选型分数与复验均值，不把单次最高值当成稳定性证据。

### 图 7：ResNet18 调参敏感性

[查看图 7](../../experiments_paddle/figures/fig07_resnet_sensitivity.png)。**比较**：ResNet18 基线及其受控配置的最佳验证 Macro-F1。**观察**：非加权交叉熵为 0.7448，宽度 32 为 0.7385，三阶段为 0.6174，基线为 0.6482。**可能原因**：模型容量与类别损失权衡都影响宏平均。**影响**：选择非加权组进入冻结；其他配置作为敏感性证据，不从测试集回调参数。

### 图 8：VGG11-BN 调参敏感性

[查看图 8](../../experiments_paddle/figures/fig08_vgg_sensitivity.png)。**比较**：VGG 基线及五组调参的验证 Macro-F1。**观察**：AdamW/0.001 组合 0.7461 最高，非加权交叉熵 0.7334，Label Smoothing 0.7017，基线 0.6755。**可能原因**：优化器与学习率的联合作用及损失策略影响分类边界。**影响**：冻结 AdamW 组，并把组合变量写清楚；不能声称单独验证了 AdamW 的收益。

### 图 9：最终混淆矩阵

[查看图 9](../../experiments_paddle/figures/fig09_confusion_matrix.png)。**比较**：两模型的真实类与预测类计数。**观察**：ResNet18 把 58 张 Dead knot 判作 Live Knot，把 36 张 Knot with crack 判作 Live Knot；VGG11-BN 把 58 张 Live Knot 判作 Knot with crack。**可能原因**：节、带裂节在局部纹理上相似，部分裁剪还包含邻近结构。**影响**：错误样本优先覆盖这些类别对，少数类另看逐类召回率。

### 图 10：逐类 Precision、Recall、F1

[查看图 10](../../experiments_paddle/figures/fig10_per_class_metrics.png)。**比较**：测试集八类逐类指标。**观察**：Knot missing 仅 17 张，ResNet18 F1 为 0.3478，VGG11-BN 为 0.5283；两者都低于多数类 Dead knot 的约 0.85。**可能原因**：训练样本少、类间视觉相似，个别误判对少数类 F1 影响更大。**影响**：按类报告不确定性和失败模式，不能用 82% 左右的总体准确率概括全部类别。

### 图 11：参数、时间、显存与推理效率

[查看图 11](../../experiments_paddle/figures/fig11_efficiency.png)。**比较**：两套冻结配置的参数量、该次训练耗时、Paddle 峰值分配显存和单图 FP32 推理延迟。**观察**：ResNet18 为 11.18M 参数、26.14 分钟、832 MiB、4.62 ms；VGG11-BN 为 9.23M、46.14 分钟、4,587 MiB、2.83 ms。**可能原因**：参数量不能单独预测训练激活显存或推理延迟；训练时间还受轮数与设备状态影响。**影响**：依据目标资源约束权衡模型，避免把单次耗时当成跨硬件结论。

### 图 12：Grad-CAM 对比

[查看图 12](../../experiments_paddle/figures/fig12_gradcam.png)。**比较**：同一张已评分的 Dead knot 测试裁剪图，两模型都误判为 Resin 时的预测类热图。**观察**：热区都落在中央深色缺陷附近，VGG 热区较集中，ResNet 较宽。**可能原因**：两模型均利用了局部暗纹，但这一视觉证据不能证明其内部判别规则。**影响**：将该图用作错误定位线索，不把热图当成标签正确性或模型因果解释的证明。

### 图 13：代表性高置信度错误

[查看图 13](../../experiments_paddle/figures/fig13_error_cases.png)。**比较**：每个模型三个不同类别对、不同来源组的高置信度错误。**观察**：包括 Dead knot→Resin、Knot with crack→Live Knot、Live Knot→Dead knot 或 Knot with crack；部分裁剪失焦或目标边界模糊。**可能原因**：局部纹理相似、邻近缺陷或原图清晰度限制。**影响**：优先复核高置信度错误的原始标注与裁剪，不能仅凭模型错误认定标签有误。样本路径见 `qualitative_samples.json`。

### 图 14：原始划分与来源组划分的泄漏对比

[查看图 14](../../experiments_paddle/figures/fig14_source_group_overlap.png)。**比较**：原始 Roboflow 划分与冻结来源组划分的来源组交集。**观察**：原始 train/valid 共享 80 个来源组，77 个来源组同时跨三集合；冻结划分的所有非对角交集为 0。**可能原因**：原始划分按图像而非木板来源隔离，连续或近似画面可能落入不同集合。**影响**：原始划分不可用于最终准确率，全部正式指标使用冻结来源组划分。这里是泄漏统计论证，没有声称虚高了具体百分点。
