# 基于 VGG11-BN 与 ResNet18 的木材表面缺陷八分类

**内部完整技术报告 v1.0（PaddlePaddle 正式实验版）**

| 项 | 内容 |
|---|---|
| 课程 | 《人工智能》课程项目 |
| 小组成员 | 王锴霖（A）、王泰（B）、闵世宇（C）、刘玮丞（D）、张茜（E）、刘毅（F） |
| 撰写 | F（刘毅）；第 7–11 章图表分析基于 E（张茜）的分析章节，实验与复现证据由 D（刘玮丞）审计 |
| 日期 | 2026-12-15 |
| 数据版本 | `dataset-v1`（commit `8c67546`，2026-11-26 冻结） |
| 正式框架 | PaddlePaddle 3.3.0，两模型从零训练 |
| 正式权重与测试 | 2026-12-09 16:08（北京时间）冻结，commit `923034b`；冻结后对 1,370 张测试图单次评估 |
| 版本说明 | v1.0 按 PaddlePaddle 重训、复验和冻结测试结果编写，含 8.5 节补充统计与置信区间；旧 PyTorch v0.9 报告作为迁移前存档保留于 `docs/legacy/pytorch_report_v0.9.md` |

> 本报告图号沿用 `experiments_paddle/figures/` 源文件编号，与成员 E 的分析章节一致；图表索引见附录 A。所有正式指标来自 `experiments_paddle/` 的 PaddlePaddle 正式记录、冻结测试、成员 D 的实验审计和成员 E 的图表验收；补充统计见 8.5 节，迁前的 PyTorch 结果仅作历史记录。

> **教师版报告说明（2026-12-16）**：教师已确认传统 CNN 项目使用旧模板《人工智能基础》专题研究报告模板；本文件保留为内部完整技术报告，不作为课程提交件。教师提交版为 [专题研究报告_木材表面缺陷八分类.docx](专题研究报告_木材表面缺陷八分类.docx)（可编辑源文件为 [专题研究报告_木材表面缺陷八分类.md](专题研究报告_木材表面缺陷八分类.md)）。

---

## 目录

| 章节 | PDF 页码 |
|---|---:|
| 摘要 | 3 |
| 1 问题背景与目标 | 4 |
| 2 数据集来源与许可 | 5 |
| 3 YOLO 标注转分类数据 | 7 |
| 4 来源组无泄漏划分 | 8 |
| 5 VGG11-BN 模型 | 10 |
| 6 ResNet18 模型 | 11 |
| 7 训练设置与调参实验 | 12 |
| 8 准确率与分类指标 | 18 |
| 9 混淆矩阵与类别不平衡 | 21 |
| 10 Grad-CAM 与错误分析 | 23 |
| 11 效率与模型选择 | 25 |
| 12 局限性与结论 | 27 |
| 13 复现说明与代码来源 | 29 |
| 参考文献 | 31 |
| 附录 A 图表索引 | 32 |
| 附录 B 实验台账字段 | 33 |
| 附录 C 团队分工 | 34 |

---

## 摘要

本项目以木材表面缺陷检测数据为来源，将 YOLO 检测标注转换为 9,134 张单标签 224×224 分类裁剪图，覆盖 8 类缺陷、81 个木材来源组。为避免同一块木材的连续帧跨越数据集划分造成信息泄漏，项目按来源组重新执行 57/12/12 的划分，并在 PaddlePaddle 3.3.0 中从零训练 VGG11-BN 与 ResNet18，两个模型独立完成同一八分类任务。正式实验包含 2 组基线、15 组受控调参和每种模型 3 个随机种子的复验；最终配置冻结后，两个模型共同评估 1,370 张、12 个来源组的固定测试集。

测试集上，ResNet18 取得 **82.48%** Accuracy 与 **0.7074** Macro-F1，VGG11-BN 取得 **82.12%** Accuracy 与 **0.7506** Macro-F1。ResNet18 的总体准确率点估计略高 0.36 个百分点，VGG11-BN 的宏平均指标点估计更高；但按 12 个来源组整群重采样得到的 95% 区间显示，两模型的 Accuracy 与 Macro-F1 差异均包含 0，这些点估计不足以支持“某一模型显著更优”的结论。同时 ResNet18 的训练耗时和训练峰值显存更低，而本机 GPU 单图推理延迟以 VGG11-BN 更低。主要误差集中在 Live Knot、Dead knot 与 Knot with crack 之间的混淆，以及 Knot missing、Quartzity 等少数类。报告同时给出逐类指标、混淆矩阵、效率对比、Grad-CAM 与代表性错误样本，并明确数据与实验层面的局限。

**关键词**：木材缺陷分类；VGG11-BN；ResNet18；PaddlePaddle；来源组划分；类别不平衡；Grad-CAM

---

## 1 问题背景与目标

### 1.1 背景

木材表面缺陷（活节、死节、裂纹、树脂、缺节等）直接影响板材分级与出材率。人工目检依赖经验、速度慢且一致性差，基于图像的自动分类是木材加工质检的常见需求。缺陷在整张木板上可能多处并存，因此“一张图一个标签”的整图分类不适用，需要先定位缺陷区域，再对区域做单标签分类。

### 1.2 任务定义

给定一张 224×224 的缺陷裁剪图，输出 8 类缺陷之一的概率分布。任务为单标签八分类，评价指标为 Top-1 Accuracy 与 Macro-F1，辅助指标为每类 Precision/Recall/F1、混淆矩阵、参数量、训练耗时、峰值显存和推理延迟。

### 1.3 课程要求与本文对应

| 评分项 | 本项目证据 | 章节 |
|---|---|---|
| 两个以上经典 CNN，任务相同、分别独立完成 | VGG11-BN 与 ResNet18，在 PaddlePaddle 中分别独立训练，使用同一冻结数据、类别映射和随机初始化政策 | 5、6 |
| 至少 15 组受控实验 | 15 组受控调参（VGG11-BN 5 组 + ResNet18 10 组），另有 2 组基线；两个模型各 3 个种子复验 | 7 |
| 图表与深入分析 | 14 张 Paddle 正式图表插入正文，每图给出“比较—观察—解释—影响” | 2、4、7–11 |
| 最终模型准确率 | 测试集 ResNet18 82.48% / VGG11-BN 82.12%，配置冻结后单次评估 | 8 |
| AIStudio 项目 | 发布包内容、图表与结果入口见 `docs/aistudio.md`；项目链接随课程提交邮件提供 | 13.4 |
| 文档与邮件命名 | 报告、压缩包和邮件按教师最终确认的模板核对后提交 | 13.4 |

### 1.4 目标与边界

目标：在统一数据协议下完成两个模型的独立训练、调参与评估，产出可复现的结果、图表和报告。边界：YOLO 只作为标注来源，不参与最终分类；不使用大模型或视觉 Transformer；不把同一配置的不同随机种子计为不同实验；测试集只在配置冻结后评估一次；正式模型不从旧框架权重迁移，而是在 PaddlePaddle 中从随机初始化重新训练。

---

## 2 数据集来源与许可

### 2.1 数据来源

原始数据为公开的木材表面缺陷检测数据集（YOLO 格式导出），包含 3,612 张约 2800×1024 的木板图像、9,211 个标注框与 8 个类别，许可证为 **CC BY 4.0**。该数据是 Kodytek 等发布的木材表面缺陷数据集 [1][2] 的 8 类子集，经平台导出为 YOLO 标注格式后使用。据 Zenodo 原始记录 [2]，源数据覆盖 10 类，本项目 8 类子集未包含 blue stain 与 overgrown。原始数据与导出配置保留在本地 `dataset/` 目录，子集导出页 URL 由数据负责人归档，不进入版本库；处理后的分类数据保存在本地 `processed/dataset-v1/`，同样不随源码仓库分发。

### 2.2 类别体系与分布

8 类缺陷在三个划分中共用同一套 ID 与显示名称（`class_mapping.json`）。按冻结版 `class_statistics.csv` 统计：

**表 1** 八类缺陷在三个划分中的分布

| ID | 类别 | 训练 | 验证 | 测试 | 合计 | 占比 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Crack | 378 | 81 | 54 | 513 | 5.62% |
| 1 | Dead knot | 2,002 | 438 | 473 | 2,913 | 31.89% |
| 2 | Knot missing | 81 | 20 | 17 | 118 | 1.29% |
| 3 | Knot with crack | 352 | 76 | 96 | 524 | 5.74% |
| 4 | Live Knot | 2,822 | 650 | 575 | 4,047 | 44.31% |
| 5 | Marrow | 130 | 46 | 30 | 206 | 2.26% |
| 6 | Quartzity | 127 | 23 | 15 | 165 | 1.81% |
| 7 | Resin | 427 | 111 | 110 | 648 | 7.09% |
| | **合计** | **6,319** | **1,445** | **1,370** | **9,134** | 100% |

![图 1 八类缺陷总体分布与三集合分布](../../experiments_paddle/figures/fig01_class_distribution.png)

**图 1** 八类缺陷的总体分布，以及训练、验证、测试三个集合各自的类别构成（源文件 `fig01_class_distribution.png`）。

- **比较**：8 类缺陷在训练、验证、测试集合中的样本数量与占比。
- **观察**：Live Knot（44.31%）与 Dead knot（31.89%）合计占 76.20%；Knot missing 仅 1.29%（118 张）。三个集合的类别占比与总体接近，最大偏差约 2.7 个百分点（Live Knot：训练 44.66%，测试 41.97%）。
- **解释**：缺陷的自然发生率高度不均；按来源组分层抽样使每个集合覆盖全部 8 类，同时保持与总体接近的类别比例。
- **影响**：总体准确率会被前两类主导，因此本文以 Macro-F1 作为选型主指标，并对少数类单独分析（2.3、8.3、9.2）。

### 2.3 不平衡程度

Live Knot 与 Dead knot 合计占 76.2%，而 Knot missing 仅 118 张（1.29%），最大与最小类比例为 **34.3:1**。总体准确率容易被多数类主导，因此本项目以 **Macro-F1 作为选型主指标**，Accuracy 作为辅助指标并同时报告。

### 2.4 许可与引用义务

原始数据集由 Kodytek、Bodzas 与 Bilik 发布 [1]，数据托管于 Zenodo [2]，采用 [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/)（署名 4.0 国际）许可。按该许可的要求，本报告给出数据集名称、作者、来源链接与许可证，并声明本项目对数据所做的修改：仅使用其 8 类子集的标注框，对每个标注框构造 1.2 倍正方形裁剪窗口并缩放至 224×224，且按木材来源组重新划分训练/验证/测试。本项目与原作者无隶属或背书关系，不暗示原作者认可本项目结论。

正式训练使用 PaddlePaddle 3.3.0（Apache-2.0）；数据处理、指标和图件生成使用 NumPy、Pillow、Matplotlib、pandas 与 pytest。各依赖的版本、来源和许可证见 `docs/references.md` 与提交包内依赖清单。旧 PyTorch 版本仅用于迁移前探索，不作为正式结果。本项目未使用任何 ImageNet 预训练权重。

### 2.5 原始划分的可用性

原始数据集自带平台随机划分，但同一块木材的连续帧可能同时进入训练、验证和测试集。81 个来源组中，**80 个跨训练+验证，77 个同时横跨三个集合**，构成信息泄漏，其准确率不能作为最终成绩。本项目因此重新划分数据，原始划分仅用于泄漏统计对比（4.3 节）。

---

## 3 YOLO 标注转分类数据

### 3.1 为什么需要转换

一张木板图通常包含多个不同类别的缺陷框，无法直接对应单标签。项目把每个有效标注框转换为一个独立的分类样本：以框为中心构造正方形裁剪区域，保留局部纹理并尽量不引入邻近缺陷。

### 3.2 裁剪规则

1. 取框宽高的较大者 `s = max(w, h)`，窗口边长取 `1.2 × s`（即向外约 20% 上下文）；
2. 最小边长限制为 64 像素，避免极小框放大后失真；
3. 窗口中心与框中心对齐，超出图像边界时以黑色画布补边，并在 manifest 记录补边量；
4. 统一缩放至 224×224，保存为 JPEG。

规则固化在 `processing_config.json`（`seed=20261117`、`context_ratio=0.2`、`min_side=64`、`target_size=224`），保证可复现。

### 3.3 无效框处理

9,211 个标注框中，**77 个为零或负尺寸框（w≤0 或 h≤0）**，全部排除并逐条记录在 `excluded_boxes.csv`，不做静默丢弃。其余 9,134 个框全部生成裁剪图，未发现坐标越界或类别 ID 越界。

### 3.4 产物与可追溯性

`manifest.csv` 为每张裁剪图记录源图文件名、来源组、标注框坐标、裁剪窗口、补边量、类别 ID 与输出路径。任意一张训练图都能反查到源图与原始标注，是后续抽检纠错和泄漏检查的基础。

### 3.5 质量控制

按类别各抽 20 张进行人工复核，共检查 160 张裁剪图，覆盖 69 个来源组，其中 114 张来自原始训练集、32 张来自验证集、14 张来自测试集。抽检未发现成批的裁剪错位或类别 ID 错配；记录的边界问题包括：6 张邻近缺陷可见但已核对保留，7 张原框极小、放大后语义难辨，7 张原标注语义仍需原标注方确认。问题样本在冻结前已逐条登记；冻结后图片与标签不再直接修改，`dataset-v1` 于 2026-11-26 冻结（commit `8c67546`），校验和保存在数据目录的 `checksums.sha256` 中。

---

## 4 来源组无泄漏划分

### 4.1 来源组的构造

数据文件名前四位可标识同一块木材（同一来源的连续拍摄帧），据此提取 `source_group`，共 **81 组**。同一来源组的样本高度相似，必须整体进入同一个划分。

### 4.2 分层划分

以来源组为单位执行分层抽样，目标比例约 70%/15%/15%，实际得到 **训练 57 组 / 验证 12 组 / 测试 12 组**。约束条件为：三个划分均覆盖全部 8 类，且各组类别比例尽量接近总体分布。最终训练、验证、测试分别含 6,319、1,445、1,370 张裁剪图。

### 4.3 泄漏检查与对比

`check` 阶段自动校验“任意来源组只出现在一个划分”，失败则阻止训练。两种划分的对比如下：

**表 2** 两种划分的来源组重叠情况

| 划分方案 | 来源组数 | 跨训练+验证 | 横跨三个集合 | 存在跨集合的组 |
|---|---:|---:|---:|---:|
| 平台原始随机划分 | 81 | 80 | 77 | 81 |
| `dataset-v1` 来源组划分 | 81 | 0 | 0 | 0 |

![图 14 随机划分与来源组划分的泄漏对比](../../experiments_paddle/figures/fig14_source_group_overlap.png)

**图 14** 左侧为平台随机划分下 81 个来源组在集合间的重叠分布，右侧为按来源组重划后 57/12/12 的组级互斥情况（源文件 `fig14_source_group_overlap.png`）。

- **比较**：平台原始随机划分与 `dataset-v1` 来源组划分的重叠组数。
- **观察**：原始划分中 80 个来源组跨训练+验证，77 个同时横跨三个集合；重划后跨集合组数为 0。
- **解释**：连续拍摄帧是同一块木材的近重复图像，随机划分会让训练侧与测试侧共享木材纹理，模型可以通过记忆纹理而非识别缺陷获得高分。
- **影响**：原始划分的精度数值不具备泛化意义，本文所有正式指标一律来自来源组划分（4.4）。该对比是组级重叠统计，不据此声称具体的准确率虚高数值。

### 4.4 冻结与测试集口径

`dataset-v1` 于 2026-11-26 冻结，测试集固定为 **1,370 张、12 个来源组**。两套 PaddlePaddle 最终配置于 **2026-12-09 16:08（北京时间）** 冻结（commit `923034b`），冻结记录明确 `test_used_before_freeze=false`，冻结后仅执行一次正式测试。冻结记录 SHA-256 为 `a750b7d84a712c20cdc444e2f0000d2cd63950e8ae8996bbfcac1c5ad6b47ea8`，保存于 `experiments_paddle/final_freeze.json`。

项目在迁移前曾查看 PyTorch 版本在同一测试划分上的结果。PaddlePaddle 的最终配置选择只依据训练与验证结果；这一历史暴露作为方法学限制在 12.2 节说明。

---

## 5 VGG11-BN 模型

### 5.1 结构

Backbone 为经典 VGG11-BN：8 个 3×3 卷积层（64 → 128 → 256×2 → 512×2 → 512×2），每个卷积后接 BatchNorm 与 ReLU，共 5 次最大池化下采样；分类头采用 GAP 紧凑头（`AdaptiveAvgPool(1) → Dropout(0.5) → Linear(512, 8)`）。实测参数量 **9,230,088**，输入 3×224×224，输出 8 维 logits。PaddlePaddle 中通过显式 `nn.Layer` 实现，不调用旧 `.pt` 权重。

### 5.2 分类头的选择

原版 VGG 的 4096 维全连接分类头参数量大，在小规模训练数据上从零训练容易过拟合，也是显存的主要消耗者。GAP 头把总参数量压到约 9.23M，与 6,319 张训练图规模匹配；训练中 Dropout 与早停共同提供正则化。

### 5.3 初始化政策

两个必选模型统一采用随机初始化、**不使用 ImageNet 预训练权重**，在 PaddlePaddle 中从零训练。这样既满足正式项目使用 PaddlePaddle 的要求，也避免一个模型预训练、另一个从零训练导致的比较不公平。若未来获准使用预训练，两模型应同时切换并重新执行完整实验与冻结流程。

### 5.4 输入输出与检查点

模型接收 `N×3×224×224` 张量，输出 `N×8` 未归一化 logits，训练时直接送入交叉熵损失。检查点保存 Paddle 原生模型状态与重建元数据（模型名、类别数、输入尺寸、初始化政策等），加载时核对结构一致性。正式权重为 `.pdparams` 文件，最终检查点由 `experiments_paddle/final_freeze.json` 记录哈希。

### 5.5 Grad-CAM 目标层

VGG11-BN 取最后一个 Conv2D 的输出特征图作为 Grad-CAM 目标层；ResNet18 取最后一个 BasicBlock 的第二个卷积（`stages[-1][-1].conv2`）输出。两者都是语义最强的深层特征图，用于第 10 章的可解释性对比。

---

## 6 ResNet18 模型

### 6.1 结构

ResNet18 采用标准残差结构：`conv1` 为 7×7 下采样卷积，随后是最大池化与四个 stage，每个 stage 含 2 个 BasicBlock，通道数为 64/128/256/512；全局平均池化后接 `Linear(512, 8)`。实测参数量 **11,180,616**，与 VGG11-BN 处于同一量级。实现与训练均在 PaddlePaddle 中独立完成。

### 6.2 与 VGG11-BN 的结构差异

VGG11-BN 是纯层级卷积堆叠，没有跨层通路；ResNet18 通过 BasicBlock 的恒等映射把输入直接加到输出上，梯度可沿捷径回传。该差异是第 7、8、11 章比较的结构性解释之一；它既影响收敛稳定性，也影响训练显存与推理延迟。

### 6.3 受控变体

在结构层面完成了激活函数 ReLU→SiLU/GELU、基础宽度 64→32、残差 stage 数 4→3 等受控实验；在训练策略层面完成了学习率、优化器、数据增强、Label Smoothing 和类别加权对照。除注明为组合变量者外，主要对照只改变一个因素，完整清单见 7.3 与 `experiments_paddle/experiment_matrix.csv`。

### 6.4 最终权重

按验证集 Macro-F1 选定 ResNet18 的最终配置为 `d_r18_unweighted_ce`：SGD（学习率 0.05、momentum 0.9、weight decay 5e-4）配合非加权交叉熵。该运行在第 38 轮取得最佳验证 Macro-F1 0.7448（验证 Accuracy 83.04%），第 48 轮早停。最终测试使用该配置的最佳检查点，并在冻结后只对测试集评估一次。

### 6.5 Grad-CAM 目标层

ResNet18 的目标层为最后一个 BasicBlock 的第二个卷积（`stages[-1][-1].conv2`）；与 VGG11-BN 的最后一层卷积输出共同作为两模型热力图的比较基础。

---

## 7 训练设置与调参实验

### 7.1 共享训练协议

正式训练在 Windows + NVIDIA GeForce RTX 4060 Laptop GPU 上使用 PaddlePaddle 3.3.0、CUDA 11.8 和 AMP O1 完成。两模型共享如下协议：

| 项目 | 设定 |
|---|---|
| 输入 | 224×224 RGB，ImageNet mean/std 归一化 |
| 优化器 | 基线为 SGD，momentum 0.9、weight decay 5e-4、学习率 0.05；ResNet18 最终配置沿用 SGD 0.05；VGG11-BN 最终配置为 AdamW、学习率 0.001、weight decay 5e-4（betas 0.9/0.999） |
| 学习率调度 | cosine 退火 + 3 轮线性 warmup |
| batch size | 64 |
| epoch 预算 | 最多 60 轮；验证 Macro-F1 连续 10 轮未改善时早停，保存验证最优权重 |
| 数据增强 | 仅训练侧：RandomHorizontalFlip(0.5)、RandomRotation(±15°)、ColorJitter（亮度/对比度各 0.1，色调 0.02）；饱和度抖动 ResNet18 为 0.1、VGG11-BN 为 0.05 |
| 类别不平衡 | 基线采用训练侧逆频率加权交叉熵；最终 ResNet18 使用非加权交叉熵；最终 VGG11-BN 使用加权交叉熵；验证和测试集保留自然分布，不做重采样 |
| 随机种子 | ResNet18 系列为 20261122，VGG11-BN 系列为 20261127；三种子复验使用 20261208、20261209、20261210 |
| 选型口径 | 验证集 Macro-F1 为主，Accuracy 为辅；不使用测试集选型 |

> 两模型的数据、类别映射、输入尺寸和初始化政策一致；训练增强中的饱和度抖动幅度不同（ResNet18 0.1、VGG11-BN 0.05），因此“增强完全一致”不能作为结论，该差异已纳入 12.2 节的比较限制。

### 7.2 实验设计

按“一次只改一个变量”的原则规划实验空间，实际完成的 15 组受控调参覆盖学习率、优化器、ResNet18 基础宽度、激活函数、残差 stage 数、训练增强、Label Smoothing 和类别不平衡策略。实验矩阵列出 18 个配置，其中 2 个基线、15 组受控调参完成，1 组 VGG11-BN 无增强配置（`vgg_t06_no_augmentation`）只完成配置登记、未训练。基线不计入 15 组调参，三种子复验不计入新配置。

### 7.3 实际完成情况

**两个基线（验证集）：**

**表 3** 两个模型的基线验证结果

| 基线 | 验证 Accuracy | 验证 Macro-F1 | 最佳轮 | 训练耗时 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| ResNet18（SGD 0.05，加权 CE） | 74.39% | 0.6482 | 17 | 16.50 min | 832 MiB |
| VGG11-BN（SGD 0.05，加权 CE） | 74.05% | 0.6755 | 23 | 23.11 min | 4,552 MiB |

**15 组受控调参（不含基线）：**

**表 4** 15 组受控调参实验（种子复验不计入；加粗为各列最高值，选型按验证 Macro-F1）

| 模型 | 实验 | 唯一变化（除注明外相对本模型基线） | 验证 Accuracy | 验证 Macro-F1 | 最佳轮 |
|---|---|---|---:|---:|---:|
| ResNet18 | `r18_sgd_lr_010` | 学习率 0.05→0.10 | 76.06% | 0.6524 | 27 |
| ResNet18 | `r18_sgd_lr_003` | 学习率 0.05→0.03 | 81.73% | 0.7245 | 56 |
| ResNet18 | `r18_sgd_lr_001` | 学习率 0.05→0.01 | 81.73% | 0.7335 | 42 |
| ResNet18 | `r18_adamw_lr_0001` | SGD→AdamW，学习率同时设为 0.001（组合变量） | 75.71% | 0.6665 | 11 |
| ResNet18 | `r18_width_32` | 基础宽度 64→32 | 80.97% | 0.7385 | 49 |
| ResNet18 | `r18_three_stages` | 残差 stage 4→3 | 70.10% | 0.6174 | 14 |
| ResNet18 | `r18_gelu` | 激活函数 ReLU→GELU | 82.70% | 0.7268 | 59 |
| ResNet18 | `r18_silu` | 激活函数 ReLU→SiLU | 81.04% | 0.7337 | 55 |
| ResNet18 | `d_r18_no_augmentation` | 关闭训练增强 | 81.11% | 0.7036 | 36 |
| ResNet18 | `d_r18_unweighted_ce` | 加权 CE→非加权 CE | **83.04%** | **0.7448** | 38 |
| VGG11-BN | `vgg_t01_lr_010` | 学习率 0.05→0.10 | 79.86% | 0.7288 | 57 |
| VGG11-BN | `vgg_t02_lr_001` | 学习率 0.05→0.01 | 79.17% | 0.7193 | 50 |
| VGG11-BN | `vgg_t03_adamw` | SGD→AdamW，学习率同时设为 0.001（组合变量） | **82.42%** | **0.7461** | 53 |
| VGG11-BN | `vgg_t04_label_smoothing` | Label Smoothing 0→0.1 | 80.69% | 0.7017 | 50 |
| VGG11-BN | `vgg_t05_unweighted_ce` | 加权 CE→非加权 CE | **83.11%** | 0.7334 | 38 |

![图 8 VGG11-BN 受控实验的验证指标](../../experiments_paddle/figures/fig08_vgg_sensitivity.png)

**图 8** VGG11-BN 基线与五组受控调参的验证 Accuracy 与 Macro-F1 对比（源文件 `fig08_vgg_sensitivity.png`）。

- **比较**：VGG11-BN 基线及五组受控调参在验证集上的 Accuracy 与 Macro-F1。
- **观察**：AdamW/0.001 组合的 Macro-F1 最高（0.7461），非加权交叉熵为 0.7334，Label Smoothing 0.1 为 0.7017，基线为 0.6755；非加权交叉熵的验证 Accuracy 最高（83.11%）。
- **解释**：AdamW 组同时改变优化器和学习率，结果反映两项共同调整；学习率、损失函数与正则化都会改变少数类与多数类之间的取舍。
- **影响**：按预先声明的 Macro-F1 选型规则冻结 AdamW 组，并在报告中明确其组合变量性质。

![图 7 ResNet18 受控实验的验证指标](../../experiments_paddle/figures/fig07_resnet_sensitivity.png)

**图 7** ResNet18 基线与十组受控调参的验证 Macro-F1 对比（源文件 `fig07_resnet_sensitivity.png`）。

- **比较**：ResNet18 基线及十组受控配置在验证集上的最佳验证 Macro-F1。
- **观察**：非加权交叉熵最高（0.7448），宽度 32 为 0.7385，SiLU 为 0.7337，学习率 0.01 为 0.7335，基线为 0.6482；三阶段残差为 0.6174，AdamW 组合为 0.6665。
- **解释**：模型容量、类别损失权重、学习率与激活函数共同影响宏平均；较宽的网络和不同的类别损失策略并不总是同向。
- **影响**：冻结非加权交叉熵组；宽度 32 与 SiLU 作为有潜力的替代方案记录，但不依据测试集回调参数。

### 7.4 VGG11-BN 结果分析

VGG11-BN 的选型最高项为 AdamW/0.001 组合，验证 Macro-F1 0.7461、Accuracy 82.42%；非加权交叉熵取得最高的 Accuracy（83.11%）但 Macro-F1 较低（0.7334）。Label Smoothing 与调整学习率均未超过 AdamW 组。由于 AdamW 组同时改为 AdamW 优化器与 0.001 学习率，不能将提升单独归因于优化器。

![图 2 VGG11-BN 基线与最终配置的训练/验证曲线](../../experiments_paddle/figures/fig02_vgg_curves.png)

**图 2** VGG11-BN 基线与最终配置的训练/验证损失和 Accuracy 曲线（源文件 `fig02_vgg_curves.png`）。

- **比较**：`vgg_baseline` 与最终配置 `vgg_t03_adamw` 的训练/验证损失和 Accuracy。
- **观察**：最终配置在第 53 轮取得最佳验证 Macro-F1 0.7461，验证 Accuracy 82.42%；基线第 23 轮取得最佳 Macro-F1 0.6755。最终配置后期训练损失继续下降，验证损失在后期保持较高水平。
- **解释**：AdamW 与 0.001 学习率组合在该数据上收敛更好，但两项同时改变，无法单独归因；后期训练损失下降与验证表现不再同步，提示出现过拟合。
- **影响**：正式结果使用验证 Macro-F1 对应的最佳检查点，而非最后一轮；若要拆解因素，需要新增单变量实验。

### 7.5 ResNet18 结果分析

ResNet18 的最终配置 `d_r18_unweighted_ce` 在第 38 轮取得验证 Macro-F1 0.7448、Accuracy 83.04%，相比基线 0.6482 提升 0.0966；第 48 轮早停。宽度 32 的 Macro-F1 为 0.7385，参数量较小，但与最终配置相比仍略低；SiLU 为 0.7337，三阶段为 0.6174。

![图 3 ResNet18 基线与最终配置的训练/验证曲线](../../experiments_paddle/figures/fig03_resnet_curves.png)

**图 3** ResNet18 基线与最终配置 `d_r18_unweighted_ce` 的训练/验证损失和 Accuracy 曲线（源文件 `fig03_resnet_curves.png`）。

- **比较**：`resnet18_baseline` 与最终配置 `d_r18_unweighted_ce` 的训练/验证损失和 Accuracy。
- **观察**：最终配置第 38 轮验证 Macro-F1 达 0.7448；到第 48 轮训练损失降至约 0.146，验证损失升至约 0.575。
- **解释**：后期训练集拟合继续加强，而验证泛化未同步改善；早停与最佳检查点保留了泛化较好的模型状态。
- **影响**：报告采用验证最优检查点而非最后一轮；非加权交叉熵成为冻结配置。

### 7.6 三种子复验

对每个模型的冻结配置再做 3 个独立随机种子的验证复验（20261208、20261209、20261210）：

**表 5** 三种子复验（验证集；选型单次运行与复验均值分别报告）

| 模型 | 冻结配置 | 选型验证 Accuracy / Macro-F1 | 三种子验证 Accuracy 均值 ± 样本标准差 | 三种子验证 Macro-F1 均值 ± 样本标准差 |
|---|---|---:|---:|---:|
| ResNet18 | `d_r18_unweighted_ce` | 83.04% / 0.7448 | 83.16% ± 0.52 个百分点 | 0.7370 ± 0.0150 |
| VGG11-BN | `vgg_t03_adamw` | 82.42% / 0.7461 | 79.31% ± 5.63 个百分点 | 0.7142 ± 0.0493 |

VGG11-BN 的 Macro-F1 样本标准差约为 ResNet18 的 3.3 倍。VGG 的选型单次结果（0.7461）高于其三种子均值（0.7142），说明单次高分不能代表典型稳定性；ResNet18 的选型单次结果（0.7448）也略高于其三种子均值（0.7370），但波动范围明显更小。报告同时给出选型单次值、种子均值与标准差，避免只挑最高值。

![图 6 两个模型的多种子均值与标准差](../../experiments_paddle/figures/fig06_seed_variance.png)

**图 6** 两个模型各 3 个随机种子的验证 Macro-F1 均值 ± 样本标准差（源文件 `fig06_seed_variance.png`）。

- **比较**：ResNet18 与 VGG11-BN 各 3 个种子的验证 Macro-F1 分布。
- **观察**：ResNet18 为 0.7370 ± 0.0150，VGG11-BN 为 0.7142 ± 0.0493，VGG 的样本标准差约为 ResNet18 的 3.3 倍。
- **解释**：VGG11-BN 的配置对随机初始化或样本顺序更敏感；3 个种子不足以定位具体来源。
- **影响**：VGG 的结果必须与种子方差并读，稳定性是 ResNet18 的一项实际优势（11.3 节）。

### 7.7 两模型验证集对照

![图 4 两模型最终配置的验证集对照](../../experiments_paddle/figures/fig04_validation_comparison.png)

**图 4** VGG11-BN 与 ResNet18 冻结配置在验证集上的 Accuracy 与 Macro-F1（源文件 `fig04_validation_comparison.png`）。

- **比较**：两套冻结配置逐轮验证 Accuracy 与 Macro-F1，并标出选型最佳轮。
- **观察**：ResNet18 选型轮为 0.8304 / 0.7448，VGG11-BN 为 0.8242 / 0.7461；两者 Accuracy 接近，Macro-F1 方向与 Accuracy 不完全一致。
- **解释**：不同类别的错误分布使总体准确率与类别等权汇总不同向；验证集本身也由 12 个来源组构成，存在抽样波动。
- **影响**：维持预先声明的 Macro-F1 选型规则，测试结果同时报告 Accuracy 与 Macro-F1（8.1）。

### 7.8 实验管理

所有正式实验登记在 `experiments_paddle/experiment_registry.csv` 中，共 17 条已完成记录（2 个基线 + 15 组受控调参）；台账字段包括框架版本、设备、配置哈希、随机种子、最佳轮、验证指标、参数量、训练耗时、峰值显存、权重哈希和测试状态。18 个配置矩阵中另有 1 个 VGG 无增强配置为计划状态、未训练，未计入完成数。成员 D 于 2026-12-12 完成只读审计，核对数据指纹、配置/权重哈希、逐张预测与冻结记录一致，并确认测试结果可由冻结 manifest 重新计算；详见 `docs/experiment_audit.md`。

---

## 8 准确率与分类指标

### 8.1 最终测试结果

测试集为 1,370 张、12 个来源组，配置冻结后单次评估：

**表 6** 最终测试指标与对应验证指标

| 指标 | ResNet18 | VGG11-BN |
|---|---:|---:|
| 测试 Accuracy | **82.48%** | 82.12% |
| 测试 Macro-F1 | 0.7074 | **0.7506** |
| Macro-Recall（逐类 Recall 平均，即 Balanced Accuracy） | 0.6943 | **0.8266** |
| 选型验证 Accuracy | 83.04% | 82.42% |
| 选型验证 Macro-F1 | 0.7448 | 0.7461 |
| 测试集样本数 | 1,370 | 1,370 |

![图 5 冻结后测试对比](../../experiments_paddle/figures/fig05_final_test_comparison.png)

**图 5** 两套冻结权重在相同 1,370 张测试裁剪图上的 Accuracy 与 Macro-F1（源文件 `fig05_final_test_comparison.png`）。

- **比较**：两套冻结权重在同一测试集上的 Accuracy 与 Macro-F1。
- **观察**：ResNet18 Accuracy 为 82.48%，略高于 VGG11-BN 的 82.12%；VGG11-BN Macro-F1 为 0.7506，高于 ResNet18 的 0.7074；逐类 Recall 平均也是 VGG 更高（0.8266 对 0.6943）。
- **解释**：Accuracy 按样本数加权，受 Live Knot、Dead knot 等多数类主导；Macro-F1 对 8 类等权，少数类的召回差异被放大。
- **影响**：点估计上两模型各有侧重，但 8.5 节的按来源组重采样区间显示两模型 Accuracy 与 Macro-F1 的差异均包含 0；选择模型应结合部署目标与进一步独立验证，不能仅凭单次测试点估计下结论。

### 8.2 验证到测试的变化

ResNet18 的选型验证 Macro-F1 0.7448 降至测试 0.7074（下降 0.0374），Accuracy 从 83.04% 降至 82.48%；VGG11-BN 的选型验证 Macro-F1 0.7461 在测试为 0.7506（略升），Accuracy 从 82.42% 降至 82.12%。两模型的变化方向和幅度不同，说明 12 个验证来源组与 12 个测试来源组的类别构成和样本难度存在差异；测试集单次评估且少数类支持数小，不应把差异解释为确定的泛化规律。

### 8.3 每类指标

**表 7** 每类 Precision / Recall / F1（加粗为同一类别中较高的 F1）

| 类别 | 测试支持数 | ResNet18 P / R / F1 | VGG11-BN P / R / F1 |
|---|---:|---|---|
| Crack | 54 | 0.935 / 0.796 / 0.860 | 0.911 / 0.944 / **0.927** |
| Dead knot | 473 | 0.870 / 0.833 / **0.851** | 0.890 / 0.803 / 0.844 |
| Knot missing | 17 | 0.667 / 0.235 / 0.348 | 0.389 / 0.824 / **0.528** |
| Knot with crack | 96 | 0.582 / 0.552 / 0.567 | 0.503 / 0.813 / **0.622** |
| Live Knot | 575 | 0.834 / 0.883 / **0.858** | 0.894 / 0.810 / 0.850 |
| Marrow | 30 | 0.684 / 0.867 / 0.765 | 0.781 / 0.833 / **0.806** |
| Quartzity | 15 | 0.615 / 0.533 / **0.571** | 0.476 / 0.667 / 0.556 |
| Resin | 110 | 0.825 / 0.855 / 0.839 | 0.828 / 0.918 / **0.871** |

![图 10 两模型每类 Precision/Recall/F1](../../experiments_paddle/figures/fig10_per_class_metrics.png)

**图 10** 两个模型 8 类缺陷的 Precision、Recall 与 F1（源文件 `fig10_per_class_metrics.png`）。

- **比较**：两个模型在 8 个类别上的 Precision、Recall 与 F1。
- **观察**：VGG11-BN 在 Crack、Knot missing、Knot with crack、Marrow、Resin 上 F1 更高；ResNet18 在 Dead knot、Quartzity 上略高。Knot missing 的测试支持数仅 17 张，ResNet18 F1 为 0.3478，VGG11-BN 为 0.5283；Quartzity 支持数 15 张，两者 F1 分别为 0.5714 和 0.5556。
- **解释**：少数类少量误判就会造成 F1 大幅波动；VGG11-BN 对 Knot missing 的召回较高（0.824），但 Precision 仅 0.389，说明其更积极地预测少数类。
- **影响**：按类别报告指标和失败模式，不能用约 82% 的总体准确率概括全部类别的可用性。

### 8.4 度量选择

ResNet18 的 Accuracy 82.48% 与 Macro-F1 0.7074 相差约 11.7 个百分点，VGG11-BN 的 82.12% 与 0.7506 相差约 7.1 个百分点，差距主要来自 Knot missing、Quartzity 和 Marrow 等少数类。因此本文在选型阶段以 Macro-F1 为准，在汇报阶段同时给出 Accuracy、Macro-F1 和逐类指标，避免“高分低覆盖”的误导。

### 8.5 补充：统计不确定度与配对比较

为补充第 8.1 节的点估计，基于冻结后的逐张测试预测进行重采样与配对检验；该补充不重新执行测试，也不参与模型选型。图像级 bootstrap 对 1,370 张测试图有放回抽样；来源组整群 bootstrap 对 12 个测试来源组有放回抽样并在组内保留全部图像。两种方法各重复 20,000 次，随机种子为 20261215。

**表 8** 冻结测试预测的补充统计不确定度（20,000 次 bootstrap，区间为 95% 百分位区间）

| 指标 | 点估计 | 图像级 bootstrap 95% CI | 12 来源组整群 bootstrap 95% CI |
|---|---:|---:|---:|
| ResNet18 Accuracy | 82.48% | 80.44%–84.45% | 80.46%–84.99% |
| VGG11-BN Accuracy | 82.12% | 80.07%–84.09% | 80.06%–84.24% |
| ResNet18 Macro-F1 | 0.7074 | 0.6511–0.7544 | 0.5745–0.7716 |
| VGG11-BN Macro-F1 | 0.7506 | 0.7060–0.7883 | 0.6161–0.7929 |
| ΔAccuracy（ResNet18−VGG11-BN） | +0.36 个百分点 | −1.61 至 +2.34 个百分点 | −1.89 至 +2.53 个百分点 |
| ΔMacro-F1（ResNet18−VGG11-BN） | −0.0432 | −0.0910 至 +0.0029 | −0.0800 至 +0.0401 |

来源组整群 bootstrap 中约 3.8% 的重采样至少缺少一个类别，该类 F1 按 0 计，因此该区间更保守。Accuracy 的配对比较采用精确 McNemar 检验：两模型均正确 1,032 张，仅 ResNet18 正确 98 张，仅 VGG11-BN 正确 93 张，均错 147 张，双侧 p=0.772。两模型 Accuracy 与 Macro-F1 的差异区间均包含 0，说明本测试集上的点估计差异不足以支持显著优势的结论；逐类支持数小是区间较宽的主要原因。计算脚本为 `scripts/analyze_report_uncertainty.py`，结果为 `experiments_paddle/analysis_tables/report_uncertainty.json`。

---

## 9 混淆矩阵与类别不平衡

### 9.1 主要混淆对

**表 9** 各模型数量较多的混淆对（按混淆计数选取）

| 模型 | 真实类 → 预测类 | 数量 | 占该真实类比例 |
|---|---|---:|---:|
| ResNet18 | Dead knot → Live Knot | 58 | 12.3% |
| ResNet18 | Knot with crack → Live Knot | 36 | 37.5% |
| ResNet18 | Live Knot → Dead knot | 34 | 5.9% |
| ResNet18 | Live Knot → Knot with crack | 30 | 5.2% |
| ResNet18 | Knot missing → Dead knot | 12 | 70.6% |
| VGG11-BN | Live Knot → Knot with crack | 58 | 10.1% |
| VGG11-BN | Dead knot → Live Knot | 42 | 8.9% |
| VGG11-BN | Live Knot → Dead knot | 40 | 7.0% |
| VGG11-BN | Dead knot → Knot missing | 20 | 4.2% |
| VGG11-BN | Knot with crack → Live Knot | 12 | 12.5% |

![图 9 两个模型的混淆矩阵](../../experiments_paddle/figures/fig09_confusion_matrix.png)

**图 9** 两个模型在测试集上的 8×8 混淆矩阵（源文件 `fig09_confusion_matrix.png`）。

- **比较**：两个模型在同一测试集上的真实类与预测类计数。
- **观察**：ResNet18 把 58 张 Dead knot 判为 Live Knot，把 36 张 Knot with crack 判为 Live Knot；VGG11-BN 把 58 张 Live Knot 判为 Knot with crack。ResNet18 的 Knot missing 仅 4/17 正确，VGG11-BN 为 14/17 正确，但 VGG11-BN 另有 20 张 Dead knot 被判为 Knot missing。
- **解释**：活节、死节和带裂节在局部纹理上相似，带裂节又是复合缺陷，裁剪窗口可能只保留结节部分；少数类样本量少，模型更容易在相邻类之间摆动。
- **影响**：主要误差来自类间相似性与裁剪上下文，改进方向包括定向补样、复合缺陷扩窗和高质量复核，而不是单纯加大模型容量。

### 9.2 不平衡分析

测试集中 Knot missing 仅 17 张、Quartzity 15 张、Marrow 30 张，单张样本就会显著改变类别指标。ResNet18 的 Accuracy 较高，但 Macro-F1 和逐类 Recall 平均（0.6943）明显低于 VGG11-BN（0.7506、0.8266），差额主要来自 Knot missing、Knot with crack 和 Quartzity 的召回。说明总体准确率会掩盖少数类失效，选型必须同时看宏平均指标。

### 9.3 类别加权策略的作用

两个基线都采用逆频率加权交叉熵。ResNet18 将损失改为非加权后，选型 Macro-F1 由基线 0.6482 提高到 0.7448；VGG11-BN 的非加权组为 0.7334，而保留加权的 AdamW 组达到 0.7461。可见“加权一定提升少数类”的假设并不成立：加权收益依赖模型、优化器和具体类间重叠，过度加权也可能把相邻类样本误判进来。该结果支持把类别加权当作受控实验因素，而不是默认正确项。

### 9.4 对部署的含义

若产线更重视少数类覆盖率或类别等权的表现，VGG11-BN 的 Macro-F1 与逐类召回均值更高；若更重视总体准确率与训练资源，ResNet18 略优。两者不是简单的优劣关系。由于最终测试只执行一次且少数类支持数小，部署前应在独立现场数据上做置信区间与代价敏感的阈值评估，不能直接把本报告的单次测试分数当作生产承诺。

---

## 10 Grad-CAM 与错误分析

### 10.1 方法

对同一张已评分测试图计算两个模型的 Grad-CAM，目标层见 5.5 与 6.5 节。样本为 `test/105600073_0011_c1.jpg`，真实类为 Dead knot，两个模型都误判为 Resin。为保证可比，两模型使用同一输入、同一目标预测类和相同的预处理；Paddle 原生梯度用于生成热力图。

### 10.2 观察

![图 12 同一误判样本的 Grad-CAM 对比](../../experiments_paddle/figures/fig12_gradcam.png)

**图 12** 同一张 Dead knot 裁剪图在两个模型上的 Grad-CAM；两模型均误判为 Resin（源文件 `fig12_gradcam.png`）。

- **比较**：两个模型对同一已评分测试裁剪图预测类别的关注区域。
- **观察**：ResNet18 的预测置信度为 0.9973，VGG11-BN 为 0.9579；两者热区都落在中央深色缺陷附近，VGG 热区更集中，ResNet18 热区较宽。
- **解释**：两模型都可能利用局部暗色纹理做出 Resin 判断；热图只能说明相关性，不能证明内部判别规则或标注错误。
- **影响**：把 Grad-CAM 用作错误定位线索，引导人工复核这些高置信度错误及同类裁剪，不把它当作标签正确性的证据。

### 10.3 高置信度错误

![图 13 代表性错误样本](../../experiments_paddle/figures/fig13_error_cases.png)

**图 13** 每个模型 3 个不同类别对、不同来源组的高置信度错误样本（源文件 `fig13_error_cases.png`）。

- **比较**：两个模型在多个类别对上的高置信度误分类样本。
- **观察**：ResNet18 的例子包括 Dead knot→Resin（置信度约 99.7%）、Knot with crack→Live Knot（约 99.7%）和 Live Knot→Dead knot（约 99.5%）；VGG11-BN 的例子包括 Dead knot→Knot missing（约 99.96%）、Live Knot→Knot with crack（约 99.6%）和 Dead knot→Resin（约 98.9%）。部分裁剪存在失焦、边界模糊或邻近结构。
- **解释**：局部纹理相似、复合缺陷裁剪和原始图像清晰度共同影响判断；高置信度错误也可能来自原始标注语义不清。
- **影响**：优先复核这些样本的原始标注与裁剪，不能仅凭模型错误认定标签有误；若确认标签错误，应生成新数据版本并重新编号实验。

### 10.4 失败模式归纳

| 失败模式 | 典型样本 | 可能根因 | 可行改进 |
|---|---|---|---|
| 相似类混淆 | Dead knot ↔ Live Knot、Live Knot ↔ Knot with crack | 局部纹理高度相似，裁剪可能包含相邻结构 | 补充对照样本、引入局部纹理特征、人工复核边界 |
| 复合缺陷退化 | Knot with crack → Live Knot | 裁剪只保留结节，裂纹上下文被裁掉 | 放宽裁剪上下文或增加复合缺陷标注 |
| 稀有类漏判/误判 | Knot missing、Quartzity | 训练样本少，测试支持数仅 15–30 张 | 训练侧定向增强、类别权重对照、阈值与代价分析 |
| 高置信度错误 | 两模型多个类别对 | 纹理相似、清晰度限制或标注语义不清 | 复核原图与原标注，必要时建立新数据版本 |

---

## 11 效率与模型选择

### 11.1 效率指标

**表 10** 效率、资源与精度对比（GPU 为 RTX 4060 Laptop，CUDA 11.8）

| 指标 | ResNet18 | VGG11-BN | 说明 |
|---|---:|---:|---|
| 参数量 | 11.18M | 9.23M | 模型结构固定 |
| 训练耗时 | 26.14 min | 46.14 min | 各自正式冻结运行的单次记录 |
| 训练峰值显存 | 832 MiB | 4,587 MiB | Paddle 峰值分配显存 |
| 单张 GPU FP32 推理延迟 | 4.62 ms | 2.83 ms | batch=1，预热 10 次，记录 30 次前向均值 |
| 测试 Accuracy | **82.48%** | 82.12% | 同一测试集 |
| 测试 Macro-F1 | 0.7074 | **0.7506** | 同一测试集 |

![图 11 两模型的四项效率指标](../../experiments_paddle/figures/fig11_efficiency.png)

**图 11** 两模型在参数量、训练耗时、峰值显存和单图 GPU 推理延迟上的对比（源文件 `fig11_efficiency.png`）。

- **比较**：两套冻结配置在相同设备和测量协议下的资源与延迟指标。
- **观察**：ResNet18 参数量更多（11.18M 对 9.23M），但训练耗时更短（26.14 min 对 46.14 min）、训练峰值显存更低（832 MiB 对 4,587 MiB）；VGG11-BN 的单张 GPU 推理更快（2.83 ms 对 4.62 ms）。
- **解释**：参数量不能单独预测训练显存或推理延迟；VGG11-BN 的深层卷积激活占用更大显存，而 ResNet18 的残差结构在训练时更省资源。两者的早停轮数不同，训练耗时不能当成单轮吞吐的严格对照。
- **影响**：部署选择取决于瓶颈在训练资源还是在强制推理时延；本报告的 GPU 延迟不外推到 CPU 或边缘设备。

### 11.2 精度与效率的权衡

ResNet18 以约 0.36 个百分点的总体准确率点估计优势，换取更低的训练耗时和峰值显存，但测试 Macro-F1 点估计低 0.0432，GPU 单图推理也更慢。VGG11-BN 参数量更少、GPU 推理更快，但训练耗时约为 ResNet18 的 1.77 倍、训练峰值显存约为 5.5 倍。若设备固定为 GPU 且推理吞吐是瓶颈，VGG11-BN 的延迟优势值得关注；若训练算力受限或更重视总体准确率，ResNet18 更合适。

### 11.3 选型建议

| 场景 | 推荐 | 理由 |
|---|---|---|
| 重视类别等权表现/少数类覆盖 | VGG11-BN | 测试 Macro-F1 0.7506，逐类 Recall 平均 0.8266，高于 ResNet18 |
| 重视总体准确率与训练资源 | ResNet18 | 测试 Accuracy 82.48% 略高，训练耗时和峰值显存更低 |
| 固定 GPU、单图延迟敏感 | VGG11-BN | 本机 GPU 单图 FP32 延迟 2.83 ms，低于 ResNet18 的 4.62 ms |
| 重视随机种子稳定性 | ResNet18 | 三种子验证 Macro-F1 标准差 0.0150，低于 VGG11-BN 的 0.0493 |

> 注：上表的精度与稳定性判断依据点估计、验证集三种子与单次测试；测试集模型差异的 95% 区间包含 0（8.5 节），部署前应补充独立验证。

---

## 12 局限性与结论

### 12.1 数据层面

- 单一公开数据源、8 类、9,134 张裁剪图，规模有限，结论对其他木材品类、拍摄条件和缺陷定义的泛化性未验证；
- 测试集中 Knot missing、Quartzity、Marrow 的支持数分别只有 17、15、30 张，单样本波动即显著影响指标，置信区间较宽；
- 裁剪规则固定为 20% 上下文，复合缺陷可能被裁掉关键部分，是 Knot with crack 混淆的主要原因之一；
- 抽检记录中仍有 7 张原标注语义需原标注方确认、7 张极小框放大后难辨；这些问题未改变 `dataset-v1` 冻结状态，但构成标签噪声风险。
- 本项目使用的 8 类 YOLO 子集不含 Zenodo 原始记录的 blue stain 与 overgrown 两类；平台导出页、10 类到 8 类的筛选过程和子集来源仍由数据负责人归档复核；
- 来源组按文件名前四位构造，尚未与木材实物来源做独立对照；该规则是泄漏控制论证的前提，需保留原始命名和复核记录。

### 12.2 实验层面

- 最终测试各执行一次，未做测试集重复评估；8.5 节的区间仅基于冻结预测的事后重采样，且差异区间跨 0；
- 迁移前团队已查看旧 PyTorch 版本在同一测试划分上的结果；PaddlePaddle 的配置只按验证集选择，最终测试执行了单次评估，但历史暴露仍是不可完全消除的方法学限制；
- 两个模型的数据、类别映射和初始化政策一致，但训练增强的饱和度抖动不同（ResNet18 0.1、VGG11-BN 0.05），因此不能把全部差异严格归因于网络结构；
- 两模型冻结配置同时改变了损失加权与优化器设置（VGG11-BN 为 AdamW + 加权 CE，ResNet18 为 SGD 0.05 + 非加权 CE）；在同为 SGD 0.05 + 非加权 CE 的验证集对照中，VGG11-BN 的 `vgg_t05_unweighted_ce` 与 ResNet18 的 `d_r18_unweighted_ce` 的 Macro-F1 分别为 0.7334 和 0.7448，说明最终配置差异不能直接归因于网络结构；
- VGG11-BN 的最终配置同时改变优化器和学习率，无法单独分离 AdamW 的贡献；
- VGG11-BN 的三种子验证 Macro-F1 标准差为 0.0493，单次选型结果高于种子均值，稳定性弱于 ResNet18；
- 实验矩阵第 18 个 VGG11-BN 无增强配置仅登记、未训练；课程要求的 15 组受控调参已完成，但矩阵未全部执行。

### 12.3 结论

1. 按来源组重新划分数据消除了连续帧泄漏：原始划分中 80 个来源组跨训练+验证、77 个横跨三个集合；冻结划分的跨集合来源组为 0。所有正式指标来自 `dataset-v1`。
2. VGG11-BN 与 ResNet18 均在 PaddlePaddle 3.3.0 中从零独立完成八分类。测试集上 ResNet18 的总体准确率点估计略高（82.48% 对 82.12%），VGG11-BN 的 Macro-F1（0.7506 对 0.7074）与类别平均召回点估计更高；但 8.5 节按来源组重采样得到的差异 95% 区间均包含 0，本测试集尚不能支持显著优势的结论。
3. 两模型的效率各有优势：ResNet18 训练更快、峰值显存更低；VGG11-BN 参数量更少、本机 GPU 单图推理更快。选型应依据部署目标，而非单一准确率。
4. 类别不平衡和少数类样本不足是主要误差来源；Knot missing 在 ResNet18 上仅 4/17 正确，在 VGG11-BN 上为 14/17，但 VGG11-BN 也把 20 张 Dead knot 判为 Knot missing。类别加权不是普遍有效策略，需要按模型做受控实验。
5. 项目完成了 2 组基线、15 组受控调参、每模型 3 个种子复验、冻结后单次测试、14 张正式图表与深入分析，并补充了基于冻结预测的置信区间与配对 McNemar 检验；所有正式数字都由 PaddlePaddle 记录、冻结记录和成员审计核对。

---

## 13 复现说明与代码来源

### 13.1 目录结构

```text
dataset/                      原始数据（本地，不入库）
processed/dataset-v1/         冻结分类数据集、manifest 与校验和（本地，不入库）
src/wood_defect/              数据处理、Paddle 模型与训练管线
scripts/                      Paddle 训练、评测、冻结、审计与图表脚本
configs/                      实验配置与计划矩阵
experiments_paddle/           Paddle 正式实验、冻结记录、测试预测和分析表
docs/                         数据说明、引用、审计验收与课程报告
```

旧 PyTorch 的 `runs/`、`experiments/`、`analysis/` 与 `docs/legacy/pytorch_report_v0.9.md` 保留作迁移前历史记录，不参与正式评分口径。正式数据、配置和结果以 `experiments_paddle/` 为准。

### 13.2 环境

正式训练环境为 Windows、Python 3.11、PaddlePaddle 3.3.0（GPU）、CUDA 11.8、NVIDIA GeForce RTX 4060 Laptop GPU，训练使用 AMP O1。依赖锁定见 `requirements-paddle-gpu.txt`、`requirements-paddle-analysis.txt` 和 `pyproject.toml`；数据与 Paddle 模型实现位于 `src/wood_defect/`。正式权重为 Paddle 原生 `.pdparams`，通过 Git LFS 存储。

### 13.3 复现命令

在仓库根目录执行。原始数据置于本地 `dataset/`；已有冻结数据时只运行 `check`，不要覆盖已用于训练的 `processed/dataset-v1`：

```powershell
$env:PYTHONPATH = "src"
python -m wood_defect.data check --raw-dir dataset --out-dir processed/dataset-v1
```

Paddle 训练与复现入口（完整说明见根目录 `README.md`）：

```powershell
& $py scripts/train_paddle.py --list
& $py scripts/train_paddle.py --experiment resnet18_baseline --smoke
& $py scripts/run_paddle_experiments.py --stage baselines
& $py scripts/run_paddle_experiments.py --stage matrix
& $py scripts/run_paddle_experiments.py --stage repeats
& $py scripts/evaluate_paddle.py freeze
& $py scripts/evaluate_paddle.py test
```

其中 `$py` 指向已安装 PaddlePaddle 3.3.0 的 Python 解释器。`run_paddle_experiments.py` 的参数与目录复用规则、冻结和测试的隔离要求、以及恢复训练说明以 `README.md` 为准。分析导出与验收：

```powershell
python scripts/export_paddle_analysis.py --final --output experiments_paddle/analysis_tables
python scripts/audit_member_d.py
python scripts/build_paddle_figures.py --output artifacts/paddle_figures_reproduced
python scripts/audit_member_e.py
python scripts/audit_report.py
python scripts/analyze_report_uncertainty.py --iterations 20000 --seed 20261215
```

`build_paddle_figures.py` 可从已发布的测试记录生成 14 张报告图；若本机无法运行 GPU Grad-CAM，可按 README 的说明使用 `--reuse-heatmaps experiments_paddle/figures` 复用已发布热图并校验样本与预测。`analyze_report_uncertainty.py` 只读取冻结的逐张测试预测，输出 `experiments_paddle/analysis_tables/report_uncertainty.json`，不重新训练或执行正式测试。

### 13.4 数据与代码来源

- **数据集**：Kodytek P, Bodzas A, Bilik P. Supporting data for Deep Learning and Machine Vision based approaches for automated wood defect detection and quality control[DB/OL]. Zenodo, 2021. DOI: 10.5281/zenodo.4694695 [2]；论文见 [1]。原始记录覆盖 10 类；本项目使用不含 blue stain 与 overgrown 的 8 类子集 YOLO 导出（3,612 张图、9,211 框），并对标注框执行裁剪与按来源组重新划分（属修改）；子集导出页与来源复核由数据负责人归档，署名与许可声明见 2.4 节。
- **开源框架与依赖**：PaddlePaddle 3.3.0（Apache-2.0）[7]；NumPy 2.4.6、Pillow 12.2.0、pytest 9.1.1、Matplotlib 3.11、pandas 3.0。旧 PyTorch 2.11.0 / torchvision 0.26.0 仅用于迁移前探索 [9]。完整版本与许可证见 `docs/references.md`。
- **方法来源**：VGG [3]、Batch Normalization [4]、ResNet [5]、Grad-CAM [6]；YOLO 标注格式按 Ultralytics 规范解析（`class cx cy w h`，归一化坐标）[8]。
- **AIStudio 项目**：项目说明、数据来源与许可证、预处理脚本、冻结 manifest 与划分说明（由数据负责人随数据包提供）、训练与图表脚本、实验台账、最终结果表、14 张图表与报告入口已按发布清单整理，具体发布记录与同任务检查见 `docs/aistudio.md`；访问链接随课程提交邮件提供。

### 13.5 冻结与验收证据

- `dataset-v1`：2026-11-26 冻结，commit `8c67546`，manifest 共 9,134 条裁剪记录，校验和保存在 `processed/dataset-v1/checksums.sha256`。
- 冻结记录：`experiments_paddle/final_freeze.json`，SHA-256 `a750b7d84a712c20cdc444e2f0000d2cd63950e8ae8996bbfcac1c5ad6b47ea8`；ResNet18 权重 SHA-256 `4bff409cc2659aae0d187890384ad8492a934b6fa54179f5ed5cd557d11035f6`，VGG11-BN 权重 SHA-256 `b4b07b81fe8be31969ef2bd29664df3a4edbf53e45ddbb584f6f3122f6bb7f6b`。
- 最终测试：`experiments_paddle/final_test/attempt.json` 记录 `status=completed` 与冻结记录哈希；两个模型各 1,370 条逐张预测。
- 补充统计：`scripts/analyze_report_uncertainty.py` 基于 1,370 条冻结预测生成 `experiments_paddle/analysis_tables/report_uncertainty.json`（20,000 次重采样，随机种子 20261215）；该分析不参与模型选择，结果见 8.5 节。
- 成员 D 于 2026-12-12 完成只读实验审计，确认数据检查、台账、权重哈希、冻结记录和测试结果一致；成员 E 于 2026-12-12 完成 160 张抽检、14 张图的编号/引用/类别名称/数值验收；详见 `docs/experiment_audit.md` 和 `docs/member_e_acceptance.md`。最终报告图号沿用源文件编号，与 E 的验收口径一致；报告与冻结结果的自动一致性检查由 `scripts/audit_report.py` 完成。

---

## 参考文献

[1] Kodytek P, Bodzas A, Bilik P. A large-scale image dataset of wood surface defects for automated vision-based quality control processes[J]. F1000Research, 2022, 10: 581. DOI: 10.12688/f1000research.52903.2.

[2] Kodytek P, Bodzas A, Bilik P. Supporting data for Deep Learning and Machine Vision based approaches for automated wood defect detection and quality control[DB/OL]. Zenodo, 2021. DOI: 10.5281/zenodo.4694695. 许可证：CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）.

[3] Simonyan K, Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition[C]//International Conference on Learning Representations (ICLR). 2015. arXiv:1409.1556.

[4] Ioffe S, Szegedy C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift[C]//International Conference on Machine Learning (ICML). 2015. arXiv:1502.03167.

[5] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778. arXiv:1512.03385.

[6] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization[C]//IEEE International Conference on Computer Vision (ICCV). 2017: 618-626. arXiv:1610.02391.

[7] PaddlePaddle Contributors. PaddlePaddle: PArallel Distributed Deep LEarning[CP/OL]. Version 3.3.0. https://github.com/PaddlePaddle/Paddle. 许可证：Apache-2.0.

[8] Ultralytics. YOLO 目标检测标注格式说明（`class cx cy w h`，归一化坐标）[EB/OL]. https://docs.ultralytics.com/.

[9] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]//Advances in Neural Information Processing Systems (NeurIPS). 2019. arXiv:1912.01703.

---

## 附录 A 图表索引

报告图号沿用 `experiments_paddle/figures/` 源文件编号，并与成员 E 分析章节的图号一致；报告中的引用均使用同一编号。

| 图号 | 内容 | 所在节 | 源文件 |
|---|---|---|---|
| 图 1 | 八类分布与三集合分布 | 2.2 | `fig01_class_distribution.png` |
| 图 2 | VGG11-BN 训练/验证曲线 | 7.4 | `fig02_vgg_curves.png` |
| 图 3 | ResNet18 训练/验证曲线 | 7.5 | `fig03_resnet_curves.png` |
| 图 4 | 两模型验证集对照 | 7.7 | `fig04_validation_comparison.png` |
| 图 5 | 最终测试对比 | 8.1 | `fig05_final_test_comparison.png` |
| 图 6 | 多种子均值±标准差 | 7.6 | `fig06_seed_variance.png` |
| 图 7 | ResNet18 调参敏感性 | 7.3 | `fig07_resnet_sensitivity.png` |
| 图 8 | VGG11-BN 调参敏感性 | 7.3 | `fig08_vgg_sensitivity.png` |
| 图 9 | 混淆矩阵 | 9.1 | `fig09_confusion_matrix.png` |
| 图 10 | 每类 P/R/F1 | 8.3 | `fig10_per_class_metrics.png` |
| 图 11 | 效率对比 | 11.1 | `fig11_efficiency.png` |
| 图 12 | Grad-CAM 对比 | 10.2 | `fig12_gradcam.png` |
| 图 13 | 代表性错误样本 | 10.3 | `fig13_error_cases.png` |
| 图 14 | 原始划分与来源组划分的泄漏对比 | 4.3 | `fig14_source_group_overlap.png` |

## 附录 B 实验台账字段

`experiments_paddle/experiment_registry.csv` 的字段包括：`experiment_id, framework, framework_version, device_name, cuda_version, git_commit, source_sha256, config_sha256, seed, best_epoch, last_epoch, stop_reason, validation_accuracy, validation_macro_f1, parameter_count, training_seconds, peak_gpu_memory_mib, best_checkpoint_sha256, test_status, model, factor, counts_toward_15, config, history, result, checkpoint`。

台账共 17 条已完成记录（2 个基线 + 15 组受控调参）；`counts_toward_15=1` 的 15 条为受控调参，两个基线 `counts_toward_15=0`，三种子复验单独存放于 `experiments_paddle/seed_repeats/`。实验矩阵还列出 1 个未训练的计划配置 `vgg_t06_no_augmentation`，不纳入完成数。

## 附录 C 团队分工

| 成员 | 角色 | 主责交付物 | 主要复核人 |
|---|---|---|---|
| A 王锴霖 | 数据工程 | 数据审计、来源组划分、分类裁剪与质量控制、`dataset-v1` 冻结 | D、E |
| B 王泰 | VGG11-BN 模型 | VGG11-BN 结构、基线与受控实验、第 5 章相关数值 | D |
| C 闵世宇 | ResNet18 模型 | ResNet18 结构、基线与受控实验、第 6 章相关数值 | D |
| D 刘玮丞 | 训练工程 | Paddle 训练与评测框架、实验台账、最终测试、冻结记录与复现验收 | F |
| E 张茜 | 数据分析 | 14 张图表、分析章节初稿、抽检与图表编号/数值验收 | B、C |
| F 刘毅 | 项目协调与文档 | 教师规则记录、课程报告、引用清单、AIStudio 整理与最终提交 | 全体 |

各成员另设备份职责，并在最终验收中签字确认；成员分工与任务书以 `openspec/changes/add-wood-defect-classification/team-division.md` 和六份个人任务书为准。

---

*本报告为 2026-12-15 v1.0（PaddlePaddle 正式实验版）。正式数字来自 `experiments_paddle/` 的冻结数据、冻结配置与单次测试记录；旧 PyTorch 结果仅作为迁移前历史存档。*
