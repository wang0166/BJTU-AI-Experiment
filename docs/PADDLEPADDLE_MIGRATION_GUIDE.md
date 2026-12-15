# 木材缺陷分类项目 PaddlePaddle 迁移说明

> 状态更新（2026-12-15）：本迁移已完成。两套模型、正式调参、三种子复验、冻结测试、图表和课程报告均已在 PaddlePaddle 3.3.0 中完成或按 Paddle 正式结果重写；正式记录见 `experiments_paddle/`。教师版课程报告见 [专题研究报告_木材表面缺陷八分类.docx](report/专题研究报告_木材表面缺陷八分类.docx)，内部完整技术报告见 [report.md](report/report.md)。本文保留为迁移方案、验收清单与历史依据。
>
> 编写日期：2026-12-05。本文保留迁移方案及其验收顺序。
>
> 适用范围：VGG11-BN、ResNet18、训练/验证/测试、实验记录、分析图表和课程报告

## 1. 结论先行

当前项目使用的是 **PyTorch + torchvision**，不满足老师新提出的“使用百度 PaddlePaddle 深度学习框架”要求。

本次工作不能只把接口名称从 PyTorch 改成 PaddlePaddle，也不能把现有 `.pt` 权重直接作为最终成果。正确做法是：

1. 保留已经冻结的数据集、分组划分、类别映射和清洗结果；
2. 用 PaddlePaddle 重写模型、数据加载、训练、验证、测试和模型保存链路；
3. 把已有 PyTorch 调参结论当作 PaddlePaddle 调参的起点，而不是最终证据；
4. 使用 PaddlePaddle 从头重新训练正式模型，重新生成验证结果、最终测试结果、权重和图表；
5. 更新 README、课程报告、参考文献、实验登记表和冻结记录，使最终提交物只把 PaddlePaddle 结果列为正式结果。

因此，**数据不用重新清洗，正式权重和正式实验结果需要重新训练**。如确有需要，可以转换 PyTorch 权重做一次跨框架输出一致性检查，但转换权重不能替代 PaddlePaddle 的正式训练，也不能把原 PyTorch 训练描述成 PaddlePaddle 训练。

## 2. 当前项目基线

### 2.1 当前框架

- 项目依赖包含 `torch` 和 `torchvision`；
- VGG11-BN 基于 `torchvision.models.vgg11_bn`；
- 数据加载、数据增强、损失函数、优化器、AMP、检查点和测试均使用 PyTorch API；
- 当前 `.pt` 权重及其优化器、学习率调度器、混合精度状态均属于 PyTorch 格式。

### 2.2 已完成且可以保留的资产

- 已清洗并冻结的数据集 `processed/dataset-v1`；
- 9,134 张有效裁剪图像；
- train / valid / test 数量分别为 6,319 / 1,445 / 1,370；
- 按原始木板分组的 57 / 12 / 12 组划分；
- 8 类类别映射、manifest、文件校验和与冻结记录；
- 当前实验配置的设计思路、超参数范围和失败/成功经验；
- 读取 CSV/JSON 结果的通用绘图逻辑与报告结构。

### 2.3 只能作为历史参考的 PyTorch 结果

已有 VGG11-BN 调参结果可以帮助缩小 PaddlePaddle 搜索范围，例如当前最好的 PyTorch 验证结果约为：

- 非加权交叉熵：Accuracy 84.15%，Macro-F1 75.89%；
- AdamW：Accuracy 82.77%，Macro-F1 74.23%；
- 加权交叉熵基线：Accuracy 81.38%，Macro-F1 73.59%。

远程主分支还记录了 PyTorch 最终测试结果和分析图表。这些数字应保留为迁移前历史记录，但不能直接写成 PaddlePaddle 的最终结果。两个框架的初始化、算子实现、BatchNorm 数值行为、优化器细节和随机性并不完全相同，即使超参数一致，结果也不会保证一致。

## 3. 迁移范围

### 3.1 必须迁移的代码

| 模块 | 当前实现 | PaddlePaddle 目标实现 | 验收重点 |
|---|---|---|---|
| 模型基类 | `torch.nn.Module` | `paddle.nn.Layer` | 前向输出为 `[N, 8]` |
| VGG11-BN | torchvision 模型/改造头 | 显式 Paddle 网络结构 | 层序列、GAP、Dropout、参数量一致 |
| ResNet18 | torchvision 模型 | Paddle 原生或显式实现 | BasicBlock 和分类头一致 |
| 数据集 | `torch.utils.data.Dataset` | `paddle.io.Dataset` | 样本路径、标签和顺序正确 |
| 数据加载 | PyTorch DataLoader | `paddle.io.DataLoader` | shuffle、batch、worker、drop_last 一致 |
| 数据增强 | torchvision transforms | `paddle.vision.transforms` 或自定义变换 | 尺寸、归一化和增强概率一致 |
| 损失函数 | PyTorch CrossEntropyLoss | `paddle.nn.CrossEntropyLoss` | 类别权重、label smoothing 行为核对 |
| SGD | `torch.optim.SGD` | `paddle.optimizer.Momentum` | momentum、weight decay 语义核对 |
| AdamW | `torch.optim.AdamW` | `paddle.optimizer.AdamW` | 参数组与 weight decay 核对 |
| 学习率 | PyTorch scheduler | Paddle LR scheduler | warmup 与 cosine 的逐步变化一致 |
| 混合精度 | torch AMP / GradScaler | `paddle.amp.auto_cast` / `GradScaler` | O1、loss scaling、溢出处理 |
| 检查点 | `torch.save/load` | `paddle.save/load` | 模型、优化器、epoch、最佳指标可恢复 |
| 推理模式 | `train/eval/no_grad` | Paddle 对应接口 | BN/Dropout 状态正确 |
| 指标 | PyTorch/NumPy | 建议保留独立 NumPy 实现 | Accuracy、Macro-F1 口径完全不变 |

建议不要机械调用框架自带的 VGG11 后再随意替换末层。项目当前 VGG11-BN 使用了自定义的 `GAP → Dropout → Linear(512, 8)` 分类头，最好显式定义完整网络，以保证结构、参数量和报告描述一致。ResNet18 也应固定 BasicBlock、下采样和分类头定义，避免版本差异。

### 3.2 必须更新的项目文件

- `pyproject.toml`、`requirements.txt`：改为明确、可复现的 PaddlePaddle 版本；
- `src/wood_defect/models/`：新增或替换 Paddle 模型实现；
- `src/wood_defect/training/`：迁移数据、训练循环、验证、指标、检查点；
- `scripts/train_vgg_experiment.py` 及 ResNet、评估、测速、Grad-CAM 脚本；
- `configs/experiments/`：记录 `framework`、`framework_version`、设备和随机种子；
- `tests/`：全部切换到 PaddlePaddle 正式链路；
- `README.md`、`docs/vgg11_bn.md`、`docs/references.md`、课程报告和 OpenSpec 任务；
- 实验登记表、最终冻结记录、模型哈希与结果摘要。

### 3.3 不需要重做的部分

- 原始数据、清洗后的图像和类别定义；
- 固定的 train / valid / test manifest；
- 分组防泄漏策略；
- 实验输出的 CSV/JSON 字段设计；
- 只读取结果文件、不导入 PyTorch 模型的绘图代码。

## 4. 权重处理原则

### 4.1 为什么现有权重不能直接用

PyTorch `.pt` 与 PaddlePaddle `.pdparams` 的序列化格式、参数命名和部分张量排列规则不同。即使完成参数映射，也只能说明“把某个 PyTorch 模型的参数搬到了 Paddle 模型”，不能说明该模型是在 PaddlePaddle 中训练的。

优化器、学习率调度器和 GradScaler 状态不应跨框架迁移；正式训练必须从 PaddlePaddle 原生状态开始。

### 4.2 允许的可选用途

转换权重仅可用于迁移验证：

1. 构造结构严格一致的 PyTorch 与 Paddle 模型；
2. 映射卷积、全连接和 BatchNorm 参数；
3. 对同一批固定输入比较两边 logits；
4. 把最大绝对误差记录到迁移测试报告；
5. 验证完成后，不把转换权重作为最终提交权重。

本项目时间紧，转换权重不是必须项。优先级应低于 Paddle 原生训练链路、实验复跑和报告更新。

## 5. 推荐迁移策略

### 5.1 先并行保留，验收后切换

第一阶段不要直接删除 PyTorch 实现。建议保留原实现作为只读历史基线，同时新增 Paddle 正式链路和独立结果目录，例如：

```text
src/wood_defect/
  models/                 # 最终只暴露 Paddle 正式模型
  training/               # Paddle 正式训练链路
experiments_paddle/       # 新实验，不覆盖 PyTorch 历史结果
legacy/pytorch/           # 可选：迁移完成后归档旧实现
```

迁移通过全部验收后，README 和默认命令切换到 PaddlePaddle。PyTorch 内容若保留，只能标记为“迁移前探索记录”，不能与正式 Paddle 结果混用。

### 5.2 先追求实验口径一致，再追求数值接近

迁移时固定以下条件：

- 使用同一份冻结 manifest 和类别映射；
- 图像使用相同 RGB 读取、尺寸、均值/标准差和增强概率；
- VGG11-BN 结构固定为 `64-M-128-M-256-256-M-512-512-M-512-512-M`，每个卷积后为 BN + ReLU；
- 分类头固定为 GAP、Dropout、8 类全连接；
- 早停和最佳权重选择仅依据验证集 Macro-F1；
- 保持原 batch size、epoch 上限、warmup、cosine、损失函数和种子策略；
- 在实验登记中记录 Paddle 版本、CUDA 版本、GPU、Git commit 和配置哈希。

跨框架结果不要求逐位相同。验收目标是实验条件和指标口径可解释、可复现，而不是强行让 Paddle 复刻 PyTorch 的每个小数。

## 6. 分阶段执行计划

### 阶段 0：确认要求并保护现场

1. 把老师关于 PaddlePaddle 的要求、确认日期和原始证据补到 `docs/teacher_requirements.md`；
2. 在真正改代码前同步远程 `main`，因为当前本地分支落后远程主分支；
3. 新建迁移变更和工作分支，例如 `migrate-training-to-paddlepaddle`；
4. 冻结现有 PyTorch 结果目录和哈希，禁止覆盖。

### 阶段 1：环境可用性验证

1. 按官方安装页选择与本机 Python、CUDA 和 GPU 匹配的 PaddlePaddle 版本；
2. 执行 `paddle.utils.run_check()`；
3. 检查 `paddle.device.is_compiled_with_cuda()`、可见 GPU 和一次小矩阵运算；
4. 在项目环境文件中锁定实际验证过的版本，不能仅写宽泛的最低版本。

截至本文编写时，PaddlePaddle 官方 Windows 安装页展示 3.3.0，并分别提供 CUDA 11.8、12.6、12.9 的 GPU 安装源。实际实施时必须根据本机驱动重新核对，不能直接复制某个安装命令。

### 阶段 2：数据链路等价性

1. 分别读取 train、valid、test 的首批样本；
2. 核对路径、标签、类别计数、图像通道顺序和张量形状；
3. 关闭随机增强后，对固定图像比较预处理结果；
4. 检查训练增强只作用于训练集；
5. 保证 valid/test 不 shuffle、不使用随机增强。

### 阶段 3：模型等价性

1. 实现 VGG11-BN 和 ResNet18；
2. 用随机输入验证输出为 `[batch_size, 8]`；
3. 核对 VGG11-BN 参数量应接近当前约 9.23M，ResNet18 接近约 11.18M；
4. 测试 `train()` / `eval()` 下 BN 和 Dropout 行为；
5. 完成 `.pdparams` 保存、加载和推理一致性测试。

### 阶段 4：训练引擎等价性

1. 实现前向、损失、反向、优化器更新和梯度清零；
2. 实现 warmup + cosine 学习率；
3. 接入 Paddle AMP，初始使用较稳妥的 O1；
4. 实现验证 Macro-F1 早停和最佳权重保存；
5. 实现中断恢复，但只恢复 Paddle 原生检查点；
6. 保持原 JSON/CSV 结果字段，新增框架和版本元数据。

### 阶段 5：最小冒烟与基线训练

按以下顺序运行：

1. 8～16 个样本过拟合测试；
2. 单 batch 前向/反向；
3. 一个 epoch 的小数据冒烟；
4. 完整 VGG11-BN 基线；
5. 完整 ResNet18 基线。

任何一步出现 NaN、标签错位、指标异常或无法恢复检查点，都不进入下一步。

### 阶段 6：正式调参复跑

最稳妥的方案是把报告中计入“正式实验数”的全部实验用 PaddlePaddle 复跑。原有 15 组 PyTorch 实验不能继续作为 PaddlePaddle 实验计数。

VGG11-BN 的前 5 组可以直接从已有经验收缩为：

| 组 | 变量 | 建议 Paddle 起点 | 目的 |
|---|---|---|---|
| 1 | 损失函数 | 非加权 CE | 验证 PyTorch 最优趋势是否保留 |
| 2 | 损失函数 | 加权 CE | 观察长尾类别收益 |
| 3 | 优化器 | AdamW | 与 Momentum/SGD 比较 |
| 4 | 初始学习率 | 原基线附近较小值 | 避免直接重复明显不佳的大 LR |
| 5 | label smoothing | 0.1 | 核对泛化和少数类表现 |

每次只改变指定变量，其余配置保持不变。边训练边调的正确方式是：先跑一组，读取训练曲线和验证 Macro-F1，再决定下一组是否需要缩小学习率或调整策略；但不能根据 test 结果调参。

### 阶段 7：种子、冻结和最终测试

1. 用验证集选择 Paddle 最优配置；
2. 对最优配置运行规定的 3 个随机种子；
3. 冻结配置、代码 commit 和权重哈希；
4. 冻结后只运行一次 Paddle 最终测试；
5. 生成 `.pdparams` 正式权重、测试结果和测速结果。

这里有一个必须在报告中说明的方法学风险：团队已经看过同一 test 划分上的 PyTorch 最终结果。Paddle 迁移期间必须禁止使用这些 test 数字选择配置，只能依据 valid 选择。最好向老师确认是否继续沿用原 test 以保证跨框架可比性；若老师要求重新划分，应创建新的数据集版本并完整记录，不能悄悄更换划分。

### 阶段 8：分析和文档收尾

1. 用 Paddle 结果重新生成混淆矩阵、各类别指标、训练曲线、效率对比和 Grad-CAM；
2. 替换报告中所有 PyTorch 正式指标；
3. 更新框架说明、依赖、许可证和参考文献；
4. 检查图表、正文、摘要和结论中的数字完全一致；
5. 更新冻结记录、模型哈希和提交清单。

## 7. 建议排期（2026-12-05 至 2026-12-10）

| 日期 | 必须完成 |
|---|---|
| 12 月 5 日 | 老师要求留证；同步主分支；环境检查；数据/模型迁移骨架 |
| 12 月 6 日 | 训练引擎、单元测试、过拟合测试、双模型基线 |
| 12 月 7 日 | VGG 与 ResNet 正式调参批次；更新内部冻结计划 |
| 12 月 8 日 | 最优配置 3 种子、冻结、Paddle 最终测试 |
| 12 月 9 日 | 重生成 14 张图、报告数字、README、参考文献和复现说明 |
| 12 月 10 日 | 全量复现检查、AI Studio/目标环境验证、最终打包提交 |

这个排期非常紧。原“12 月 7 日冻结”计划已经被框架迁移实质性打破，应明确改版，而不是继续沿用旧冻结记录。团队可并行处理“框架代码”“实验运行”“图表报告”，但所有正式数字必须来自同一批 Paddle 实验登记表。

## 8. 验收清单

迁移只有同时满足以下条件才算完成：

- [ ] 老师的 PaddlePaddle 要求已留证并写入要求文档；
- [ ] `paddle.utils.run_check()` 成功，实际版本和设备已登记；
- [ ] 官方训练入口不再导入 `torch` 或 `torchvision`；
- [ ] 数据 manifest、类别映射、样本数量和分组划分未变；
- [ ] VGG11-BN、ResNet18 输出、参数量、保存/加载测试通过；
- [ ] 训练、验证、早停、AMP、恢复训练测试通过；
- [ ] 每个正式实验都记录配置、种子、commit、框架版本和设备；
- [ ] 报告要求的实验组均已由 PaddlePaddle 重新运行；
- [ ] 最优配置完成 3 种子验证；
- [ ] 最终权重为 Paddle 原生 `.pdparams`；
- [ ] 最终 test 在配置冻结后运行，且未用于调参；
- [ ] 所有图表和报告数字已从 Paddle 结果重新生成；
- [ ] README、环境文件、参考文献和复现命令均以 PaddlePaddle 为准；
- [ ] 旧 PyTorch 结果已清楚标注为迁移前历史记录。

## 9. 建议的最终交付物

```text
configs/experiments/                  # Paddle 正式实验配置
experiments_paddle/                   # 各组训练、验证、测试结果
models/*.pdparams                     # 最终 Paddle 权重
src/wood_defect/models/               # Paddle 模型
src/wood_defect/training/             # Paddle 训练链路
scripts/                              # Paddle 训练、评估、分析入口
tests/                                # Paddle 单元与集成测试
docs/PADDLEPADDLE_MIGRATION_GUIDE.md  # 本迁移说明
docs/teacher_requirements.md          # 老师要求及证据
README.md                             # Paddle 复现入口
```

## 10. 实施决策

建议采用以下最终决策，不再把“只重构不重训”作为候选方案：

- **数据**：原样复用，不重新清洗；
- **模型结构**：按现有 VGG11-BN/ResNet18 规格在 Paddle 中重建；
- **权重**：正式权重重新训练，旧 `.pt` 仅归档；
- **调参**：复用 PyTorch 经验缩小范围，但正式组数全部用 Paddle 复跑；
- **测试**：Paddle 配置冻结后再测，禁止用 test 选超参数；
- **报告**：以 Paddle 结果重生成，PyTorch 结果只作迁移历史说明；
- **迁移顺序**：环境 → 数据 → 模型 → 训练引擎 → 冒烟 → 正式实验 → 最终测试 → 图表报告。

## 11. 官方资料

- PaddlePaddle Windows PIP 安装：<https://www.paddlepaddle.org.cn/documentation/docs/zh/install/pip/windows-pip.html>
- Paddle AMP `auto_cast`：<https://www.paddlepaddle.org.cn/documentation/docs/zh/api/paddle/amp/auto_cast_cn.html>
- Paddle ResNet18 API：<https://www.paddlepaddle.org.cn/documentation/docs/zh/api/paddle/vision/models/resnet18_cn.html>

实施时应以实际锁定版本的官方文档为准，并在环境文件中记录精确版本。
