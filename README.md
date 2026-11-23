# 木材表面缺陷分类

基于经典卷积神经网络完成木材表面缺陷八分类的课程项目。项目使用与板面缺陷对应的图像裁剪样本，分别独立训练和评估 VGG11-BN 与 ResNet18。

## 当前状态

项目已完成 OpenSpec 规划并发布 `dataset-v1`。VGG11-BN 与 ResNet18 均有独立模型和冒烟验证入口。

规划入口：

- [提案](openspec/changes/add-wood-defect-classification/proposal.md)
- [设计](openspec/changes/add-wood-defect-classification/design.md)
- [规格](openspec/changes/add-wood-defect-classification/specs)
- [任务](openspec/changes/add-wood-defect-classification/tasks.md)
- [六人分工](openspec/changes/add-wood-defect-classification/team-division.md)

VGG11-BN 实现入口：

- [模型使用说明](docs/vgg11_bn.md)
- [独立实现 change](openspec/changes/build-vgg11-bn-network)
- 模型代码：`src/wood_defect/models/`
- 自动化测试：`tests/test_vgg11_bn.py`
- GPU 冒烟脚本：`scripts/vgg_smoke_test.py`

### ResNet18 基线

在已安装项目依赖的 CUDA 环境中，从仓库根目录运行：

```powershell
python scripts/resnet_smoke_test.py --device cuda
python scripts/train_classifier.py --config configs/resnet18_baseline.json
python scripts/profile_classifier.py runs/resnet18_baseline
```

基线仅训练和验证 `dataset-v1`。来源组与类别映射在训练前检查，验证集 Macro-F1 用于选择最佳检查点和早停。默认结果目录 `runs/resnet18_baseline/` 保存配置、逐轮指标、曲线、最佳与最后检查点、最佳轮每类指标以及单张验证图推理耗时。重新运行时用 `--output` 指定新目录，保留原始记录。

用同一训练配置复跑 VGG11-BN 并生成基线对比表：

```powershell
python scripts/train_classifier.py --config configs/resnet18_baseline.json --model-config configs/vgg11_bn.json --experiment-id vgg11_bn_baseline_local
python scripts/profile_classifier.py runs/vgg11_bn_baseline_local
python scripts/compare_baselines.py runs/vgg11_bn_baseline_local runs/resnet18_baseline --output runs/baseline_comparison
```

对比脚本核对两个运行的训练参数、数据文件校验和、初始化方式和硬件，并输出对比表、两条逐轮曲线的数据以及每类验证指标。

### ResNet18 受控实验和多种子复验

```powershell
python scripts/run_resnet_experiments.py
python scripts/repeat_resnet_best.py
python scripts/prepare_resnet_handoff.py
```

第一条命令根据已完成的基线配置运行 8 组实验，逐组更新 `runs/resnet18_experiments/experiment_registry.csv`。第二条命令在基线与 8 组实验中按验证 Macro-F1 选配置，使用三个独立种子复验，并在 `runs/resnet18_seed_repeats/seed_summary.json` 保存均值和样本标准差。第三条命令核对各轮记录和检查点，并将验证集预测、混淆矩阵、代表性错误和交接索引写入 `runs/member_c_handoff/`。这些步骤只读取训练和验证图像。

### 成员 C 的验证结果

| 运行 | 验证准确率 | 验证 Macro-F1 |
|---|---:|---:|
| ResNet18 基线 | 69.97% | 0.6014 |
| SiLU，受控实验的最优配置 | 80.97% | 0.7337 |
| SiLU，三种子复验均值 ± 样本标准差 | 81.96% ± 0.50 个百分点 | 0.7289 ± 0.0074 |

- [基线对比](runs/baseline_comparison/baseline_comparison.csv)，VGG11-BN 为本机复跑，待成员 B 复核。
- [8 组实验台账](runs/resnet18_experiments/experiment_registry.csv)与[三种子汇总](runs/resnet18_seed_repeats/seed_summary.json)。
- [交接索引](runs/member_c_handoff/handoff_summary.json)与[运行证据表](runs/member_c_handoff/member_d_experiment_evidence.csv)。

已发布的记录使用原始 `runs/` 路径。重新训练或导出时指定新输出目录来保留这些记录。模型检查点使用 Git LFS 保存。测试集仍由组内统一冻结配置后评估。

## 数据说明

原始数据位于本地 `dataset/`，包含 3612 张木板图像、8 类缺陷和 9211 个 YOLO 标注框，许可证为 CC BY 4.0。

原始数据不提交到 Git，打开项目后需另行放置。处理后的分类裁剪数据集已提交到 `processed/dataset-v1/`，包含 9134 张 224×224 裁剪图与完整追溯清单（manifest、来源组划分、类别统计、无效框记录）。处理脚本按 OpenSpec 规格可从原始数据重新生成相同结果，运行说明见 `docs/data_pipeline.md`。

## 项目约束

- VGG11-BN 与 ResNet18 均独立完成同一个八分类任务；
- 两个模型使用相同的数据划分、类别映射和初始化政策；
- 按文件名前四位划分木材来源组，避免连续帧泄漏；
- 至少完成 15 组可复现的受控实验；
- 最终测试集只在模型配置冻结后评估。

## 目录

```text
dataset/               本地原始数据，不纳入 Git
processed/dataset-v1/  处理后的分类数据集（已提交）
docs/                  数据流水线与交接说明
openspec/              变更提案、规格、设计、任务和分工
src/                   模型与数据处理代码
README.md              项目入口
```
