# 木材表面缺陷分类

## PaddlePaddle VGG 重训

VGG11-BN 已用 PaddlePaddle 3.3.0 从随机初始化重训。冻结数据集未变；第 33 轮早停，最佳第 23 轮验证 Accuracy **84.50%**、Macro-F1 **0.7483**。这些是验证集指标，Paddle 版本尚未做最终测试。权重、配置和训练历史见 [`experiments_paddle/vgg_t05_unweighted_ce/`](experiments_paddle/vgg_t05_unweighted_ce/)，实现见 [Paddle VGG 说明](docs/paddle_vgg11_bn.md)。

Windows GPU 环境使用 Python 3.11–3.13 和 `pip install -r requirements-paddle.txt`，先运行 `python -c "import paddle; paddle.utils.run_check()"`，再运行：

```powershell
python scripts/train_vgg_paddle.py --config configs/experiments/vgg_t05_unweighted_ce.json
```

迁移计划见 [PaddlePaddle 迁移说明](docs/PADDLEPADDLE_MIGRATION_GUIDE.md)。下方记录的两模型最终测试和课程报告来自**迁移前 PyTorch 实验**，不能当作 Paddle 测试结果。

基于两个经典卷积神经网络的木材表面缺陷八分类课程项目：VGG11-BN 与 ResNet18 在同一份冻结数据、同一类别映射、同一初始化政策下分别独立训练、调参与评估。

**迁移前 PyTorch 最终结果**（冻结测试集 1370 张 / 12 个来源组，配置冻结后单次评估）：

| 模型 | Accuracy | Macro-F1 | 参数量 | 训练耗时 | CPU 推理 |
|---|---:|---:|---:|---:|---:|
| VGG11-BN | **82.70%** | **0.7148** | 9.23 M | 29.6 min | 77.58 ms/张 |
| ResNet18 | 72.85% | 0.6040 | 11.18 M | 13.3 min | 22.38 ms/张 |

## 当前状态

已完成：数据冻结（`dataset-v1`，9134 张）、两模型独立基线、15 组唯一配置受控实验、三种子复验、最终测试与 14 张图表。报告见 [`docs/report/report.md`](docs/report/report.md)（v0.9 定稿候选）。

## 环境

Python 3.11+（数据处理）/ 3.14（分析）、PyTorch 2.11.0+cu128、torchvision 0.26.0，Windows + 8 GB 显存笔记本可跑通。

```powershell
pip install -r requirements.txt
```

依赖版本与许可证清单见 [`docs/references.md`](docs/references.md)。

## 数据

原始数据为公开的木材表面缺陷数据集（CC BY 4.0）的 8 类子集，3612 张图、9211 个 YOLO 标注框。出处、许可证与本项目的修改说明见 [`docs/references.md`](docs/references.md) 第 1 节。

原始数据不纳入 Git，需置于本地 `dataset/`。处理后的分类数据集已提交到 `processed/dataset-v1/`（9134 张 224×224 裁剪图 + 完整追溯清单），无需原始数据即可直接训练。

## 复现

数据处理（输入 `dataset/`，输出 `processed/dataset-v1/`）：

```powershell
$env:PYTHONPATH = "src"
python -m wood_defect.data audit
python -m wood_defect.data split
python -m wood_defect.data crop
python -m wood_defect.data check
python -m wood_defect.data stats
python -m wood_defect.data freeze
```

迁移前 PyTorch 训练与评估（示例：VGG11-BN 基线；其余实验换 `--config`）：

```powershell
python scripts/train_vgg_experiment.py --config configs/experiments/vgg_baseline.json
```

ResNet18 的训练与验证支持以下入口。复跑时使用新的输出目录，以保留原始结果。

```powershell
python scripts/resnet_smoke_test.py --device cuda
python scripts/train_classifier.py --config configs/resnet18_baseline.json --output runs/resnet18_baseline_replay
python scripts/profile_classifier.py runs/resnet18_baseline_replay
```

成员 C 的[8 组调参](runs/resnet18_experiments/experiment_registry.csv)、[三种子复验](runs/resnet18_seed_repeats/seed_summary.json)和[交接索引](runs/member_c_handoff/handoff_summary.json)记录的是训练、验证及验证集选型。正式测试见上方结果和[课程报告](docs/report/report.md)。

图表与数值表：

```powershell
cd analysis\scripts
python make_all.py            # FIG-01…FIG-11、FIG-14 共 12 张图与对应数值表
python fig12_gradcam.py       # FIG-12，需最终权重文件
python fig13_error_cases.py   # FIG-13，需测试集预测结果
```

单元测试：

```powershell
python -m pytest tests
```

## 目录

```text
dataset/               本地原始数据，不纳入 Git
processed/dataset-v1/  冻结的分类数据集（9134 张裁剪图与追溯清单）
configs/               模型与实验配置
experiments/           各次实验的配置、history 与结果
runs/                  成员 C 的基线、调参、复验和 Git LFS 检查点
analysis/              图表脚本、14 张图、数值表
src/wood_defect/       数据处理与模型代码
scripts/               训练与冒烟脚本
docs/                  报告、数据流水线、引用清单与提交文档
openspec/              变更提案、规格、设计、任务与六人分工
```

## 项目约束

- VGG11-BN 与 ResNet18 各自独立完成同一个八分类任务；
- 两模型共用同一份冻结数据、同一类别映射，且均从零训练；
- 按文件名前四位划分木材来源组，训练/验证/测试三集合组级互斥；
- 15 组唯一配置实验，同一配置的不同随机种子不计为新实验；
- 测试集只在配置冻结后评估一次。

## 已知限制

- 成员 C 的历史检查点通过 Git LFS 保存。若打包需要实际权重，先在本地克隆中运行 `git lfs pull`，并核对交付文件，避免把指针当作权重；
- FIG-12/FIG-13 依赖最终权重与预测结果文件，单独运行前需按实际位置配置输入目录；
- 少数类（Knot missing、Quartzity）测试支持数仅 15–17 张，单样本波动对指标影响明显。

完整讨论见报告第 12 章。
