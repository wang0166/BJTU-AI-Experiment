# 木材表面缺陷分类（PaddlePaddle）

本项目用 VGG11-BN（GAP 分类头）和 ResNet18 独立完成木材表面缺陷八分类。正式训练采用 PaddlePaddle，从随机初始化开始。

## 数据与结果

复用冻结的 `processed/dataset-v1/`，共 9,134 张 224×224 RGB 裁剪图。训练、验证和测试分别为 6,319 / 1,445 / 1,370 张，来自互斥的 57 / 12 / 12 个来源组。数据、manifest、类别映射和来源组划分保持原样。数据集需单独取得并放在上述路径；数据出处及许可证见 [引用清单](docs/references.md)。

Paddle 的正式记录写入 `experiments_paddle/`，包括原生 `.pdparams` 权重、`history.csv`、验证指标、实验台账、配置与校验和。正式数据以该目录为准。此前的 `runs/`、`experiments/`、`analysis/` 和 [PyTorch 报告存档](docs/legacy/pytorch_report_v0.9.md) 是迁移前探索记录。

已完成两套基线、15 组受控调参、每种模型 3 次种子复验，以及冻结后的单次测试。两种模型各评估同一批 1,370 张测试图。

| 模型 | 冻结配置 | 测试准确率 | 测试 Macro-F1 |
|---|---|---:|---:|
| ResNet18 | 非加权交叉熵 | 82.48% | 0.7074 |
| VGG11-BN | AdamW 0.001 | 82.12% | 0.7506 |

- [教师版课程报告（Word，旧模板）](docs/report/专题研究报告_木材表面缺陷八分类.docx)、[可编辑 Markdown](docs/report/专题研究报告_木材表面缺陷八分类.md)、[内部完整技术报告](docs/report/report.md)与[PaddlePaddle 技术摘要](docs/report/paddle_report.md)
- [调参台账](experiments_paddle/experiment_registry.csv)和[种子复验](experiments_paddle/seed_repeats)
- [18 组实验矩阵](experiments_paddle/experiment_matrix.csv)和[成员 D 审计与验收记录](docs/experiment_audit.md)
- [冻结记录](experiments_paddle/final_freeze.json)、[测试原始结果](experiments_paddle/final_test)及[正式图表](experiments_paddle/figures)
- [成员 E 图表分析](docs/report/member_e_analysis.md)及[抽检与图表验收](docs/member_e_acceptance.md)

正式实验的最佳权重和最后一轮权重通过 Git LFS 存储。克隆后可以运行 `git lfs pull --include="experiments_paddle/**/*.pdparams"` 下载模型文件。

网络较慢时，先跳过权重下载并只克隆 `main` 当前版本：

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone --depth 1 --single-branch --branch main https://github.com/wang0166/BJTU-AI-Experiment.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd BJTU-AI-Experiment
git lfs pull --include="experiments_paddle/d_r18_unweighted_ce/best.pdparams,experiments_paddle/vgg_t03_adamw/best.pdparams"
```

最后一条命令只下载两种最终模型的最佳权重；需要全部权重时再运行 `git lfs pull`。下载中断后可重新运行该命令获取缺失文件。仓库中的 `processed/dataset-v1/` 数据集需另行取得。

## 增强版识别

本机双击 [木材缺陷识别网页/Start.cmd](木材缺陷识别网页/Start.cmd) 可启动独立网页。默认选择 DINOv2（增强版融合模型），也可切换到 ResNet18。已裁好的局部图可以直接识别。整板照片可先点击「框选缺陷」，拖框圈住单处缺陷，确认预览再识别。前两名得分接近时会提示复核。

增强版是独立的迁移学习实验，使用 PyTorch 微调并导出 ONNX，在网页上用 CPU 运行。它沿用冻结数据划分，未替换原课程实验的 Paddle 权重、台账或报告。验证准确率 88.65%，全量测试准确率 86.50%。参见[训练与复现](docs/enhanced.md)、[验证集结果](experiments_enhanced/valid/comparison.md)、[测试集结果](experiments_enhanced/test/comparison.md)和[错分图集](experiments_enhanced/test/errors.html)。

## 单张图片试用

在仓库根目录安装 CPU 依赖后，可用正式冻结权重识别一张单缺陷裁剪图：

```powershell
python -m venv .venv-infer
& .\.venv-infer\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv-infer\Scripts\python.exe scripts/predict_image.py "processed/dataset-v1/test/101700000_0000_c1.jpg"
& .\.venv-infer\Scripts\python.exe scripts/predict_image.py "C:\path\to\your\crop.jpg" --model vgg11_bn
```

CPU 默认优先加载 `models/enhanced/`，增强版文件缺失或加载失败时回退至 ResNet18。用 `--model enhanced` 可明确要求增强版。用 `--model resnet18` 或 `--model vgg11_bn` 可运行旧模型。输出为概率最高的三个类别。请使用单个缺陷的 RGB 裁剪图，其他尺寸会缩放到 224×224。所有模型都需要 `processed/dataset-v1/class_mapping.json`。旧模型还需要 `experiments_paddle/*/best.pdparams`，可按上文运行 `git lfs pull` 下载。增强版 ONNX 文件在本地生成，未包含在旧模型的 LFS 发布中。

## Windows CUDA 环境

项目使用 Python 3.11、PaddlePaddle GPU 3.3.0 和 CUDA 11.8 软件源。创建专用环境后，在仓库根目录运行：

```powershell
python -m venv .venv-paddle
$py = ".\.venv-paddle\Scripts\python.exe"
& $py -m pip install -r requirements-paddle-gpu.txt
& $py -m unittest discover -s tests/paddle_native -v
& $py scripts/smoke_paddle.py
```

纯 CPU 环境可用 `requirements.txt` 进行数据、模型和检查点检查。Windows 安装细节见 [PaddlePaddle 官方说明](https://www.paddlepaddle.org.cn/documentation/docs/zh/install/pip/windows-pip.html)。

## 数据生成与冻结版检查

原始数据单独取得后放在 `dataset/`。首次生成新数据版本时，在仓库根目录依次运行：

```powershell
$env:PYTHONPATH = "src"
& $py -m wood_defect.data audit --raw-dir dataset --out-dir processed/dataset-v1
& $py -m wood_defect.data split --raw-dir dataset --out-dir processed/dataset-v1
& $py -m wood_defect.data crop --raw-dir dataset --out-dir processed/dataset-v1
& $py -m wood_defect.data check --raw-dir dataset --out-dir processed/dataset-v1
& $py -m wood_defect.data stats --raw-dir dataset --out-dir processed/dataset-v1
```

上述前 3 条会生成数据，只用于空白输出目录；已有冻结版时只运行 `check`，不要覆盖已训练所用的 `dataset-v1`。处理参数见 [数据流水线说明](docs/data_pipeline.md)。`check` 失败时停止训练。

## 从基线到正式实验

```powershell
& $py scripts/train_paddle.py --list
& $py scripts/train_paddle.py --experiment resnet18_baseline --smoke
& $py scripts/run_paddle_experiments.py --stage baselines
& $py scripts/run_paddle_experiments.py --stage matrix
& $py scripts/run_paddle_experiments.py --stage repeats
```

已发布的结果包含两套基线和 15 组调参；[实验矩阵](experiments_paddle/experiment_matrix.csv)另列一组未训练的 VGG 增强对照，不能计入完成数。用 `--family resnet18` 或 `--family vgg11_bn` 分开运行。Windows 的 Paddle DataLoader 使用单进程（`workers=0`），batch size 保持 64。使用原输出目录重新执行同一命令会复用已完成的结果，并尝试从最近一轮已保存的 Paddle 检查点恢复。使用验证 Macro-F1 早停和选型，正式配置只从训练与验证结果得出。

## 冻结、最终测试和可解释性

由团队核对两种模型的正式实验、三种子复验及代码版本后执行：

```powershell
& $py scripts/evaluate_paddle.py freeze
& $py scripts/evaluate_paddle.py test
```

冻结记录锁定代码、数据指纹、配置和权重哈希。正式测试预留独立目录，输出逐张预测、每类指标、混淆矩阵和测速。分析阶段从 Paddle 记录生成图表和报告；验证样本的 Grad-CAM 可用 `scripts/gradcam_paddle.py` 生成。团队曾查看旧框架在同一测试集上的结果，Paddle 的配置选择只依据验证集。

已发布的 `experiments_paddle/final_test/` 是正式单次测试记录。验收时运行 `python scripts/audit_member_d.py`，它只读取冻结数据、台账、权重和逐张预测，不再次执行正式测试。重新训练的完整独立复现应使用全新的输出目录，并重新冻结后才能评估测试集。

成员 D 的[验收记录](docs/experiment_audit.md)列出完整的数据检查、基线验证重放与最终结果汇总命令，以及本机 Windows Paddle 环境的临时兼容设置。

分析交接可运行 `python scripts/export_paddle_analysis.py --output experiments_paddle/analysis_tables`，汇总已完成的 Paddle 验证结果和逐轮曲线数据。正式测试完成后，加 `--final` 一并导出测试表。Grad-CAM 的 `--final` 也仅接受已评估的测试图和同一冻结权重。

从发布的测试记录重新生成 14 张报告图：

```powershell
& $py -m pip install -r requirements-paddle-analysis.txt
& $py scripts/build_paddle_figures.py --output artifacts/paddle_figures_reproduced
```

若当前机器不能运行 GPU Grad-CAM，可复用已发布的两张热图并校验对应测试样本与预测：`& $py scripts/build_paddle_figures.py --output artifacts/paddle_figures_reproduced --reuse-heatmaps experiments_paddle/figures`。成员 E 的抽检图集可用 `python scripts/member_e_spotcheck.py` 重建，`python scripts/audit_member_e.py` 检查图号、引用、类别、测试数值与样本追溯；`python scripts/audit_report.py` 检查最终课程报告与冻结结果的一致性。

补充统计（只读取已发布的逐张预测，不重新执行测试）：

```powershell
& $py scripts/analyze_report_uncertainty.py --iterations 20000 --seed 20261215
```

输出写入 `experiments_paddle/analysis_tables/report_uncertainty.json`，用于报告 8.5 节的 bootstrap 区间与配对 McNemar 检验。

重新训练时给矩阵、复验、冻结和测试命令指定同一个空白结果目录，例如 `--output experiments_paddle_reproduced`。报告引用的是已发布的冻结版本。中断续训所用的 `resume.pdstate` 是运行机器的训练状态文件。

迁移范围及验收清单见 [迁移指南](docs/PADDLEPADDLE_MIGRATION_GUIDE.md)。
