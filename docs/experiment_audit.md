# 成员 D：Paddle 实验审计与复现验收

验收日期：2026-12-12（北京时间）。正式记录位于 `experiments_paddle/`，旧 PyTorch 结果不计入本次审计。

## 交付索引

| 交付物 | 位置与状态 |
|---|---|
| 完整台账 | `experiments_paddle/experiment_registry.csv`，17 条已完成记录 |
| 受控实验矩阵 | `experiments_paddle/experiment_matrix.csv`，18 个配置，其中 17 个已完成、1 个计划未训练 |
| 15 组调参索引 | 台账中 `counts_toward_15=1` 的 15 条；两个基线不计入 |
| 最终配置和权重 | `experiments_paddle/final_freeze.json`；ResNet18 为 `d_r18_unweighted_ce`，VGG11-BN 为 `vgg_t03_adamw` |
| 正式测试原始结果 | `experiments_paddle/final_test/attempt.json`、两个模型的 `test_result.json` 和 `predictions.csv` |
| 环境与操作 | 根目录 `README.md`、`requirements-paddle-gpu.txt`、`docs/data_pipeline.md` |
| 复现验收 | 本文和 `scripts/audit_member_d.py`、`scripts/replay_member_d_baseline.py` |

## 公平性与实验控制

两套基线读取同一 `processed/dataset-v1`，输入均为 224×224 RGB，归一化参数相同，8 类映射相同，模型均为随机初始化、无预训练权重。两套基线的类别不平衡策略都为训练侧加权交叉熵。VGG 与 ResNet 的增强参数有轻微不同（色彩饱和度抖动分别为 0.05 与 0.1），所以“完全相同增强”不能作为公平性结论；数据、映射和初始化政策一致。

`load_manifest` 在训练启动前核对 81 个唯一来源组、57/12/12 组划分、6,319/1,445/1,370 张裁剪图、路径和类别映射，不合格会抛错中止。训练集加载器可打乱并增强；验证和测试加载器按原始顺序、自然分布读取。类别权重只传入训练阶段的 `run_epoch`，验证和测试不使用。训练引擎包含固定种子、AMP、验证 Macro-F1 早停、最佳权重、续训状态与逐轮记录。指标模块包含 Accuracy、Macro-F1、逐类 Precision/Recall/F1 与混淆矩阵；测试结果另记录推理延迟，训练结果记录参数量、训练耗时和峰值显存。

对照配置相对于对应基线只改变一个实验因素；AdamW 对照同时改变优化器类型和学习率，矩阵中显式列为两个变化。增强、Label Smoothing 与去类别权重的已完成实验分别为 `d_r18_no_augmentation`、`vgg_t04_label_smoothing`、`d_r18_unweighted_ce` 和 `vgg_t05_unweighted_ce`。第 18 组 `vgg_t06_no_augmentation` 已定义配置，但**未训练、无结果、无权重，不计入 15 组完成实验**。

## 2026-12-12 只读核验结果

运行 `python scripts/audit_member_d.py`：

- 来源组 81 个互斥，裁剪图共 9,134 张，三个划分均覆盖 8 类；数据 `check` 命令通过。
- 17 个已完成实验的 ID、配置哈希均唯一；每组 `result.json`、`history.csv`、最佳 `.pdparams` 权重哈希与台账相符；其中 15 个调参实验完整。三种子复验与最终冻结记录的哈希一致。
- `final_freeze.json` 锁定的两组配置、数据指纹和权重与台账一致；`final_test/attempt.json` 指向该冻结记录。两种模型各有 1,370 条逐张预测，其标签、混淆矩阵、准确率和 Macro-F1 可从冻结 manifest 重新计算且与发布指标一致。
- ResNet18：测试 Accuracy 0.824818、Macro-F1 0.707396；VGG11-BN：测试 Accuracy 0.821168、Macro-F1 0.750574。

复现验收命令及结果：

```powershell
$env:PYTHONPATH = "src"
python -m wood_defect.data check --raw-dir dataset --out-dir processed/dataset-v1
python scripts/audit_member_d.py
$env:KMP_DUPLICATE_LIB_OK = "TRUE"  # 本机 OpenMP 冲突的临时进程设置
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe scripts/replay_member_d_baseline.py
Remove-Item Env:KMP_DUPLICATE_LIB_OK
Remove-Item Env:OMP_NUM_THREADS
python scripts/export_paddle_analysis.py --final --output artifacts/member_d_analysis_reproduced
```

数据检查与只读审计通过。ResNet18 基线完整重放 1,445 张验证图，Accuracy `0.7439446366782007`、Macro-F1 `0.6481694607493352`，与发布结果一致。最终汇总导出生成 6 个 CSV：验证运行、逐类指标、曲线，以及测试模型、逐类指标、混淆矩阵。Paddle 原生测试 3/3 通过；`openspec validate add-wood-defect-classification` 通过。

数据指纹：`manifest.csv` 为 `7903e90f98b3ac4afd7a4d802f0d80b5363d7d4477f561016d799efb294e2682`，`group_split.csv` 为 `4d4bdc15eb3d44add900b440e7756568c5a6688e73d91f6cf600e9498341f559`，`class_mapping.json` 为 `6ef7b4f6c5c3492059734369955bef8cf7cc76f5b5fb19bdf465b8283d12e225`。

## 未解决事项

- 已发布的测试结果文件没有独立执行时间字段。冻结记录的 UTC 时间为 2026-12-09 08:08:39，测试脚本设计为先锁定冻结记录再独占创建测试目录；现存文件能证明结果对应冻结权重，无法仅凭文件内容独立证明测试操作发生的实际时间。
- 本机 Windows `.venv` 的 Paddle GPU 3.3.0 与运行环境原生库有冲突。CPU 基线重放使用了仅在该进程生效的 `KMP_DUPLICATE_LIB_OK=TRUE` 和 cuDNN 版本查询绕行；OpenMP 对该设置提示潜在风险，因此复验仅作为验收辅证，以冻结权重及逐张记录校验为主。发布实验记录使用 RTX 4060 / CUDA 11.8，本机是不同硬件环境。
- 第 18 组仅为计划配置；若团队要求 18 组全部完成，需训练它并生成新台账，不能填造旧结果。

本审计没有再次调用正式测试命令，也没有修改冻结数据、已发布权重或测试预测。
