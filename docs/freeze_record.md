# 内部冻结记录

> **框架迁移更新（2026-12-07）**：`dataset-v1` 的冻结继续有效。下列 2026-11-30 模型及测试冻结属于 PyTorch 历史记录。新的正式冻结须在 Paddle 两模型完成调参及三种子复验后重新生成，入口为 `scripts/evaluate_paddle.py freeze`。

## PaddlePaddle 正式冻结

2026-12-09 16:08（北京时间）冻结标准 ResNet18 的非加权交叉熵配置和 VGG11-BN 的 AdamW 0.001 配置。两者分别按原始验证集 Macro-F1 选出，三种子复验记录齐全。冻结代码为 `923034b331b3c0ddda5fd47f0f9187c1f07a7e30`。

冻结记录保存训练代码、配置、检查点和数据清单指纹。测试流程只执行了一次，两套模型各对 1,370 张固定测试裁剪图评分。冻结记录的 SHA-256 为 `a750b7d84a712c20cdc444e2f0000d2cd63950e8ae8996bbfcac1c5ad6b47ea8`。[冻结原件](../experiments_paddle/final_freeze.json) · [测试执行记录](../experiments_paddle/final_test/attempt.json)

**任务号**：9.1  **负责人**：F（刘毅）  **计划冻结日**：2026-12-07
**规则**：冻结后任何数字、图片或文本变更，都须由 F 重新发起验收；冻结产物保存校验和，避免合并时版本混淆。

## 1. 已冻结项

| 产物 | 冻结时间 | 标识 | 校验方式 |
|---|---|---|---|
| `dataset-v1`（9134 张裁剪图 + 清单） | 2026-11-26 12:56:58 | commit `8c67546` | `processed/dataset-v1/checksums.sha256`（9151 个文件） |
| 最终模型配置与权重 | 2026-11-30T12:58Z | `test_used_before_freeze=false` | 配置 JSON + 检查点 SHA-256 |
| 测试集口径 | 2026-11-30T12:58Z | 1370 张 / 12 个来源组 | `analysis/tables/t05_model_comparison.csv` |

## 2. 待冻结项（12-07 执行）

| # | 产物 | 位置 | 状态 | 冻结前须完成 |
|---|---|---|---|---|
| 1 | 课程报告 v1.0 | `docs/report/report.md` | v0.9 定稿候选 | 补 AIStudio 地址；B/C/D/E 复核 |
| 2 | 图表包（14 张 SVG/PNG） | `analysis/figures/` | 已完成 | E 的编号与数值核对（9.3） |
| 3 | 结果表（15 个 CSV） | `analysis/tables/` | 已完成 | 与报告表号一致 |
| 4 | 实验台账 | `experiments/experiment_registry.csv` + D 台账 | 分两处 | 合并为提交用单表 |
| 5 | README | `README.md` | 已重写 | D 端到端复跑并复核（8.3） |
| 6 | AIStudio 项目 | `docs/aistudio.md` | 未发布 | 发布并填地址 |
| 7 | 提交压缩包 | — | 未打包 | 命名规则确认后打包 |

## 3. 冻结时执行的命令

在仓库根目录执行，把输出粘贴到第 4 节：

```powershell
# 报告与关键文档
Get-FileHash docs\report\report.md -Algorithm SHA256
Get-FileHash README.md -Algorithm SHA256
Get-FileHash docs\references.md, docs\teacher_requirements.md -Algorithm SHA256

# 结果表与图表（逐文件）
Get-ChildItem analysis\tables\*.csv | Get-FileHash -Algorithm SHA256 | Select-Object Hash, Path
Get-ChildItem analysis\figures\* | Get-FileHash -Algorithm SHA256 | Select-Object Hash, Path

# 提交包
Get-FileHash <最终压缩包>.zip -Algorithm SHA256
```

## 4. 冻结清单（12-07 回填）

| 文件 | SHA-256 | 冻结时间 |
|---|---|---|
| `docs/report/report.md` | 待填 | 待填 |
| `README.md` | 待填 | 待填 |
| 提交压缩包 | 待填 | 待填 |
| AIStudio 地址 | 待填 | 待填 |

## 5. 冻结后的变更规则

1. 报告数字或图片变更 → F 重新验收，更新本节校验和，版本号 +0.1；
2. 数据集或权重变更 → 视为新版本，禁止在原测试集上继续试错；
3. AIStudio 内容变更 → 重新执行同任务检查并更新 `docs/aistudio.md`；
4. 压缩包重打包 → 必须重新计算并记录 SHA-256。
