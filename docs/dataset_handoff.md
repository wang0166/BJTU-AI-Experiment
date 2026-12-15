# 数据集交接说明（dataset-v1 冻结版，2026-11-26）

负责人：成员 A（王锴霖）· 数据工程

## 1. 版本状态

**dataset-v1 已于 2026-11-26 冻结**（任务 3.5）。成员 E/D 对 160 张裁剪完成人工抽检（每类 20 张，覆盖 69 个来源组），未发现成批的错误裁剪或类别错配；20 张待复核样本已逐条处置并记录在 `spot_check_decisions.csv`（全部保留：6 张直接可用、7 张极小框记录供训练侧参考、7 张标记待人工复核），无样本被静默删除。冻结内容与抽检所用版本一致（manifest SHA-256 `7903e90f…e2682`），全量文件校验和见 `checksums.sha256`。冻结后本版本不再修改；如后续需要变更，将生成新版本并重新走抽检与冻结流程。

> 2026-12-15 按最终抽检索引（69 个来源组）与 E 的验收记录校正抽检表述；类别计数按冻结版 `class_statistics.csv` 校正。

## 2. 交接包内容

```text
processed/dataset-v1/
├── train/ valid/ test/         224x224 分类裁剪图（共 9134 张）
├── manifest.csv                逐张追溯：来源组、源图、框序号、类别、框坐标、裁剪窗口、补边量
├── group_split.csv             来源组 -> train/valid/test 划分（57/12/12 组）
├── source_group_audit.csv      来源组审计（图片数、有效框数、各类框数、原始划分跨越情况）
├── class_statistics.csv        各划分类别计数与占比
├── group_statistics.csv        各划分组数 / 源图数 / 裁剪数
├── excluded_boxes.csv          77 个无效框清单及原因
├── class_mapping.json          8 类 ID 与名称（与 data.yaml 一致）
├── minority_class_report.json  少数类清单
├── audit_report.json           原始数据审计报告
├── split_summary.json          划分摘要（种子、各类框数、覆盖率）
├── crop_summary.json           裁剪摘要
├── check_report.json           数据集校验报告（当前为通过状态）
├── distribution_by_split.svg   类别分布图
└── processing_config.json      全部处理配置（复现依据）
```

任务编号 3.1 / 3.2 / 3.3 对应产物均在本包内；处理脚本在仓库 `src/wood_defect/data/`，运行说明见 `docs/data_pipeline.md`。

## 3. 数据概况

| 项 | 数值 |
|---|---|
| 原始数据 | 3612 张图、9211 个 YOLO 标注行（CC BY 4.0，Roboflow 导出） |
| 有效框 | 9134；排除 77（全部为零/负尺寸框，无其他异常） |
| 来源组 | 81 个（按文件名前四位），全部有有效框 |
| 最终划分 | train 57 组 6319 张 / valid 12 组 1445 张 / test 12 组 1370 张 |
| 类别覆盖 | 三个划分均覆盖全部 8 类 |
| 泄漏检查 | 通过：任意来源组只出现在一个划分 |
| 输入规格 | 全部 224×224 RGB JPEG（quality 95） |

类别分布（有效框全量）：Crack 513 / Dead knot 2913 / Knot missing 118 / Knot with crack 524 / Live Knot 4047 / Marrow 206 / Quartzity 165 / Resin 648（合计 9134）。少数类为 Knot missing、Quartzity、Marrow，不平衡处理只能作用于训练侧（约束见 `wood-defect-dataset` 规格）。

原始 Roboflow 划分已证实存在严重泄漏（81 组中 80 组跨 train+valid，77 组横跨三集合），仅保留作泄漏对比基线（任务 7.6），**不得用于最终准确率**。

## 4. 各接收人注意事项

**成员 B（VGG11-BN）/ 成员 C（ResNet18）**

- 现在可用本版验证 DataLoader、训练循环干跑和 8 GB 显存 batch size 探测；
- 任务 4.3 的单 batch 前向/反向/存取冒烟测试不依赖数据，应已先行完成；
- 正式基线训练等冻结版；
- 训练侧的类别加权 / 重采样只允许作用于 train 划分，valid/test 保持自然分布；
- 数据读取以 `manifest.csv` 与 `group_split.csv` 为唯一依据，不要自行重新划分。

**成员 D（训练工程）**

- 任务 2.5 的来源组泄漏自动检查可直接基于 `group_split.csv` 实现，判据：任意 `source_group` 不同时出现在两个划分；
- `processing_config.json` 中的种子（20261117）与配置是实验台账的输入版本依据；
- 复现命令见下节，`check` 失败时禁止进入训练。

**成员 E（数据分析）**

- 需要你完成任务 3.4：每类至少 20 张人工抽检，重点核对误裁、类别标错、邻近缺陷干扰；
- 样本可在 `manifest.csv` 中按 `crop_path` 定位，或等 A 提供分层抽样目录；
- 类别分布与少数类数据见 `class_statistics.csv` 与 `minority_class_report.json`；
- 抽检结论请按"个别标注错误 / 系统性裁剪错误 / 类别覆盖不足 / 待人工复核"四类反馈给 A。

**成员 F（协调与文档）**

- 本包对应任务 3.1–3.3 交付；冻结版交付时将补充 `checksums.sha256` 与 `freeze_info.json`；
- 报告中引用的数据数字以本包 CSV/JSON 为准，不使用记忆值。

## 5. 复现命令

在仓库根目录执行（将原始数据放在 `dataset/`，或运行时用 `--raw-dir` 指向实际位置）：

```bash
PYTHONPATH=src python -m wood_defect.data audit --raw-dir dataset --out-dir processed/dataset-v1
PYTHONPATH=src python -m wood_defect.data split --raw-dir dataset --out-dir processed/dataset-v1
PYTHONPATH=src python -m wood_defect.data crop --raw-dir dataset --out-dir processed/dataset-v1
PYTHONPATH=src python -m wood_defect.data check --raw-dir dataset --out-dir processed/dataset-v1
PYTHONPATH=src python -m wood_defect.data stats --raw-dir dataset --out-dir processed/dataset-v1
```

依赖：Python 3.11+ 与 Pillow，无需 torch。使用同一份原始数据与 `processing_config.json` 重跑，结果逐位一致。

## 6. 已知问题与边界

- 标签文件行尾缺换行符，解析已按 `splitlines` 处理；
- 裁剪窗口超出源图边界时用黑色画布补边，补边量记录在 manifest（`pad_*` 字段），当前数据中占比极小；
- 77 个排除框均为零/负尺寸，已完整记录在 `excluded_boxes.csv`，无静默丢弃；
- 类别 1 显示名 `Live Knot` 与其他类命名风格不一致，已保持 data.yaml 原样并在 `class_mapping.json` 中记录，是否统一待成员 F 确认教师规则后决定。

## 7. 冻结记录

- 2026-11-25：成员 E/D 完成人工抽检（每类 20 张，共 160 张，覆盖 69 个来源组），未发现成批的错误裁剪、类别错配或系统性误判；问题样本及后续处置见 `docs/member_e_acceptance.md` 与 `spot_check_decisions.csv`。
- 2026-11-26：成员 A 处置 20 张待复核样本（见 `spot_check_decisions.csv`）：极小框（短边 ≤4 px）7 张记录保留，训练侧可按 manifest 框像素尺寸自行过滤；邻近缺陷混入类保留；语义难辨 7 张标记待人工复核，需原始标注方确认。全量极小框清单见 `flagged_small_boxes.csv`（train+valid 共 251 张，与抽检扫描逐类一致）。
- 2026-11-26：执行 `freeze`，生成 `checksums.sha256`（覆盖 9151 个文件）与 `freeze_info.json`；冻结后 `check` 再次通过。
- 冻结版本即当前仓库 `processed/dataset-v1/` 目录，正式基线训练（任务 5.1 / 5.2）以本版本为准。
