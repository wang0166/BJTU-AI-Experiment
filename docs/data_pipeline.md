# 数据处理流水线使用说明

成员 A（王锴霖）负责的数据主链路。原始数据保持只读，所有产物写入 `processed/dataset-v1/`（不纳入 Git）。

## 环境

- Python 3.11+，需安装 Pillow（当前使用 Python 3.13 + Pillow 12.x 验证通过）。
- 不依赖 torch；训练侧环境另行准备。
- 无需安装包，直接以 `PYTHONPATH=src` 运行模块。

## 运行顺序

在仓库根目录执行（PowerShell 下将 `PYTHONPATH=src` 换成 `$env:PYTHONPATH="src"`）：

```bash
# 1. 审计：配对核验、无效框清单、来源组统计（任务 2.2 / 2.3）
PYTHONPATH=src python -m wood_defect.data audit --raw-dir <原始数据目录> --out-dir processed/dataset-v1

# 2. 来源组划分：57/12/12 分层划分，三集合互斥且 8 类全覆盖（任务 2.4）
PYTHONPATH=src python -m wood_defect.data split --raw-dir <原始数据目录> --out-dir processed/dataset-v1

# 3. 裁剪：20% 上下文、正方形补边、最小边 64px、最终 224x224（任务 3.1 / 3.2）
PYTHONPATH=src python -m wood_defect.data crop --raw-dir <原始数据目录> --out-dir processed/dataset-v1

# 4. 校验：来源组互斥、manifest 与磁盘一致、类别覆盖（任务 2.5 / 9.4）
PYTHONPATH=src python -m wood_defect.data check --raw-dir <原始数据目录> --out-dir processed/dataset-v1

# 5. 统计与分布图（任务 3.3）
PYTHONPATH=src python -m wood_defect.data stats --raw-dir <原始数据目录> --out-dir processed/dataset-v1

# 6. 冻结（任务 3.5，仅在人工抽检问题处理完毕后执行）
PYTHONPATH=src python -m wood_defect.data freeze --out-dir processed/dataset-v1
```

`--raw-dir` 默认 `dataset`；若原始数据放在其他位置，运行时显式传入即可。

`crop` 支持 `--limit N` 只处理前 N 个框，用于冒烟验证。

## 当前结果（2026-11-22）

| 项 | 数值 |
|---|---|
| 图片 | 3612 张（train 2528 / valid 723 / test 361，原始划分） |
| 标注行 | 9211；有效框 9134；排除 77（全部为零/负尺寸） |
| 来源组（文件名前四位） | 81 个 |
| 最终划分 | train 57 组 / valid 12 组 / test 12 组 |
| 裁剪图 | train 6319 / valid 1445 / test 1370，共 9134 张，全部 224×224 |
| 类别覆盖 | 三个划分均覆盖全部 8 类 |
| 泄漏检查 | 通过：任意来源组只出现在一个划分 |

原始 Roboflow 划分的泄漏实锤：81 个来源组中 80 个跨 train+valid，77 个横跨三个集合，故原始划分只保留作泄漏对比基线（任务 7.6），不用于最终准确率。

## 类别分布（有效框，全量）

Crack 513 / Dead knot 2913 / Knot missing 118 / Knot with crack 524 / Live Knot 4047 / Marrow 206 / Quartzity 165 / Resin 648（合计 9134）。

少数类：Knot missing（118）、Marrow（206）、Quartzity（165），详见 `minority_class_report.json`；不平衡处理只能作用于训练侧。

> 2026-12-15 按冻结版 `class_statistics.csv` 校正；早期草稿的类别合计 9162 作废。

## 输出文件

```text
processed/dataset-v1/
├── train/ valid/ test/        224x224 分类裁剪图，命名 <数字ID>_<框序号>_c<类别ID>.jpg
├── manifest.csv               每张裁剪图的完整追溯字段（来源组、源图、框坐标、裁剪窗口、补边）
├── group_split.csv            来源组 -> 划分
├── source_group_audit.csv     来源组审计（图片数、框数、各类框数、原始划分跨越情况）
├── class_statistics.csv       各划分类别计数与占比
├── group_statistics.csv       各划分组数/源图数/裁剪数
├── excluded_boxes.csv         77 个无效框及原因
├── class_mapping.json         8 类 ID 与名称（与 data.yaml 一致）
├── minority_class_report.json 少数类清单
├── audit_report.json / split_summary.json / crop_summary.json / check_report.json
├── distribution_by_split.svg  类别分布图
├── processing_config.json     本次处理的全部配置（种子、上下文比例等）
└── checksums.sha256           冻结后生成（freeze 命令）
```

## 复现

全部阶段由 `processing_config.json` 固定：`seed=20261117`、`source_group_chars=4`、`context_ratio=0.2`、`min_side=64`、`target_size=224`、`split_targets={train:57, valid:12, test:12}`。用同一份原始数据和同一配置重跑 audit → split → crop 应得到逐位一致的结果；`check` 失败时禁止进入训练。

## 已知注意事项

- 标签文件行尾缺换行符，逐行解析已用 `splitlines` 处理（早期 shell 统计出现的"跨文件拼行"假象即由此而来）。
- 排除的 77 个框全部是 `w<=0` 或 `h<=0` 的零尺寸框，未发现坐标越界、类别 ID 越界或配对缺失。
- 裁剪窗口超出图像边界时使用黑色画布补边并在 manifest 记录补边量；当前数据中此类情况占比极小。
- `freeze` 已于 2026-11-26 执行：`dataset-v1` 冻结，校验和见 `checksums.sha256`；冻结后不得直接修改，变更需生成新版本。
