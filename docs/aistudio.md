# AIStudio 项目发布说明与检查记录

**任务号**：8.5  **负责人**：F（刘毅）  **复核**：A（王锴霖）
**更新日期**：2026-12-16
**状态**：**未发布**。教师版报告（旧模板）和项目地址已就绪；发布材料已按 PaddlePaddle 正式版整理，待上传 AIStudio 后补上平台链接和同任务检查。

## 1. 项目基本信息

| 项 | 内容 |
|---|---|
| 项目名称 | 基于 VGG11-BN 与 ResNet18 的木材表面缺陷八分类 |
| 任务 | 9,134 张 224×224 裁剪图的八类单标签分类 |
| 数据 | 来源组无泄漏划分 57/12/12，共 81 个来源组；CC BY 4.0 |
| 正式框架 | PaddlePaddle 3.3.0，两模型从零训练 |
| 正式结果 | ResNet18：Accuracy 82.48%，Macro-F1 0.7074；VGG11-BN：Accuracy 82.12%，Macro-F1 0.7506 |
| 实验 | 2 个基线 + 15 组受控调参；每模型 3 个随机种子复验；冻结后单次测试 |
| 项目地址 | 教师版报告封面填写 <https://github.com/wang0166/BJTU-AI-Experiment>（用户提供） |
| 公开性 | 旧模板要求项目地址链接公开；AIStudio 平台项目待发布 |

## 2. 发布包内容清单

按任务书 8.5 的要求，AIStudio 项目应包含以下内容：

| # | 内容 | 仓库对应位置 | 状态 |
|---|---|---|---|
| 1 | 项目说明（问题、方法、结果摘要） | 教师版报告的数据集、网络结构和实验结果；内部完整技术报告 | ✅ |
| 2 | 数据来源与许可证 | `docs/references.md` | ✅ 已写；A 的子集来源独立复核另记于提交清单 |
| 3 | 数据预处理脚本 | `src/wood_defect/data/`、`docs/data_pipeline.md` | ✅ |
| 4 | 冻结 manifest 与划分说明 | `processed/dataset-v1/`（本地数据，不入库）及 `docs/data_pipeline.md` | ⚠️ 打包时由 A 提供 manifest、group_split、class_mapping；不上传原图 |
| 5 | 训练、测试与图表脚本 | `scripts/`、`configs/` | ✅ |
| 6 | 实验台账 | `experiments_paddle/experiment_registry.csv`（17 条已完成：2 基线 + 15 组调参）及 `experiments_paddle/seed_repeats/` | ✅ |
| 7 | 最终结果表 | `experiments_paddle/analysis_tables/`、`experiments_paddle/final_test/` | ✅ |
| 8 | 报告图表 | `experiments_paddle/figures/`（14 张正式图的 PNG/SVG 与 2 张 Grad-CAM 热图） | ✅ |
| 9 | 课程报告入口 | [专题研究报告_木材表面缺陷八分类.docx](report/专题研究报告_木材表面缺陷八分类.docx)（教师版，旧模板，Word）及[同名 Markdown](report/专题研究报告_木材表面缺陷八分类.md) | ✅ 教师模板版已生成 |
| 10 | 已知限制与运行环境 | 内部完整技术报告第 12、13 章；`README.md`；`requirements-paddle-gpu.txt` | ✅ |
| 附 | 模型权重（可选） | `experiments_paddle/d_r18_unweighted_ce/best.pdparams`、`experiments_paddle/vgg_t03_adamw/best.pdparams`（Git LFS） | 视平台限制决定是否上传 |

> 说明：原始图片与 `processed/` 下的裁剪图不进入 AIStudio 发布包，只上传 manifest、划分说明和已公开报告中的统计结果；数据获取方式和 CC BY 4.0 署名要求见 `docs/references.md`。

## 3. 发布包建议目录

```text
aistudio-wood-defect/
├── README.md
├── 专题研究报告_木材表面缺陷八分类.docx（教师版，Word）
├── requirements-paddle-gpu.txt
├── requirements-paddle-analysis.txt
├── src/wood_defect/
├── configs/
├── scripts/
├── experiments_paddle/      # 正式结果、冻结记录、图表、分析表
├── docs/                    # 数据说明、引用、审计验收与发布记录
└── checksums.sha256
```

## 4. 发布要点

- 项目名称：`基于 VGG11-BN 与 ResNet18 的木材表面缺陷八分类`
- 简介：使用冻结的 9,134 张木材缺陷裁剪图，在 PaddlePaddle 3.3.0 中从零训练 VGG11-BN 与 ResNet18；两模型独立完成同一八分类任务，经 15 组受控调参和三种子复验后冻结，并在 1,370 张测试图上单次评估。
- 数据集：原始数据 CC BY 4.0，**不上传原始图片**，只放 manifest、来源组划分、类别映射与获取说明。
- 权重：正式权重为 Paddle 原生 `.pdparams`，仓库通过 Git LFS 存储；若平台不能容纳权重，则在说明中给出获取方式。
- 报告入口：`docs/report/专题研究报告_木材表面缺陷八分类.docx`（教师版，旧模板 Word）；内部完整技术报告为 `docs/report/report.md`。
- 项目地址：用户提供的 GitHub 地址为 `https://github.com/wang0166/BJTU-AI-Experiment`，已填入教师版报告封面；AIStudio 项目发布后补充平台链接。
- 公开性：旧模板要求项目地址链接公开；AIStudio 平台项目待发布。

## 5. 发布前检查

- [ ] 教师任务书要求的 AIStudio 发布与公开访问检查。
- [ ] A 提供冻结 manifest、group_split、class_mapping 与子集来源复核结论。
- [ ] 上传教师版报告（Word）并将项目说明、代码、结果和图表入口放入发布包。
- [ ] 上传后退出登录检查匿名可访问。
- [ ] 完成同任务搜索并填写第 6 节。
- [ ] 把 AIStudio 平台链接回填 AIStudio 发布记录、提交清单和冻结记录。

## 6. 同任务检查（发布后填写）

检查目的：确认 AIStudio 上不存在与本项目相同的任务展示，避免重复提交或误用他人项目。

| 检查项 | 方法 | 结果 |
|---|---|---|
| 关键词搜索“木材缺陷分类” | 平台搜索框 | 待填（发布后执行） |
| 关键词搜索“wood defect” | 平台搜索框 | 待填（发布后执行） |
| 关键词搜索“VGG11 木材” | 平台搜索框 | 待填（发布后执行） |
| 是否存在同名/同数据项目 | 人工比对 | 待填（发布后执行） |
| 本项目是否由他人项目改名 | 自查 | 否（代码为本组独立实现） |

## 7. 发布记录（发布后回填）

| 项 | 内容 |
|---|---|
| 项目地址 | 【待发布后填入】 |
| 发布时间 | 【待填】 |
| 可见性 | 【待填】 |
| 检查结论 | 【待填】 |
| 复核人意见 | 【待填】 |

## 8. 同步动作

发布完成后：

1. 把 AIStudio 项目链接填入本文件发布记录；教师版报告封面目前使用用户提供的 GitHub 项目地址；
2. 把地址与检查结论填入 `docs/submission_checklist.md` 第 10 项；
3. 在 `docs/freeze_record.md` 中登记 AIStudio 地址并更新文档校验和。
