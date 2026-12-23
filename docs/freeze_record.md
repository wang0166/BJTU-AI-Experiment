# 内部冻结记录

> **2026-12-16 更新。** 教师已确认传统 CNN 项目使用旧模板《人工智能基础》专题研究报告模板。教师版 Word 报告已于 2026-12-16 生成，并已填入用户提供的 GitHub 项目地址；封面成员学号与组长暂未填写。PaddlePaddle 正式实验、权重和单次测试已于 2026-12-09 冻结；此前 2026-11-30 的 PyTorch 冻结仅作历史记录。2026-12-15 的内部完整技术报告 v1.0 保留为技术证据，不再作为课程提交件；教师版报告见第 4 节校验和。**2026-12-23 教师版报告补入图 1—4（验证曲线、测试对比、混淆矩阵、效率对比），复核数值，修正误差率舍入，并使损失函数权重写法与实现一致；同日生成 Pre 答辩用对比工作簿，并补入“项目思路”与 ResNet18 卷积层汇总；README 增加本地演示前端入口，随后同步更新校验和。** AIStudio 平台项目、教师提交所需的组号/课堂号、成员确认与最终提交记录仍待完成。

**任务号**：9.1　**负责人**：F（刘毅）　**原计划冻结日**：2026-12-07　**文档复核日期**：2026-12-16
**规则**：冻结后任何数字、图片或文本变更，都须由 F 重新发起验收；冻结产物保存校验和，避免合并时版本混淆。

## PaddlePaddle 正式冻结

2026-12-09 16:08（北京时间，UTC 08:08:39）冻结 ResNet18 的非加权交叉熵配置（`d_r18_unweighted_ce`）和 VGG11-BN 的 AdamW 0.001 配置（`vgg_t03_adamw`）。两配置分别按原始验证集 Macro-F1 选出，三种子复验记录齐全；冻结代码为 `923034b331b3c0ddda5fd47f0f9187c1f07a7e30`。冻结记录锁定训练代码、配置、检查点和数据清单指纹，测试在冻结后仅执行一次，两套模型各对 1,370 张固定测试裁剪图评分。冻结记录 SHA-256 为 `a750b7d84a712c20cdc444e2f0000d2cd63950e8ae8996bbfcac1c5ad6b47ea8`。[冻结原件](../experiments_paddle/final_freeze.json) · [测试执行记录](../experiments_paddle/final_test/attempt.json)

## 1. 已冻结项

| 产物 | 冻结时间 | 标识 | 校验方式 |
|---|---|---|---|
| `dataset-v1`（9,134 张裁剪图 + 清单） | 2026-11-26 12:56:58 | commit `8c67546` | `processed/dataset-v1/checksums.sha256`（9,151 个文件） |
| PaddlePaddle 最终配置与权重 | 2026-12-09 16:08（北京时间） | `test_used_before_freeze=false`；ResNet18 `4bff409c…`、VGG11-BN `b4b07b81…` | `experiments_paddle/final_freeze.json` 中的配置/数据/权重 SHA-256 |
| PaddlePaddle 正式测试 | 2026-12-09 冻结后 | 1,370 张 / 12 个来源组；两模型各一份逐张预测 | `experiments_paddle/final_test/attempt.json` 与 `*/test_result.json`；D 于 2026-12-12 审计核对 |
| 内部完整技术报告 v1.0 | 2026-12-15 | [report.md](../docs/report/report.md)、默认排版 PDF/DOCX、README、引用、提交文档与验收证据 | 第 4 节 SHA-256 清单 |
| PyTorch 最终配置与测试（历史） | 2026-11-30T12:58Z | 迁移前记录，不作为正式评分口径 | `runs/`、`experiments/` 与 `docs/legacy/pytorch_report_v0.9.md` |

## 2. 尚未冻结或待外部确认

| # | 产物 | 位置 | 当前状态 | 冻结前须完成 |
|---|---|---|---|---|
| 1 | 教师版课程报告 | [专题研究报告_木材表面缺陷八分类.docx](../docs/report/专题研究报告_木材表面缺陷八分类.docx)、[同名 Markdown](../docs/report/专题研究报告_木材表面缺陷八分类.md) | 已按旧模板生成；封面项目地址已填，成员学号、组长暂未填写 | 成员学号/组长（按可用信息）；完成 B、C、D、E 复核签字；需课堂号/组号后才能按教师要求定名 |
| 2 | AIStudio 项目 | [docs/aistudio.md](../docs/aistudio.md) | 未发布；教师版报告封面使用用户提供的 GitHub 项目地址 | 实际发布、匿名访问检查、同任务搜索、记录 AIStudio 平台链接 |
| 3 | 教师规则与提交信息 | [docs/teacher_requirements.md](../docs/teacher_requirements.md) | 教师版报告模板、Word 格式、文件命名、邮件主题已明确；课堂号、组号、助教邮箱、具体截止日期、部分报告封面字段尚未取得 | 补齐课堂号/组号、学号、组长、助教邮箱与截止日期；记录组长确认信息 |
| 4 | 团队名单与确认记录 | [docs/team_confirmation.md](../docs/team_confirmation.md) | 六人姓名、角色、主责、备份与复核人已整理；成员确认/签字、会议和进度记录缺失 | 完成成员确认、签字与会议/进度记录 |
| 5 | README 完整复现证据 | `README.md`、`scripts/` | README 已指向教师版报告并保留 Paddle 复现入口；数据检查、ResNet18 基线验证集重放与最终结果汇总已由 D 审计；完整 GPU 重训/测试未独立复跑 | D 完成完整 GPU 复训/测试复现并签字 |
| 6 | 最终提交记录与（如组内保留）归档包 | 待生成 | 教师要求提交 Word 报告；组内归档包和提交回执尚未形成 | 按教师要求填写报告名/邮件主题并保存发送记录；如生成归档包则计算 SHA-256 |

## 3. 冻结时执行的命令

在仓库根目录执行，把输出粘贴到第 4 节或最终提交包：

```powershell
# 教师版报告与关键文档
Get-FileHash docs\report\专题研究报告_木材表面缺陷八分类.docx -Algorithm SHA256
Get-FileHash docs\report\专题研究报告_木材表面缺陷八分类.md -Algorithm SHA256
Get-FileHash README.md -Algorithm SHA256
Get-FileHash docs\references.md, docs\teacher_requirements.md, docs\aistudio.md, docs\team_confirmation.md -Algorithm SHA256

# 内部完整技术报告
Get-FileHash docs\report\report.md, docs\report\report.pdf, docs\report\report.docx -Algorithm SHA256

# 提交记录/归档包（如生成）
Get-FileHash <最终归档包>.zip -Algorithm SHA256
```

## 4. 文档校验和（2026-12-23）

> 本表为 2026-12-23 更新后的当前校验和；2026-12-16 的旧清单已被本表取代。教师规则、AIStudio 地址、成员签字或报告封面信息发生变化后，按第 5 节重新验收并更新本表。

| 文件 | SHA-256 | 说明 |
|---|---|---|
| `docs/report/专题研究报告_木材表面缺陷八分类.docx` | `18d942a5658e82fb1df05d404d4f247740266ba5f1e5c19d7fc62f6fe0ee9645` | 教师版专题研究报告（旧模板 Word；含图 1—4、项目思路与卷积层汇总；封面学号/组长暂空） |
| `docs/report/专题研究报告_木材表面缺陷八分类.md` | `edd8d78a74b53918b3bcc47c3523e828ea641081ea62a551a3c8ee7a6fb2d00c` | 教师版专题研究报告源文件（含图 1—4、项目思路与卷积层汇总） |
| `docs/VGG11-BN与ResNet18_实验对比.xlsx` | `dcc0eec2b4d62df9dce07c5566b54da6556a19f6b51c2421ffcbce56fe2a4fe8` | Pre 答辩用对比工作簿（4 个工作表；由 `scripts/export_comparison_excel.py` 生成） |
| `docs/report/report.md` | `190f5c3939572d7c627b2251f294707416a0960e31929d126622c86a2423484a` | 内部完整技术报告 v1.0（已标注教师版入口） |
| `docs/report/report.pdf` | `65c50891fca681c30965fb51cbe6a963b4638f8dc9ce921b897b3a3d44f012d6` | 内部完整技术报告 PDF（34 页） |
| `docs/report/report.docx` | `20e9c79560704b11c909f172414532fc73289df3cc81a72bacfb10d5f4ad5ab0` | 内部完整技术报告 DOCX |
| `README.md` | `2cd8fc20c709719e23aa9e112376c32ab33f9fc3ef9dd3c082a35c3f9182cc2e` | 复现入口、教师版报告链接与本地演示前端入口 |
| `docs/references.md` | `3e34f2245a22ef8170f4a7f2bb08ae9ed07fc432a6ed8b3d67d25043f88c13ee` | 数据、软件与方法引用；已补项目地址 |
| `docs/teacher_requirements.md` | `ddd47c502e3fbaa1e786d90eb5b67c16c508afba6c78b7a9efd3aea291c69fd8` | 教师规则、旧模板判定与待确认信息 |
| `docs/aistudio.md` | `ce041c8c824c5860d1ee924965ac615955a3ab0dc3ee512ffb5777f083cd524c` | AIStudio 发布包与检查记录 |
| `docs/team_confirmation.md` | `b5090a84af7f4dbac8210eae9923202601421bf638324acc2e00443da77bc556` | 六人名单、主责/备份、复核人与确认栏 |
| `docs/submission_checklist.md` | `0bbb3059f39055f3b28630f092443aeba756c3c18390fe32e61f2e679235a1fc` | 最终提交清单（当前 7 项通过/5 项待补/1 项未通过） |
| `docs/submission_email.md` | `64136f84208f6538dd14f344aa00fad9ed69a521d8ea6c6f1436b4936dc04950` | 提交邮件草稿（旧模板 Word 报告） |
| `docs/report/paddle_report.md` | `daa08e87bb6712fac26021be1d831ea4400aeaf888a0726be9dfa4eda046a1bf` | Paddle 技术摘要 |
| `docs/report/member_e_analysis.md` | `3ccb8f78b768f72546c2d7eb17d0bc261a4857d9b03d03831e6e0c9abddfbb8f` | E 的 14 图分析与数值证据 |
| `docs/experiment_audit.md` | `b0e8e5f9df3f2d537f0728612bde8bb8ec4b160191838aaaa74116de7087353a` | D 的实验审计与复现验收 |
| `docs/member_e_acceptance.md` | `703426fbe644826f8ee45b4c45570f67c3ea50f02f74a7a8ab14f5d74e85f3ac` | E 的抽检与图表验收 |
| `docs/PADDLEPADDLE_MIGRATION_GUIDE.md` | `58feef251d0623575e394446d76a2d6f4b7cc78af8b5478b28b42d9327d43f77` | 迁移方案与验收依据 |
| `openspec/changes/add-wood-defect-classification/tasks.md` | `6abf905a166c7124ee1289d9539cbf3100e86446a6f32d97f7e5559376f90eb7` | 任务状态清单 |
| `openspec/changes/add-wood-defect-classification/team/member-f-delivery.md` | `d7e120d1f5a3e20b9a3b63d282c63d6c5974248ea7097b2c80bebe32f5f0f8b6` | F 个人任务书 |
| `docs/data_pipeline.md` | `c04478084491f075fde1c0d646e0e7aac1aa7517948b33ad7d4d3c56e010870c` | 数据处理流水线 |
| `docs/dataset_handoff.md` | `9171f29f0f6a685eceedbd8ff079b7269d799b2cea0553a09bba57436c2635c5` | 数据交接 |
| `scripts/audit_report.py` | `f2d618b68041161ea23f02c10730c85c9357947754b6f7b6bda7a9b82b68c317` | 内部完整技术报告自动一致性检查 |
| `scripts/analyze_report_uncertainty.py` | `d838cb04317b152cec51c1f18d31ddd59d29e87ad53ccb5ae26a22ac43c86ed8` | 冻结预测的 bootstrap 与配对检验脚本 |
| `experiments_paddle/analysis_tables/report_uncertainty.json` | `79926588481f8cef2cb4f930b58870e1b27b14415a9559fa45041241fda3cce9` | 补充统计输出 |

实验冻结记录的校验和：`experiments_paddle/final_freeze.json` 为 `a750b7d84a712c20cdc444e2f0000d2cd63950e8ae8996bbfcac1c5ad6b47ea8`；模型权重哈希见该文件及 `experiments_paddle/experiment_registry.csv`。

## 5. 冻结后的变更规则

1. 报告数字、图片或正文变更 → F 重新验收，更新第 4 节校验和，版本号 +0.1；
2. 教师版报告的封面信息、成员确认或教师规则变化 → 更新相关文档和冻结记录；
3. 数据集或权重变更 → 视为新版本，禁止在原测试集上继续试错；
4. AIStudio 内容变更 → 重新执行同任务检查并更新 `docs/aistudio.md`；
5. 归档包重打包 → 必须重新计算并记录 SHA-256；
6. 回填教师规则、AIStudio 地址、组号或签字记录 → 更新相关文档与第 4 节校验和，并按任务 9.5 重新验收。
