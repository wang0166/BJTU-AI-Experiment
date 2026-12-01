# analysis —— 成员 E（张茜）图表与分析产物

本目录只放数据分析与可视化的生成物，不改动 `processed/`、`experiments/`、`openspec/`。
任务编号对应 `openspec/changes/add-wood-defect-classification/tasks.md`。

## 目录

```
analysis/
├── scripts/            每张图一个脚本 + common.py（配色/字体/保存）+ make_all.py
├── figures/            figXX_*.svg（插图主用）与同名 .png（300dpi）
├── tables/             tXX_*.csv，图中每个数值的来源表
├── chapter_7_4_imbalance.md   7.4 类别不平衡分析
├── chapter_draft.md           7.7 数据分析章节初稿（14 图四问）
└── README.md
```

## 运行

```bash
cd analysis/scripts
python make_all.py                  # 生成全部 12 张基础图（不含需 torch 的 FIG-12/13）
python fig12_gradcam.py             # Grad-CAM（需 D 的 best.pt）
python fig13_error_cases.py         # 错误样本（纯 CSV + 原图）
python bench_inference.py          # CPU 推理时间实测（200 张代表）
```

依赖：Python 3.14、matplotlib 3.11、pandas 3.0、numpy 2.5、torch（仅 FIG-12/bench 用）、Pillow（FIG-13）。
字体使用 Microsoft YaHei，SVG 保留文本可编辑（`svg.fonttype=none`）。

## 已完成（14 张全部完成）

| 图 | 脚本 | 任务 | 数值表 | 数据源 |
|---|---|---|---|---|
| FIG-01 八类分布与三集合分布 | `fig01_class_distribution.py` | 3.6 | `t01_class_distribution.csv` | 仓库 |
| FIG-02 VGG11-BN 训练/验证曲线 | `fig02_vgg_curves.py` | 7.1 | `t02_vgg_curve_summary.csv` | 仓库 |
| FIG-03 ResNet18 训练/验证曲线 | `fig03_resnet_curves.py` | 7.1 | `t03_resnet_curve_summary.csv` | C 12 组 + D 复建 |
| FIG-04 两模型验证准确率对照 | `fig04_valid_accuracy_compare.py` | 7.1 | `t04_valid_accuracy_compare.csv` | 仓库 |
| FIG-05 测试集对比与泛化落差 | `fig05_model_comparison.py` | 5.4 / 7.2 | `t05_model_comparison.csv` | D 交接包 |
| FIG-06 多种子均值±标准差 | `fig06_seed_variance.py` | 7.2 | `t06_seed_variance.csv` | D 3 种子 + C 3 种子 |
| FIG-07 ResNet18 调参敏感性 | `fig07_resnet_sensitivity.py` | 7.2 | `t07_resnet_sensitivity.csv` | C 9 组受控 |
| FIG-08 VGG11-BN 调参敏感性 | `fig08_vgg_sensitivity.py` | 7.2 | `t08_vgg_sensitivity.csv` | 仓库 |
| FIG-09 混淆矩阵 | `fig09_confusion_matrix.py` | 7.3 | `t09_confusion_pairs.csv` | D 预测 CSV |
| FIG-10 每类 P/R/F1 | `fig10_per_class_metrics.py` | 7.3 | `t10_per_class_metrics.csv` | D 预测 CSV |
| FIG-11 效率对比（含推理时间） | `fig11_efficiency.py` | 7.2 | `t11_efficiency.csv` + `t11_inference_time.csv` | 仓库 + D + CPU 实测 |
| FIG-12 Grad-CAM 对比 | `fig12_gradcam.py` | 7.5 | `t12_gradcam.csv` | D best.pt + 测试图 |
| FIG-13 错误样本叠加 | `fig13_error_cases.py` | 7.5 | `t13_error_cases.csv` | D 预测 CSV + 测试原图 |
| FIG-14 泄漏对比 | `fig14_leakage_comparison.py` | 7.6 | `t14_leakage.csv` | 仓库 |

## 输入来源

仓库内（只读）：

- `processed/dataset-v1/`：`class_statistics.csv`、`group_statistics.csv`、`group_split.csv`、`source_group_audit.csv`、`class_mapping.json`、测试原图
- `experiments/`：`vgg_baseline/history.csv`、`vgg_t0*/history.csv`、`experiment_registry.csv`、`experiment_matrix.csv`

交接包：

- `../木材缺陷分类最终交接_20261130/`：`final_test/*_metrics.json`、`*_predictions.csv`、`final_selection.json`、`experiment_registry_15.csv`、`vgg_seed_repeats/20261128/`、`recreated_resnet/r18_silu_seed_20261122_recreated/`
- `../member-C-to-E_20261202/`：12 个实验目录（baseline + 8 受控 + 3 种子）、`resnet18.py`（SiLU 实现）、`seed_summary.json`
- `../member-D-to-E_20261201/`：两个 `best.pt`、`member-d-finalization/`（同版本脚本）、`member-d-strategy-training/train_member_d.py`（支持 SiLU）、`verify_for_e.py`（自检脚本，已通过）

## 数字口径（写正文前必读，勿混用）

1. 最终模型：VGG11-BN = `vgg_t05_unweighted_ce_seed_20261128`（测试 acc 82.70% / Macro-F1 0.7148）；ResNet18 = `r18_silu_seed_20261122_recreated`（测试 acc 72.85% / Macro-F1 0.6040）。测试集固定 1370 张 / 12 个来源组，配置冻结于 2026-11-30T12:58Z（`test_used_before_freeze=false`）。
2. VGG 三种子验证 Macro-F1 = 0.6855±0.0733；最终种子单点 0.7636 处于上沿，报告需同时给均值，不能只引用单点。
3. ResNet18 最终权重是 D 复建版（验证 Macro-F1 0.6510）；C 公开的 SiLU 三种子均值 0.7289±0.0074 与它不是同一次运行，**不可混用或平均**。
4. 峰值显存：ResNet18 取 `result.json`（1238 MiB）；VGG 最终种子未记录，FIG-11 用台账 `vgg_t05_unweighted_ce`（seed 20261127）的 2930 MiB，图上以星号标注。
5. 推理时间：CPU 实测（200 张代表样本），VGG 77.6±8.8 ms/张 vs R18 22.4±2.9 ms/张；图上以 † 标注"CPU 参考值"，正式部署应为 GPU。
6. Grad-CAM：目标层 VGG = `model.features[-1]`（最后一个 Conv2d），R18 = `model.layer4[-1].conv2`（C 确认）；SiLU 模块数 = 9（已验证）。
7. 类别名一律取 `class_mapping.json` 的 `name`（含 `Live Knot` 原样大小写）；显示名待 F 按教师模板定。

## 自检记录（D 交付验收）

- 2026-12-01：`verify_for_e.py` CPU 烟测通过（SHA-256 三方对账 + strict load + SiLU 模块数 9 个 + 合成图前向/梯度有限）。逐张对比跳过（无 GPU，且正式测试口径是 CUDA FP32）。

## 复核分工

- A：FIG-01（分布数字）
- B：模型解释、类别语义（FIG-02/04/08/12/13）
- C：R18 口径（FIG-03/06/07/09/10）
- D：数值与台账一致性（FIG-05/11/14）
- F：章节结构、编号与引用（全部，任务 7.7 / 9.3）

审计表见 `tables/t15_figure_audit.csv`。
