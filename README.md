# 木材表面缺陷分类

基于经典卷积神经网络完成木材表面缺陷八分类的课程项目。项目使用与板面缺陷对应的图像裁剪样本，分别独立训练和评估 VGG11-BN 与 ResNet18。

## 当前状态

项目已完成 OpenSpec 规划，并已搭建通过冒烟验证的 VGG11-BN 模型；尚未开始数据处理、正式模型训练和结果生成。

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
