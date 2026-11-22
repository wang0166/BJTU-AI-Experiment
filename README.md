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

原始数据和生成数据不提交到 Git：

```text
dataset/
processed/
```

打开项目后需另行放置原始数据。处理脚本将按照 OpenSpec 规格生成无来源组泄漏的分类数据集。

## 项目约束

- VGG11-BN 与 ResNet18 均独立完成同一个八分类任务；
- 两个模型使用相同的数据划分、类别映射和初始化政策；
- 按文件名前四位划分木材来源组，避免连续帧泄漏；
- 至少完成 15 组可复现的受控实验；
- 最终测试集只在模型配置冻结后评估。

## 目录

```text
dataset/   本地原始数据，不纳入 Git
openspec/  变更提案、规格、设计、任务和分工
README.md  项目入口
```
