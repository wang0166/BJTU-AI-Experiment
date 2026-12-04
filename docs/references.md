# 数据与代码引用清单

**任务号**：8.4  **负责人**：F（刘毅）、A（王锴霖）  **复核**：D（刘玮丞）
**日期**：2026-12-05

本清单对应报告第 2.4、13.4 节。每项外部来源均给出名称、链接、许可证与在本项目中的使用说明。

## 1. 数据集

| 项 | 内容 |
|---|---|
| 名称 | 木材表面缺陷检测数据集（Wood Surface Defect Detection Dataset） |
| 形式 | YOLO 检测标注（`data.yaml` + images/labels），Roboflow 导出 |
| 规模 | 3612 张图、9211 个标注框、8 类缺陷 |
| 许可证 | **CC BY 4.0**（署名 4.0 国际） |
| 来源链接 | **【待补：原始发布页 URL】** |
| 获取日期 | 2026-11（由 A 统一下载，原始数据不入库） |
| 使用方式 | 仅用于本课程项目；由 `src/wood_defect/data` 转换为 9134 张 224×224 分类裁剪图 |
| 署名要求 | 报告中注明数据集名称、作者/发布方与 CC BY 4.0；不得暗示原作者背书 |

> CC BY 4.0 要求：署名、附许可证链接、标明是否修改。本项目对原始标注做了裁剪与重划分（属修改），须在报告中说明。

## 2. 软件与依赖

| 软件 | 版本 | 许可证 | 用途 |
|---|---|---|---|
| Python | 3.11+（验证于 3.14.6） | PSF License | 运行环境 |
| PyTorch | 2.11.0+cu128 | BSD-3-Clause | 模型训练与推理 |
| torchvision | 0.26.0+cu128 | BSD-3-Clause | ResNet18 结构、数据变换 |
| pytest | 9.1.1 | MIT | 单元测试 |
| matplotlib | 3.11 | PSF-based（Matplotlib License） | 14 张图表 |
| pandas | 3.0 | BSD-3-Clause | 结果表处理 |
| numpy | 2.5 | BSD-3-Clause | 数值计算 |
| Pillow | 12.x | MIT-CMU（HPND） | 图像裁剪与读取 |
| Git LFS | 3.5.1 | MIT | 权重文件存储（成员分支） |

版本锁定见 `requirements.txt` 与 `pyproject.toml`。

**未使用**：ImageNet 预训练权重。两个必选模型均从零训练，torchvision 仅提供网络结构定义。若后续启用预训练，须在此补充权重来源与许可证。

## 3. 方法与论文

| 方法 | 出处 | 在项目中的用途 |
|---|---|---|
| VGG | Simonyan K, Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition. ICLR 2015. arXiv:1409.1556 | VGG11-BN 网络结构 |
| Batch Normalization | Ioffe S, Szegedy C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML 2015. arXiv:1502.03167 | VGG11-BN 中的 BN 层 |
| ResNet | He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR 2016. arXiv:1512.03385 | ResNet18 结构与残差对比论点 |
| Grad-CAM | Selvaraju R R, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017. arXiv:1610.02391 | 第 10 章可解释性分析 |
| YOLO 标注格式 | Ultralytics YOLO label format（`class cx cy w h`，归一化） | 数据解析规则 |

## 4. 字体与图表

- 图表字体：Microsoft YaHei（Windows 系统字体），仅用于渲染，不随项目分发字体文件；
- SVG 保留可编辑文本（`svg.fonttype=none`），便于报告排版时修改字号。

## 5. 报告引用格式示例

```text
[1] 数据集名称[DB/OL]. (发布年). 来源链接. CC BY 4.0.
[2] Simonyan K, Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition[C]//ICLR. 2015.
[3] He K, et al. Deep Residual Learning for Image Recognition[C]//CVPR. 2016: 770-778.
[4] Selvaraju R R, et al. Grad-CAM[C]//ICCV. 2017: 618-626.
```

## 6. 待办

- [ ] 补数据集原始发布链接（A 提供）
- [ ] 确认 AIStudio 项目地址后补入第 1 节与报告 13.4
- [ ] 若启用预训练权重，补充权重来源与许可证
