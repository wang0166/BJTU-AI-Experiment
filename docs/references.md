# 数据与代码引用清单

**任务号**：8.4  **负责人**：F（刘毅）、A（王锴霖）  **复核**：D（刘玮丞）
**日期**：2026-12-05（2026-12-15 复核；2026-12-16 按教师版报告更新）

本清单服务于教师版报告中的数据来源与许可证说明，并保留内部完整技术报告第 2.4、13.4 节的引用依据。每项外部来源均给出名称、链接、许可证与在本项目中的使用说明。

**项目地址**：<https://github.com/wang0166/BJTU-AI-Experiment>（用户提供的项目地址，已填入教师版报告封面；AIStudio 平台项目地址待发布后补充）。

## 1. 数据集

| 项 | 内容 |
|---|---|
| 名称 | Supporting data for Deep Learning and Machine Vision based approaches for automated wood defect detection and quality control（木材表面缺陷数据集） |
| 原始论文 | Kodytek P, Bodzas A, Bilik P. F1000Research, 2022, 10: 581. DOI: 10.12688/f1000research.52903.2 |
| 数据托管 | Zenodo, 2021. DOI: 10.5281/zenodo.4694695（CC BY 4.0） |
| 形式 | 原始数据为 BMP 图 + 边界框/语义图标注；本项目使用其 8 类子集的 YOLO 格式导出（`data.yaml` + images/labels） |
| 规模 | 原始数据集 20,275 张 2800×1024 图、10 类；本项目子集 3612 张图、9211 个标注框、8 类 |
| 类别 | 据 Zenodo 记录，原始数据覆盖 10 类（含 blue stain、overgrown）；本项目使用 8 类子集，不含上述两类 |
| 许可证 | [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/)（署名 4.0 国际） |
| 来源链接 | 数据：https://doi.org/10.5281/zenodo.4694695 ；论文：https://doi.org/10.12688/f1000research.52903.2 |
| 获取日期 | 2026-11（由 A 统一下载，原始数据不入库；子集导出页 URL 由 A 归档） |
| 使用方式 | 仅用于本课程项目；由 `src/wood_defect/data` 转换为 9134 张 224×224 分类裁剪图 |
| 修改说明 | 仅保留 8 类、按标注框裁剪到 224×224、按木材来源组重新划分三集合 |
| 署名要求 | 报告中注明数据集名称、作者、来源链接、许可证与修改说明；不得暗示原作者背书 |

> CC BY 4.0 要求：署名、附许可证链接、标明是否修改。本项目对原始标注做了裁剪与重划分（属修改），须在报告中说明。

## 2. 软件与依赖

| 软件 | 版本 | 许可证 | 用途 |
|---|---|---|---|
| Python | 3.11 | PSF License | Paddle 运行环境 |
| [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) | 3.3.0 | Apache-2.0 | 正式模型、训练、验证、测试与 Grad-CAM |
| PyTorch / torchvision | 2.11.0 / 0.26.0 | BSD-3-Clause | 迁移前探索记录 |
| pytest | 9.1.1 | MIT | 单元测试 |
| matplotlib | 3.11 | PSF-based（Matplotlib License） | 14 张图表 |
| pandas | 3.0 | BSD-3-Clause | 结果表处理 |
| numpy | 2.4.6 | BSD-3-Clause | 数值计算 |
| Pillow | 12.2.0 | MIT-CMU（HPND） | 图像裁剪与读取 |
| Git LFS | 3.5.1 | MIT | 权重文件存储（成员分支） |

正式实验版本锁定见 `requirements-paddle-gpu.txt`、`requirements-paddle-analysis.txt` 与 `pyproject.toml`；`requirements.txt` 保留用于仅 CPU 的数据、模型和检查点检查。旧 PyTorch 版本只用于迁移前探索。

两个必选模型在 Paddle 中从零训练。安装使用 [PaddlePaddle Windows 官方说明](https://www.paddlepaddle.org.cn/documentation/docs/zh/install/pip/windows-pip.html)；正向与反向使用 Paddle 原生算子。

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

- [x] 补数据集原始发布链接（已按 Zenodo DOI 与论文 DOI 归档；子集导出页 URL 由 A 归档）
- [ ] A 复核来源判定：确认 3612 张 8 类子集确系上述数据集的平台导出，而非第三方转载
- [ ] AIStudio 平台项目发布后补入项目地址
- [x] 正式模型统一从零训练，未启用预训练权重，无需补充权重来源

> 2026-12-15 复核：已对照 Zenodo 元数据补全数据记录题名、年份与 10 类→8 类的类别范围；数据出处、许可证、软件版本与报告引用已对齐 PaddlePaddle 正式实验。未决项仍为 A 对子集来源与导出页的独立复核，以及 AIStudio 发布后的项目地址回填。
