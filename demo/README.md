# 本地模型演示前端

一个可选的浏览器演示页，用来在本机演示最终冻结的两个模型。界面采用紧凑的
检测台式布局：左侧为图片输入与示例，右侧为模型对比结果，底部为冻结测试指标。
页面会在本机 CPU 上同时运行 **VGG11-BN** 与 **ResNet18** 权重，展示预测类别、
置信度、8 类概率分布和与示例真实类别的对照。

![演示页面截图](preview.png)

## 启动

在仓库根目录执行：

```powershell
py -m demo.app
```

如果本机没有 `py` 启动器，请换成已安装依赖的解释器，例如 `python -m demo.app`；
本机上可用 `py -3.14 -m demo.app`。默认监听 `127.0.0.1:7860`，启动后打开：

<http://127.0.0.1:7860>

可通过环境变量调整监听地址：

```powershell
$env:DEMO_PORT = "7861"
$env:DEMO_HOST = "127.0.0.1"
py -m demo.app
```

依赖见 [requirements-demo.txt](../requirements-demo.txt)。当前开发环境为
Python 3.14.6、PyTorch 2.13.0+cpu、FastAPI 0.139.0。运行时不访问外网，
不需要原始数据集；只有最终权重、冻结记录和抽检图集需要在本地。

## 功能

- 点击、拖拽或按 `Ctrl+V` 粘贴上传 JPG / PNG / WebP 图片（最大 10 MB）；按 `Esc` 或点“清除”重置。
- 两个模型各自输出 Top-1 类别、置信度和耗时，用一张对比表呈现。
- 8 类概率并排显示为两组条形，按两个模型的平均概率排序。
- 显示两个模型是否一致；示例图会额外显示 sample ID、裁剪路径、真实类别与每个模型是否正确。
- 展开“模型输入”可查看 224 × 224 中心裁剪和预处理后的图片。
- 页面底部展示最终测试集的 Accuracy 与 Macro-F1，读取自已发布记录。
- 可用 `/?sample=3-14` 这样的链接直接打开并识别某个示例（示例 ID 见 `/api/info`）。

## 实现方式

正式的最终权重是 PaddlePaddle 的 `.pdparams` 文件，其内容是 NumPy 数组字典。
为了不改动正式实验环境，本演示不安装 PaddlePaddle，而是：

1. 读取 [`experiments_paddle/final_freeze.json`](../experiments_paddle/final_freeze.json)，
   得到两个最终模型的权重与配置路径；
2. 用 PyTorch 重建与 [`src/wood_defect/paddle_pipeline/models.py`](../src/wood_defect/paddle_pipeline/models.py)
   相同的两个网络；
3. 将 Paddle 的 BatchNorm 键（`_mean` / `_variance`）映射为 PyTorch 名称，
   并将 Paddle Linear 的 `[in, out]` 权重转置为 PyTorch 的 `[out, in]`，
   以严格模式加载权重；
4. 按训练配置做 RGB → 224 × 224 居中裁剪 → ImageNet 归一化，再在 CPU 上推理。

模型权重、配置和测试记录都只读使用，不改动冻结实验的任何文件。
如果 `.pdparams` 仍是 Git LFS 指针，服务启动时会抛出明确错误并提示先执行
`git lfs pull`。

## 示例图片

示例来自 [`docs/figures/member_e_spotcheck/`](../docs/figures/member_e_spotcheck)：
成员 E 的抽检拼图每格包含一张 224 × 224 的单张裁剪块，演示页按网格位置裁出这些
单张图片，不需要原始数据集。示例每类一张，选自在抽检复核中无标注争议的最终测试
集图片，仅用于界面演示，**不代表模型在测试集上的整体表现**；正式指标以
`experiments_paddle/final_test/` 下的记录为准。

## 验证

开发时做过以下一致性检查（都在 `demo/test_inference.py` 中，可重复运行）：

- 最终 `.pdparams` 权重以 `strict=True` 成功加载到重建的 PyTorch 网络；
- 从抽检拼图裁出的 160 张裁剪块上，ResNet18 / VGG11-BN 的分类准确率分别为
  80.00% 和 86.88%（该拼图集包含歧义样本，只作为转换正确性的粗略检查）；
- 与已发布测试预测 CSV 重叠的 31 张裁剪块上，两模型的 Top-1 类别 31/31 全部
  与发布记录一致，置信度最大差异约 0.03 / 0.05（来自抽样拼图的 JPEG 重编码）。

运行测试：

```powershell
py -m unittest discover -s demo -t . -v
```

## 目录

```text
demo/
├── app.py            # FastAPI 接口与静态页面
├── inference.py      # PyTorch 重建网络、权重映射与推理
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── test_inference.py
├── test_app.py
└── README.md
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 演示页面 |
| GET | `/api/info` | 类别、模型指标、示例列表（含 `crop_path` / `split` / `source_group`） |
| GET | `/api/samples/{sample_id}` | 示例裁剪图片，如 `/api/samples/0-08` |
| POST | `/api/predict` | `multipart/form-data`，字段名 `file`，返回两模型预测 |
| GET | `/api/docs` | FastAPI 自动接口文档 |

## 已知限制

- 演示只做单张缺陷裁剪图的八分类，不定位缺陷位置；上传整块木板时只使用中心
  224 × 224 区域。
- 推理在 CPU 上进行，延迟取决于本机配置；页面显示的单次耗时包含预处理。
- 没有加入 Grad-CAM 或批量预测；这些不属于本次演示页的范围。
- 示例和上传图片不会被保存到磁盘。
