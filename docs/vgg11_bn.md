# VGG11-BN 模型使用说明

项目提供独立的 VGG11-BN 木材表面缺陷分类器。模型接收 `N×3×224×224` 图像张量，直接输出 `N×8` 未归一化 logits，不依赖 ResNet18、YOLO 或其他分类器。

## 环境

已验证环境：

- Python 3.14.6
- PyTorch 2.11.0+cu128
- torchvision 0.26.0+cu128
- pytest 9.1.1

安装项目及测试依赖：

```powershell
python -m pip install -e ".[test]"
```

也可以在仓库根目录直接运行测试，`pyproject.toml` 已将 `src/` 加入 pytest 导入路径：

```powershell
python -m pytest -q
```

## GAP 紧凑头

从零训练默认使用 GAP 头，参数更少，适合当前数据规模和 8 GB 显存环境：

```python
from wood_defect.models import build_model

model = build_model(
    "vgg11_bn",
    num_classes=8,
    weights="none",
    head_type="gap",
    dropout=0.5,
)
```

## Standard 标准头

若教师允许 ImageNet 预训练，使用标准 VGG 分类头并替换最终八分类层：

```python
from wood_defect.models import build_vgg11_bn

model = build_vgg11_bn(
    num_classes=8,
    weights="imagenet1k_v1",
    head_type="standard",
    dropout=0.5,
)
```

首次使用 ImageNet 权重时，torchvision 会下载权重文件。正式比较前必须保证 VGG11-BN 与 ResNet18 使用相同初始化政策。

## 前向传播

```python
import torch

images = torch.randn(4, 3, 224, 224)
logits = model(images)       # [4, 8]，未执行 softmax
probabilities = logits.softmax(dim=1)
predictions = logits.argmax(dim=1)
```

训练时将 logits 直接交给 `torch.nn.CrossEntropyLoss`，不要先执行 softmax。

## 保存与恢复

检查点包含模型状态以及模型标识、类别数、权重来源、分类头类型和输入尺寸等重建元数据：

```python
from wood_defect.models import load_model_checkpoint, save_model_checkpoint

save_model_checkpoint(model, "checkpoints/vgg11_bn.pt")

restored_model, restored_config = load_model_checkpoint(
    "checkpoints/vgg11_bn.pt",
    map_location="cpu",
)
restored_model.eval()
```

加载过程使用严格状态字典匹配。结构不一致、键缺失或元数据缺失时会直接报错，不会静默执行部分加载。

## 冒烟测试

默认在 CUDA 可用时使用 GPU，运行单 batch 训练、检查点往返和训练 batch size 显存探测：

```powershell
python scripts/vgg_smoke_test.py
```

输出写入 `artifacts/vgg_smoke_test.log`。若只验证 CPU 路径：

```powershell
python scripts/vgg_smoke_test.py --device cpu --probe-batches 2
```

标准头的显存探测示例：

```powershell
python scripts/vgg_smoke_test.py --head-type standard --probe-batches 2,4,8,16
```

冒烟测试只证明模型结构、梯度和检查点可运行，不代表真实数据准确率，也不能替代正式训练与验证。
