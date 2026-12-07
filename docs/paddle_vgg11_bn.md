# PaddlePaddle VGG11-BN

`build_vgg11_bn()` 显式构建 `64-M-128-M-256-256-M-512-512-M-512-512-M` 特征层。每个卷积后接 BatchNorm 与 ReLU；分类头为全局平均池化、Dropout、`Linear(512, 8)`。输入为 NCHW 的 `224×224` RGB 图像，输出八类 logits。从随机初始化训练，不读取旧 PyTorch `.pt` 权重。

```python
import paddle
from wood_defect.models.paddle_vgg11_bn import build_vgg11_bn
from wood_defect.models.paddle_checkpoint import save_model_checkpoint, load_model_checkpoint

model = build_vgg11_bn()
model.eval()
with paddle.no_grad():
    logits = model(paddle.randn([1, 3, 224, 224]))
save_model_checkpoint(model, "checkpoints/vgg11_bn.pdparams")
restored, config = load_model_checkpoint("checkpoints/vgg11_bn.pdparams")
```

正式训练命令：

```powershell
python scripts/train_vgg_paddle.py --config configs/experiments/vgg_t05_unweighted_ce.json
```

训练读取已冻结的 `processed/dataset-v1/manifest.csv`，只用验证集 Macro-F1 选择最佳权重。`experiments_paddle/` 与旧 `experiments/` 分开。使用 `--resume` 可从同一 Paddle 检查点继续。

2026-12-07 的 Paddle 重训在第 33 轮早停，最佳第 23 轮，验证 Accuracy 0.84498、Macro-F1 0.74833。最佳权重为 `experiments_paddle/vgg_t05_unweighted_ce/best.pdparams`，SHA-256 为 `d8e2f71a7776edaedf1afd0821f8278e06e6bb9832480370ac15ea9ffc5c4670`。测试集尚未使用。
