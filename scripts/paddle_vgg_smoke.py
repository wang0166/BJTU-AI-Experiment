"""One real-data Paddle VGG training and validation batch."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import paddle

from wood_defect.models.paddle_vgg11_bn import build_vgg11_bn
from wood_defect.training.paddle_data import build_dataloaders
from wood_defect.training.paddle_engine import build_optimizer, run_epoch


def main():
    paddle.set_device("gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu")
    train, valid, _, _ = build_dataloaders(ROOT / "processed" / "dataset-v1", batch_size=8, augmentation="conservative", seed=123, num_workers=0)
    model = build_vgg11_bn()
    optimizer = build_optimizer(model, {"optimizer": "sgd", "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0005})
    criterion = paddle.nn.CrossEntropyLoss()
    train_result = run_epoch(model, (next(iter(train)) for _ in range(1)), criterion, optimizer=optimizer, use_amp=paddle.device.is_compiled_with_cuda(), scaler=paddle.amp.GradScaler(init_loss_scaling=1024) if paddle.device.is_compiled_with_cuda() else None)
    valid_result = run_epoch(model, (next(iter(valid)) for _ in range(1)), criterion, use_amp=paddle.device.is_compiled_with_cuda())
    print({"train_loss": train_result["loss"], "valid_loss": valid_result["loss"], "train_samples": train_result["samples"], "valid_samples": valid_result["samples"]})


if __name__ == "__main__":
    main()
