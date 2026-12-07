from pathlib import Path

import numpy as np
import pytest
paddle = pytest.importorskip("paddle")
from paddle import nn

from wood_defect.models.paddle_vgg11_bn import build_vgg11_bn, get_model_config
from wood_defect.models.paddle_checkpoint import load_model_checkpoint, save_model_checkpoint


def test_vgg_structure_and_logits():
    model = build_vgg11_bn()
    layers = list(model.features.children())
    convs = [layer for layer in layers if isinstance(layer, nn.Conv2D)]
    assert [int(layer.weight.shape[0]) for layer in convs] == [64, 128, 256, 256, 512, 512, 512, 512]
    assert sum(isinstance(layer, nn.MaxPool2D) for layer in layers) == 5
    assert sum(int(p.numel()) for p in model.parameters() if not p.stop_gradient) == 9_230_088
    model.eval()
    with paddle.no_grad():
        logits = model(paddle.randn([1, 3, 224, 224]))
    assert list(logits.shape) == [1, 8]
    assert bool(paddle.isfinite(logits).all().item())


def test_native_checkpoint_round_trip(tmp_path: Path):
    model = build_vgg11_bn(dropout=0.2)
    model.eval()
    x = paddle.randn([1, 3, 224, 224])
    with paddle.no_grad():
        before = model(x).numpy()
    path = save_model_checkpoint(model, tmp_path / "model.pdparams")
    restored, config = load_model_checkpoint(path)
    with paddle.no_grad():
        after = restored(x).numpy()
    assert config == get_model_config(model)
    np.testing.assert_allclose(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [{"weights": "imagenet1k_v1"}, {"head_type": "standard"}, {"dropout": 1.0}])
def test_rejects_unsupported_configs(kwargs):
    with pytest.raises(ValueError):
        build_vgg11_bn(**kwargs)
