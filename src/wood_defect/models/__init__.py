"""Model interfaces, loaded lazily so Paddle can run without PyTorch."""
from importlib import import_module

__all__ = [
    "MODEL_NAME", "VGG11BNConfig", "ResNet18Config", "available_models",
    "build_model", "build_vgg11_bn", "build_resnet18", "get_model_config",
    "load_model_checkpoint", "save_model_checkpoint",
]

_MODULES = {
    "MODEL_NAME": "vgg11_bn", "VGG11BNConfig": "vgg11_bn",
    "build_vgg11_bn": "vgg11_bn", "get_model_config": "vgg11_bn",
    "ResNet18Config": "resnet18", "build_resnet18": "resnet18",
    "available_models": "factory", "build_model": "factory",
    "load_model_checkpoint": "checkpoint", "save_model_checkpoint": "checkpoint",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value
