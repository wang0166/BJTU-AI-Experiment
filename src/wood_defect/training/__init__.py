"""Training interfaces, loaded lazily for separate framework environments."""
from importlib import import_module

__all__ = ["ManifestDataset", "build_dataloaders", "compute_class_weights", "classification_metrics"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = "metrics" if name == "classification_metrics" else "data"
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
