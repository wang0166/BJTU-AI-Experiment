"""Wood surface defect classification package.

Model imports are deferred to attribute access so that data-pipeline
subpackages (``wood_defect.data``) can run in environments without torch.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from wood_defect.models import build_model, build_vgg11_bn

__all__ = ["build_model", "build_vgg11_bn"]


def __getattr__(name: str):
    if name in __all__:
        from wood_defect import models  # local import: requires torch

        return getattr(models, name)
    raise AttributeError(f"module 'wood_defect' has no attribute {name!r}")
