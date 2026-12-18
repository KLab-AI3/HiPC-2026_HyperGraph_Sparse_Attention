"""Local ImageNet folder or manifest reader. Installed as hipc_imagenet."""

from .loader import ImageNet, sample_image

__all__ = ["ImageNet", "sample_image"]
