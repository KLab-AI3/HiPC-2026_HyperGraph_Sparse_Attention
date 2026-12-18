"""VisionLongformer inference and ImageNet evaluation."""

from models.vision_longformer import VisionLongformer

from .common import forward, image_data, label, predict, transfer

__all__ = ["forward", "label", "load", "predict", "transfer"]


def load(method, device, options=None):
    """Load this model with its matching config, task head and input pipeline."""
    return image_data(VisionLongformer, "vision_longformer", method, device, options)
