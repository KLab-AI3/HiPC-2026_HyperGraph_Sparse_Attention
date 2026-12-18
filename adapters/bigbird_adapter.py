"""BigBird inference and WikiHop evaluation."""

from models.bigbird import BigBird

from .common import forward, label, language_data, next_token, predict, prompt, transfer

__all__ = ["forward", "label", "load", "next_token", "predict", "prompt", "transfer"]


def load(method, device, options=None):
    """Load this model with its matching config, task head and input pipeline."""
    return language_data(BigBird, "bigbird", method, device, options)
