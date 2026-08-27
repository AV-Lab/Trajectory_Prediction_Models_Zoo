"""Adversarial trajectory model family."""

from .context_gan import ContextGAN
from .gan import GAN

__all__ = [
    "GAN",
    "ContextGAN",
]
