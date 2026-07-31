"""General adversarial trajectory models."""

from .gan import AutoregressiveGAN, BaseGAN, DirectGAN

__all__ = ["BaseGAN", "DirectGAN", "AutoregressiveGAN"]
