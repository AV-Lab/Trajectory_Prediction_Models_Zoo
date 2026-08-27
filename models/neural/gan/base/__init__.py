"""Shared generator and discriminator modules for trajectory GANs."""

from .discriminator import TrajectoryDiscriminator
from .generator import BaseGenerator, Generator

__all__ = [
    "BaseGenerator",
    "Generator",
    "TrajectoryDiscriminator",
]
