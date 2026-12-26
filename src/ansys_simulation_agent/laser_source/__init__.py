"""Laser heat-source models."""

from .base import LaserSource
from .beer_lambert import VolumetricBeerLambertSource
from .dual_gaussian import DualDiscretePowerAudit, DualGaussianSurfaceSource
from .gaussian_surface import DiscretePowerAudit, GaussianSurfaceSource

# Preferred Phase 3 name; the old name remains an exact alias for frozen Phase 2.
SurfaceGaussianSource = GaussianSurfaceSource

__all__ = [
    "DiscretePowerAudit",
    "DualDiscretePowerAudit",
    "DualGaussianSurfaceSource",
    "GaussianSurfaceSource",
    "LaserSource",
    "SurfaceGaussianSource",
    "VolumetricBeerLambertSource",
]
