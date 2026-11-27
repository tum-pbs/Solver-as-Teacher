# SaT runtime subset: packaging-only extraction; upstream script demos may be omitted.
"""Vendored P3D model from tum-pbs/pde-transformer p3d-dev branch."""
from .p3d import (
    P3D_S, P3D_B, P3D_L, P3D_XL,
    P3DBackbone, PlaceholderModel,
    WrapperModel3D,
)