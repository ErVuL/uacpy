"""
Multimodal parabolic equation (He & Guo, 2026): a one-way, wide-angle fluid PE
whose depth operator is projected on sine functions instead of a depth grid.

uacpy's own solver (``uacpy/native/multimodal_pe``) runs one frequency per
launch and takes range-dependent bathymetry, sound speed and layered seabeds.
"""

from uacpy.models.multimodal_pe._model import MultimodalPE
from uacpy.models.multimodal_pe._settings import (
    MultimodalGrid, MultimodalPESettings,
)

__all__ = ['MultimodalPE', 'MultimodalGrid', 'MultimodalPESettings']
