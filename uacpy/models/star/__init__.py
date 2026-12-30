"""
STAR (Slab Transfer by Algebraic Recursion): two-way propagation through fluid
and elastic media that change with range, on spectral elements. Experimental.

uacpy's own solver (``uacpy/native/star``) runs one frequency per launch.
"""

from uacpy.models.star._model import STAR
from uacpy.models.star._settings import StarGrid, StarSettings

__all__ = ['STAR', 'StarGrid', 'StarSettings']
