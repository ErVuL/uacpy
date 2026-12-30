"""The settings records of a :class:`~uacpy.models.star.STAR` run:
:class:`StarGrid` (one launch's mesh) and :class:`StarSettings` (the run)."""

from dataclasses import dataclass
from typing import Tuple

from uacpy.core._records import FrozenRecord
from uacpy.core.run_settings import EngineSettings


@dataclass(frozen=True, eq=False)
class StarGrid(FrozenRecord):
    """The mesh of one launch of a :class:`STAR` run.

    Attributes
    ----------
    frequency : float
        The frequency (Hz) the launch solves.
    c_low : float
        Slowest horizontal phase speed (m/s) the slabs resolve.
    elements_per_wavelength : float
        Elements per shortest local wavelength.
    n_slabs : int
        Slabs in range.
    n_rows : int
        Rows of elements in depth, absorbing layer included.
    absorber_top : float
        Depth (m) the absorbing layer starts at; the floor of the mesh over a
        rigid or vacuum half-space.
    """

    frequency: float
    c_low: float
    elements_per_wavelength: float
    n_slabs: int
    n_rows: int
    absorber_top: float


@dataclass(frozen=True, eq=False)
class StarSettings(EngineSettings):
    """The settings one :class:`STAR` run resolved, before launching:
    ``STAR().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the field it produced.

    Attributes
    ----------
    grids : tuple of StarGrid
        One per launch, in launch order: one frequency each.
    notices : tuple of Notice
        What the run warns about: ``run`` and ``run_settings`` announce each
        as its ``category``.
    """

    grids: Tuple[StarGrid, ...]

    _TABLE_FIELD = 'grids'

    def __post_init__(self):
        # A list of dicts (the to_dict form) is stored as the tuple of grids
        # a frozen record holds.
        object.__setattr__(self, 'grids', tuple(
            g if isinstance(g, StarGrid) else StarGrid(**dict(g))
            for g in self.grids))
        super().__post_init__()
