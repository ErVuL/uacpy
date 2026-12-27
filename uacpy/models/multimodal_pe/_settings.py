"""The settings records of a :class:`~uacpy.models.multimodal_pe.MultimodalPE`
run: :class:`MultimodalGrid` (one launch's discretisation) and
:class:`MultimodalPESettings` (the run)."""

from dataclasses import dataclass
from typing import Tuple

from uacpy.core._records import FrozenRecord
from uacpy.core.run_settings import EngineSettings


@dataclass(frozen=True, eq=False)
class MultimodalGrid(FrozenRecord):
    """The discretisation of one launch of a :class:`MultimodalPE` run.

    Attributes
    ----------
    frequency : float
        The frequency (Hz) the launch solves.
    n_basis : int
        Sine functions the pressure is expanded on.
    dr : float
        Longest range step (m): the march is cut where the environment
        changes, and each section into equal steps. The farthest receiver
        range where nothing changes with range, which takes no marching.
    n_steps : int
        Range steps to the farthest receiver.
    absorber_top : float
        Depth (m) the absorbing layer starts at.
    zmax : float
        Depth (m) of the domain floor, absorbing layer included.
    """

    frequency: float
    n_basis: int
    dr: float
    n_steps: int
    absorber_top: float
    zmax: float


@dataclass(frozen=True, eq=False)
class MultimodalPESettings(EngineSettings):
    """The settings one :class:`MultimodalPE` run resolved, before launching:
    ``MultimodalPE().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the field it produced.

    Attributes
    ----------
    c0 : float
        The reference speed (m/s): the constructor's, or the one that centres
        the band ``xi_min`` to ``xi_max`` on 0.
    angle_max_deg : float
        The widest propagation angle in the water (degrees) ``c0`` and ``dr``
        carry.
    accuracy : float
        The budget of accumulated Padé error ``dr`` is chosen under.
    xi_min, xi_max : float
        The band of ``ξ = (k_r/k0)² − 1`` that angle and the media span.
    grids : tuple of MultimodalGrid
        One per launch, in launch order: one frequency each.
    peak_memory_bytes : int
        The memory the largest launch reaches (bytes): its square matrices
        and its field.
    notices : tuple of Notice
        What the run warns about: ``run`` and ``run_settings`` announce each
        as its ``category``.
    """

    c0: float
    angle_max_deg: float
    accuracy: float
    xi_min: float
    xi_max: float
    grids: Tuple[MultimodalGrid, ...]
    peak_memory_bytes: int

    _TABLE_FIELD = 'grids'

    def __post_init__(self):
        # A list of dicts (the to_dict form) is stored as the tuple of grids
        # a frozen record holds.
        object.__setattr__(self, 'grids', tuple(
            g if isinstance(g, MultimodalGrid) else MultimodalGrid(**dict(g))
            for g in self.grids))
        super().__post_init__()
