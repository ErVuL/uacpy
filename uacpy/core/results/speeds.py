"""The sound speeds a :class:`~uacpy.core.results.Field` carries for the
time-series synthesis: where its window opens, and how much travel time a
range span spans."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from uacpy.core._records import FrozenRecord
from uacpy.core.exceptions import ConfigurationError

__all__ = ['SoundSpeeds']


@dataclass(frozen=True, eq=False)
class SoundSpeeds(FrozenRecord):
    """Named sound speeds (m/s) of the medium a Field was computed in.

    Each None where its producer states none. A synthesis opens its record on
    the fastest (``water_max``, else ``waveguide_max``; ``surface`` competes)
    and times a range span with ``surface``, else ``waveguide_min``.

    Parameters
    ----------
    surface : float, optional
        Water speed at the sea surface of the first profile (Bellhop). Default
        is None.
    water_min : float, optional
        The slowest water-column speed (mpiramS anchors its window on it).
        Default is None.
    water_max : float, optional
        The fastest water-column speed (Bellhop); from arrivals, the fastest
        ``r / tau`` of a first arrival. Default is None.
    waveguide_min : float, optional
        The slowest compressional speed of the run's waveguide, water and every
        layer. Default is None.
    waveguide_max : float, optional
        The fastest compressional speed of the run's waveguide. Default is None.

    Raises
    ------
    ConfigurationError
        A speed that is not finite and positive.

    See Also
    --------
    uacpy.Field.speeds : The record a Field carries.
    uacpy.Field.impulse_response : A synthesis that places its record by them.

    Examples
    --------
    >>> import uacpy
    >>> speeds = uacpy.SoundSpeeds(surface=1500.0, water_max=1520.0)
    >>> speeds.water_max, speeds.waveguide_min
    (1520.0, None)
    """

    surface: Optional[float] = None
    water_min: Optional[float] = None
    water_max: Optional[float] = None
    waveguide_min: Optional[float] = None
    waveguide_max: Optional[float] = None

    _REPR_UNITS = {name: 'm/s' for name in ('surface', 'water_min', 'water_max',
                                            'waveguide_min', 'waveguide_max')}

    def __post_init__(self):
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is None:
                continue
            speed = float(value)
            if not np.isfinite(speed) or speed <= 0.0:
                raise ConfigurationError(
                    f"SoundSpeeds.{f.name}={value!r}: a sound speed is a "
                    f"finite positive number of m/s.")
            object.__setattr__(self, f.name, speed)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'SoundSpeeds':
        """Rebuild the record that ``to_dict`` wrote.

        Parameters
        ----------
        d : mapping
            The named speeds (m/s), None where none is stated.

        Returns
        -------
        SoundSpeeds
            The record.
        """
        return cls(**d)

    def with_waveguide(self, waveguide) -> 'SoundSpeeds':
        """Return this record with ``waveguide_min`` and ``waveguide_max`` filled from ``waveguide``.

        Only where this record states none.

        Parameters
        ----------
        waveguide : object or None
            A record with ``c_min`` and ``c_max`` (m/s), such as a run's
            ``run_settings.waveguide``; None returns this record.

        Returns
        -------
        SoundSpeeds
            The record.
        """
        if waveguide is None:
            return self
        return dataclasses.replace(
            self,
            waveguide_min=(self.waveguide_min if self.waveguide_min is not None
                           else waveguide.c_min),
            waveguide_max=(self.waveguide_max if self.waveguide_max is not None
                           else waveguide.c_max))
