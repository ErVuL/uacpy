"""The physical quantities a :class:`~uacpy.core.results.Field` can carry.

A Field is described on three independent axes — ``kind`` (what it is),
``unit`` (what it is measured in) and the data's ``dtype`` (how it is stored).
This module is the registry behind the first two: it names every quantity the
package produces, the units each may be expressed in, and how each pairing is
labelled.

The registry exists so those facts have one home. Re-derived per consumer they
diverge, and each consumer gets a different one wrong: the axis label becomes a
hardcoded string in one plotter, the colour limits a test on the render mode in
the next, and nothing reconciles them. Registering
a quantity here is what makes a new Field kind a *data* edit rather than a
hunt through the plotters.

Deliberately **not** modelled: unit conversion or dimensional analysis.

Which way is louder has one declaration, :data:`LOSS_KINDS`, read through
:func:`is_loss`. Linear data is louder where its magnitude is larger; for dB
data two of the registered quantities are inverted — transmission loss
(``pressure`` in dB) and OASS reverberation, both *losses*, so less of either
is louder — and every other dB quantity is a level. :meth:`Field.max`, the
incoherent :meth:`Field.superpose` and the plotters ask :func:`is_loss`
for dB data, never ``unit`` alone.

The reverberation direction is not a convention uacpy chose. OASS's
``kind='reverberation'`` data is -10*log10 E[|p_scat|^2], REVINT's dB
conversion at oassun26.f:853-858, where CVMAGS squares an accumulator that is
already an intensity, VCLIP floors it at 1e-30, and VALG10 then VSMUL by -5E0
give the -10*log10 on that intensity. The leading minus makes it a LOSS: a
larger value is a weaker scattered field, and RL = SL - this; uacpy's reader
applies no sign change. Not transmission loss, though, so it does not compare
against a TL field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from uacpy.core.exceptions import ConfigurationError


@dataclass(frozen=True)
class Quantity:
    """One physical quantity: the units it may carry, and how it renders.

    ``units`` maps a unit symbol to the axis / colorbar label for that
    pairing. A quantity with a single entry has no representational choice —
    reverberation is always a loss in dB — while ``pressure`` carries two,
    because ``-20·log10|p|`` is the same field written differently.
    ``long_names`` maps the same symbols to the plain name an export writes
    as the CF ``long_name`` attribute, and ``export_names`` to the variable
    name an export gives the numbers in that unit where :attr:`name` would
    not say what they are (:meth:`export_name`).

    Labels are domain vocabulary, so they live here. The **colormap** does
    not: that is a rendering choice and belongs to
    ``uacpy.visualization.style``, which core must not depend on.
    """

    name: str
    units: Mapping[str, str]
    long_names: Mapping[str, str] = field(default_factory=dict)
    export_names: Mapping[str, str] = field(default_factory=dict)

    def export_name(self, unit: str) -> str:
        """The variable name an export gives this quantity in ``unit``:
        its ``export_names`` entry, else :attr:`name`."""
        return self.export_names.get(unit, self.name)


#: Every quantity a Field may carry. The first unit listed is the default.
QUANTITIES: Mapping[str, Quantity] = {
    q.name: q for q in (
        # Pressure is the only quantity with several units: linear Pa
        # (complex narrowband, H(f), or a real time trace) and dB, which
        # *is* transmission loss. They are one quantity, which is why a RAM
        # TL field and a Kraken complex field share a colour scale. Pa·s is
        # the received spectrum, the transform of a received pressure trace
        # (Field.to_transfer_function of p(t)): source spectrum × channel
        # transfer function, a density in Pa per hertz, captioned for what
        # it is so it is not read as a model's H(f). An export names each
        # unit's numbers for what they are: the dB view is the transmission
        # loss, the dB ratio of the intensity at a field point to that at
        # 1 m from the source (Jensen et al., Computational Ocean Acoustics,
        # §1.3.4 and §2.3.5).
        Quantity('pressure', {'Pa': 'Pressure (Pa)', 'dB': 'TL (dB)',
                              'Pa·s': 'Received spectrum (Pa·s)'},
                 {'Pa': 'acoustic pressure', 'dB': 'transmission loss',
                  'Pa·s': 'received spectrum'},
                 {'dB': 'transmission_loss', 'Pa·s': 'received_spectrum'}),
        # A loss, not a level: OASES writes -10·log10 E[|p_scat|²], so the
        # axis rises as the scattered field weakens. Labelled for what the
        # numbers are, since the plot is where the direction is read off.
        Quantity('reverberation',
                 {'dB': 'Reverberation loss (dB re unit source)'},
                 {'dB': 'reverberation loss'}),
        Quantity('signal_excess', {'dB': 'Signal excess (dB)'},
                 {'dB': 'signal excess'}),
        # An absolute received level, SL - TL: what a hydrophone at that cell
        # would measure. Its own quantity and NOT a loss, so it reads upward
        # on a 1-D cut and is never captioned "TL (dB)" — the reference is
        # the source's, not the unit source at 1 m a TL is quoted against.
        Quantity('level', {'dB': 'Level (dB re 1 µPa²)'},
                 {'dB': 'received level'}),
        # A signed RESIDUAL between two dB fields, not a level and not a loss:
        # zero means the two agree, and the sign says which way they differ.
        # It exists so a difference stops inheriting 'pressure', which would
        # caption it "TL (dB)" and invert a 1-D cut through it — both wrong
        # for a quantity whose zero is the meaningful value.
        Quantity('difference', {'dB': 'Difference (dB)'},
                 {'dB': 'difference in dB'}),
        Quantity('probability_of_detection', {'1': 'Probability of detection'},
                 {'1': 'probability of detection'}),
        # A matched-field / range-Doppler ambiguity surface: correlation
        # power against a hypothesis, normalised by its own maximum, so the
        # peak is 0 dB by construction and every cell says how far under the
        # best hypothesis it sits. dB only, like reverberation: the peak
        # power it is relative to is kept on the Field (Field.reference), so
        # the linear surface is reference * 10**(dB / 10) and a linear unit
        # would be a second spelling of the same values; reading it in dB re
        # max is what makes sidelobes visible. It is a LEVEL, not a
        # loss (more of it is a better match), which is what ``LOSS_KINDS``
        # leaving it out already says.
        Quantity('ambiguity', {'dB': 'Normalised power (dB re max)'},
                 {'dB': 'normalised ambiguity power'}),
        # Time-integrated squared pressure over one transient — Abraham's
        # energy flux density numerator (sect. 3.2.1.5), ISO 18405's sound
        # exposure. Its own quantity because a pulse's currency is energy,
        # not pressure: a level in dB re 1 µPa²·s answers a different
        # question from a level in dB re 1 µPa², and the two references must
        # never share a colorbar. A LEVEL, so more of it is more.
        Quantity('sound_exposure', {'dB': 'SEL (dB re 1 µPa²·s)'},
                 {'dB': 'sound exposure level'}),
        # The other half of the impulsive dual metric: "frequency-weighted
        # SEL and unweighted peak sound pressure level", either exceeding
        # its criterion being sufficient (Southall et al. 2019, abstract
        # and "Introduction and Overview"). Its own
        # quantity and not 'level', because a peak map and a mean-square
        # received-level map are both dB re 1 µPa² and are not the same
        # reading of the same field. A LEVEL, so more of it is more.
        Quantity('peak_pressure', {'dB': 'Peak SPL (dB re 1 µPa²)'},
                 {'dB': 'peak sound pressure level'}),
        # The band-limited impulse response Field.impulse_response returns
        # (and Field.to_time_trace with no waveform): sum H(f) e^{2πift} Δf, a
        # pressure ratio re a unit source at 1 m times hertz, so per second.
        # Its own quantity because a pressure axis would caption it Pa, and
        # a unit arrival reads about the bandwidth in value, not 1. Neither
        # a loss nor a dB quantity.
        Quantity('impulse_response', {'1/s': 'h(t) (1/s)'},
                 {'1/s': 'impulse response'}),
    )
}


#: dB quantities whose numbers run BACKWARDS — less of them is louder. A loss
#: is what a source level can be subtracted from and what an intensity sum has
#: to invert before adding; a level, a residual, a normalised ambiguity power
#: and a signal excess are none of those. This is the only
#: declaration: ``uacpy.visualization`` asks :func:`is_loss` for the axis
#: direction rather than keeping a copy, so a new kind is added here once and
#: every consumer follows.
#
# The reverberation entry rests on REVINT (module docstring). REVRAN's block
# at oassun26.f:633-638 is byte-identical arithmetic and is NOT the routine
# behind the data: it accumulates a cross-range covariance and writes
# CFF(1,1), while REVINT writes CFFs, the array unoass21.f:38 equivalences to
# the XS that PLTLOS plots into the .plt uacpy reads. Option 'r' reaches
# REVINT; REVRAN belongs to the capital-'C' CCONTU contour branch
# (unoass21.f:626-628). OASES option letters are case-sensitive: lowercase
# 'c' sets ICONTU, the depth-integrand contours (unoass21.f:602-604), which
# reach neither routine.
LOSS_KINDS = ('pressure', 'reverberation')


def is_loss(kind: str) -> bool:
    """Whether ``kind``'s dB view is a loss rather than a level."""
    return str(kind) in LOSS_KINDS


def quantity(kind: str) -> Quantity:
    """Look up ``kind``, or raise naming this module.

    Unknown kinds raise rather than falling back to a default: a silent
    default is how a mislabelled quantity reaches a plot looking correct.
    """
    try:
        return QUANTITIES[kind]
    except KeyError:
        raise ConfigurationError(
            f"unknown Field kind {kind!r}; register it in "
            f"uacpy/core/results/quantities.py. Known kinds: "
            f"{', '.join(sorted(QUANTITIES))}."
        ) from None


#: The dB quantities whose reference pressure the caller chooses
#: (``Field.sound_exposure_level(ref=)``, ``peak_sound_pressure_level(ref=)``),
#: each with the label naming a reference other than the registry's 1 µPa.
#: The Field records the squared reference (``Field.reference``).
_PRESSURE_REFERENCED_LABELS: Mapping[str, str] = MappingProxyType({
    'sound_exposure': 'SEL (dB re ({})²·s)',
    'peak_pressure': 'Peak SPL (dB re ({})²)',
})


def label(kind: str, unit: str, *, reference=None) -> str:
    """Axis / colorbar label for a ``(kind, unit)`` pairing.

    ``reference`` is the Field's :attr:`~uacpy.core.results.Field.reference`.
    On ``sound_exposure`` or ``peak_pressure`` in dB it is the squared
    reference pressure (Pa²·s for an exposure, Pa² for a peak), and a
    reference other than 1 µPa is named in the label —
    ``'SEL (dB re (20 µPa)²·s)'`` for 20 µPa. Every other kind ignores it.
    """
    q = quantity(kind)
    try:
        text = q.units[unit]
    except KeyError:
        raise ConfigurationError(
            f"{kind!r} is not measured in {unit!r}; "
            f"valid units: {', '.join(q.units)}."
        ) from None
    if reference is None or unit != 'dB' or kind not in _PRESSURE_REFERENCED_LABELS:
        return text
    micropascals = float(reference) ** 0.5 * 1e6
    if abs(micropascals - 1.0) <= 1e-9:
        return text
    return _PRESSURE_REFERENCED_LABELS[kind].format(f'{micropascals:g} µPa')


#: The unit of each coordinate name a result uses, what the CF ``units``
#: attribute of that exported axis says: SI axes unsuffixed, degree angles
#: named with ``_deg`` as every non-SI unit is. A name outside the table
#: (an element index, a mode number) is unitless and written without one.
COORDINATE_UNITS: Mapping[str, str] = MappingProxyType({
    'depth': 'm', 'range': 'm', 'source_depth': 'm',
    'receiver_depth': 'm', 'receiver_range': 'm',
    'x': 'm', 'y': 'm', 'z': 'm', 'along': 'm', 'position': 'm',
    'frequency': 'Hz', 'time': 's',
    'angle_deg': 'deg', 'bearing_deg': 'deg',
    'phase_speed': 'm/s', 'wavenumber': 'rad/m',
})


def coordinate_unit(name: str) -> str:
    """The unit of coordinate ``name`` (:data:`COORDINATE_UNITS`), or ``''``
    for a unitless one."""
    return COORDINATE_UNITS.get(str(name), '')
