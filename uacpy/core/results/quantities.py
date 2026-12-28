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

Which way is louder has one declaration, each kind's :attr:`Quantity.loss`,
read through :func:`is_loss`. Linear data is louder where its magnitude is
larger; for dB data two of the registered quantities are inverted —
transmission loss (``pressure`` in dB) and OASS reverberation, both
*losses*, so less of either is louder — and every other dB quantity is a
level. :meth:`Field.max`, the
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
from typing import Mapping, Optional, Tuple

import numpy as np

from uacpy.core.exceptions import ConfigurationError, UnavailableViewError


@dataclass(frozen=True)
class Quantity:
    """One physical quantity: the units it may carry, and how it renders.

    ``units`` maps a unit symbol to the axis / colorbar label for that
    pairing. A quantity with a single entry has no representational choice —
    reverberation is always a loss in dB — while ``pressure`` carries two:
    Pa and dB, because ``-20·log10|p|`` is the same field written
    differently.
    ``long_names`` maps the same symbols to the plain name an export writes
    as the CF ``long_name`` attribute, and ``export_names`` to the variable
    name an export gives the numbers in that unit where :attr:`name` would
    not say what they are (:meth:`export_name`).

    ``level`` is ``(reference, factor)`` for a quantity whose dB view is a
    level of its linear unit, ``factor·log10(|x| / reference)``
    (:func:`level_dB`): ``(1e-9, 20.0)`` for a particle velocity, dB re
    1 nm/s, ``(1e-12, 10.0)`` for an intensity, dB re 1 pW/m², and
    ``(1e-6, 20.0)`` for the received spectrum, whose level is the one-sided
    ``10·log10(E_f / 1 µPa²·s/Hz)`` below. ``None`` for every other
    quantity, pressure included, whose complex data's dB view stays the
    transmission loss ``-20·log10|p|``. ``one_sided`` says the quantity is
    a spectral density over positive frequencies whose level is one-sided:
    each bin's ``|x|²`` counts twice, for its negative frequency too, but
    at 0 Hz and at the Nyquist frequency, which have none (the received
    spectrum; Pierce, *Acoustics*, §2.8.2). That weight needs the
    bins' frequencies and the record's sample rate, which the values alone
    do not state, so its level is ``Field.dB``'s, and :func:`level_dB`
    refuses the kind.

    ``family`` is the physical quantity the kind is a case of (``'velocity'``
    for every particle-velocity component and for its length), the kind's
    own name for a quantity that is its own family; ``component`` the axis
    of a vector component (``'radial'``, ``'vertical'``, ``'x'``, ``'y'``,
    ``'z'``), ``None`` for any other kind. ``symbol`` is the mathtext a
    label names a component by, a template with one ``{}`` for the
    subscript of its axis (``'$v_{}$'``); ``None`` where a label says
    ``p``. ``loss`` says the dB view runs backwards, less of it louder
    (:func:`is_loss`). ``log_scale`` asks for the magnitude on a logarithmic
    scale (a ratio that runs over decades), and ``carrier_phase=False``
    says the phase carries no carrier, so a phase view of it is not checked
    against the grid's half wavelength. ``limits`` is the domain of the
    values, ``(low, high)``, ``high`` ``None`` where only the floor is
    fixed, and ``scale`` the colour class of the linear view:
    ``'cyclic'`` (an angle that wraps), ``'diverging'`` (signed about a
    neutral zero), ``'sequential'`` (unsigned) or ``None`` (a signed
    amplitude, the plotters' default).

    Labels are domain vocabulary, so they live here. The **colormap** does
    not: that is a rendering choice and belongs to
    ``uacpy.visualization.style``, which core must not depend on; the
    registry names the scale class and style.py maps the class to a map.
    """

    name: str
    units: Mapping[str, str]
    long_names: Mapping[str, str] = field(default_factory=dict)
    export_names: Mapping[str, str] = field(default_factory=dict)
    level: Optional[Tuple[float, float]] = None
    family: Optional[str] = None
    component: Optional[str] = None
    symbol: Optional[str] = None
    loss: bool = False
    one_sided: bool = False
    log_scale: bool = False
    carrier_phase: bool = True
    limits: Optional[Tuple[float, Optional[float]]] = None
    scale: Optional[str] = None

    def __post_init__(self):
        if self.family is None:
            object.__setattr__(self, 'family', self.name)

    def export_name(self, unit: str) -> str:
        """The variable name an export gives this quantity in ``unit``:
        its ``export_names`` entry, else :attr:`name`."""
        return self.export_names.get(unit, self.name)


#: The intensity families, active and reactive: products of pressure and
#: velocity, which no sum of their values superposes.
_INTENSITY_FAMILIES = ('intensity', 'reactive_intensity')

#: The families of the flow a vector sensor measures, each registered per
#: component (:func:`_component_quantities`): a particle velocity, and an
#: intensity, active or reactive.
_FLOW_FAMILIES = ('velocity',) + _INTENSITY_FAMILIES

#: The families of the medium record's uses: ρc·v, the specific impedance
#: p/v and the characteristic impedance ρc.
_MEDIUM_FAMILIES = ('rho_c_velocity', 'specific_impedance',
                    'characteristic_impedance')

#: The families of what else a VectorField method returns of a vector: its
#: direction and its energy density.
_DERIVED_FAMILIES = ('declination', 'azimuth', 'bearing', 'energy_density')

#: The families whose components a VectorField holds, each a
#: ``VectorField.quantity``: the flow, and the velocity in pressure units.
_VECTOR_FAMILIES = _FLOW_FAMILIES + ('rho_c_velocity',)

#: The components a vector quantity is registered for, in the order each
#: tuple of its kinds runs, with the word its labels open on. ``vertical``
#: and ``z`` are positive DOWN, as depth is, and the label says so; ``x``
#: and ``y`` are the horizontal axes of a sensor frame.
_COMPONENT_WORDS: Mapping[str, str] = MappingProxyType({
    'radial': 'Radial', 'vertical': 'Vertical (down)',
    'x': 'x', 'y': 'y', 'z': 'z (down)',
})


def _component_quantities(family: str, name: str, level_name: str,
                          unit: str, reference_unit: str,
                          level: Tuple[float, float],
                          symbol: str) -> Tuple[Quantity, ...]:
    """One :class:`Quantity` per vector component of ``family``, kind
    ``f'{family}_{component}'``: linear in ``unit``, labelled ``name``, and
    in dB its ``level_name`` re 1 ``reference_unit`` (``level``, as
    :class:`Quantity` reads it), named in a label by ``symbol``. Each long
    name is its label without the unit, opening in lower case like every
    other CF ``long_name`` of the registry (``'acoustic pressure'``); a
    title capitalises it."""
    def lower(text):
        return text[:1].lower() + text[1:]

    quantities = []
    for component, word in _COMPONENT_WORDS.items():
        linear, in_dB = f'{word} {name}', f'{word} {level_name}'
        quantities.append(Quantity(
            f'{family}_{component}',
            {unit: f'{linear} ({unit})',
             'dB': f'{in_dB} (dB re 1 {reference_unit})'},
            {unit: lower(linear), 'dB': lower(in_dB)}, level=level,
            family=family, component=component, symbol=symbol))
    return tuple(quantities)


# One quantity per component, so a component taken out of its vector keeps
# its label, CF long_name and export name. Each is a LEVEL in dB, not a
# loss: a velocity re 1 nm/s (Jacobsen & Juhl, *Fundamentals of General
# Linear Acoustics*, §4.3) and an intensity, active or reactive, re 1 pW/m²
# (Kim, *Sound Propagation*, Table 2.5, after ANSI S1.8 / ISO 1683).
# A 1.5 mPa RMS plane wave carries 1 nm/s and 1.5 pW/m² (Ainslie,
# *Principles of Sonar Performance Modelling*, §10.2.2.1).
# The reactive intensity is J, as Fahy, *Sound Intensity*, §4.5, names the
# imaginary part of the complex intensity.
_VELOCITY = _component_quantities('velocity', 'particle velocity',
                                  'velocity level', 'm/s', 'nm/s',
                                  (1e-9, 20.0), '$v_{}$')
_INTENSITY = _component_quantities('intensity', 'intensity',
                                   'intensity level', 'W/m²', 'pW/m²',
                                   (1e-12, 10.0), '$I_{}$')
_REACTIVE_INTENSITY = _component_quantities(
    'reactive_intensity', 'reactive intensity', 'reactive intensity level',
    'W/m²', 'pW/m²', (1e-12, 10.0), '$J_{}$')

def _derived_quantity(name: str, text: str, unit: str,
                      level: Optional[Tuple[str, str, Tuple[float, float]]]
                      = None, **plot) -> Quantity:
    """One :class:`Quantity` a ``VectorField`` method returns: ``text`` in
    ``unit`` and, when ``level`` is given as ``(level name, reference unit,
    (reference, factor))``, its level in dB (:class:`Quantity` reads the
    pair); ``plot`` its other fields (``family``, ``limits``, ``scale``).
    Each long name is its label without the unit, in lower case."""
    def lower(words):
        return words[:1].lower() + words[1:]

    units = {unit: f'{text} ({unit})'}
    names = {unit: lower(text)}
    if level is not None:
        level_name, reference_unit, pair = level
        in_dB = f'{level_name} (dB re 1 {reference_unit})'
        units['dB'] = in_dB
        names['dB'] = lower(level_name)
        return Quantity(name, units, names, level=pair, **plot)
    return Quantity(name, units, names, **plot)


#: The plot scale of an unsigned quantity: a sequential map from 0, the
#: top from the data.
_UNSIGNED = {'scale': 'sequential', 'limits': (0.0, None)}


# The length, direction and energy density of a vector: what the VectorField
# methods norm, declination, azimuth and energy_density return. A length is
# a level in dB as its components are (the same references). An angle is a
# direction, with no level. An energy density level is re 1 pJ/m³, factor 10
# (Kim, *Sound Propagation: An Impedance Based Approach*, Table 2.5,
# after ISO 1683:1983).
_MAGNITUDES = (
    _derived_quantity('velocity_magnitude', 'Particle velocity magnitude',
                      'm/s', ('Velocity level', 'nm/s', (1e-9, 20.0)),
                      family='velocity', **_UNSIGNED),
    _derived_quantity('intensity_magnitude', 'Intensity magnitude', 'W/m²',
                      ('Intensity level', 'pW/m²', (1e-12, 10.0)),
                      family='intensity', **_UNSIGNED),
    _derived_quantity('reactive_intensity_magnitude',
                      'Reactive intensity magnitude', 'W/m²',
                      ('Reactive intensity level', 'pW/m²', (1e-12, 10.0)),
                      family='reactive_intensity', **_UNSIGNED),
)
# The direction of a vector, one kind per angle whatever the vector: a
# declination is signed about the horizontal; an azimuth, from a sensor's x
# axis toward its y axis, wraps in (-180, 180]; and an azimuth on north,
# east, down axes is a compass bearing, in [0, 360) as every bearing uacpy
# stores is.
_ANGLES = (
    _derived_quantity('declination', 'Declination', 'deg',
                      scale='diverging', limits=(-90.0, 90.0)),
    _derived_quantity('azimuth', 'Azimuth', 'deg', scale='cyclic',
                      limits=(-180.0, 180.0)),
    _derived_quantity('bearing', 'Bearing', 'deg', scale='cyclic',
                      limits=(0.0, 360.0)),
)
_ENERGY_DENSITIES = tuple(
    _derived_quantity(name, f'{text} density', 'J/m³',
                      (f'{text} density level', 'pJ/m³', (1e-12, 10.0)),
                      family='energy_density', **_UNSIGNED)
    for name, text in (('energy_density', 'Energy'),
                       ('potential_energy_density', 'Potential energy'),
                       ('kinetic_energy_density', 'Kinetic energy')))

# The medium of a vector sensor and what it turns the velocity into. ρc·v of
# every component, in Pa (Jensen et al., Computational Ocean Acoustics,
# §10.8, Eq. 10.65, writes the ρc pre-weights that give the velocity
# the units of pressure); p/v of the radial and vertical components, the
# field's own ratio cell by cell (Fahy, Sound Intensity, §3.7.3); and
# ρc of the medium itself.
_RHO_C_VELOCITY = tuple(
    Quantity(f'rho_c_velocity_{component}',
             {'Pa': f'ρc·v_{component} (Pa)'},
             {'Pa': f'{word[:1].lower()}{word[1:]} ρc·v'},
             family='rho_c_velocity', component=component,
             symbol='ρc·$v_{}$')
    for component, word in _COMPONENT_WORDS.items())
# p/v runs over decades and is unbounded where v passes through zero, so its
# magnitude is drawn on a log scale; in the ratio the carrier cancels, so its
# phase has none to alias.
_SPECIFIC_IMPEDANCE = tuple(
    Quantity(f'specific_impedance_{component}',
             {'Pa·s/m': f'p/v_{component} (Pa·s/m)'},
             {'Pa·s/m': f'{component} specific impedance p/v'},
             family='specific_impedance', component=component,
             symbol='$Z_{}$', log_scale=True, carrier_phase=False)
    for component in ('radial', 'vertical'))
_CHARACTERISTIC_IMPEDANCE = Quantity(
    'characteristic_impedance',
    {'Pa·s/m': 'Characteristic impedance ρc (Pa·s/m)'},
    {'Pa·s/m': 'characteristic impedance'})
# The length of a vector in pressure units, what norm returns for one.
_RHO_C_VELOCITY_DERIVED = (
    _derived_quantity('rho_c_velocity_magnitude', 'ρc·v magnitude', 'Pa',
                      family='rho_c_velocity', **_UNSIGNED),)

#: Every quantity a Field may carry. The first unit listed is the default.
QUANTITIES: Mapping[str, Quantity] = {
    q.name: q for q in (
        # Pressure carries two units: linear Pa (complex narrowband, H(f),
        # or a real time trace) and dB, which *is* transmission loss. It is
        # the one quantity whose dB is a loss of its linear values; a vector
        # component's (registered after it) is a level re 1 nm/s or
        # 1 pW/m². Pa and dB are one quantity, which is why a RAM TL field
        # and a Kraken complex field share a colour scale. An export names
        # each unit's numbers for what they are: the dB view is the
        # transmission loss, the dB ratio of the intensity at a field point
        # to that at 1 m from the source (Jensen et al., Computational Ocean
        # Acoustics, §1.3.4 and §2.3.5).
        Quantity('pressure', {'Pa': 'Pressure (Pa)', 'dB': 'TL (dB)'},
                 {'Pa': 'acoustic pressure', 'dB': 'transmission loss'},
                 {'dB': 'transmission_loss'}, symbol='p', loss=True),
        # The received spectrum, the transform of a received pressure trace
        # (Field.to_transfer_function of p(t)): source spectrum × channel
        # transfer function, a density in Pa per hertz. It carries the
        # source, so it is no transmission loss and no model's H(f); its
        # dB view is a LEVEL, the one-sided sound-exposure spectral density
        # level E_f = 2|X|² re 1 µPa²·s/Hz, |X|² at 0 Hz and at the Nyquist
        # frequency (Pierce, Acoustics, §2.8.2), so the sum of E_f·Δf
        # over the band is the trace's ∫p²dt.
        Quantity('received_spectrum',
                 {'Pa·s': 'Received spectrum (Pa·s)',
                  'dB': 'Received spectrum level (dB re 1 µPa²·s/Hz)'},
                 {'Pa·s': 'received spectrum',
                  'dB': 'received spectrum level'},
                 {'Pa·s': 'received_spectrum',
                  'dB': 'received_spectrum_level'},
                 level=(1e-6, 20.0), one_sided=True),
        # A loss, not a level: OASES writes -10·log10 E[|p_scat|²], so the
        # axis rises as the scattered field weakens. Labelled for what the
        # numbers are, since the plot is where the direction is read off.
        # The loss rests on REVINT (module docstring). REVRAN's block at
        # oassun26.f:633-638 is byte-identical arithmetic and is NOT the
        # routine behind the data: it accumulates a cross-range covariance
        # and writes CFF(1,1), while REVINT writes CFFs, the array
        # unoass21.f:38 equivalences to the XS that PLTLOS plots into the
        # .plt uacpy reads. Option 'r' reaches REVINT; REVRAN belongs to the
        # capital-'C' CCONTU contour branch (unoass21.f:626-628). OASES
        # option letters are case-sensitive: lowercase 'c' sets ICONTU, the
        # depth-integrand contours (unoass21.f:602-604), which reach neither
        # routine.
        Quantity('reverberation',
                 {'dB': 'Reverberation loss (dB re unit source)'},
                 {'dB': 'reverberation loss'}, loss=True),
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
                 {'1': 'probability of detection'}, limits=(0.0, 1.0)),
        # A matched-field / range-Doppler ambiguity surface: correlation
        # power against a hypothesis, normalised by its own maximum, so the
        # peak is 0 dB by construction and every cell says how far under the
        # best hypothesis it sits. dB only, like reverberation: the peak
        # power it is relative to is kept on the Field (Field.reference), so
        # the linear surface is reference * 10**(dB / 10) and a linear unit
        # would be a second spelling of the same values; reading it in dB re
        # max is what makes sidelobes visible. It is a LEVEL, not a
        # loss (more of it is a better match), which is what its ``loss``
        # left False already says.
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
        *_VELOCITY, *_INTENSITY, *_REACTIVE_INTENSITY,
        *_MAGNITUDES, *_ANGLES, *_ENERGY_DENSITIES,
        *_RHO_C_VELOCITY, *_RHO_C_VELOCITY_DERIVED, *_SPECIFIC_IMPEDANCE,
        _CHARACTERISTIC_IMPEDANCE,
    )
}


def is_loss(kind: str) -> bool:
    """Whether ``kind``'s dB view is a loss rather than a level: its numbers
    run BACKWARDS, less of them louder (:attr:`Quantity.loss`, set on
    ``'pressure'``, whose dB view is the transmission loss, and on
    ``'reverberation'``). A loss is what a source level can be subtracted
    from and what an intensity sum has to invert before adding; a level, a
    residual, a normalised ambiguity power and a signal excess are none of
    those. The registry is the only declaration: ``uacpy.visualization``
    asks here for the axis direction rather than keeping a copy, so a new
    kind declares it once and every consumer follows. A kind the registry
    does not hold is no loss."""
    spec = QUANTITIES.get(str(kind))
    return spec is not None and spec.loss


def _kind_of(family: str, component: Optional[str] = None) -> str:
    """The kind registered for ``family`` and ``component``
    (:attr:`Quantity.family`, :attr:`Quantity.component`):
    ``_kind_of('velocity', 'x')`` is ``'velocity_x'``,
    ``_kind_of('velocity')`` the velocity's length. The one way a kind name
    is built from its parts; a pair that names no kind, or several, is
    refused."""
    kinds = [q.name for q in QUANTITIES.values()
             if q.family == family and q.component == component]
    if len(kinds) != 1:
        raise ConfigurationError(
            f"quantities: family={family!r}, component={component!r} names "
            f"{len(kinds)} registered kinds ({', '.join(kinds) or 'none'}), "
            f"not one.")
    return kinds[0]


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


def level_dB(kind: str, values) -> Optional[np.ndarray]:
    """``values`` as a level in dB re ``kind``'s registered reference, or
    ``None`` for a kind with no :attr:`Quantity.level`.

    ``factor·log10(|values| / reference)``: ``20·log10(|v| / 1 nm/s)`` for
    a particle velocity, ``10·log10(|I| / 1 pW/m²)`` for an intensity,
    active or reactive, whose sign (the direction of the flow) the
    magnitude drops. The level of ``pressure`` is not defined here, since
    the dB view of a complex pressure field is its transmission loss
    (:func:`~uacpy.core.acoustics.transmission_loss_dB`). The received
    spectrum's reference is registered, 1 µPa·s (``20·log10``), but its
    level is one-sided, each bin weighed by its frequency, which only
    ``Field.dB`` knows, so it is refused here.

    A cell no energy reached is an exact zero, and its level is ``-inf``,
    as its transmission loss is ``+inf``. A ``NaN`` no-data cell stays
    ``NaN``.

    Parameters
    ----------
    kind : str
        A registered Field kind (:data:`QUANTITIES`).
    values : array_like
        The linear values, real or complex, in the kind's first unit.

    Returns
    -------
    numpy.ndarray or None
        The level, same shape as ``values``; ``None`` when ``kind`` has no
        registered level.

    Raises
    ------
    UnavailableViewError
        A one-sided kind (:attr:`Quantity.one_sided`, the received
        spectrum; code ``field.no_level``, ``parameter='kind'``): its
        level weighs each bin by whether it has a negative-frequency twin,
        which the values alone do not say; ``Field.dB`` of the spectrum
        gives it.
    """
    if quantity(kind).one_sided:
        raise UnavailableViewError(
            f"level_dB: {kind!r} is a one-sided spectral density, whose "
            f"level counts each bin twice but at 0 Hz and at the Nyquist "
            f"frequency; the values alone do not say which bins those "
            f"are.",
            remediation="Read Field.dB of the spectrum, which weighs its "
                        "bins by its frequency axis and its sample_rate.",
            code='field.no_level', parameter='kind')
    return _level_dB(kind, values)


def _level_dB(kind: str, values) -> Optional[np.ndarray]:
    """:func:`level_dB` with no refusal of a one-sided kind: the
    conversion ``factor·log10(|values| / reference)`` of the values as
    given, for ``Field`` to apply to a one-sided density it has weighed
    by bin."""
    level = quantity(kind).level
    if level is None:
        return None
    reference, factor = level
    with np.errstate(divide='ignore'):
        return factor * np.log10(np.abs(np.asarray(values)) / reference)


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
    'latitude_deg': 'deg', 'longitude_deg': 'deg',
    'phase_speed': 'm/s', 'wavenumber': 'rad/m',
})


def coordinate_unit(name: str) -> str:
    """The unit of coordinate ``name`` (:data:`COORDINATE_UNITS`), or ``''``
    for a unitless one."""
    return COORDINATE_UNITS.get(str(name), '')
