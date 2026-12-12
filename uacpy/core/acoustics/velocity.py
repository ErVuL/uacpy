"""Particle velocity and acoustic intensity from a complex pressure grid.

The linearised momentum equation ``ρ ∂v/∂t = −∇p`` in uacpy's ``exp(+iωt)``
convention (outgoing waves ``exp(−ikr)``) gives

    ``v = (i / (ωρ)) ∇p``

(Fahy, *Sound Intensity*, §4.4; Jensen et al., *Computational Ocean
Acoustics*, eq. 10.63 writes the conjugate form for ``exp(−iωt)``).
A plane wave ``exp(−ikx)`` then moves the water at ``v_x = p/(ρc)``, along
its propagation. :func:`particle_velocity` takes the gradient of a complex
pressure on a ``(depth, range)`` grid by finite differences: ``v_r`` is
positive away from the source and ``v_z`` positive **down**, like the depth
axis. It takes the density in g/cm³, as every density input of the package,
and converts it to kg/m³ for the equation.

The stencil, per cell and per axis, uses only *usable* samples: in the
cell's medium (the ``medium`` labels) and finite. ``∂p/∂z`` jumps with ``ρ``
across a fluid–fluid interface while ``p`` and the normal velocity do not
(Jensen et al., §5.12.2, eq. 5.290), so a difference never spans two media.

* **central**, where both adjacent samples are usable: the three-point
  second-order difference on uneven spacing ``h1``, ``h2``, with error
  ``h1·h2·p'''/6`` (``h²·p'''/6`` on even spacing, where on ``exp(ikx)`` it
  reads ``sin(kh)/(kh)`` of the true gradient; Sauer, *Numerical Analysis*,
  §5.1, gives the even formula, and the uneven error follows from the same
  Taylor expansion);
* **one-sided second order**, otherwise, on the next two adjacent usable
  samples on one side (``(−3, 4, −1)/(2h)`` on even spacing, Sauer, §5.1,
  Exercise 8; the Taylor expansion gives its error term, ``h²·p'''/3``,
  twice the central one);
* **two-point first order**, where only one adjacent sample is usable;
* NaN, where none is.

:func:`complex_intensity` is ``½·p·conj(v)`` of complex amplitudes (active
intensity its real part, reactive its imaginary part) and
:func:`instantaneous_intensity` is ``p(t)·v(t)`` of real traces.

Five private functions do the arithmetic of the
:class:`~uacpy.core.results.VectorField` methods on what a vector is made
of, from inputs the vector has already checked:
:func:`_vector_magnitude` is the length of a vector
(:meth:`~uacpy.core.results.VectorField.norm`), :func:`_declination_deg`
and :func:`_azimuth_deg` its two angles (a zero vector has no direction:
NaN), and :func:`_mean_energy_density` and
:func:`_instantaneous_energy_density` the potential and kinetic energy
densities of a pressure and its particle velocity, from complex amplitudes
and from real traces (:meth:`~uacpy.core.results.VectorField.energy_density`).
The energy formulas are a fluid's: an elastic medium carries shear energy
they do not count.
"""

import warnings

import numpy as np

from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core._validate import (
    DENSITY_UNITS_SUSPECT, require_finite, require_positive,
    require_real_array, require_strictly_increasing)
from uacpy.core._warn_frames import USER_FRAME_SKIP

__all__ = ['particle_velocity', 'complex_intensity',
           'instantaneous_intensity']

#: The ``formula`` codes of a stencil record (:func:`_particle_velocity`),
#: which the derivation's accuracy checks read: no formula (NaN), two-point
#: first order, central and one-sided second order.
_NO_FORMULA, _TWO_POINT, _CENTRAL, _ONE_SIDED = 0, 1, 2, 3


def particle_velocity(pressure, *, depths, ranges, frequency, density,
                      medium=None) -> tuple[np.ndarray, np.ndarray]:
    """Return the particle velocity ``(v_r, v_z)`` (m/s) of a complex pressure on a ``(depth, range)`` grid.

    Finite differences that never cross a medium label or a non-finite
    sample; ``v_r`` positive away from the source, ``v_z`` positive down.

    Parameters
    ----------
    pressure : array_like
        Complex pressure, Pa, shape ``(..., n_depths, n_ranges)``; a NaN
        sample is left out of every difference and its cell is NaN, and with
        leading axes a sample counts only where finite in every slice.
    depths : array_like
        Depths, m, positive down, strictly increasing, any spacing.
    ranges : array_like
        Ranges, m, strictly increasing, any spacing.
    frequency : float or array_like
        Frequency, Hz, above 0: one, or ``(..., 1, 1)`` against the leading
        axes.
    density : float or array_like
        Density, g/cm³, above 0 and at most 20: one, or one per cell.
    medium : array_like of int, optional
        Medium label of each cell, ``(n_depths, n_ranges)``, whole numbers.
        Default is None: one medium.

    Returns
    -------
    v_r : numpy.ndarray
        Radial velocity, m/s, complex, the shape of ``pressure``.
    v_z : numpy.ndarray
        Vertical velocity, m/s, complex; NaN on an axis a cell has no usable
        neighbour along (a single depth gives NaN everywhere).

    Raises
    ------
    ConfigurationError
        ``velocity.shape_mismatch`` (an axis, ``density``, ``medium`` or
        ``frequency`` that does not fit ``pressure``),
        ``velocity.frequency_not_positive``, ``velocity.density_units`` (a
        density above 20, kg/m³ typed for g/cm³), ``velocity.medium_labels``
        (a label that is not a whole number), ``value.not_a_number``,
        ``value.not_finite``, ``axis.not_increasing``, ``value.not_positive``
        (density).

    Warns
    -----
    NumericsWarning
        Cells that took the two-point first-order difference, with their
        count and axis; once per call.

    See Also
    --------
    complex_intensity : The intensity of a pressure and its velocity.
    uacpy.Field.particle_velocity : The same on a Field.

    Notes
    -----
    Pass ``medium=`` for a field that spans the seabed: the pressure is
    continuous across a fluid-fluid interface, but its depth derivative jumps
    with the density.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import particle_velocity
    >>> f, c, rho = 100.0, 1500.0, 1.0
    >>> r = np.arange(0.0, 50.0, 0.5)
    >>> p = np.exp(-1j * 2 * np.pi * f / c * r)[None, :] * np.ones((3, 1))
    >>> vr, vz = particle_velocity(p, depths=[0.0, 1.0, 2.0], ranges=r,
    ...                            frequency=f, density=rho)
    >>> round(float(abs(vr[1, 50])) * 1000 * c, 3)
    0.993
    """
    who = 'uacpy.acoustics.particle_velocity'
    v_r, v_z, stencil = _particle_velocity(
        pressure, depths=depths, ranges=ranges, frequency=frequency,
        density=density, medium=medium, who=who, with_weights=False)
    _warn_two_point(stencil, who)
    return v_r, v_z


def _warn_two_point(stencil, who):
    """One ``NumericsWarning`` when a cell of ``stencil`` took the two-point
    first-order difference, naming how many did along each axis and the
    largest spacing among them."""
    counts, spacing = [], 0.0
    for axis in ('range', 'depth'):
        two = stencil[axis]['formula'] == _TWO_POINT
        n = int(np.count_nonzero(two))
        if n:
            counts.append(f"{n} cell(s) along {axis}")
            spacing = max(spacing,
                          float(np.max(stencil[axis]['spacing_max'][two])))
    if counts:
        warnings.warn(
            f"{who}: {' and '.join(counts)} have a single usable neighbour "
            f"on that axis and take the two-point first-order difference. "
            f"Its error is about k·h/2 of the gradient (k the wavenumber "
            f"along the axis, h the spacing, up to {spacing:g} m here), "
            f"first order where the other cells are second order. Give "
            f"those cells a second sample on their own side (same medium, "
            f"finite), or leave them out.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)


def _particle_velocity(pressure, *, depths, ranges, frequency, density,
                       medium, who, with_weights=True):
    """:func:`particle_velocity` reporting its refusals as ``who``, and the
    stencil it used: ``(v_r, v_z, stencil)``. It warns of nothing: the
    caller judges the stencil from the record.

    ``stencil`` is ``{'range': record, 'depth': record}``, each record a dict
    of per-cell arrays over ``(n_depths, n_ranges)``:

    * ``spacing_max`` — the largest distance (m) between the cell and a
      sample its formula uses; NaN where there is no formula;
    * ``formula`` — int8: 0 none (NaN), 1 two-point first order, 2 central
      second order, 3 one-sided second order;
    * ``weights`` — ``(n_depths, n_ranges, 3)``, the formula's three weights
      (1/m), 0 for an unused slot;
    * ``offsets`` — ``(n_depths, n_ranges, 3)``, each sample's signed distance
      from the cell (m), 0 for an unused slot.

    The slots hold the used samples in increasing order of offset, the
    unused ones last, so ``∂p ≈ Σ weights·p(cell + offsets)``.
    ``with_weights=False`` drops ``weights`` and ``offsets`` once each
    axis's difference is taken, keeping the two per-cell arrays a warning
    reads, about a sixth of the record's memory.
    """
    p = _pressure_grid(pressure, who)
    n_depths, n_ranges = p.shape[-2:]
    z = _grid_axis(depths, 'depths', n_depths, p.shape, who)
    r = _grid_axis(ranges, 'ranges', n_ranges, p.shape, who)
    f = _frequency(frequency, p.shape, who)
    rho = _density(density, (n_depths, n_ranges), who)
    labels = _medium_labels(medium, (n_depths, n_ranges), who)

    # One stencil for the whole stack: a sample left out of one leading
    # slice is left out of all of them.
    finite = np.all(np.isfinite(p), axis=tuple(range(p.ndim - 2)))
    # Non-finite samples carry weight 0 or sit in a cell set to NaN; zeroing
    # them (in the copy _pressure_grid made) keeps 0·inf out of the sums.
    p[~np.isfinite(p)] = 0.0
    factor = 1j / (2.0 * np.pi * f * rho)

    velocity, stencil = {}, {}
    for axis, x in (('range', r), ('depth', z)):
        along_depth = axis == 'depth'
        record, steps = _axis_stencil(x, finite, labels,
                                      along_depth=along_depth)
        dp = _apply(p, steps, record, along_depth=along_depth)
        dp *= factor
        velocity[axis] = dp
        if not with_weights:
            del record['weights'], record['offsets']
        stencil[axis] = record
    return velocity['range'], velocity['depth'], stencil


def _apply(p, steps, record, *, along_depth):
    """``Σ weights·p`` over the three slots, slot ``k`` reading the sample
    ``steps[..., k]`` away from the cell along depth (``along_depth``) or
    range: the difference at each cell, NaN where the record has no
    formula. One slot at a time, so the temporaries are the size of ``p``."""
    rows = np.arange(steps.shape[0])[:, None]
    cols = np.arange(steps.shape[1])
    dp = np.zeros(p.shape, dtype=np.complex128)
    for k in range(3):
        if along_depth:
            sample = p[..., rows + steps[..., k], cols]
        else:
            sample = p[..., rows, cols + steps[..., k]]
        sample *= record['weights'][..., k]
        dp += sample
    dp[..., record['formula'] == _NO_FORMULA] = np.nan
    return dp


def _axis_stencil(x, usable, labels, *, along_depth):
    """The stencil record along one axis of ``(n_depths, n_ranges)`` grids
    (depth when ``along_depth``, else range), and the ``(n_depths,
    n_ranges, 3)`` int8 step from the cell to each slot's sample along it.

    ``usable`` marks the finite samples and ``labels`` their medium
    (``None``: one medium); a neighbour is usable for a cell when it is
    finite and carries the cell's label, and only a usable cell takes a
    formula."""
    if along_depth:
        record, steps = _axis_stencil(
            x, usable.T, None if labels is None else labels.T,
            along_depth=False)
        return ({key: np.swapaxes(value, 0, 1)
                 for key, value in record.items()},
                np.swapaxes(steps, 0, 1))
    n_other, n = usable.shape

    def neighbour(step):
        # Sample j + step usable for cell j: on the grid, finite, same medium.
        ok = np.zeros((n_other, n), dtype=bool)
        if abs(step) < n:
            cell = slice(max(-step, 0), n - max(step, 0))
            other = slice(max(step, 0), n + min(step, 0))
            ok[:, cell] = usable[:, other]
            if labels is not None:
                ok[:, cell] &= labels[:, other] == labels[:, cell]
        return ok & usable

    left1, right1 = neighbour(-1), neighbour(1)
    left2, right2 = neighbour(-2), neighbour(2)
    central = left1 & right1
    # Not central, so at most one side has an adjacent usable sample.
    forward = ~central & right1 & right2
    backward = ~central & left1 & left2
    two_forward = ~central & right1 & ~right2
    two_backward = ~central & left1 & ~left2

    steps = np.zeros((n_other, n, 3), dtype=np.int8)
    steps[central] = (-1, 0, 1)
    steps[forward] = (0, 1, 2)
    steps[backward] = (-2, -1, 0)
    steps[two_forward] = (0, 1, 0)
    steps[two_backward] = (-1, 0, 0)
    cells = np.arange(n)
    offsets = np.empty((n_other, n, 3))
    for k in range(3):
        offsets[..., k] = x[cells + steps[..., k]] - x

    formula = np.full((n_other, n), _NO_FORMULA, dtype=np.int8)
    formula[two_forward | two_backward] = _TWO_POINT
    formula[central] = _CENTRAL
    formula[forward | backward] = _ONE_SIDED

    weights = np.zeros((n_other, n, 3))
    three = (formula == _CENTRAL) | (formula == _ONE_SIDED)
    slopes = _lagrange_slopes(*(offsets[..., k][three] for k in range(3)))
    for k, slope in enumerate(slopes):
        weights[..., k][three] = slope
    two = formula == _TWO_POINT
    h = offsets[..., 1][two] - offsets[..., 0][two]
    weights[..., 0][two] = -1.0 / h
    weights[..., 1][two] = 1.0 / h

    spacing_max = np.abs(offsets).max(axis=-1)
    spacing_max[formula == _NO_FORMULA] = np.nan
    record = {'spacing_max': spacing_max, 'formula': formula,
              'weights': weights, 'offsets': offsets}
    return record, steps


def _lagrange_slopes(o0, o1, o2):
    """Weights ``w_k = L_k'(0)`` of the quadratic through three samples at
    offsets ``o0 < o1 < o2`` (one of them 0, the cell): ``Σ w_k·p_k`` is the
    slope of that quadratic at the cell, the central formula when the
    offsets straddle 0 and the one-sided one when they do not."""
    return (-(o1 + o2) / ((o0 - o1) * (o0 - o2)),
            -(o0 + o2) / ((o1 - o0) * (o1 - o2)),
            -(o0 + o1) / ((o2 - o0) * (o2 - o1)))


def _shape_mismatch(message, parameter):
    return ConfigurationError(message, code='velocity.shape_mismatch',
                              parameter=parameter)


def _pressure_grid(pressure, who):
    """``pressure`` as a new complex128 array of at least two axes."""
    p = np.asarray(pressure)
    if not np.issubdtype(p.dtype, np.number):
        raise ConfigurationError(
            f"{who}: pressure must be complex numbers (Pa); got an array of "
            f"dtype {p.dtype}.", code='value.not_a_number',
            parameter='pressure')
    if p.ndim < 2:
        raise _shape_mismatch(
            f"{who}: pressure must have shape (..., n_depths, n_ranges); got "
            f"shape {p.shape}.", 'pressure')
    return p.astype(np.complex128)


def _grid_axis(values, name, n, shape, who):
    """``values`` as the ``n`` strictly increasing coordinates (m) of one
    grid axis of a pressure of ``shape``."""
    label = f"{who}: {name}"
    x = require_real_array(values, label, hint='m')
    require_finite(x, label, hint='m')
    if x.ndim != 1 or x.size != n:
        axis = 'depth' if name == 'depths' else 'range'
        raise _shape_mismatch(
            f"{who}: {name} must hold one value per {axis} of pressure "
            f"({n}, from pressure shape {shape}); got shape {x.shape}.",
            name)
    require_strictly_increasing(x, label)
    return x


def _frequency(frequency, shape, who):
    """``frequency`` (Hz) as an array broadcasting against a pressure of
    ``shape`` while staying constant over its last two axes."""
    label = f"{who}: frequency"
    f = require_real_array(frequency, label, hint='Hz')
    if f.ndim:
        padded = (1,) * (len(shape) - f.ndim) + f.shape
        fits = (f.ndim <= len(shape) and padded[-2:] == (1, 1)
                and all(a in (1, b) for a, b in zip(padded, shape)))
        if not fits:
            raise _shape_mismatch(
                f"{who}: frequency of shape {f.shape} does not fit pressure "
                f"of shape {shape}: it must be one value, or one per slice "
                f"of pressure's leading axes, shape (..., 1, 1).",
                'frequency')
    require_finite(f, label, hint='Hz')
    if np.any(f <= 0.0):
        raise ConfigurationError(
            f"{who}: frequency must be > 0 Hz; got "
            f"{float(f.ravel()[np.argmax(f.ravel() <= 0.0)])} Hz.",
            code='velocity.frequency_not_positive', parameter='frequency')
    return f


def _density(density, grid, who):
    """``density`` (g/cm³), one value or one per cell of ``grid``, in kg/m³.

    A value above :data:`~uacpy.core._validate.DENSITY_UNITS_SUSPECT` is a
    kg/m³ number in a g/cm³ slot and is refused, as every other density
    input of the package refuses it."""
    label = f"{who}: density"
    rho = require_real_array(density, label, hint='g/cm³')
    if rho.ndim and rho.shape != grid:
        raise _shape_mismatch(
            f"{who}: density must be one value or one per cell, shape "
            f"(n_depths, n_ranges) = {grid}; got shape {rho.shape}.",
            'density')
    require_positive(rho, label, hint='g/cm³')
    if np.any(rho > DENSITY_UNITS_SUSPECT):
        largest = float(np.max(rho))
        raise ConfigurationError(
            f"{who}: density={largest:g} reads as kg/m³; the argument is "
            f"g/cm³.",
            remediation=(f"Pass density={largest / 1000.0:g}." if rho.ndim == 0
                         else "Pass density / 1000, the array in g/cm³."),
            code='velocity.density_units', parameter='density')
    return rho * 1000.0                                   # g/cm³ → kg/m³


def _medium_labels(medium, grid, who):
    """``medium`` as one integer label per cell of ``grid``, ``None`` (one
    medium) kept as ``None``.

    Floats holding whole numbers are read as those integers. A fraction,
    NaN or inf, a bool, complex or text is refused: compared by value, a NaN
    label matches no sample, which would leave its cell without a stencil
    and NaN with no word."""
    if medium is None:
        return None
    labels = np.asarray(medium)
    if labels.shape != grid:
        raise _shape_mismatch(
            f"{who}: medium must hold one label per cell, shape "
            f"(n_depths, n_ranges) = {grid}; got shape {labels.shape}.",
            'medium')
    if np.issubdtype(labels.dtype, np.integer):
        return labels
    if np.issubdtype(labels.dtype, np.floating):
        whole = np.isfinite(labels) & (labels == np.trunc(labels))
        if np.all(whole):
            return labels.astype(np.int64)
        bad = int(np.argmin(whole.ravel()))
        got = f"{labels.ravel()[bad]} at flat index {bad}"
    else:
        got = f"an array of dtype {labels.dtype}"
    raise ConfigurationError(
        f"{who}: medium must hold one integer label per cell; got {got}.",
        remediation="Label each cell with the integer of its medium (0 for "
                    "the water, 1, 2, … below it), as an int array.",
        code='velocity.medium_labels', parameter='medium')


def complex_intensity(pressure, velocity) -> np.ndarray:
    """Return the complex intensity ``½·p·conj(v)`` (W/m²) of complex amplitudes.

    Its real part is the active intensity, the time-averaged power flow; its
    imaginary part the reactive intensity.

    Parameters
    ----------
    pressure : array_like
        Complex pressure amplitude, Pa.
    velocity : array_like
        Complex particle-velocity amplitude of one component, m/s, broadcast
        against ``pressure``.

    Returns
    -------
    numpy.ndarray
        The complex intensity of that component, W/m².

    See Also
    --------
    instantaneous_intensity : The same product on real traces.
    particle_velocity : The velocity of a pressure grid.

    Examples
    --------
    >>> from uacpy.acoustics import complex_intensity
    >>> c = complex_intensity(2.0 + 0j, 2.0 / 1.5e6)
    >>> round(float(c.real) * 1e6, 4), float(c.imag)
    (1.3333, 0.0)
    """
    return 0.5 * np.asarray(pressure) * np.conj(np.asarray(velocity))


def instantaneous_intensity(pressure, velocity) -> np.ndarray:
    """Return the instantaneous intensity ``p(t)·v(t)`` (W/m²) of real traces.

    Complex records are refused: the product of two analytic or baseband
    signals is not the power flow.

    Parameters
    ----------
    pressure : array_like
        Real pressure trace, Pa.
    velocity : array_like
        Real particle-velocity trace of one component, m/s, broadcast against
        ``pressure``.

    Returns
    -------
    numpy.ndarray
        The instantaneous intensity of that component, W/m².

    Raises
    ------
    ConfigurationError
        ``intensity.complex_trace`` (either trace complex).

    See Also
    --------
    complex_intensity : The intensity of complex amplitudes.

    Examples
    --------
    >>> from uacpy.acoustics import instantaneous_intensity
    >>> instantaneous_intensity([1.0, -1.0], [2.0, -2.0]).tolist()
    [2.0, 2.0]
    """
    who = 'uacpy.acoustics.instantaneous_intensity'
    for name, values in (('pressure', pressure), ('velocity', velocity)):
        if np.iscomplexobj(values):
            raise ConfigurationError(
                f"{who}: {name} must be a real trace; got complex values.",
                remediation="Pass the real time series (.real of an "
                            "analytic signal), or use complex_intensity "
                            "for complex amplitudes.",
                code='intensity.complex_trace', parameter=name)
    return np.asarray(pressure) * np.asarray(velocity)


def _squared_modulus(values):
    """``|values|²`` of a real or complex array, without the square root."""
    values = np.asarray(values)
    if np.iscomplexobj(values):
        return values.real ** 2 + values.imag ** 2
    return values.astype(float) ** 2


def _vector_magnitude(*components) -> np.ndarray:
    """Length ``√(Σ|cₖ|²)`` of a vector from its components, which broadcast
    together; real or complex. NaN in any component gives NaN.

    The length of a complex velocity (complex amplitudes, uacpy's peak
    phasors) is ``√2`` times the RMS particle speed, not, in general, its
    largest speed (equal only when the motion is linear): the tip of the
    vector traces an ellipse over a cycle (Fahy, *Sound Intensity*, §3.7.3). The length of an
    averaged vector is not the average of the lengths: take the length
    last.

    Parameters
    ----------
    *components : array_like
        The numeric components of one vector on one grid, at least one, as
        a VectorField holds them, in the unit of the vector.

    Returns
    -------
    ndarray
        The length, in the components' unit, of their broadcast shape (a
        NumPy float64 scalar for a scalar).
    """
    total = 0.0
    for component in components:
        total = total + _squared_modulus(component)
    return np.sqrt(np.asarray(total))[()]


def _declination_deg(horizontal, vertical) -> np.ndarray:
    """Declination (degrees) of a vector: the angle from the horizontal,
    ``degrees(arctan2(vertical, |horizontal|))``, positive down (``vertical``
    is positive down), in [−90, 90]. ``horizontal`` is the length of the
    horizontal part (a radial component, which may be negative on a return
    flow, or the length of ``(x, y)``): only its modulus counts. A zero
    vector (both exactly 0) has no direction: NaN, as for NaN in either.

    Parameters
    ----------
    horizontal, vertical : array_like
        The real horizontal component or its length, and the real vertical
        component, positive down, on one grid (a VectorField's, refused
        there when complex or in dB).

    Returns
    -------
    ndarray
        The declination, in degrees (a NumPy float64 scalar for a scalar).
    """
    h = np.asarray(horizontal, dtype=float)
    v = np.asarray(vertical, dtype=float)
    with np.errstate(invalid='ignore'):
        angle = np.degrees(np.arctan2(v, np.abs(h)))
    return np.where((h == 0) & (v == 0), np.nan, angle)[()]


def _azimuth_deg(x, y) -> np.ndarray:
    """Azimuth (degrees) of a vector: ``degrees(arctan2(y, x))``, from the
    x axis toward the y axis, in (−180, 180] (a vector along −x is +180°,
    never −180°). A vector with no horizontal part (x and y exactly 0) has no
    direction: NaN, as for NaN in either.

    Parameters
    ----------
    x, y : array_like
        The real horizontal components on one grid (a VectorField's, refused
        there when complex or in dB).

    Returns
    -------
    ndarray
        The azimuth, in degrees (a NumPy float64 scalar for a scalar).
    """
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    with np.errstate(invalid='ignore'):
        angle = np.degrees(np.arctan2(b, a))
    angle = np.where(angle == -180.0, 180.0, angle)
    return np.where((a == 0) & (b == 0), np.nan, angle)[()]


def _medium_value(values, who, name, unit):
    """``values`` (``density`` in g/cm³ or ``sound_speed`` in m/s, named by
    ``name``, ``unit`` its unit) as a float array, NaN kept for a cell in no
    medium, every other value finite and > 0; a density above
    :data:`~uacpy.core._validate.DENSITY_UNITS_SUSPECT` reads as kg/m³ and
    is refused (``velocity.density_units``). The rule of the medium a
    :class:`~uacpy.core.results.VectorField` records."""
    label = f"{who}: {name}"
    array = require_real_array(values, label, hint=unit, parameter=name)
    # NaN is a cell in no medium; a placeholder keeps the validator's flat
    # index and count those of the array the caller passed.
    require_positive(np.where(np.isnan(array), 1.0, array), label, hint=unit,
                     parameter=name)
    if name == 'density' and np.any(array > DENSITY_UNITS_SUSPECT):
        raise ConfigurationError(
            f"{label}={float(np.nanmax(array)):g} reads as kg/m³; the "
            f"argument is g/cm³.",
            remediation="Pass density / 1000, in g/cm³.",
            code='velocity.density_units', parameter='density')
    return array


def _energy_density(pressure, velocity, density, sound_speed, *,
                    instantaneous):
    """``(potential, kinetic)`` energy density (J/m³): ``|p|²/(d·ρ·c²)`` and
    ``ρ·Σ|vₖ|²/d`` with ``d`` 2 for real traces and 4 for the cycle mean of
    peak phasors. ``density`` is in g/cm³; NaN in it or in ``sound_speed``
    gives NaN."""
    divisor = 2.0 if instantaneous else 4.0
    pressure = np.asarray(pressure)
    rho = 1000.0 * np.asarray(density, dtype=float)
    c = np.asarray(sound_speed, dtype=float)
    shape = np.broadcast_shapes(pressure.shape,
                                *(np.shape(v) for v in velocity),
                                rho.shape, c.shape)
    potential = _squared_modulus(pressure) / (divisor * rho * c ** 2)
    speed_squared = 0.0
    for component in velocity:
        speed_squared = speed_squared + _squared_modulus(component)
    kinetic = rho * speed_squared / divisor
    return (np.broadcast_to(potential, shape).copy()[()],
            np.broadcast_to(kinetic, shape).copy()[()])


def _mean_energy_density(pressure, velocity, *, density, sound_speed
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Cycle-mean potential and kinetic energy density (J/m³) of complex
    amplitudes (peak phasors): ``|p|²/(4ρc²)`` and ``ρ·Σ|vₖ|²/4`` (Fahy,
    *Sound Intensity*, §4.6.2, Eq. 4.48). A plane wave splits its
    energy equally between the two.

    The formulas are a fluid's: in an elastic medium they leave out the
    shear energy, and the result there is not the total. A cell with NaN
    density or sound speed is a cell in no medium (above the surface, or in
    a vacuum): NaN density gives NaN in both parts; NaN sound speed gives a
    NaN potential part while the kinetic part, which does not use it, stays
    finite.

    Parameters
    ----------
    pressure : array_like
        Complex pressure amplitude (Pa).
    velocity : sequence of array_like
        The particle-velocity components (m/s), one array per component,
        each broadcast against ``pressure``.
    density, sound_speed : float or array_like
        The medium, density in g/cm³ and sound speed in m/s, broadcast
        against ``pressure``, NaN a cell in no medium, as a VectorField
        records them (checked there).

    Returns
    -------
    potential, kinetic : ndarray
        The two energy densities (J/m³), of the broadcast shape (NumPy
        float64 scalars for scalars).
    """
    return _energy_density(pressure, velocity, density, sound_speed,
                           instantaneous=False)


def _instantaneous_energy_density(pressure, velocity, *, density, sound_speed
                                  ) -> tuple[np.ndarray, np.ndarray]:
    """Potential and kinetic energy density (J/m³) of real traces:
    ``p²/(2ρc²)`` and ``ρ·Σvₖ²/2`` (Zotter & Frank, *Ambisonics*, §A.6.2;
    Kim, *Sound Propagation*, Eq. 5.1). The square of an
    analytic or baseband signal is not the energy of its trace, so the
    traces are real (a VectorField refuses complex ones,
    ``energy.complex_trace``). The arguments and the formulas' reach are
    those of :func:`_mean_energy_density`.

    Returns
    -------
    potential, kinetic : ndarray
        The two energy densities (J/m³), of the broadcast shape (NumPy
        float64 scalars for scalars).
    """
    return _energy_density(pressure, velocity, density, sound_speed,
                           instantaneous=True)
