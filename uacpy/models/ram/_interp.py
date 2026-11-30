"""The PE field resampled onto the receiver grid: the complex field
interpolated in depth, then its envelope in range with the modulus and the
phase apart."""

import numpy as np


def interp_envelope_to_receiver_grid(src_depths, src_ranges, psi,
                                      rcv_depths, rcv_ranges, *,
                                      carrier_rate=0.0):
    """Resample a complex PE field onto the receivers: in depth as the
    complex field, then in range as its envelope, modulus and phase apart.

    Depth. The binary keeps a depth every ``dz × ndz``, sized for the
    march's own accuracy, a few dozen samples per vertical wavelength. In
    depth the field has no carrier: it varies on the vertical wavenumbers
    of the modes, at most the medium's ``k``, so a linear interpolation of
    the complex field between two kept depths is faithful: its level dips
    by up to ``(k·H)²/8`` of the field (about 0.05 dB at a λ/29 ``dz``).
    It is the interpolation mpiramS makes of its depths
    (:func:`~uacpy.models.ram._mpirams._psif_on_receiver_depths`).

    Range. The Collins output grid is spaced ``dr·ndr``, sized for Padé
    march accuracy, with nothing tying it to the envelope's range Nyquist:
    even with the carrier divided out, a steep mode still turns by up to
    about a radian between two output ranges, and a complex interpolation
    averages across those turns and lowers the level. So in range the
    modulus, which has no carrier and varies on the modal-beat scale, is
    interpolated on its own, and the unit phasor is interpolated separately
    and renormalised, so it carries phase only and contributes nothing to
    the level. Measured on the ramgeo Pekeris field (100 m, 1500 m/s over
    1700 m/s, 1.8 g/cm³, 0.5 dB/λ) with output ranges dropped and read back
    from the rest, a complex interpolation of the envelope roughly doubles
    the median TL error of this one: 0.29 against 0.14 dB at 250 Hz over
    10 m steps, 0.67 against 0.33 dB at 400 Hz over 10 m, 1.75 against
    0.99 dB at 400 Hz over 20 m, with slightly smaller tails. In depth the
    two agree to three decimals in median TL error and complex error, from
    λ/12 to λ/2 steps, which is why depth
    takes the complex field and a derivative of it the ordinary linear
    bound. Near a pressure minimum, modulus and phase interpolated apart
    have no such bound: a range derivative reads them exactly only on the
    output ranges themselves.

    ``carrier_rate`` (rad/m, see :func:`_stability.collins_carrier_rate`) is
    the phase rate the backend baked into ψ. Linear interpolation of the
    unit phasor is only faithful while the rotation between two output
    samples stays under π, so the carrier is divided out on the output
    ranges, the slowly varying residual is interpolated, and the carrier is
    restored on the receiver ranges; the two are exact inverses at the
    output ranges, so a receiver on one reads the binary's sample.

    A receiver outside the binary's grid is NaN, and so is one read from a
    NaN sample (a sample nothing computed is no data); a receiver on a
    sample reads that sample alone."""
    psi = np.asarray(psi)
    src_r = np.asarray(src_ranges, dtype=float)
    rcv_r = np.atleast_1d(np.asarray(rcv_ranges, dtype=float))
    column = _linear(psi, src_depths, rcv_depths, axis=-2)
    if carrier_rate:
        column = column * np.exp(-1j * float(carrier_rate) * src_r)
    mag = np.abs(column)
    with np.errstate(invalid='ignore', divide='ignore'):
        unit = np.where(mag > 0.0, column / mag, 0.0)
    mag_out = _linear(mag, src_r, rcv_r, axis=-1)
    unit_out = _linear(unit, src_r, rcv_r, axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mod = np.abs(unit_out)
        unit_out = np.where(mod > 0.0, unit_out / mod, 1.0 + 0.0j)
    out = mag_out * unit_out
    if carrier_rate:
        out = out * np.exp(1j * float(carrier_rate) * rcv_r)
    return out


def _linear(values, positions, new, *, axis):
    """``values`` interpolated linearly along ``axis`` from the samples at
    ``positions`` (m, increasing) onto ``new``: NaN outside them and where a
    sample of nonzero weight is NaN; a point on a sample reads it alone."""
    x = np.asarray(positions, dtype=float)
    new = np.atleast_1d(np.asarray(new, dtype=float))
    v = np.moveaxis(np.asarray(values), axis, 0)
    v = v.astype(np.result_type(v.dtype, float), copy=False)
    shape = (-1,) + (1,) * (v.ndim - 1)
    if x.size == 1:
        out = np.where((new == x[0]).reshape(shape), v[:1], np.nan)
        return np.moveaxis(out, 0, axis)
    j = np.clip(np.searchsorted(x, new, side='right') - 1, 0, x.size - 2)
    t = ((new - x[j]) / (x[j + 1] - x[j])).reshape(shape)
    lower, upper = v[j], v[j + 1]
    with np.errstate(invalid='ignore'):
        out = np.where(t == 0.0, lower, np.where(
            t == 1.0, upper, lower * (1.0 - t) + upper * t))
    out[(new < x[0]) | (new > x[-1])] = np.nan
    return np.moveaxis(out, 0, axis)
