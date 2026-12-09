"""Waveguide dispersion: :func:`modal_group_speeds` reads it from the
modal wavenumbers, and :func:`warp_signal` / :func:`unwarp_signal` undo it
in the time domain.
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np
from uacpy.core.exceptions import ConfigurationError
from typing import Optional
from uacpy.acoustic_signal._results import ResultTuple
from uacpy.core._validate import (
    require_positive_finite_scalar, require_real_signal,
)
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core._finite_difference import warn_if_storage_under_resolves


# ──────────────────────────────────────────────────────────────────────
# Modal dispersion
#
# Group velocity in a waveguide, and the warping
# that straightens a dispersed mode.
# ──────────────────────────────────────────────────────────────────────

def modal_group_speeds(frequencies, *, k_horizontal):
    """Group speed ``v_g = d(omega)/d(Re k_r)`` of each mode, m/s, from its dispersion curve.

    A centred difference over ``frequencies``; ``Im k_r`` sets decay, not
    travel time.

    Parameters
    ----------
    frequencies : 1-D array
        Frequencies, Hz, strictly increasing, at least two.
    k_horizontal : array
        Horizontal wavenumbers, rad/m, ``(n_freq,)`` or ``(n_freq, n_modes)``,
        real or complex; each mode rising strictly with frequency.

    Returns
    -------
    ndarray
        Group speed, m/s, ``k_horizontal``'s shape.

    Raises
    ------
    ConfigurationError
        Without a code: ``frequencies`` not 1-D strictly increasing or fewer
        than two, ``k_horizontal`` not one row per frequency, a mode flat,
        falling or doubling back in frequency.

    Warns
    -----
    NumericsWarning
        A storage floor (quantised ``k_r``) above 1e-5 relative, with the
        grid step that would do better.

    See Also
    --------
    warp_signal : Separates the modes of a received trace.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> f = np.linspace(30.0, 70.0, 41)
    >>> kr = np.sqrt((2 * np.pi * f / 1500.0) ** 2 - (np.pi / 100.0) ** 2)
    >>> vg = sig.modal_group_speeds(f, k_horizontal=kr)
    >>> bool(np.allclose(vg, 1500.0 * np.sqrt(1 - (7.5 / f) ** 2), rtol=2e-3))
    True
    """
    f = np.asarray(frequencies, dtype=float)
    # Complex wavenumbers carry the modal attenuation in the imaginary part;
    # the dispersion (and hence the group velocity) lives in the real part.
    kr = np.real(np.asarray(k_horizontal)).astype(float)
    if f.ndim != 1 or np.any(np.diff(f) <= 0):
        detail = (f" with {int(np.count_nonzero(np.diff(f) <= 0))} "
                  "non-increasing step(s)") if f.ndim == 1 else ""
        raise ConfigurationError(
            "modal_group_speeds: frequencies must be 1-D increasing; got "
            f"shape {f.shape}{detail}.")
    if f.size < 2:
        # np.gradient below needs two samples per axis; one reached it as
        # "Shape of array too small to calculate a numerical gradient",
        # naming no input the caller supplied.
        raise ConfigurationError(
            f"modal_group_speeds: frequencies needs at least 2 samples — "
            f"the group speed is a numerical derivative d(omega)/d(kr) "
            f"over the axis; got {f.size}.")
    omega = 2.0 * np.pi * f
    if kr.shape[0] != f.size:
        raise ConfigurationError(
            "modal_group_speeds: k_horizontal axis 0 must match freqs; got "
            f"k_horizontal shape {kr.shape} and {f.size} frequencies.")
    # Both gradients are taken in index space (unit spacing). Their ratio is
    # (domega/di)/(dkr/di) = domega/dkr, so no frequency spacing is needed and
    # a non-uniform `frequencies` grid is handled without extra care.
    dkr = np.gradient(kr) if kr.ndim == 1 else np.gradient(kr, axis=0)
    # A zero step in kr is the one value the division cannot survive: it
    # returns inf, announced by nothing but numpy's own "divide by zero".
    # Tested exactly rather than against a tolerance, because exact zero is
    # what produces the inf and a *small* step is the physical near-cutoff
    # case (kr flattens in range, not in frequency) that must keep working.
    flat = dkr == 0.0
    if np.any(flat):
        by_frequency = np.any(flat.reshape(flat.shape[0], -1), axis=1)
        first = int(np.flatnonzero(by_frequency)[0])
        raise ConfigurationError(
            f"modal_group_speeds: k_horizontal is flat in frequency at "
            f"{int(np.count_nonzero(by_frequency))} of {f.size} frequency "
            f"sample(s), first at index {first} ({f[first]:g} Hz). The group "
            f"velocity is d(omega)/d(kr), so a flat step divides by zero and "
            f"comes back inf. A propagating mode's horizontal wavenumber "
            f"rises strictly with frequency — check this is one mode's "
            f"dispersion curve sampled across frequency, not a constant "
            f"or several modes "
            f"stacked on the frequency axis.")
    # The rest of the contract: k_r must RISE with frequency. v_g is the speed
    # energy travels at, so it is positive and no larger than the fastest
    # medium speed, and d(kr)/d(omega) = 1/v_g is therefore positive at every
    # frequency. v_g itself is *not* monotonic — it dips through the Airy
    # minimum (Jensen et al., COA Sect. 2.4.5.2 and Fig. 2.28b) — but k_r
    # never falls. A falling step hands back a negative speed, which nothing
    # downstream reads as an error: it is a travel-time denominator.
    #
    # The two ways a column can fall want different remedies, so they are
    # reported separately: a column that falls *throughout* is a curve stored
    # the wrong way round, while one that both rises and falls is a mixed or
    # mode-shifted set. Each mode column is judged on its own.
    columns = dkr.reshape(dkr.shape[0], -1)
    rising = np.any(columns > 0, axis=0)
    falling = np.any(columns < 0, axis=0)
    turning = rising & falling
    if np.any(turning):
        col = columns[:, int(np.flatnonzero(turning)[0])]
        turn = int(np.flatnonzero(np.sign(col[1:]) != np.sign(col[:-1]))[0]) + 1
        raise ConfigurationError(
            f"modal_group_speeds: k_horizontal doubles back in frequency in "
            f"{int(np.count_nonzero(turning))} of {columns.shape[1]} mode "
            f"column(s), first turning at index {turn} ({f[turn]:g} Hz). The "
            f"group speed is d(omega)/d(kr), the speed energy travels at, "
            f"so a step that reverses sign hands back a negative speed there "
            f"while the rest of the curve looks ordinary. A propagating mode's "
            f"horizontal wavenumber rises strictly with frequency — its phase "
            f"speed is bounded by the medium sound speeds — so a curve that "
            f"turns is not one mode's dispersion: check for several modes "
            f"stacked on the frequency axis, or a mode index that shifted "
            f"where the model's mode list changed length across a cutoff.")
    # Reached only once ``turning`` is empty, so no column mixes the two signs
    # and no step is zero — a column that falls at all therefore falls
    # throughout. That is why this branch has to stay BELOW the one above: run
    # first, it would claim a doubling-back curve falls all the way and send
    # the caller to reverse an axis that is not the problem.
    if np.any(falling):
        raise ConfigurationError(
            f"modal_group_speeds: k_horizontal falls with frequency "
            f"throughout {int(np.count_nonzero(falling))} of "
            f"{columns.shape[1]} mode column(s) — over "
            f"{f[0]:g}-{f[-1]:g} Hz. A propagating mode's horizontal "
            f"wavenumber rises strictly with frequency, because the group "
            f"speed d(omega)/d(kr) is the speed energy travels at and is "
            f"positive; a falling curve makes every group speed in the "
            f"column negative. The usual cause is a mode set stored against a "
            f"descending frequency axis: reverse k_horizontal (and "
            f"frequencies with it) so both run low to high.")
    domega = np.gradient(omega)
    v_g = domega / dkr if kr.ndim == 1 else domega[:, None] / dkr
    # The floor is measured on the step between neighbouring frequencies, not
    # on np.gradient's centred half-step, so the same expression covers both
    # this function and Modes.group_speeds_between, which differences one
    # step directly. dkr is aligned with the FIRST of each pair.
    step = np.diff(kr, axis=0)
    # `grid=` lets the notice prescribe a MEASURED step, which needs a grid
    # it can decimate. Two frequencies cannot separate truncation from
    # storage — that is the case warn_if_storage_under_resolves documents
    # as giving the test instead of the step — so the grid is withheld and
    # the notice falls back to the advice that does not need one.
    warn_if_storage_under_resolves(
        kr[:-1], step, v_g[:-1], "modal_group_speeds",
        grid=(omega, kr) if omega.size >= 3 else None)
    return v_g


#: Elements of the dense sinc matrix :func:`_resample_uniform` builds at a
#: time. Whittaker-Shannon is O(N·K), so the whole matrix for a long record
#: does not fit in memory; 2e6 doubles is 16 MB per block, and the block loop
#: costs nothing next to the matrix product itself.
_SINC_BLOCK_ELEMENTS = 2_000_000


_INTERPOLATIONS = ('linear', 'sinc')


def _resample_uniform(values, t0: float, dt: float, t_query, *, method: str,
                      who: str):
    """``values``, sampled uniformly from ``t0`` at step ``dt``, read at
    ``t_query``.

    ``'linear'`` is :func:`numpy.interp`. ``'sinc'`` is the
    Whittaker-Shannon interpolation of Bonnel et al. (2020) Eq. (C12),
    ``y(t) = sum_n y[n] sinc(t f_s - n)``, which the paper advises over linear
    because linear "sometimes creates high frequency artifacts in the warped
    signal". It is exact for a signal band-limited to the grid it is read
    from — and faithful to the aliased content of one that is not, which is
    why it is not unconditionally better (see :func:`warp_signal`).
    """
    if method not in _INTERPOLATIONS:
        raise ConfigurationError(
            f"{who}: method must be one of "
            f"{', '.join(repr(m) for m in _INTERPOLATIONS)}; got {method!r}.")
    values = np.asarray(values, dtype=float)
    t_query = np.asarray(t_query, dtype=float)
    if method == 'linear':
        t_src = t0 + np.arange(values.size) * dt
        return np.interp(t_query, t_src, values)
    # ``np.sinc`` is the normalised sinc(x) = sin(pi x)/(pi x), which is the
    # kernel Eq. (C12) is written in: the argument is the query's position in
    # units of the source sample index.
    index = (t_query - t0) / dt
    n_src = np.arange(values.size)
    out = np.empty(index.size, dtype=float)
    block = max(1, _SINC_BLOCK_ELEMENTS // max(values.size, 1))
    for start in range(0, index.size, block):
        stop = min(start + block, index.size)
        out[start:stop] = np.sinc(index[start:stop, None] - n_src) @ values
    return out


def _prescribed_warped_length(n: int, sample_rate: float, t_r: float) -> int:
    """``K`` of Bonnel et al. (2020) Eq. (14), for a record of ``n`` samples.

    Eq. (13) sets the warped sampling rate ``f_s^h = 2/dt_N`` with
    ``dt_N = (1/f_s)·t_max/h^-1(t_max)``, i.e.
    ``f_s^h = 2·f_s·h^-1(t_max)/t_max``; Eq. (14) then takes
    ``K = ceil([h^-1(t_max) - h^-1(t_min)]·f_s^h)``, and ``h^-1(t_min) = 0``
    here because the record starts at ``t_r`` (App. C 1, C 2.b).

    The factor 2 is the paper's margin over its own Nyquist bound Eq. (C8),
    ``f_s^h > [h^-1(t_max)/t_max]·f_s``.
    """
    t_max = t_r + (n - 1) / sample_rate
    span = float(np.sqrt(max(t_max ** 2 - t_r ** 2, 0.0)))
    if span <= 0.0:
        return 2
    fs_h = 2.0 * sample_rate * span / t_max
    return max(2, int(np.ceil(span * fs_h)))


class Warped(ResultTuple, namedtuple("Warped", "times data")):
    """A trace :func:`warp_signal` warped: ``(times, data)`` with the settings that made it.

    Unpacks axis first; :func:`unwarp_signal` reads the attributes back, and
    ``warped._replace(data=filtered)`` keeps them.

    Parameters
    ----------
    times : ndarray
        The warped time axis, s.
    data : ndarray
        The Jacobian-weighted trace on it.
    sample_rate : float
        Rate of the original record, Hz.
    range : float
        Trial range, m.
    sound_speed : float
        Trial sound speed, m/s.
    method : {'sinc', 'linear'}, optional
        The interpolation. Default is ``'sinc'``.

    See Also
    --------
    warp_signal : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> x = np.hanning(512) * np.sin(2 * np.pi * 40 * np.arange(512) / 1000.0)
    >>> times, data = sig.warp_signal(x, 1000.0, 10000.0, method='linear')
    >>> times.size == data.size
    True
    """

    _attrs = ("sample_rate", "range", "sound_speed", "method")

    def __new__(cls, times, data, *, sample_rate, range, sound_speed,
                method="sinc"):
        self = super().__new__(cls, times, data)
        self.sample_rate = float(sample_rate)
        self.range = float(range)
        self.sound_speed = float(sound_speed)
        self.method = str(method)
        return self

    def _field_units(self):
        # The trace carries the input record's samples, resampled and
        # weighted by a dimensionless Jacobian.
        return {"times": "s", "data": None}


def warp_signal(data, sample_rate: float, range: float,
                sound_speed: float = DEFAULT_SOUND_SPEED, *,
                oversample: Optional[float] = None,
                method: str = 'sinc'):
    """Warp an impulsive shallow-water arrival so each ideal-waveguide mode becomes one warped frequency.

    Maps time ``t`` to ``t_w = sqrt(t**2 - t_r**2)``, ``t_r = range/sound_speed``,
    Jacobian-weighted to conserve energy; ``data`` starts at ``t_r``.

    Parameters
    ----------
    data : array_like
        The record, real 1-D, starting at the direct arrival.
    sample_rate : float
        Sample rate, Hz.
    range : float
        Trial range, m; enters only through ``t_r``.
    sound_speed : float, optional
        Trial sound speed, m/s. Default is 1500.0.
    oversample : float, optional
        Warped length as a multiple of the input length, at least 1. Default
        is None: ``2*(1 + t_r/t_max)``, in (2, 4).
    method : {'sinc', 'linear'}, optional
        Reading ``data`` off-grid: Whittaker-Shannon (exact, ``O(N*K)``) or
        ``numpy.interp``. Default is ``'sinc'``.

    Returns
    -------
    Warped
        ``(times, data)`` over ``[0, sqrt(t_end**2 - t_r**2)]``, with the
        settings :func:`unwarp_signal` reads.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite`` (``data``),
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: ``oversample`` below 1 or not a number, an
        unknown method.

    See Also
    --------
    unwarp_signal : The inverse.
    Warped : The result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> x = np.hanning(512) * np.sin(2 * np.pi * 40 * np.arange(512) / 1000.0)
    >>> w = sig.warp_signal(x, 1000.0, 10000.0)
    >>> w.times.size, w.method
    (1972, 'sinc')
    """
    x = require_real_signal(
        data, "warp_signal", shape_hint=" (n_samples,)",
        why="; the warp resamples a real pressure trace.")
    fs = require_positive_finite_scalar(sample_rate, "warp_signal",
                                        "sample_rate", " Hz")
    n = x.size
    range = require_positive_finite_scalar(range, "warp_signal",
                                           "range", " m")
    sound_speed = require_positive_finite_scalar(sound_speed, "warp_signal",
                                                 "sound_speed", " m/s")
    t_r = range / sound_speed
    # The record is taken to start at the direct arrival: t_min = [t_r]+, the
    # convention of App. C 1, under which the warped domain is Eq. (C1)'s
    # [0, sqrt(t_max^2 - t_r^2)] — the axis returned below.
    t = t_r + np.arange(n) / fs
    t_w = np.sqrt(np.maximum(t ** 2 - t_r ** 2, 0.0))
    if oversample is None:
        n_w = _prescribed_warped_length(n, fs, t_r)
    else:
        # Scale first and round after, so a fractional factor lengthens the
        # axis instead of truncating to the integer below it (int(1.5) == 1
        # makes the accuracy knob a no-op for every non-integer value). A
        # factor below 1 would shorten the warped axis, which is the opposite
        # of what the argument is for, so it is refused rather than clamped.
        try:
            os_factor = float(oversample)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"warp_signal: oversample must be a number >= 1; got "
                f"{oversample!r}.") from exc
        if not (os_factor >= 1.0):
            raise ConfigurationError(
                f"warp_signal: oversample must be >= 1 — it is the warped "
                f"axis' length as a multiple of the input's, and the warp is "
                f"expansive; got {oversample!r}.")
        n_w = max(2, int(round(n * os_factor)))
    tw_axis = np.linspace(t_w[0], t_w[-1], n_w)
    t_orig = np.sqrt(tw_axis ** 2 + t_r ** 2)
    warped = _resample_uniform(x, t[0], 1.0 / fs, t_orig,
                               method=method, who='warp_signal')
    # Unitary Jacobian weighting — ``sqrt(|h'|)``, Bonnel et al. (2020)
    # Eq. (7). App. C 2.d works it through to the form used here: "Because
    # h'(t) = t/h(t), this factor is given as sqrt(|h'[k/f_s^h]|) =
    # sqrt(t_k/h(t_k)) for the kth sample of the warped data", which is
    # Eq. (15)'s weight. So with h(t_w) = t = sqrt(t_w^2 + t_r^2) the
    # energy-preserving weight is sqrt(t_w / t) —
    # verified numerically against np.gradient(t, t_w), and by the resulting
    # E_warp/E_in being range-INDEPENDENT (the reciprocal inflates it by ~30x
    # at 20 km and grows with range). t_w = 0 at the direct arrival t = t_r, so
    # the numerator is floored at one sample.
    warped = warped * np.sqrt(np.maximum(tw_axis, 1.0 / fs) / t_orig)
    return Warped(tw_axis, warped, sample_rate=fs, range=range,
                  sound_speed=sound_speed, method=method)


def unwarp_signal(warped):
    """Inverse of :func:`warp_signal`: ``(t, signal)`` on the original grid.

    Reads the forward call's sample rate, trial range, sound speed and
    interpolation off ``warped``.

    Parameters
    ----------
    warped : Warped
        What :func:`warp_signal` returned, its ``data`` possibly replaced
        (``warped._replace(data=filtered)``).

    Returns
    -------
    t : ndarray
        The original time axis, s.
    signal : ndarray
        The unwarped trace.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: not a ``Warped``, times and data not 1-D of
        one length (at least 2), an unknown method.

    See Also
    --------
    warp_signal : The forward transform.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> x = np.hanning(512) * np.sin(2 * np.pi * 40 * np.arange(512) / 1000.0)
    >>> t, back = sig.unwarp_signal(sig.warp_signal(x, 1000.0, 10000.0))
    >>> bool(np.allclose(back, x, atol=1e-6))
    True
    """
    if not isinstance(warped, Warped):
        raise ConfigurationError(
            f"unwarp_signal: warped must be the Warped result warp_signal "
            f"returns, which carries the forward call's sample rate, trial "
            f"range and sound speed; got {type(warped).__name__}.",
            remediation="Pass warp_signal's result (or "
                        "result._replace(data=filtered)); for a warped trace "
                        "of your own, build Warped(times, data, "
                        "sample_rate=, range=, sound_speed=).")
    w = np.asarray(warped.data, dtype=float)
    tw = np.asarray(warped.times, dtype=float)
    method = warped.method
    fs = require_positive_finite_scalar(warped.sample_rate, "unwarp_signal",
                                        "sample_rate", " Hz")
    range = require_positive_finite_scalar(warped.range, "unwarp_signal",
                                           "range", " m")
    sound_speed = require_positive_finite_scalar(
        warped.sound_speed, "unwarp_signal", "sound_speed", " m/s")
    if w.ndim != 1 or tw.shape != w.shape or w.size < 2:
        raise ConfigurationError(
            f"unwarp_signal: the Warped times and data must be 1-D arrays of "
            f"one length (at least 2); got shapes {tw.shape} and {w.shape}.")
    t_r = range / sound_speed
    # The output grid follows the warped axis' own extent, not ``w.size``:
    # ``warp_signal(oversample=k)`` returns k times as many samples over the
    # same warped span, and reading the length off the array would unwarp onto
    # a record k times too long, the tail of it extrapolated.
    t_end = float(np.sqrt(tw[-1] ** 2 + t_r ** 2))
    n = max(2, int(round((t_end - t_r) * fs)) + 1)
    t = t_r + np.arange(n) / fs
    t_w_of_t = np.sqrt(np.maximum(t ** 2 - t_r ** 2, 0.0))
    # Divide out the forward weight sqrt(t_w / t) applied by ``warp_signal``.
    w_unweighted = w / np.sqrt(np.maximum(tw, 1.0 / fs)
                               / np.sqrt(tw ** 2 + t_r ** 2))
    dt_w = (tw[-1] - tw[0]) / max(tw.size - 1, 1)
    signal = _resample_uniform(w_unweighted, tw[0], dt_w, t_w_of_t,
                               method=method, who='unwarp_signal')
    return t, signal
