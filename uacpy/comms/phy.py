"""The passband PHY: the raised-cosine and root-raised-cosine pulses,
pulse shaping and its matched filter, and the up- and down-conversion
between baseband and a carrier."""

from __future__ import annotations

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.core._validate import (require_below_nyquist,
                                  require_positive_finite_scalar)


#: Symbol periods within which a pulse time counts as ON a removable
#: singularity of the raised-cosine pulses and takes its limit.
_SINGULARITY_ATOL = 1e-8


def _require_integer_sps(who, sps):
    """Return ``sps`` as an ``int``, accepting exactly-integral floats.

    ``fs / baud`` naturally produces a float (``4.0``, ``np.float64(4.0)``)
    that names the same sample grid as the integer, so it coerces. A
    fractional value names no grid at all: the upsampler's ``up[::sps]``
    stride and the RRC time axis ``arange(span*sps + 1) / sps`` are defined
    only for a whole number of samples per symbol.
    """
    try:
        i = int(sps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError(
            f"{who}: sps must be a whole number of samples per symbol; "
            f"got {sps!r} ({exc}).") from exc
    if i != sps:
        raise ConfigurationError(
            f"{who}: sps must be a whole number of samples per symbol; "
            f"got {sps!r}. If fs/baud is fractional, pick a sample rate the "
            f"baud rate divides evenly.")
    return i


def _require_rolloff(who, rolloff):
    """Refuse a raised-cosine roll-off outside ``[0, 1]``."""
    if not 0.0 <= rolloff <= 1.0:
        raise ConfigurationError(
            f"{who}: rolloff must be in [0, 1]; got {rolloff!r}.")


def rrc_pulse(t_symbols, rolloff):
    """Root-raised-cosine pulse ``g(t)`` at any times, unnormalised.

    Its value at ``t = 0`` is ``1 - rolloff + 4*rolloff/pi``.

    Parameters
    ----------
    t_symbols : float or array_like
        Times in symbol periods, any shape.
    rolloff : float
        Excess bandwidth (roll-off factor), in ``[0, 1]``.

    Returns
    -------
    float or ndarray
        The pulse, in the shape of ``t_symbols``.

    Raises
    ------
    ConfigurationError
        Without a code: a ``rolloff`` outside ``[0, 1]``.

    See Also
    --------
    rrc_filter : The pulse sampled, at unit energy.
    rc_pulse : The pulse through its matched filter.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> round(float(comms.rrc_pulse(0.0, 0.25)), 4)
    1.0683
    """
    _require_rolloff("rrc_pulse", rolloff)
    t = np.asarray(t_symbols, dtype=float)
    b = float(rolloff)
    # The general expression divides by ``pi*t*(1 - (4*b*t)**2)``, which
    # vanishes at t = 0 and at |t| = 1/(4b). Both are removable singularities
    # of the RRC impulse response, so those points take their analytic
    # limits; _SINGULARITY_ATOL catches a grid landing on (or numerically
    # next to) either.
    at_zero = np.abs(t) < _SINGULARITY_ATOL
    at_pole = (np.abs(np.abs(t) - 1 / (4 * b)) < _SINGULARITY_ATOL if b > 0
               else np.zeros(t.shape, dtype=bool))
    safe = np.where(at_zero | at_pole, 0.5, t)
    with np.errstate(divide='ignore', invalid='ignore'):
        num = (np.sin(np.pi * safe * (1 - b))
               + 4 * b * safe * np.cos(np.pi * safe * (1 + b)))
        den = np.pi * safe * (1 - (4 * b * safe) ** 2)
        g = num / den
    g = np.where(at_zero, 1 - b + 4 * b / np.pi, g)
    if b > 0:
        pole = (b / np.sqrt(2)) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * b))
                                   + (1 - 2 / np.pi) * np.cos(np.pi / (4 * b)))
        g = np.where(at_pole, pole, g)
    return g


def rc_pulse(t_symbols, rolloff):
    """Raised-cosine pulse at any times, unit peak.

    ``sinc(t) cos(pi b t) / (1 - (2 b t)**2)``, ``b`` the roll-off, with its
    limit ``(pi/4) sinc(1/(2 b))`` at ``|t| = 1/(2 b)``.

    Parameters
    ----------
    t_symbols : float or array_like
        Times in symbol periods, any shape.
    rolloff : float
        Excess bandwidth (roll-off factor), in ``[0, 1]``.

    Returns
    -------
    float or ndarray
        The pulse, in the shape of ``t_symbols``.

    Raises
    ------
    ConfigurationError
        Without a code: a ``rolloff`` outside ``[0, 1]``.

    See Also
    --------
    rrc_pulse : Its square-root half.
    pulse_shaped_taps : Lays arrivals down with it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> g = comms.rc_pulse([0.0, 1.0, 2.0], 0.25)
    >>> float(g[0]), bool(np.allclose(g[1:], 0.0))
    (1.0, True)
    """
    _require_rolloff("rc_pulse", rolloff)
    t = np.asarray(t_symbols, dtype=float)
    b = float(rolloff)
    at_pole = (np.abs(np.abs(t) - 1 / (2 * b)) < _SINGULARITY_ATOL if b > 0
               else np.zeros(t.shape, dtype=bool))
    safe = np.where(at_pole, 0.0, t)
    g = np.sinc(safe) * np.cos(np.pi * b * safe) / (1 - (2 * b * safe) ** 2)
    if b > 0:
        g = np.where(at_pole, (np.pi / 4) * np.sinc(1 / (2 * b)), g)
    return g


def rrc_filter(sps, rolloff, span):
    """Root-raised-cosine taps of unit energy, ``span`` symbols at ``sps`` samples a symbol.

    :func:`rrc_pulse` sampled at ``(arange(span*sps + 1) - span*sps/2) / sps``
    symbol periods.

    Parameters
    ----------
    sps : int
        Samples per symbol, a whole number >= 1.
    rolloff : float
        Excess bandwidth (roll-off factor), in ``[0, 1]``.
    span : int
        Filter length in symbols, >= 1.

    Returns
    -------
    ndarray
        ``span*sps + 1`` taps.

    Raises
    ------
    ConfigurationError
        Without a code: an ``sps`` not whole or below 1, a ``rolloff``
        outside ``[0, 1]``, a ``span`` below 1.

    See Also
    --------
    rrc_pulse : The continuous pulse.
    pulse_shape : Filters symbols with these taps.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> h = comms.rrc_filter(4, 0.25, 8)
    >>> h.size, round(float(np.sum(h ** 2)), 6)
    (33, 1.0)
    """
    _require_rolloff("rrc_filter", rolloff)
    sps = _require_integer_sps("rrc_filter", sps)
    # sps is the divisor of the symbol-period axis: 0 makes every tap NaN and
    # returns a length-1 filter, a negative value makes `span*sps` negative
    # and returns an empty one — both convolve without complaint.
    if sps < 1:
        raise ConfigurationError(
            f"rrc_filter: sps must be >= 1 (samples per symbol); got "
            f"{sps!r}. It sets the taps' time axis (arange(span*sps + 1) "
            f"scaled by 1/sps), so the filter is undefined below 1.")
    if int(span) < 1:
        raise ConfigurationError(
            f"rrc_filter: span must be >= 1 (symbols); got {span!r}.")
    n = span * sps
    t = (np.arange(n + 1) - n / 2) / sps      # time in symbol periods
    h = rrc_pulse(t, rolloff)
    return h / np.sqrt(np.sum(h ** 2))


def pulse_shape(symbols, sps, rolloff=0.25, span=8):
    """Upsample symbols by ``sps`` and root-raised-cosine filter them to baseband samples.

    Parameters
    ----------
    symbols : array_like
        Symbols to shape.
    sps : int
        Samples per symbol, a whole number >= 1.
    rolloff : float, optional
        Excess bandwidth, in ``[0, 1]``; uacpy guidance. Default is 0.25.
    span : int, optional
        Filter length in symbols, >= 1; uacpy guidance. Default is 8.

    Returns
    -------
    ndarray of complex
        ``len(symbols)*sps + span*sps`` samples, the full convolution.

    Raises
    ------
    ConfigurationError
        Without a code: an ``sps`` not whole or below 1, a ``rolloff``
        outside ``[0, 1]``, a ``span`` below 1.

    See Also
    --------
    rrc_matched_filter : The receive half.
    upconvert : Puts the samples on a carrier.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.pulse_shape([1, -1], 4).size
    40
    """
    sps = _require_integer_sps("pulse_shape", sps)
    if sps < 1:
        raise ConfigurationError(
            f"pulse_shape: need sps >= 1 (samples per symbol); got {sps!r}.")
    s = np.asarray(symbols, dtype=complex).ravel()
    up = np.zeros(s.size * sps, dtype=complex)
    up[::sps] = s
    return np.convolve(up, rrc_filter(sps, rolloff, span))


def rrc_matched_filter(samples, sps, rolloff=0.25, span=8):
    """Root-raised-cosine receive filter matched to :func:`pulse_shape`.

    The pair is a raised cosine. Not the replica correlation of
    :func:`uacpy.acoustic_signal.matched_filter`.

    Parameters
    ----------
    samples : array_like
        The received baseband samples.
    sps : int
        Samples per symbol, a whole number >= 1.
    rolloff : float, optional
        Excess bandwidth, in ``[0, 1]``; uacpy guidance. Default is 0.25.
    span : int, optional
        Filter length in symbols, >= 1; uacpy guidance. Default is 8.

    Returns
    -------
    ndarray of complex
        The full convolution, ``span*sps`` samples longer than ``samples``.

    Raises
    ------
    ConfigurationError
        Without a code: an ``sps`` not whole or below 1, a ``rolloff``
        outside ``[0, 1]``, a ``span`` below 1.

    See Also
    --------
    pulse_shape : The transmit half.
    symbol_sync : Picks one sample per symbol from the output.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> y = comms.rrc_matched_filter(comms.pulse_shape([1, -1], 4), 4)
    >>> y.size, round(float(y[32].real), 2)
    (72, 1.0)
    """
    return np.convolve(np.asarray(samples, dtype=complex),
                       rrc_filter(sps, rolloff, span))


def upconvert(baseband, sample_rate, fc):
    """Mix complex baseband up to a real passband signal at carrier ``fc``.

    Parameters
    ----------
    baseband : array_like
        Complex baseband samples.
    sample_rate : float
        Sample rate, Hz.
    fc : float
        Carrier frequency, Hz, below the Nyquist frequency.

    Returns
    -------
    ndarray
        ``Re(baseband * exp(2j*pi*fc*n/sample_rate))``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``); ``frequency.above_nyquist`` (``fc`` at
        or above ``sample_rate/2``).

    See Also
    --------
    downconvert : The inverse, at unit gain.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> np.round(comms.upconvert(np.ones(4), 8000.0, 1000.0), 3).tolist()
    [1.0, 0.707, 0.0, -0.707]
    """
    sample_rate = _checked_mixer_rate(sample_rate, fc, "upconvert")
    x = np.asarray(baseband, dtype=complex)
    n = np.arange(x.size)
    return np.real(x * np.exp(2j * np.pi * fc * n / sample_rate))


def _checked_mixer_rate(sample_rate, fc, who):
    """``sample_rate`` as a float, refused unless positive and finite, with
    the carrier ``fc`` below its Nyquist frequency."""
    sample_rate = require_positive_finite_scalar(
        sample_rate, who, "sample_rate", " Hz")
    require_below_nyquist(fc, sample_rate, who, "the carrier fc",
                          "the mixed signal aliases")
    return sample_rate


def downconvert(passband, sample_rate, fc):
    """Mix a real passband signal down to complex baseband, at unit gain.

    ``2 * x * exp(-2j*pi*fc*n/sample_rate)``: the image at ``-2 fc`` is left
    for the low-pass or matched filter.

    Parameters
    ----------
    passband : array_like
        Real passband samples.
    sample_rate : float
        Sample rate, Hz.
    fc : float
        Carrier frequency, Hz, below the Nyquist frequency.

    Returns
    -------
    ndarray of complex
        The baseband samples, image included.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``); ``frequency.above_nyquist`` (``fc`` at
        or above ``sample_rate/2``); without a code: a complex ``passband``.

    See Also
    --------
    upconvert : The forward mix.
    rrc_matched_filter : Removes the image.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = comms.upconvert(np.ones(8), 8000.0, 1000.0)
    >>> round(float(np.mean(comms.downconvert(x, 8000.0, 1000.0)).real), 6)
    1.0
    """
    sample_rate = _checked_mixer_rate(sample_rate, fc, "downconvert")
    if np.iscomplexobj(passband):
        raise ConfigurationError(
            "downconvert: passband must be real; a complex record is "
            "already baseband (or analytic), and casting it to real drops "
            "its imaginary part.")
    x = np.asarray(passband, dtype=float)
    n = np.arange(x.size)
    return 2.0 * x * np.exp(-2j * np.pi * fc * n / sample_rate)
