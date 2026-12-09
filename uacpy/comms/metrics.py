"""How good the link was: bit and symbol error rates, the error vector
magnitude, and the theoretical bit-error rate of each scheme."""

from __future__ import annotations

from collections import namedtuple

from scipy.special import erfc
import numpy as np

from uacpy.acoustic_signal._results import PlottedResult
from uacpy.comms.constellations import SCHEMES
from uacpy.core.exceptions import ConfigurationError


def _q(x):
    """Gaussian Q-function ``Q(x) = 0.5*erfc(x/sqrt(2))``."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def bit_error_rate(*, reference, received):
    """Fraction of ``received`` bits differing from ``reference``, over their overlap.

    Parameters
    ----------
    reference : array_like
        The transmitted sequence.
    received : array_like
        The received sequence, compared over the overlap of the two.

    Returns
    -------
    float
        The bit error rate.

    Raises
    ------
    ConfigurationError
        Without a code: an empty input.

    See Also
    --------
    symbol_error_rate : Of symbols.
    simulate_link : Measures it over a link.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.bit_error_rate(reference=[0, 1, 1, 0], received=[0, 1, 0, 0])
    0.25
    """
    a = np.asarray(reference, dtype=int).ravel()
    b = np.asarray(received, dtype=int).ravel()
    n = min(a.size, b.size)
    if n == 0:
        raise ConfigurationError(
            f"bit_error_rate: empty input — reference carries {a.size} bits, "
            f"received {b.size}. The BER is taken over the overlap of the two "
            f"streams, so both must be non-empty.")
    return float(np.mean(a[:n] != b[:n]))


def symbol_error_rate(*, reference, received):
    """Fraction of ``received`` symbols differing from ``reference``, over their overlap.

    Integer labels or complex symbols, compared exactly.

    Parameters
    ----------
    reference : array_like
        The transmitted sequence.
    received : array_like
        The received sequence, compared over the overlap of the two.

    Returns
    -------
    float
        The symbol error rate.

    Raises
    ------
    ConfigurationError
        Without a code: an empty input.

    See Also
    --------
    bit_error_rate : Of bits.
    slicer : Decides symbols before the comparison.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> round(comms.symbol_error_rate(reference=[1, 2, 3], received=[1, 2, 0, 9]), 3)
    0.333
    """
    a = np.asarray(reference).ravel()
    b = np.asarray(received).ravel()
    n = min(a.size, b.size)
    if n == 0:
        raise ConfigurationError(
            f"symbol_error_rate: empty input — reference carries {a.size} "
            f"symbols, received {b.size}. The SER is taken over the overlap of the two "
            f"streams, so both must be non-empty.")
    return float(np.mean(a[:n] != b[:n]))


def evm(*, reference, received):
    """Root-mean-square error-vector magnitude of ``received`` against ``reference``.

    ``sqrt(mean|received - reference|**2 / mean|reference|**2)`` over the overlap.

    Parameters
    ----------
    reference : array_like
        The transmitted sequence.
    received : array_like
        The received sequence, compared over the overlap of the two.

    Returns
    -------
    float
        The EVM; times 100 for percent.

    Raises
    ------
    ConfigurationError
        Without a code: an empty input, a reference of no energy.

    See Also
    --------
    symbol_error_rate : The decisions' error rate.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> round(comms.evm(reference=[1, -1], received=[1.1, -0.9]), 6)
    0.1
    """
    r = np.asarray(received, dtype=complex).ravel()
    s = np.asarray(reference, dtype=complex).ravel()
    n = min(r.size, s.size)
    if n == 0:
        raise ConfigurationError(
            f"evm: empty input — received carries {r.size} symbols, "
            f"reference {s.size}. The EVM is taken over the overlap of the "
            f"two streams, so both must be non-empty.")
    err = np.mean(np.abs(r[:n] - s[:n]) ** 2)
    ref = np.mean(np.abs(s[:n]) ** 2)
    if ref == 0.0:
        # EVM is a ratio to the reference power, so a zero-energy reference
        # leaves it undefined; returning inf behind a numpy divide warning
        # reads as "infinitely bad", not "not defined".
        raise ConfigurationError(
            "evm: reference symbols carry no energy, so the error vector has "
            "nothing to be relative to. Pass the transmitted constellation "
            "symbols as reference=.")
    return float(np.sqrt(err / ref))


def ber_theory(scheme, ebn0_dB):
    """Theoretical AWGN bit error rate against Eb/N0 for a Gray-mapped scheme.

    Exact for BPSK, QPSK, ``'dpsk2'`` and ``'bfsk'``; the nearest-neighbour
    approximation for higher M-PSK and square M-QAM.

    Parameters
    ----------
    scheme : str
        A scheme of ``SCHEMES``; ``'dpsk2'``, binary DPSK; or ``'bfsk'``,
        orthogonal binary FSK detected non-coherently.
    ebn0_dB : float or array_like
        Energy per bit over the noise density, dB.

    Returns
    -------
    float or ndarray
        The bit error rate.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown scheme, a scheme not a string.

    See Also
    --------
    ber_theory_curve : The same on a grid, drawable.
    ber_sweep : The measured curve.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> round(float(comms.ber_theory('dpsk2', 0.0)), 4)
    0.1839
    """
    valid = (*SCHEMES, "dpsk2", "bfsk")
    if not isinstance(scheme, str):
        raise ConfigurationError(
            f"ber_theory: scheme must be a scheme name; got "
            f"{type(scheme).__name__} {scheme!r}; valid: {', '.join(valid)}.")
    ebn0 = 10.0 ** (np.asarray(ebn0_dB, dtype=float) / 10.0)
    s = scheme.lower()
    if s in ("bpsk", "qpsk"):
        return _q(np.sqrt(2.0 * ebn0))
    if s == "dpsk2":
        return 0.5 * np.exp(-ebn0)
    if s == "bfsk":
        return 0.5 * np.exp(-0.5 * ebn0)
    if s in SCHEMES:
        family, M = SCHEMES[s]
        k = np.log2(M)
        if family == 'psk':
            return (2.0 / k) * _q(np.sqrt(2.0 * k * ebn0) * np.sin(np.pi / M))
        c = 4.0 / k * (1.0 - 1.0 / np.sqrt(M))
        return c * _q(np.sqrt(3.0 * k / (M - 1.0) * ebn0))
    raise ConfigurationError(
        f"ber_theory: unsupported scheme {scheme!r}; valid: {', '.join(valid)}.")


class BerTheory(PlottedResult, namedtuple("BerTheory", "ebn0_dB ber")):
    """A theoretical AWGN bit error rate on a grid, as :func:`ber_theory_curve` returns it.

    Unpacks as ``ebn0_dB, ber``; ``plot()`` draws a dashed line with
    :func:`~uacpy.plot.plot_ber_curve`, over a :class:`BerCurve` through ``ax=``.

    Parameters
    ----------
    ebn0_dB : ndarray
        The Eb/N0 grid, dB.
    ber : ndarray
        The bit error rate at each.
    scheme : str
        The scheme.

    See Also
    --------
    ber_theory_curve : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> ebn0, ber = comms.ber_theory_curve('qpsk', [0.0, 4.0])
    >>> ebn0.tolist()
    [0.0, 4.0]
    """

    _attrs = ("scheme",)
    _plotter = "plot_ber_curve"

    def __new__(cls, ebn0_dB, ber, *, scheme):
        self = super().__new__(cls, np.asarray(ebn0_dB, dtype=float),
                               np.asarray(ber, dtype=float))
        self.scheme = str(scheme)
        return self

    def _field_units(self):
        return {"ebn0_dB": "dB", "ber": ""}


def ber_theory_curve(scheme, ebn0_dB) -> BerTheory:
    """The theoretical AWGN bit error rate of ``scheme`` on an Eb/N0 grid, as a drawable curve.

    Parameters
    ----------
    scheme : str
        As :func:`ber_theory` takes it.
    ebn0_dB : array_like
        Eb/N0 grid, dB.

    Returns
    -------
    BerTheory
        ``(ebn0_dB, ber)`` with ``.scheme``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown scheme, a scheme not a string.

    See Also
    --------
    ber_theory : The values.
    BerCurve : A measured curve to overlay.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> c = comms.ber_theory_curve('bpsk', [0.0, 5.0, 10.0])
    >>> c.scheme, c.ber.size
    ('bpsk', 3)
    """
    ebn0_dB = np.atleast_1d(np.asarray(ebn0_dB, dtype=float))
    return BerTheory(ebn0_dB, ber_theory(scheme, ebn0_dB), scheme=scheme)
