"""The one rule by which a power spectral density is integrated: its samples
are bins, summed.

A sample of a spectrum stands for its bin, one constant density over the
band between the midpoints to its neighbours (:func:`bin_edges`), and a band
takes each bin by the part of it inside the band
(:func:`fractional_bin_weights`); a band reaching past the bins
(:func:`covered_extent`) has no power the spectrum states.
:func:`uacpy.core.acoustics.integrate_psd`
and :func:`uacpy.core.acoustics.band_level` (and through them
``WenzNoise.band_level`` and ``weighted_level``),
:func:`uacpy.acoustic_signal.band_levels` and
:func:`uacpy.acoustic_signal.sound_exposure` all read a spectrum so.
"""

from __future__ import annotations

import numpy as np


def bin_edges(frequencies, nyquist=None):
    """The interval ``(lo, hi)`` each sample of a spectrum stands for.

    A sample of a spectrum is a bin, a constant density over a band, not a
    point of a curve: it reaches to the midpoint to each neighbour, which on
    an FFT grid is ``f ± df/2``. An end sample has one neighbour and reaches
    as far on its open side as toward it, a whole bin like the others.
    Nothing lies below 0 Hz, nor above ``nyquist`` where the caller knows
    it: an rfft grid of even length ends on the Nyquist line, whose bin is
    the lower half ``[fs/2 - df/2, fs/2]``. A lone sample has no width.
    """
    f = np.asarray(frequencies, dtype=float)
    if f.size < 2:
        return f.copy(), f.copy()
    mid = (f[:-1] + f[1:]) / 2.0
    lo = np.maximum(np.concatenate(([2.0 * f[0] - mid[0]], mid)), 0.0)
    hi = np.concatenate((mid, [2.0 * f[-1] - mid[-1]]))
    if nyquist is not None:
        hi = np.minimum(hi, nyquist)
    return lo, hi


def covered_extent(frequencies):
    """The band ``(low, high)`` the bins of a spectrum cover: from the lower
    edge of its first bin, clipped at 0 Hz, to the upper edge of its last
    (:func:`bin_edges`). A 0 Hz sample's bin is covered, so a band from
    0 Hz is inside the bins of a grid that holds one, but the sample itself
    is the record's mean and adds nothing to a band
    (:func:`fractional_bin_weights`).
    """
    lo, hi = bin_edges(np.asarray(frequencies, dtype=float))
    return float(lo[0]), float(hi[-1])


def overlaps_a_counted_bin(weights):
    """Whether a band has data: a band must overlap a bin that counts.
    ``weights`` is the ``(indices, fractions)`` pair
    :func:`fractional_bin_weights` gives the band. A band inside the
    covered extent that overlaps no counted bin — on a grid holding a 0 Hz
    sample, one lying wholly inside that sample's bin — has no data, not
    zero energy: a level of it is ``nan`` and its power is refused, as for
    a band reaching past the bins.
    """
    indices, _ = weights
    return indices.size > 0


def fractional_bin_weights(frequencies, bands, *, nyquist=None):
    """Per band ``(low, _, high)`` of ``bands``, the samples of a spectrum it
    overlaps and the fraction of each bin it takes, as ``(indices,
    fractions)``.

    Each sample stands for its bin (:func:`bin_edges`), and a band takes
    each bin in proportion to the part of it inside ``[low, high]``. A
    sample at or below 0 Hz is the record's mean, energy AT 0 Hz rather than
    spread over a half-bin, so it belongs to no band. The fractions of one
    bin over adjacent bands sum to 1, so energy is still counted once: the
    total over the bands is the energy between the first band's lower edge
    and the last band's upper edge, the edge bins counted by the part
    inside. Whole-bin sums instead measure each band over the width of the
    bins whose centres fall in it — on a flat spectrum at 1 Hz bins the
    10 Hz decidecade band (2.31 Hz wide) counted 3 bins, +1.14 dB, and the
    16 Hz band -0.86 dB.

    This is how a band spectrum is made from an FFT one: each line holds
    one constant density, and a band's power is that density taken over
    every line in the band, an edge line by the part of it inside (Randall,
    "Spectral Analysis and Correlation" §4, in Havelock, Kuwano and
    Vorländer, *Handbook of Signal Processing in Acoustics*).
    """
    lo, hi = bin_edges(frequencies, nyquist)
    width = hi - lo
    in_no_band = np.asarray(frequencies, dtype=float) <= 0.0
    out = []
    for low, _, high in bands:
        overlap = np.minimum(hi, high) - np.maximum(lo, low)
        overlap[in_no_band] = 0.0
        idx = np.flatnonzero(overlap > 0.0)
        out.append((idx, overlap[idx] / width[idx]))
    return out
