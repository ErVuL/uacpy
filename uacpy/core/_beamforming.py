"""The Bartlett/MVDR numerical core and the snapshot covariance.

:func:`uacpy.acoustic_signal.bartlett` / :func:`~uacpy.acoustic_signal.mvdr`
run their two operations over a Hermitian covariance ``R`` and a bank of
weight rows ``W`` through :func:`quadratic_form` and :func:`loaded_inverse`;
every matched-field surface in the package (:func:`uacpy.sonar.mfp_bartlett`,
:meth:`uacpy.core.results.Covariance.bartlett`, and their MVDR twins) is
those functions over a replica bank.

The covariance they consume is built here as well:
:func:`snapshot_covariance` is the ``(d dH)/L`` average behind
:func:`uacpy.sonar.csdm` and :meth:`uacpy.acoustic_signal.Snapshots.covariance`,
so the estimate, its diagonal loading and the checks that make it meaningful
are one implementation.

This module sits in ``core`` because ``acoustic_signal`` and ``sonar`` both
depend on ``core`` and ``core`` must depend on neither.
"""

import numpy as np

from uacpy.core.exceptions import ConfigurationError

#: Default MVDR diagonal loading, as a fraction of the average eigenvalue
#: ``tr(K)/N`` (uacpy guidance). No source gives a fixed value:
#: Stergiopoulos, *Advanced Signal Processing Handbook*, §4.2.3, says only that
#: "it may be necessary to diagonally load the matrix, i.e., add some small
#: quantity to the diagonal"; JKPS §10.3.4.1 sets the loading per replica from
#: an allowed drop of the white-noise gain ("A typical constraint might be
#: 3-dB down, with trial and error being an excellent starting guide"). Any
#: positive loading keeps the inverse defined for a CSDM of fewer snapshots
#: than sensors (rank at most L < N); the value 1e-2 itself is uacpy's.
MVDR_DIAGONAL_LOADING = 1e-2


def snapshot_covariance(snapshots, who: str, *,
                        diagonal_loading: float = 0.0) -> np.ndarray:
    """``K = (d dH) / L`` for an ``(N, L)`` snapshot matrix, with its guards,
    plus ``diagonal_loading · tr(K)/N`` on the diagonal when it is set.

    Backs :func:`uacpy.sonar.csdm` and
    :meth:`uacpy.acoustic_signal.Snapshots.covariance`: one average, one set
    of checks. ``diagonal_loading`` must be a finite number ``>= 0``: only a
    non-negative ridge regularises ``K``. The four checks on the snapshots
    travel with the arithmetic because each of them is a property of the
    average itself:

    * 2-D shape - a flat array is not a snapshot matrix;
    * ``N >= 1`` - a zero-sensor matrix averages to an empty ``(0, 0)``
      covariance, which every beamformer then scores as a silent all-zero
      surface - the same shape of failure as the NaN one below;
    * ``L >= 1`` - the average over ``L`` snapshots is undefined at ``L = 0``
      and every entry would be NaN;
    * finiteness - one NaN sample poisons every entry of ``K``, and the
      Bartlett/MVDR surface built from it comes back all-NaN, which
      :func:`uacpy.sonar.mfp_bartlett` reports with no diagnostic at all.

    ``who`` names the public function in every message.
    """
    try:
        loading = float(diagonal_loading)
    except (TypeError, ValueError):
        loading = np.nan
    if (isinstance(diagonal_loading, bool) or not np.isfinite(loading)
            or loading < 0.0):
        raise ConfigurationError(
            f"{who}: diagonal_loading must be a finite number >= 0; got "
            f"{diagonal_loading!r}. It scales the tr(K)/N ridge added to the "
            f"diagonal, and only a non-negative ridge regularises K.")
    try:
        d = np.asarray(snapshots, dtype=complex)
    except (TypeError, ValueError) as exc:
        # A Field (or any object numpy cannot make a numeric array of) reaches
        # the cast as "must be real number, not Field", which names nothing the
        # caller can act on. The estimators here are array-in by design and
        # ``.data`` is the documented bridge.
        what = type(snapshots).__name__
        bridge = ("Pass {}.data.".format(what)
                  if hasattr(snapshots, "data") and hasattr(snapshots, "coords")
                  else "Pass a numeric array.")
        raise ConfigurationError(
            f"{who}: snapshots must be a numeric array; got {what}. "
            f"{bridge}") from exc
    if d.ndim != 2:
        raise ConfigurationError(
            f"{who}: snapshots must be 2-D (n_sensors, n_snapshots); got "
            f"shape {d.shape}. A single snapshot is column-shaped: "
            f"d[:, None].")
    if d.shape[0] == 0:
        raise ConfigurationError(
            f"{who}: snapshots has zero sensor rows (shape {d.shape}); "
            f"the covariance would be an empty (0, 0) matrix and every "
            f"beamformer surface built from it silently all-zero. Pass at "
            f"least one sensor row.")
    if d.shape[1] == 0:
        raise ConfigurationError(
            f"{who}: snapshots has zero snapshot columns (shape {d.shape}); "
            f"the average over L snapshots is undefined at L=0 and every "
            f"matrix entry would be NaN. Pass at least one snapshot column.")
    bad = ~np.isfinite(d)
    if bad.any():
        raise ConfigurationError(
            f"{who}: snapshots contain NaN or Inf (a dead hydrophone, or a "
            f"shadow-zone column of a modelled field), which would silently "
            f"contaminate every entry of the covariance and leave the "
            f"Bartlett/MVDR surface all-NaN; clean the snapshots first. Got "
            f"{int(np.count_nonzero(bad))} non-finite value(s) of {d.size}, "
            f"first at flat index {int(np.argmax(bad))}.")
    return _diagonally_loaded((d @ d.conj().T) / d.shape[1], loading)


def _diagonally_loaded(R: np.ndarray, loading: float) -> np.ndarray:
    """``R + loading · (tr R / N) · I``: the diagonal loading, a fraction
    of the average eigenvalue ``tr(R)/N``; ``R`` itself when ``loading`` is
    0."""
    if not loading:
        return R
    n = R.shape[0]
    return R + loading * (np.real(np.trace(R)) / n) * np.eye(n)


def quadratic_form(R: np.ndarray, W: np.ndarray) -> np.ndarray:
    """``Re( w_p^H · R · w_p )`` for every row ``w_p`` of ``W``.

    The Bartlett power (with ``R`` the covariance) and the MVDR denominator
    (with ``R`` the loaded inverse) are both this contraction. ``W`` is
    ``(n_points, n_elements)``; returns ``(n_points,)`` float. The imaginary
    part of a Hermitian quadratic form is round-off, hence the ``Re``.
    """
    return np.real(np.einsum('pi,ij,pj->p', np.conj(W), R, W))


def loaded_inverse(R: np.ndarray, loading: float) -> np.ndarray:
    """``inv( R + loading · (tr R / N) · I )`` — the MVDR-stabilised inverse.

    ``loading`` is a *fraction of the average eigenvalue* ``tr(R)/N``, so it
    vanishes with the trace: callers must reject a powerless ``R``
    (``tr R <= 0``) before calling, each with its own diagnostic — that
    policy is deliberately not here.
    """
    return np.linalg.inv(_diagonally_loaded(np.asarray(R, dtype=complex),
                                            loading))
