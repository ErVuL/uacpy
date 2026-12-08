"""Depth-separated Green's function result type."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from uacpy.core.acoustics.wavenumber import (
    _hankel_sum, _warn_zero_ranges, snapshot_frequency_component,
    wavenumber_taper, wavenumbers_from_phase_speeds,
)
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   ProvenanceWarning)
from uacpy.core._grid import axis_match_tolerance, edge_sample_past_axis
from uacpy.core._warn_frames import USER_FRAME_SKIP

from uacpy.core.results._base import Result, coordinate_axis
from uacpy.core.results.quantities import coordinate_unit
from uacpy.core.results.field import Field
from uacpy.core.results._superposition import _stack_fields


class GreensFunction(Result):
    """Depth-separated Green's function ``G(k, z)`` of a wavenumber-integration run.

    What SCOOTER, and SPARC in snapshot mode, write to a ``.grn``
    (:func:`uacpy.io.read_grn_file`), on a phase-speed grid; the methods
    transform it to a range-domain Field.

    Parameters
    ----------
    data : array_like
        Complex ``G``, shape ``(n_slots, n_source_depths, n_receiver_depths,
        n_k)``, the slots frequencies or a snapshot's output times.
    phase_speeds : array_like
        The phase-speed grid (m/s) the kernel was sampled on, shape ``(n_k,)``.
    receiver_depths : array_like
        Receiver depths (m).
    times : array_like, optional
        A SPARC snapshot's output times (s), held in the file's frequency slot.
        Default is None: a frequency-domain file.
    stabilizing_attenuation : float, optional
        The contour offset ``Atten`` (1/m) the file's header records, the first
        frequency's. Default is 0.0.
    title : str, optional
        The file's title line. Default is ``''``.
    **kwargs
        The identity keywords of :class:`~uacpy.Result`: ``frequencies`` (Hz)
        is a SCOOTER file's axis, a snapshot's one source frequency.

    Raises
    ------
    ConfigurationError
        Without a code: ``data`` not 4-D or not of the axes' shape, a snapshot
        with more than one frequency; and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.Scooter : The engine that writes it.
    uacpy.acoustics.hankel_transform : The transform on plain arrays.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> gf = uacpy.GreensFunction(data=np.ones((1, 1, 2, 3), complex),
    ...                           phase_speeds=[3000.0, 2000.0, 1500.0],
    ...                           receiver_depths=[10.0, 20.0],
    ...                           source_depths=[50.0], frequencies=100.0)
    >>> gf.is_snapshot, gf.wavenumbers().shape
    (False, (3,))
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = 'plot_greens_function'

    def __init__(
        self,
        *,
        data: np.ndarray,
        phase_speeds: np.ndarray,
        receiver_depths: np.ndarray,
        times: Optional[np.ndarray] = None,
        stabilizing_attenuation: float = 0.0,
        title: str = "",
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Not copied: a snapshot cube reaches tens of GB.
        self.data = np.asarray(data)
        self.phase_speeds = np.asarray(phase_speeds, dtype=float)
        # Kept at the precision given: the file stores the depths in float32,
        # and the fields built from this carry them as their depth axis.
        self.receiver_depths = np.atleast_1d(np.asarray(receiver_depths))
        self.times = None if times is None else np.asarray(times, dtype=float)
        self.stabilizing_attenuation = float(stabilizing_attenuation)
        self.title = str(title)
        if self.data.ndim != 4:
            raise ConfigurationError(
                f"GreensFunction: data must be 4-D (n_slots, "
                f"n_source_depths, n_receiver_depths, n_k); got shape "
                f"{self.data.shape}.")
        n_slots = (len(self.times) if self.is_snapshot
                   else self.n_frequencies)
        expected = (n_slots, len(self.source_depths),
                    len(self.receiver_depths), len(self.phase_speeds))
        if self.data.shape != expected:
            raise ConfigurationError(
                f"GreensFunction: data has shape {self.data.shape}, but "
                f"the axes give {expected} ("
                f"{'times' if self.is_snapshot else 'frequencies'}, "
                f"source_depths, receiver_depths, phase_speeds).")
        if self.is_snapshot and self.n_frequencies != 1:
            raise ConfigurationError(
                f"GreensFunction: a snapshot (times given) carries its one "
                f"source frequency; got {self.n_frequencies} frequencies.")

    @property
    def is_snapshot(self) -> bool:
        """Whether this is a SPARC snapshot: its first axis holds output times.

        A snapshot's wavenumber grid is fixed at its source frequency.
        """
        return self.times is not None

    def _repr_bits(self) -> list:
        bits = [coordinate_axis('receiver_depth', self.receiver_depths),
                coordinate_axis('phase_speed', self.phase_speeds)]
        if self.is_snapshot:
            bits.append(f"snapshot {coordinate_axis('time', self.times)}")
        return bits

    # ── axes ───────────────────────────────────────────────────────────

    def wavenumbers(self, frequency: Optional[float] = None) -> np.ndarray:
        """Return the horizontal-wavenumber axis (rad/m) at ``frequency``.

        :func:`uacpy.acoustics.wavenumbers_from_phase_speeds` of the stored grid:
        SCOOTER recomputes ``k`` per frequency from one phase-speed grid.

        Parameters
        ----------
        frequency : float, optional
            Frequency (Hz) of the axis; refused on a snapshot. Default is None: the
            one frequency of a single-frequency file.

        Returns
        -------
        ndarray
            ``k``, shape ``(n_k,)``, in the order of ``phase_speeds``.

        Raises
        ------
        ConfigurationError
            ``frequency`` given on a snapshot, or omitted on a multi-frequency
            file.
        """
        if self.is_snapshot:
            if frequency is not None:
                raise ConfigurationError(
                    f"GreensFunction.wavenumbers: a snapshot's wavenumber "
                    f"grid is fixed at its source frequency "
                    f"{self.f0:g} Hz; call it without frequency=.")
            return wavenumbers_from_phase_speeds(self.phase_speeds, self.f0)
        if frequency is None:
            if self.n_frequencies != 1:
                raise ConfigurationError(
                    f"GreensFunction.wavenumbers: the Green's function holds "
                    f"{self.n_frequencies} frequencies; say which one.")
            frequency = self.f0
        return wavenumbers_from_phase_speeds(self.phase_speeds, frequency)

    def contour_attenuation(self, frequency: Optional[float] = None) -> float:
        """Return the stabilising attenuation (1/m) the transforms undo at ``frequency``.

        The ``contour_attenuation=`` a hand :func:`uacpy.acoustics.hankel_transform`
        of that slab takes: SCOOTER's ``Δk = k[1] - k[0]`` there, 0 when the
        header is 0; 0 for a snapshot; another title's header as given.

        Parameters
        ----------
        frequency : float, optional
            Frequency (Hz), as :meth:`wavenumbers` takes it. Default is None: the
            file's one frequency.

        Returns
        -------
        float
            The offset (1/m).

        Raises
        ------
        ConfigurationError
            ``frequency`` given on a snapshot, or omitted on a multi-frequency
            file.
        """
        return self._contour_attenuation(self.wavenumbers(frequency))

    def _contour_attenuation(self, k: np.ndarray) -> float:
        """The stabilising attenuation the transform undoes at grid ``k``.

        SCOOTER evaluates the FE solve on the contour ``k + i*Atten``
        (``scooter.f90:581``), so the inverse transform has to undo that
        offset with ``exp(+Atten*r)`` — which means using the ``Atten`` the
        solver actually used.

        ``scooter.f90:122-125`` recomputes ``Deltak = (kMax - kMin)/(Nk - 1)``
        inside the frequency loop from ``kMin = omega/cHigh``, so ``Deltak`` —
        and hence ``Atten`` — scales with frequency, while
        ``scooter.f90:133`` writes the header only for ``ifreq == 1``. That
        is why ``fieldsco.m:113-115`` re-derives ``Atten`` from the file's
        own per-frequency ``k`` vector instead of reading the header, and it
        is right to for a broadband run.

        But ``scooter.f90:130`` zeroes ``Atten`` for every frequency when
        ``TopOpt(7:7) == '0'``, and a zero header is therefore valid at every
        frequency. Re-deriving ``Δk`` there multiplies a Green's function
        computed on the real axis by ``exp(+Δk*r)``, biasing TL by
        ``8.686*Δk*r`` dB — 6.8 dB at the far receiver on the default
        ``rmax_factor = 2.0``. ``fieldsco.m`` has no way to know the flag
        was set; uacpy wrote it, and the value the solver used is in the
        header, so it is used.

        A snapshot gives 0 (``sparc.f90:313``). For other titles the header
        is taken as given.
        """
        if self.is_snapshot:
            return 0.0
        header_atten = self.stabilizing_attenuation
        if (self.title.upper().startswith('SCOOTER') and header_atten != 0.0
                and len(k) > 1):
            return float(k[1] - k[0])
        return header_atten

    def _every_source(self, one_source, source_depth_idx, *, who) -> Field:
        """``one_source(source_depth_idx)``; or, for ``None``, the field of
        every source of the file on one leading ``source_depth`` axis
        (:func:`~uacpy.core.results.stack_fields`), a one-source file giving
        its one field."""
        if source_depth_idx is not None:
            return one_source(source_depth_idx)
        fields = [one_source(i) for i in range(len(self.source_depths))]
        if len(fields) == 1:
            return fields[0]
        return _stack_fields(fields, self.source_depths,
                             coordinate_name='source_depth', who=who)

    def _check_source_depth_idx(self, source_depth_idx: int) -> None:
        nsd = len(self.source_depths)
        if not (0 <= source_depth_idx < nsd):
            raise ConfigurationError(
                f"source_depth_idx={source_depth_idx} out of range for "
                f"nsd={nsd}."
            )

    def _nearest_frequency_index(self, frequency) -> int:
        """Index of the stored frequency nearest ``frequency``. Warns, as
        :meth:`Field.at` does, when the request lies more than half the edge
        frequency step past either end of the stored band, where the nearest
        slice is the edge one; on a single-frequency file, which has no step,
        when the request is not its one frequency (beyond a deck's rounding,
        :func:`axis_match_tolerance`)."""
        asked = float(frequency)
        if not np.isfinite(asked):
            raise ConfigurationError(
                f"GreensFunction.to_field: frequency must be finite; got "
                f"{frequency!r}.")
        freqs = np.asarray(self.frequencies, dtype=float)
        if freqs.size == 1:
            if abs(asked - freqs[0]) > axis_match_tolerance(freqs, asked):
                warnings.warn(
                    f"GreensFunction.to_field: frequency={asked:g} Hz is not "
                    f"this file's one frequency; its slice at "
                    f"{freqs[0]:g} Hz is transformed instead.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
            return 0
        ifreq = int(np.argmin(np.abs(freqs - asked)))
        if edge_sample_past_axis(freqs, asked) is not None:
            warnings.warn(
                f"GreensFunction.to_field: frequency={asked:g} Hz lies "
                f"outside the stored band [{freqs.min():g}, {freqs.max():g}] "
                f"Hz by more than half a frequency step; the edge slice at "
                f"{freqs[ifreq]:g} Hz is transformed instead.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return ifreq

    def _refuse_snapshot(self, method: str) -> None:
        if self.is_snapshot:
            raise ConfigurationError(
                f"GreensFunction.{method} transforms a frequency-domain "
                f"Green's function; this is a SPARC snapshot (title "
                f"{self.title!r}), whose first axis holds output TIMES "
                f"(sparc.f90:317-319).",
                remediation="Use snapshot_to_field for the steady-state "
                            "field at one frequency, or "
                            "snapshot_to_time_field for p(z, r, t).")

    def _refuse_frequency_domain(self, method: str) -> None:
        if not self.is_snapshot:
            raise ConfigurationError(
                f"GreensFunction.{method} expects a SPARC snapshot; got "
                f"title {self.title!r} (no output times).",
                remediation="Use to_field or to_transfer_function for a "
                            "frequency-domain Green's function.")

    def _pressure_slice(self, ranges, ifreq, isd, *, source_type, spectrum,
                        c_low, c_high) -> np.ndarray:
        """Transform one (frequency, source depth) slab to the range domain."""
        G_src = self.data[ifreq, isd, :, :]                     # (nrd, nk)
        freq_i = float(self.frequencies[ifreq])
        k = self.wavenumbers(freq_i)
        atten = self._contour_attenuation(k)
        if c_low is not None or c_high is not None:
            win = wavenumber_taper(k, freq_i, c_low, c_high)
            G_src = G_src * win[np.newaxis, :]
        return _hankel_sum(
            G_src, k, ranges,
            contour_attenuation=atten,
            source_type=source_type,
            spectrum=spectrum,
        )

    # ── frequency-domain transforms ────────────────────────────────────

    def to_field(
        self,
        ranges: np.ndarray,
        *,
        frequency: Optional[float] = None,
        source_type: str = 'point',
        spectrum: str = 'positive',
        source_depth_idx: Optional[int] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
    ) -> Field:
        """Transform one frequency to a complex narrowband Field.

        :func:`uacpy.acoustics.hankel_transform` of one slab, after the optional
        :func:`uacpy.acoustics.wavenumber_taper`, at its level: a point source re
        1 m, a line source ``1/√(k0 r)`` (``Scooter`` multiplies by ``√k0``).

        Parameters
        ----------
        ranges : array_like
            Receiver ranges (m).
        frequency : float, optional
            Frequency (Hz); the nearest stored slice is transformed and labels the
            field. Default is None: the one slice of a single-frequency file.
        source_type : str, optional
            ``'point'`` or ``'line'``, as :func:`uacpy.acoustics.hankel_transform`
            takes it. Default is ``'point'``.
        spectrum : str, optional
            The part of the wavenumber spectrum summed, as
            :func:`uacpy.acoustics.hankel_transform` takes it. Default is
            ``'positive'``.
        source_depth_idx : int, optional
            Index of the one source to transform. Default is None: every source,
            on a leading ``source_depth`` axis.
        c_low : float, optional
            Lower phase-speed bound (m/s) of the taper. Default is None.
        c_high : float, optional
            Upper phase-speed bound (m/s) of the taper. Default is None.

        Returns
        -------
        Field
            Complex pressure on ``(depth, range)``, a leading ``source_depth`` axis
            for several sources.

        Raises
        ------
        ConfigurationError
            A snapshot, a multi-frequency file without ``frequency``, a non-finite
            ``frequency``, ``source_depth_idx`` out of range, and the refusals of
            :func:`uacpy.acoustics.hankel_transform`.

        Warns
        -----
        FallbackWarning
            A ``frequency`` over half a step outside the stored band, or off a
            single-frequency file's one: the edge or only slice is used.
        ValidityWarning
            A receiver at range 0 for a point source: NaN there.
        NumericsWarning
            Ranges at or past the alias period ``2*pi/dk``.
        """
        self._refuse_snapshot('to_field')
        if self.n_frequencies > 1 and frequency is None:
            raise ConfigurationError(
                f"GreensFunction.to_field: the Green's function holds "
                f"{self.n_frequencies} frequencies "
                f"({float(self.frequencies[0]):g} to "
                f"{float(self.frequencies[-1]):g} Hz); "
                f"say which one to transform.",
                remediation="Pass frequency= (the nearest slice is taken), "
                            "or use to_transfer_function for all of them.")
        ifreq = (0 if frequency is None
                 else self._nearest_frequency_index(frequency))
        if source_depth_idx is not None:
            self._check_source_depth_idx(source_depth_idx)
        _warn_zero_ranges(ranges, source_type, context=self.title)

        def one_source(isd):
            return Field(
                data=self._pressure_slice(
                    ranges, ifreq, isd, source_type=source_type,
                    spectrum=spectrum, c_low=c_low, c_high=c_high),
                coords={'depth': self.receiver_depths, 'range': ranges},
                # Labelled with the frequency of the slab transformed.
                **self._slab_identity(
                    isd,
                    frequencies=float(self.frequencies[ifreq]),
                    phase_reference='travelling_wave',
                    metadata={
                        "transform_method": "direct_dft",
                        "source_type": source_type,
                        "spectrum": spectrum,
                    }),
            )
        return self._every_source(one_source, source_depth_idx,
                                  who='GreensFunction.to_field')

    def to_transfer_function(
        self,
        ranges: np.ndarray,
        *,
        source_type: str = 'point',
        spectrum: str = 'positive',
        source_depth_idx: Optional[int] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
    ) -> Field:
        """Transform every frequency to a complex broadband Field.

        The level is the transform's own, as :meth:`to_field` gives it: a line
        source still needs the ``√k0`` per frequency ``Scooter`` applies.

        Parameters
        ----------
        ranges : array_like
            Receiver ranges (m).
        source_type : str, optional
            ``'point'`` or ``'line'``, as :func:`uacpy.acoustics.hankel_transform`
            takes it. Default is ``'point'``.
        spectrum : str, optional
            The part of the wavenumber spectrum summed, as
            :func:`uacpy.acoustics.hankel_transform` takes it. Default is
            ``'positive'``.
        source_depth_idx : int, optional
            Index of the one source to transform. Default is None: every source,
            on a leading ``source_depth`` axis.
        c_low : float, optional
            Lower phase-speed bound (m/s) of the taper. Default is None.
        c_high : float, optional
            Upper phase-speed bound (m/s) of the taper. Default is None.

        Returns
        -------
        Field
            Complex ``H(f)`` on ``(depth, range, frequency)``, a leading
            ``source_depth`` axis for several sources.

        Raises
        ------
        ConfigurationError
            A snapshot, ``source_depth_idx`` out of range, and the refusals of
            :func:`uacpy.acoustics.hankel_transform`.

        Warns
        -----
        ValidityWarning
            A receiver at range 0 for a point source: NaN there.
        NumericsWarning
            Ranges at or past the alias period ``2*pi/dk``.
        """
        self._refuse_snapshot('to_transfer_function')
        if source_depth_idx is not None:
            self._check_source_depth_idx(source_depth_idx)
        _warn_zero_ranges(ranges, source_type, context=self.title)
        nfreq = self.n_frequencies
        freqs = self.frequencies.copy()

        def one_source(isd):
            pressure = np.zeros((len(self.receiver_depths), len(ranges),
                                 nfreq), dtype=np.complex128)
            for ifreq in range(nfreq):
                pressure[:, :, ifreq] = self._pressure_slice(
                    ranges, ifreq, isd,
                    source_type=source_type, spectrum=spectrum,
                    c_low=c_low, c_high=c_high,
                )
            return Field(
                data=pressure,
                coords={
                    'depth': self.receiver_depths,
                    'range': ranges,
                    'frequency': freqs,
                },
                **self._slab_identity(
                    isd, frequencies=freqs,
                    phase_reference='travelling_wave',
                    metadata={
                        'source_type': source_type,
                        'spectrum': spectrum,
                    }),
            )
        return self._every_source(one_source, source_depth_idx,
                                  who='GreensFunction.to_transfer_function')

    # ── snapshot transforms ────────────────────────────────────────────

    def snapshot_to_field(
        self,
        ranges: np.ndarray,
        *,
        frequency: float,
        source_type: str = 'point',
        spectrum: str = 'positive',
        source_depth_idx: Optional[int] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
        source_waveform: Optional[np.ndarray] = None,
        normalize: str = 'source',
    ) -> Field:
        """Return the steady-state complex pressure of a SPARC snapshot at ``frequency``.

        The snapshot's component at ``frequency`` along time, then the transform
        to range; ``normalize='source'`` deconvolves the pulse SPARC marched, for
        absolute TL re 1 m comparable with Kraken and Scooter.

        Parameters
        ----------
        ranges : array_like
            Receiver ranges (m).
        frequency : float
            Frequency (Hz) to evaluate at, as :meth:`to_field` takes it.
        source_type : str, optional
            ``'point'`` or ``'line'``, as :func:`uacpy.acoustics.hankel_transform`
            takes it. Default is ``'point'``.
        spectrum : str, optional
            The part of the wavenumber spectrum summed, as
            :func:`uacpy.acoustics.hankel_transform` takes it. Default is
            ``'positive'``.
        source_depth_idx : int, optional
            Index of the one source to transform. Default is None: every source,
            on a leading ``source_depth`` axis.
        c_low : float, optional
            Lower phase-speed bound (m/s) of the taper. Default is None.
        c_high : float, optional
            Upper phase-speed bound (m/s) of the taper. Default is None.
        source_waveform : ndarray, optional
            The pulse SPARC marched, sampled at ``times``; required by
            ``normalize='source'``. Default is None.
        normalize : {'source', None}, optional
            Deconvolve ``source_waveform``, or None for the raw field
            ``S(ω)·g``. Default is ``'source'``.

        Returns
        -------
        Field
            Complex pressure on ``(depth, range)``, a leading ``source_depth`` axis
            for several sources.

        Raises
        ------
        ConfigurationError
            A frequency-domain Green's function, an unknown ``normalize``,
            ``'source'`` without ``source_waveform``, ``source_depth_idx`` out of
            range, the refusals of :func:`uacpy.acoustics.snapshot_frequency_component`
            and :func:`uacpy.acoustics.hankel_transform`.

        Warns
        -----
        ProvenanceWarning
            ``normalize=None``: the raw field's level is uncalibrated.
        ValidityWarning
            A receiver at range 0 for a point source: NaN there.
        NumericsWarning
            Ranges at or past the alias period ``2*pi/dk``.
        """
        self._refuse_frequency_domain('snapshot_to_field')
        if normalize not in ('source', None):
            raise ConfigurationError(
                "GreensFunction.snapshot_to_field: normalize must be 'source' "
                f"or None; got {normalize!r}.")
        if normalize == 'source' and source_waveform is None:
            raise ConfigurationError(
                "GreensFunction.snapshot_to_field: normalize='source' needs "
                "source_waveform (the pulse SPARC marched, sampled at "
                "self.times) to deconvolve the source spectrum. Pass it, or "
                "use normalize=None for the raw (uncalibrated) field.")
        if normalize is None:
            warnings.warn(
                "GreensFunction.snapshot_to_field: normalize=None returns "
                "the RAW field (S(omega)*g), whose absolute level is "
                "uncalibrated — a pulse-dependent offset (tens of dB) above "
                "calibrated TL (Jensen, Computational Ocean Acoustics, Eq. "
                "8.1). Use normalize='source' (with source_waveform) for "
                "calibrated absolute TL re 1 m, or treat only the field SHAPE "
                "as indicative.",
                ProvenanceWarning, skip_file_prefixes=USER_FRAME_SKIP)
        if source_depth_idx is not None:
            self._check_source_depth_idx(source_depth_idx)
        _warn_zero_ranges(ranges, source_type, context=self.title)
        return self._every_source(
            lambda i: self._snapshot_field(
                ranges, frequency, i, source_type=source_type,
                spectrum=spectrum, c_low=c_low, c_high=c_high,
                source_waveform=source_waveform, normalize=normalize),
            source_depth_idx, who='GreensFunction.snapshot_to_field')

    def _snapshot_field(self, ranges, frequency, source_depth_idx, *,
                        source_type, spectrum, c_low, c_high,
                        source_waveform, normalize) -> Field:
        """One source's field of :meth:`snapshot_to_field`, its arguments
        checked there."""
        G = self.data[:, source_depth_idx, :, :]          # (nt, nrd, nk)
        G_at_f0 = snapshot_frequency_component(
            G, self.times, frequency,
            source_waveform=(source_waveform if normalize == 'source'
                             else None))
        nt = len(self.times)
        dt = float(self.times[1] - self.times[0])
        fft_freqs = np.fft.fftfreq(nt, dt)
        nearest_bin = float(fft_freqs[np.argmin(np.abs(fft_freqs - frequency))])

        # SPARC's k grid does not depend on the frequency asked for.
        k = self.wavenumbers()
        if c_low is not None or c_high is not None:
            taper = wavenumber_taper(k, frequency, c_low, c_high)
            G_at_f0 = G_at_f0 * taper[np.newaxis, :]

        p_out = _hankel_sum(
            G_at_f0, k, ranges,
            contour_attenuation=self._contour_attenuation(k),
            source_type=source_type, spectrum=spectrum,
        )
        if normalize is None:
            # Put the RAW field on the full inverse-Hankel weight
            # Δk·√(2k/(πr)) that sparc.f90's 'D' branch carries (:595 kernel
            # with the 1/√(π·Rr) write scale at :292) — the fieldsco-style
            # Hankel above carries 1/√(2πr) and the Scooter −1 prefactor
            # instead, a constant −2 between the two. The calibrated path
            # SKIPS this: after deconvolution G_at_f0 is the Scooter
            # unit-source Green's function, so the bare Hankel already
            # matches Scooter/Kraken.
            p_out = p_out * (-2.0)

        return Field(
            data=p_out,
            coords={'depth': self.receiver_depths, 'range': ranges},
            **self._slab_identity(
                source_depth_idx, frequencies=float(frequency),
                phase_reference='travelling_wave',
                metadata={
                    "transform_method": "time_fft+hankel",
                    "normalize": normalize,
                    "snapshot_freq_bin": nearest_bin,
                    "snapshot_dt": dt,
                    "snapshot_nt": nt,
                    "source_type": source_type,
                    "spectrum": spectrum,
                }),
        )

    def snapshot_to_time_field(
        self,
        ranges: np.ndarray,
        *,
        source_type: str = 'point',
        spectrum: str = 'positive',
        source_depth_idx: Optional[int] = None,
    ) -> Field:
        """Return the range-domain time evolution ``p(z, r, t)`` of a SPARC snapshot.

        One :func:`uacpy.acoustics.hankel_transform` per output time on the
        source frequency's grid: no time FFT, no frequency selection, no source
        deconvolution.

        Parameters
        ----------
        ranges : array_like
            Receiver ranges (m).
        source_type : str, optional
            ``'point'`` or ``'line'``, as :func:`uacpy.acoustics.hankel_transform`
            takes it. Default is ``'point'``.
        spectrum : str, optional
            The part of the wavenumber spectrum summed, as
            :func:`uacpy.acoustics.hankel_transform` takes it. Default is
            ``'positive'``.
        source_depth_idx : int, optional
            Index of the one source to transform. Default is None: every source,
            on a leading ``source_depth`` axis.

        Returns
        -------
        Field
            Real, on ``(depth, range, time)``, a leading ``source_depth`` axis for
            several sources.

        Raises
        ------
        ConfigurationError
            A frequency-domain Green's function, ``source_depth_idx`` out of range.

        Warns
        -----
        ValidityWarning
            A receiver at range 0 for a point source: NaN there.
        NumericsWarning
            Ranges at or past the alias period ``2*pi/dk``.
        """
        self._refuse_frequency_domain('snapshot_to_time_field')
        if source_depth_idx is not None:
            self._check_source_depth_idx(source_depth_idx)
        _warn_zero_ranges(ranges, source_type, context=self.title)
        return self._every_source(
            lambda i: self._snapshot_time_field(ranges, i,
                                                source_type=source_type,
                                                spectrum=spectrum),
            source_depth_idx, who='GreensFunction.snapshot_to_time_field')

    def _snapshot_time_field(self, ranges, source_depth_idx, *, source_type,
                             spectrum) -> Field:
        """One source's field of :meth:`snapshot_to_time_field`, its
        arguments checked there."""
        G = self.data[:, source_depth_idx, :, :]          # (nt, nrd, nk)
        tout = self.times
        k = self.wavenumbers()
        atten = self._contour_attenuation(k)                # 0 for SPARC
        ranges = np.atleast_1d(np.asarray(ranges, dtype=float))

        # (nrd, n_ranges) per output time -> (nrd, n_ranges, nt).
        p_t = np.stack(
            [_hankel_sum(G[it], k, ranges, contour_attenuation=atten,
                         source_type=source_type, spectrum=spectrum)
             for it in range(G.shape[0])],
            axis=-1,
        )
        # Put the snapshot on the same inverse-Hankel weight the 'D' branch
        # uses, dk*sqrt(2k/(pi*r)) (sparc.f90:595 with the 1/sqrt(pi*Rr)
        # write scale at :292). The fieldsco-style Hankel above carries
        # 1/sqrt(2*pi*r) and the Scooter -1 prefactor instead; the constant
        # between the two is -2.
        p_t = p_t * (-2.0)

        # The snapshot is a real transient field; the Hankel transform
        # carries the analytic-signal convention, so the physical pressure
        # is its real part.
        return Field(
            data=np.real(p_t),
            coords={'depth': self.receiver_depths, 'range': ranges,
                    'time': tout},
            **self._slab_identity(
                source_depth_idx, frequencies=self.f0,
                phase_reference='time_domain_native',
                metadata={
                    "transform_method": "hankel_per_snapshot_time",
                    "source_type": source_type,
                    "spectrum": spectrum,
                }),
        )

    def _slab_identity(self, source_depth_idx: int, *, frequencies,
                       phase_reference: str, metadata: dict) -> dict:
        """The identity of the Field a transform builds from the source
        depth ``source_depth_idx``: this Green's function's own (model,
        backend, run mode, run settings, provenance, source level), on the
        one source depth the slab holds — one plane of a multi-depth run,
        which carries no weight stamp, as :meth:`Field.at` gives a plane —
        with ``frequencies``, ``phase_reference`` and the transform's
        ``metadata`` keys over this result's."""
        identity = self.id_kwargs()
        identity.update(
            source_depths=np.atleast_1d(self.source_depths[source_depth_idx]),
            source_weights=None, frequencies=frequencies,
            phase_reference=phase_reference,
            metadata={**identity['metadata'], **metadata})
        return identity

    # ── persistence ────────────────────────────────────────────────────

    #: ``attrs`` the xarray export writes besides the identity.
    _OWN_ATTRS = ('stabilizing_attenuation', 'title')

    def _payload(self):
        slot = 'time' if self.is_snapshot else 'frequency'
        return {'data': (self.data,
                         (slot, 'source_depth', 'receiver_depth',
                          'phase_speed'), '')}

    def _coords(self):
        coords = {}
        if self.is_snapshot:
            coords['time'] = (self.times, coordinate_unit('time'))
        else:
            coords['frequency'] = (self.frequencies,
                                   coordinate_unit('frequency'))
        coords['source_depth'] = (self.source_depths,
                                  coordinate_unit('source_depth'))
        coords['receiver_depth'] = (self.receiver_depths,
                                    coordinate_unit('receiver_depth'))
        coords['phase_speed'] = (self.phase_speeds,
                                 coordinate_unit('phase_speed'))
        return coords

    def _export_attrs(self):
        attrs = super()._export_attrs()
        attrs['stabilizing_attenuation'] = self.stabilizing_attenuation
        attrs['title'] = self.title
        return attrs

    @classmethod
    def _from_export(cls, arrays, attrs):
        identity = cls._identity_from_attrs(attrs, cls._OWN_ATTRS)
        identity['source_depths'] = arrays['source_depth']
        return cls(data=arrays['data'], phase_speeds=arrays['phase_speed'],
                   receiver_depths=arrays['receiver_depth'],
                   times=arrays.get('time'),
                   stabilizing_attenuation=float(
                       attrs.get('stabilizing_attenuation', 0.0)),
                   title=str(attrs.get('title', '')), **identity)

    def to_dict(self) -> dict:
        """Return this Green's function as plain arrays and the identity, as ``Field.to_dict`` writes it.

        ``data``, ``phase_speeds``, ``receiver_depths``, ``times``,
        ``stabilizing_attenuation`` and ``title``. ``np.savez(f, **d)`` stores it; ``np.load(f, allow_pickle=True)``
        unpickles, so load only files you wrote, and use ``to_netcdf`` for others.

        Returns
        -------
        dict
            Rebuilt by :meth:`from_dict`.
        """
        return {
            'data': self.data.copy(),
            'phase_speeds': self.phase_speeds.copy(),
            'receiver_depths': self.receiver_depths.copy(),
            'times': None if self.times is None else self.times.copy(),
            'stabilizing_attenuation': self.stabilizing_attenuation,
            'title': self.title,
            **self._identity_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GreensFunction":
        """Rebuild a GreensFunction from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of its
            ``np.savez`` file, which unpickles: load only files you wrote.

        Returns
        -------
        GreensFunction
            As it was written.
        """
        d = cls._unwrap_saved(
            d, payload=('data', 'phase_speeds', 'receiver_depths'),
            required=('times', 'title', 'stabilizing_attenuation'))
        return cls(data=d['data'],
                   phase_speeds=d['phase_speeds'],
                   receiver_depths=d['receiver_depths'], times=d['times'],
                   stabilizing_attenuation=d['stabilizing_attenuation'],
                   title=d['title'], **cls._identity_from_dict(d))
