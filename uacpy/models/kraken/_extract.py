"""The launch outputs of a Kraken run read into the package's conventions:
the ``.shd`` of a launch, its source and receiver, and the field assembled
from field.exe's pressure."""

import dataclasses
import numpy as np
from pathlib import Path
from uacpy.core.exceptions import ConfigurationError
from uacpy.models._conventions import (
    _line_source_unit_at_1m, _source_density, _source_sound_speed,
)
from uacpy.models._extract import (
    DECK_FREQUENCY_RTOL, _restore_requested_axis, result_kwargs, stamp_result,
)
from uacpy.core.results._superposition import (restack_source_depths,
                                               split_source_depths)
from uacpy.core.run_settings import RunMode
from uacpy.core.source import Source
from uacpy.core.receiver import Receiver
from uacpy.core.results import Field, PhaseReference
from uacpy.io.oalib_reader import read_shd_file, read_shd_bin
from uacpy.models.kraken._settings import KrakenLaunch, _BAND_ROUTES


#: Relative precision of the receiver-depth axis a ``.shd`` gives back:
#: field.exe holds ``Pos%Rz`` as REAL(KIND=4)
#: (``misc/SourceReceiverPositions.f90:25``) and writes it so
#: (``misc/RWSHDFile.f90:113``), each depth rounded to at most 2**-24 of
#: itself, so of the axis's largest.
_SHD_DEPTH_RTOL = 2.0 ** -23


def read_shd(shd_file: Path, launch: KrakenLaunch, *,
              one_bin: bool) -> dict:
    """The ``.shd`` field.exe wrote for ``launch``: every frequency's
    pressure of a band deck, one bin's pressure (``one_bin``: a band
    solved narrowband), or the TL reader's field (one slab per source
    depth)."""
    if launch.marched_frequencies is not None:
        freqs_read = np.asarray(read_shd_bin(str(shd_file)).frequencies,
                                dtype=float)
        # read_shd_bin returns pressure as (Ntheta, Nsz, Nrz, Nrr);
        # [0, 0] selects the single bearing and single source depth the
        # deck was written with. The band is labelled with the one the
        # deck was written from when the two agree to the deck's text.
        return {'frequencies': _restore_requested_axis(
                    freqs_read, np.asarray(launch.marched_frequencies, dtype=float),
                    DECK_FREQUENCY_RTOL),
                'pressure': [read_shd_bin(str(shd_file), frequency=float(
                    fr)).pressure[0, 0, :, :] for fr in freqs_read]}
    if one_bin:
        return {'pressure': read_shd_bin(str(shd_file)).pressure[
            0, 0, :, :]}
    return {'shd': read_shd_file(shd_file)}


def launch_of(inputs) -> KrakenLaunch:
    """The resolved settings of the launch ``inputs`` are for."""
    return inputs.settings.engine.launches[inputs.launch]


def deck_source(inputs, launch: KrakenLaunch) -> Source:
    """The source the decks of ``launch`` are written for: the call's,
    or — for a band solved bin by bin — the call's source at the bin's
    frequency."""
    if (inputs.settings.engine.route in _BAND_ROUTES
            and launch.marched_frequencies is None):
        return dataclasses.replace(
            inputs.source,
            frequencies=np.array([launch.deck_frequency]))
    return inputs.source


def deck_band(inputs, launch: KrakenLaunch):
    """The band whose bins the deck of ``launch`` carries: the run's
    resolved band, which sets its frequency line and the absorption anchor
    of its SSP rows, so every band deck of one run — its blocks past
    field.exe's limit, and the decks rewritten once bins with no mode are
    dropped — is written as that band's one deck, and a kept bin's deck
    does not depend on which other bins were dropped; ``None`` for a
    narrowband deck (no ``marched_frequencies``)."""
    if launch.marched_frequencies is None:
        return None
    return np.asarray(inputs.settings.frequencies, dtype=float)


def evaluated_receiver(inputs) -> Receiver:
    """The receiver field.exe evaluates: the call's, or its depths
    outside every elastic sub-bottom medium
    (:attr:`KrakenSettings.evaluated_depths`)."""
    engine = inputs.settings.engine
    if engine.evaluated_depths is None:
        return inputs.receiver
    return Receiver(depths=np.array(engine.evaluated_depths),
                    ranges=inputs.receiver.ranges)


def field_exe_phase(source_type: str, *, coupled: bool) -> complex:
    """The constant that puts field.exe's modal sum on the package's
    travelling-wave convention: ``-1`` for a point or scaled source; for a
    line source ``-e^{-iπ/4}``, times ``i`` more when the coupled
    evaluator summed it (``coupled``).

    ``EvaluateMod.f90:34`` applies one prefactor ``i·√(2π)·e^{iπ/4}`` to
    every source geometry; its π/4 is the stationary-phase term of the
    POINT-source Hankel asymptote. The 2-D line-source field has no such
    term — its exact kernel already integrates to the modal sum — so
    field.exe's 'X' branch comes out ``e^{+iπ/4}`` ahead of Scooter's
    line-source transform and needs the ``e^{-iπ/4}`` Bellhop applies via
    ``_LINE_SOURCE_PHASE``. field.exe runs the coupled evaluator for more
    than one profile under option 'C' (``field.f90:214-219``), and its
    line-source branch writes the prefactor ``√(2π)·e^{iπ/4}`` without the
    leading ``i`` its point branch (``EvaluateCMMod.f90:60-63``), the
    single-profile (``EvaluateMod.f90:34-37``) and the adiabatic
    (``EvaluateADMod.f90:54``) evaluators carry: that field is the others'
    times ``1/i``."""
    if source_type != 'line':
        return np.complex128(-1.0)
    phase = -np.exp(-1j * np.pi / 4.0)
    return phase * 1j if coupled else phase


def _field_exe_level(freqs, c_source=None, rho_source=1.0) -> np.ndarray:
    """The real factor, per frequency, that takes field.exe's sum to a unit
    source at 1 m beside :func:`field_exe_phase`: for a line source
    (``c_source`` = ``c(z_s)`` given) ``√k0``, ``k0 = 2πf/c(z_s)``, which
    brings ``Σ ψψ e^{ikx}/k_x`` (``EvaluateMod.f90:36``) to unit amplitude
    at 1 m (:func:`~uacpy.models._conventions._line_source_unit_at_1m`), 1
    otherwise; over ``ρ(z_s)``, which field.exe leaves out of the modal sum
    (``EvaluateMod.f90:34`` has none; Jensen et al., *Computational Ocean
    Acoustics*, eq. 5.14, carries it)."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    level = (np.ones(freqs.size) if c_source is None
             else _line_source_unit_at_1m(float(c_source), freqs))
    return level / float(rho_source)


def shd_to_pressure(field: Field, source: Source, env, *,
                    coupled: bool = False) -> Field:
    """A Kraken ``.shd`` as :func:`uacpy.io.read_shd_file` returns it —
    field.exe's own normalisation — as the complex pressure a Kraken run
    returns: a unit point (or line) source at 1 m, the travelling-wave
    phase reference, complex128.

    The factors are the ones a run applies
    (:func:`assemble_field_from_shd`): :func:`field_exe_phase` (``-1``;
    for a line source ``-e^{-iπ/4}``, times ``i`` more for the coupled
    evaluator); for a line source ``√k0``, ``k0 = 2πf/c(z_s)`` per
    frequency, which brings field.exe's ``Σ ψψ e^{ikx}/k_x``
    (``EvaluateMod.f90:36``) to unit amplitude at 1 m; and ``1/ρ(z_s)`` per
    source depth, which field.exe leaves out of the modal sum
    (``EvaluateMod.f90:34`` has none; Jensen et al., *Computational Ocean
    Acoustics*, eq. 5.14, carries it). ``ρ(z_s)`` and ``c(z_s)`` are read off
    ``env``'s range-0 profile.

    The file holds what field.exe wrote, so this applies to a coherent run
    (the complex pressure). An incoherent run's ``.shd`` holds the
    magnitude sum ``√Σ|z|²`` in a complex slot (``EvaluateMod.f90:43,66``),
    whose phase is an artefact.

    Parameters
    ----------
    field : Field
        ``read_shd_file`` of a Kraken field.exe ``.shd``: depth and range
        axes, with a leading ``source_depth`` axis for several source
        depths and a trailing ``frequency`` axis for a band.
    source : Source
        The source the deck was written for: its ``source_type`` and its
        ``depths``, as many as the file's.
    env : Environment
        The environment the deck was written from.
    coupled : bool, optional
        Whether field.exe summed the field with its coupled evaluator
        (option 'C' over more than one profile, ``field.f90:214-219``),
        which changes the line-source phase. Default ``False``.

    Returns
    -------
    Field
        The pressure field, on the file's axes.

    Raises
    ------
    ConfigurationError
        For a field already on a phase convention (a model result, not a
        file), one with no depth axis (not a rectilinear Kraken ``.shd``),
        or a source whose depth count is not the file's.
    """
    if field.phase_reference is not None:
        raise ConfigurationError(
            f"shd_to_pressure: the field already carries "
            f"phase_reference={field.phase_reference!r}, so it is a result "
            f"on the package convention, not the .shd read_shd_file "
            f"returns.",
            remediation="Pass read_shd_file(path) of the .shd itself.")
    if 'depth' not in field.coords:
        raise ConfigurationError(
            "shd_to_pressure: the field has no depth axis; a Kraken "
            "field.exe .shd is rectilinear (depth x range).",
            remediation="Pass read_shd_file of a Kraken .shd.")
    depths = np.atleast_1d(np.asarray(source.depths, dtype=float))
    n_files = (np.asarray(field.coords['source_depth']).size
               if 'source_depth' in field.coords else 1)
    if depths.size != n_files:
        raise ConfigurationError(
            f"shd_to_pressure: the .shd carries {n_files} source depth(s) "
            f"and the Source {depths.size}.",
            remediation="Pass the Source the deck was written for.")
    banded = 'frequency' in field.coords
    freqs = (np.asarray(field.coords['frequency'], dtype=float) if banded
             else np.atleast_1d(np.asarray(field.frequencies,
                                           dtype=float))[:1])
    line = source.source_type == 'line'
    level = np.array([
        _field_exe_level(
            freqs,
            _source_sound_speed(env, source.at_depth(i)) if line else None,
            _source_density(env, z))
        for i, z in enumerate(depths)])
    factor = field_exe_phase(source.source_type, coupled=coupled) * level
    if not banded:
        factor = factor[:, 0]
    factor = factor.reshape(
        ((depths.size,) if n_files > 1 else ()) + (1, 1)
        + ((freqs.size,) if banded else ()))
    return field.replace(
        data=np.asarray(field.data, dtype=np.complex128) * factor,
        phase_reference=PhaseReference.TRAVELLING_WAVE.value)


def assemble_field_from_shd(raw, source, receiver,
                             n_profiles, run_mode,
                             line_c_source=None, source_rho=None, *,
                             backend, mode_coupling, model_name,
                             provenance):
    """Build the result Field from field.exe's ``.shd`` as
    :meth:`_read_output` read it (``raw``): native-broadband
    ``(n_d, n_r, n_f)`` (``raw['frequencies']``), single-frequency
    complex pressure (``raw['pressure']``), or narrowband TL
    (``raw['shd']``). field.exe's modal sum differs
    from Scooter's Hankel path by an overall -1, negated here — times
    ``exp(-i*pi/4)`` for a line source, and by ``i`` more for the line
    source of the coupled evaluator — so every coherent branch carries
    the ``'travelling_wave'`` phase reference, upcast to complex128 (the
    ``.shd`` payload is complex64) so every uacpy engine returns one
    dtype. ``RunMode.INCOHERENT_TL`` instead yields real dB TL with no
    phase reference — a magnitude sum has no phase to reference.

    ``source_rho`` is ``ρ(z_s)`` (g/cm³) per source depth. field.exe
    leaves the ``1/ρ(z_s)`` of the modal sum out (``EvaluateMod.f90:34``
    has none, while the Kraken manual's TL formula and Jensen et al.
    eq. 5.14 carry it, and Scooter divides its forcing by ``rhoSz``), so
    its field is the unit-source field times ``ρ(z_s)``: 0.23 dB loud at
    the default 1.027 g/cm³ water, about 5 dB for a source in 1.8 g/cm³
    sediment. Every branch divides it out here.

    ``backend`` is the modes binary whose ``.mod`` field.exe summed
    (``'kraken'`` / ``'krakenc'``), the result's ``backend``;
    ``model_name`` and ``provenance`` identify the result
    (:func:`~uacpy.models._extract.result_kwargs`)."""
    phase_corr = field_exe_phase(
        source.source_type,
        coupled=int(n_profiles) > 1 and mode_coupling == 'coupled')

    rho = np.atleast_1d(np.asarray(
        1.0 if source_rho is None else source_rho, dtype=float))

    # c(z_s) per source depth: k0 = 2πf/c(z_s) is taken at each source's
    # own depth, as ``source_rho`` is.
    line_c = (None if line_c_source is None
              else np.atleast_1d(np.asarray(line_c_source, dtype=float)))

    def level(freq, i_source=0):
        # √k0 for a line source over ρ(z_s), one source depth's
        # (:func:`_field_exe_level`).
        c_s = (None if line_c is None
               else line_c[i_source if line_c.size > 1 else 0])
        return _field_exe_level(
            freq, c_s, rho[i_source if rho.size > 1 else 0])[0]
    if 'frequencies' in raw:
        freqs_read = raw['frequencies']
        # (n_d, n_r, n_f): frequency is the trailing axis.
        p_stack = np.zeros(
            (len(receiver.depths), len(receiver.ranges), len(freqs_read)),
            dtype=np.complex128,
        )
        for i_freq, fr in enumerate(freqs_read):
            # field.exe already marches the engineering carrier
            # exp(-ikr) (EvaluateMod.f90:42); only its constant is off.
            # Its prefactor (EvaluateMod.f90:34) is i·√(2π)·e^{iπ/4}
            # = -√(2π)·e^{-iπ/4}, whereas the point-source modal sum
            # normalized to 1 m under this carrier carries
            # +√(2π)·e^{-iπ/4} in that slot (the e^{-iπ/4}/√(8π) of
            # the standard sum times the 4π the 1 m free-field
            # reference strips) — the form Scooter's Hankel path
            # returns. field.exe is therefore the wanted field times
            # -1 (times e^{iπ/4} for a line source), so ``phase_corr``
            # aligns the two; conjugating instead would flip the
            # already-correct carrier sign.
            p_stack[:, :, i_freq] = (phase_corr * level(fr)
                                     * raw['pressure'][i_freq])
        field = Field(
            data=p_stack,
            coords={
                'depth': receiver.depths,
                'range': receiver.ranges,
                'frequency': freqs_read,
            },
            phase_reference=PhaseReference.TRAVELLING_WAVE,
            **result_kwargs(
                model_name, provenance, source,
                backend=backend,
                frequencies=freqs_read,
            ),
        )
    elif 'pressure' in raw:
        # (nrz, nrr) at the deck's single bearing and source depth;
        # complex128 like every other engine.
        p = (phase_corr * level(np.atleast_1d(source.frequencies)[0])
             * np.asarray(raw['pressure'], dtype=np.complex128))
        field = Field(
            data=p,
            coords={'depth': receiver.depths, 'range': receiver.ranges},
            **result_kwargs(
                model_name, provenance, source,
                backend=backend,
                frequencies=float(np.atleast_1d(source.frequencies)[0]),
            ),
        )
        # Same negated-Hankel convention as the COHERENT_TL / broadband
        # branches, so the complex pressure carries one phase reference.
        field.phase_reference = PhaseReference.TRAVELLING_WAVE
    else:
        read = raw['shd']
        # One slab per source depth of the deck — read_shd_file puts an
        # NSz > 1 .shd on a source_depth axis — each stamped with its own
        # depth, then joined on that axis again.
        slabs = split_source_depths(read)
        sources = ([source.at_depth(i) for i in range(len(slabs))]
                   if len(slabs) > 1 else [source])
        requested_depths = np.atleast_1d(
            np.asarray(receiver.depths, dtype=float))
        for i_slab, (field, slab_source) in enumerate(zip(slabs, sources)):
            # The depths the deck was written from, when the .shd's
            # single-precision copy agrees with them (_SHD_DEPTH_RTOL), as
            # every other engine and this one's band branches return.
            field.coords['depth'] = _restore_requested_axis(
                np.asarray(field.coords['depth'], dtype=float),
                requested_depths, _SHD_DEPTH_RTOL)
            # The line-source level (×√k0) over ρ(z_s) (``level``) is applied
            # ONCE here, before the INCOHERENT/COHERENT split, because both
            # branches below need it: COHERENT_TL keeps this payload as the
            # complex pressure and INCOHERENT_TL takes ``.dB`` of it. It is a
            # real, positive scalar, so it commutes with both the magnitude
            # sum and the ``phase_corr`` rotation, and it is exactly 1 for a
            # point/scaled source. Without it the narrowband line-source
            # result would sit 10·log10(k0) dB away from this engine's own
            # broadband branch, from Scooter and from Bellhop — an offset
            # that changes with frequency (and changes sign at
            # k0 = 1, f = c(z_s)/2π), so it could not be read as a constant
            # convention difference.
            field.data = (level(np.atleast_1d(source.frequencies)[0], i_slab)
                          * np.asarray(field.data))
            if run_mode == RunMode.INCOHERENT_TL:
                # Opt(4:4)='I' returns SQRT(SUM(z**2)) over the per-mode
                # contributions with the range phase dropped
                # (EvaluateMod.f90:43,66); AT parks that in the complex .shd
                # slot, where its phase is an artefact. Store real dB TL so
                # the result claims only what it has.
                field.data = np.asarray(field.dB, dtype=float)
                # The unit was fixed at construction, from the complex
                # payload; the payload is its dB view from here on.
                field._unit = 'dB'
                phase_reference = None
            else:
                # field.exe emits the modal sum with a prefactor that differs
                # from Scooter's Hankel path by an overall -1 — times
                # e^{+iπ/4} for a line source (see the broadband branch
                # above). Apply ``phase_corr`` here too, upcast to
                # complex128, and tag travelling_wave so the COHERENT_TL
                # complex pressure carries the SAME phase convention and
                # dtype as the broadband (``'pressure' in raw``) branches and as
                # Scooter (|TL| is unchanged; this only fixes the complex
                # phase).
                field.data = phase_corr * np.asarray(
                    field.data, dtype=np.complex128)
                phase_reference = 'travelling_wave'
            stamp_result(
                model_name, provenance, field, slab_source, backend=backend,
                frequencies=float(np.atleast_1d(source.frequencies)[0]),
                phase_reference=phase_reference,
            )
        field = restack_source_depths(slabs, read, who='Kraken.run')
    return field
