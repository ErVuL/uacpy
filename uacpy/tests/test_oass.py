"""OASS (OASES reverberation / scattered field): the deck writer, then the model.

Every assertion here is anchored to a line of the vendored source rather than
to the manual, because OASS is a module where the two disagree in ways that
change the deck (see ``write_oass_input``'s docstring). The record table these
tests pin is the read order in ``unoass21.f``.

The second half drives the real two-binary chain — ``oast2`` for the mean field,
then ``oass2`` over the ``.rhs`` it leaves — because that is the only way to
catch a deck OASES accepts and answers wrongly.
"""

import inspect
import pathlib
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core import BoundaryProperties, Environment, Receiver, Source
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.io.oases_writer import write_oass_input
from uacpy.tests.conftest import make_pekeris
from uacpy.tests.conftest import recorded_warnings


def _env(c_water=1500.0, roughness=0.5):
    return make_pekeris(
        ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                    sound_speed=[c_water, c_water]),
        roughness=roughness)


_SRC = uacpy.Source(depths=50.0, frequencies=250.0)
_RCV = uacpy.Receiver(depths=[10.0, 30.0, 50.0, 70.0, 90.0],
                      ranges=np.linspace(100.0, 5000.0, 20))


def _write(tmp_path, options='r', **kw):
    kw.setdefault('interface', 3)
    kw.setdefault('correlation_length', 10.0)
    kw.setdefault('spectral_exponent', 2.0)
    path = tmp_path / 'oass_run.dat'
    write_oass_input(path, _env(), _SRC, _RCV, options, **kw)
    return [ln for ln in path.read_text().splitlines() if ln.strip()]


class TestRecordTable:
    """One test per record of ``unoass21.f``'s read order."""

    def test_frequency_is_one_token_not_two(self, tmp_path):
        # ICNTIN is initialised to 0 (unoass21.f:596) and GETOPT never sets
        # it, so the two-token READ(1,*) FREQ,OFFDB at :105 is unreachable.
        assert len(_write(tmp_path)[2].split()) == 1

    def test_the_scattering_interface_carries_the_nine_token_form(self, tmp_path):
        # oass.tex:182-183 — rms roughness, correlation length and spectral
        # exponent "must be specified. These are not adopted from OASR or
        # OAST." INENVI re-reads the record as nine when RG < 0
        # (oaseun31.f:72-75, :91-93). Verified against the real oass2, whose
        # echo prints '>>> Rough Interface <<< / Rms / L_x / Exp'.
        bottom_record = _write(tmp_path, interface=3, rms_roughness=0.5)[6]
        tokens = bottom_record.split()
        assert len(tokens) == 9
        assert float(tokens[6]) < 0.0, 'negative RG is the flag CL and M follow'
        assert (float(tokens[7]), float(tokens[8])) == (10.0, 2.0)

    def test_receiver_block_is_count_then_five_tokens_each(self, tmp_path):
        lines = _write(tmp_path)
        n = int(lines[8])
        assert n == 5
        for row in lines[9:14]:
            assert len(row.split()) == 5, 'Z X Y ITYP GAIN (oasnun22.f:36)'

    def test_block_vii_wavenumber_record_has_three_tokens_not_four(self, tmp_path):
        # OASP/OASSP Block VII carries a 4th token IF; OASS does not
        # (unoass21.f:189). Emitting four would shift the whole deck.
        assert len(_write(tmp_path)[15].split()) == 3

    def test_range_block_is_in_km(self, tmp_path):
        # unoass21.f:263 reads RMIN RMAX NR in km; the receiver spans
        # 100-5000 m.
        r_min, r_max, nr = _write(tmp_path)[16].split()
        assert (float(r_min), float(r_max)) == pytest.approx((0.1, 5.0))
        assert int(nr) == 20


class TestInterfaceIndexMapsToTheRightRecord:
    """INTFC counts deck layers from 1 (upper halfspace); the ``suffix_fn``
    ``_emit_bottom_layers`` calls is indexed from its own first bottom
    record. Keying the roughness override off INTFC directly attaches the
    spectrum to the wrong record, and **the failure is silent**: the
    interface then carries a POSITIVE RG, which OASES reads as an infinite
    correlation length (oassp.tex:344-348), so P(k) collapses to a delta at
    k=0 and there is no back-scatter — from a run that exits 0 and writes a
    full set of curves."""

    def test_isovelocity_column_attaches_to_the_seafloor_record(self, tmp_path):
        # vacuum(1) + water(2) + bottom(3) → INTFC=3 is the seafloor.
        rec = _write(tmp_path, interface=3, rms_roughness=0.5)[6].split()
        assert len(rec) == 9 and float(rec[6]) < 0.0

    def test_the_sea_surface_is_a_legal_target_not_an_error(self, tmp_path):
        # Deck layer 2 is the first water record, whose RG is the sea surface
        # (oaseun31.f:377, :381-383). OASS scatters from it, so it must not be
        # refused — see TestTheSeaSurfaceIsAScatteringInterface.
        # rms_roughness is required here: _env()'s surface is smooth, and
        # asking for a scattering spectrum on a smooth interface is refused
        # by the |RG| representability guard, correctly.
        rec = _write(tmp_path, interface=2, phase_speed=1500.0,
                     rms_roughness=0.7)[5].split()
        assert len(rec) == 9 and float(rec[6]) < 0.0

    def test_an_out_of_range_interface_is_refused(self, tmp_path):
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, interface=5)
        assert excinfo.value.code == 'interface.not_in_deck'

    def test_no_record_carries_a_positive_rg_at_the_named_interface(self, tmp_path):
        # The property that matters, stated directly: whatever INTFC names
        # must be the nine-token form. A positive RG there is the silent
        # no-backscatter bug.
        lines = _write(tmp_path, interface=3, rms_roughness=0.5)
        intfc = int(lines[7].split()[1])
        record = lines[4 + intfc - 1].split()   # layer records start at [4]
        assert len(record) == 9, f'INTFC={intfc} record is {len(record)} tokens'
        assert float(record[6]) < 0.0



class TestBlockVIIIIsWrittenForEveryReverbOption:
    """``a`` sets REVERB on the way in (unoass21.f:646-653) even though
    oass.tex:254-257 says the range offset "does not apply to option a". A
    deck that omits Block VIII for a covariance run has its *next* record
    consumed as ``RMIN RMAX NR``, shifting everything after it."""

    @pytest.mark.parametrize('option', ['r', 'a', 'D', 'R'])
    def test_present_for_every_reverb_letter(self, tmp_path, option):
        lines = _write(tmp_path, options=option)
        # The range record is the one after NW IC1 IC2.
        idx = lines.index(next(ln for ln in lines if len(ln.split()) == 3
                              and ln.split()[1] == '1')) + 1
        assert len(lines[idx].split()) == 3

    def test_absent_when_no_reverb_letter_is_requested(self, tmp_path):
        # 'I' plots integrands and does not set REVERB (unoass21.f:621), so
        # Block VIII must NOT be written or the binary reads a record that
        # is not there. A kernel deck also needs a real CPH — that branch
        # forms ETA=DSQ/CPHASE (unoass21.f:342-344).
        assert len(_write(tmp_path, options='I', phase_speed=1500.0)) == 16


class TestBlockIXIsNeverWritten:
    """Block IX (``DR NDR``, oass.tex:97-101) is read only under option 'C'
    (unoass21.f:264-265), whose contour goes to units 28/29
    (unoass21.f:277-278): no uacpy reader takes it and no knob sets DR / NDR,
    so the writer refuses 'C'. Present on any other deck the record would be
    consumed by whatever READ follows."""

    def test_a_contour_deck_is_refused(self, tmp_path):
        with pytest.raises(UnsupportedFeatureError) as excinfo:
            _write(tmp_path, options='C')
        assert excinfo.value.code == 'options.contours'

    @pytest.mark.parametrize('option', ['r', 'a', 'D', 'R'])
    def test_every_other_reverb_deck_ends_with_the_range_block(
            self, tmp_path, option):
        last = _write(tmp_path, options=option)[-1].split()
        assert last != ['1.0', '1'] and len(last) == 3


class TestGuards:
    def test_two_products_refused(self, tmp_path):
        # oassun26.f:683-688 vs :899-904 — 'a' with 'r' returns a silently
        # ZERO covariance, which no downstream check would catch.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, options='r a')
        assert excinfo.value.code == 'options.several_products'

    @pytest.mark.parametrize('letter', ['N', 'J'])
    def test_oast_option_habits_refused(self, tmp_path, letter):
        # There is no field-parameter letter in OASS; GETOPT ends
        # IOUT(1)=1 / NOUT=1 (:694-696) and the parameter comes from the
        # receiver ITYP column. The manual's own example (oass.tex:305) is
        # wrong about this.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, options=f'r {letter}')
        assert excinfo.value.code == 'options.unknown_letter'

    def test_option_k_refused_with_its_own_reason(self, tmp_path):
        # 'k' IS a real GETOPT letter (:664), so it must not fall through to
        # the generic unknown-letter message: it is refused because PLPOWER
        # is never initialised in GETOPT (:577-590).
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, options='r k')
        assert excinfo.value.code == 'options.uninitialised_letter'

    def test_single_range_refused(self, tmp_path):
        # RSTEP=(RMAX-RMIN)/(LF-1) with LF=NR (unoass21.f:269).
        with pytest.raises(ConfigurationError,
                           match='n_ranges must be >= 2') as excinfo:
            _write(tmp_path, n_ranges=1)
        assert excinfo.value.code == 'receiver.too_few_ranges'

    def test_mixed_receiver_types_refused(self, tmp_path):
        # unoass21.f:165-169 STOPs with no output; refuse before writing.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, receiver_types=[1, 1, 4, 1, 1])
        assert excinfo.value.code == 'receiver_types.mixed'

    @pytest.mark.parametrize('exponent', [1.5, float('inf')])
    def test_non_integrable_spectral_exponent_refused(self, tmp_path,
                                                      exponent):
        with pytest.raises(ConfigurationError, match='1.5') as excinfo:
            _write(tmp_path, spectral_exponent=exponent)
        assert excinfo.value.code == 'spectral_exponent.not_integrable'

    def test_interface_must_be_at_least_two(self, tmp_path):
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, interface=1)
        assert excinfo.value.code == 'interface.out_of_range'

    @pytest.mark.parametrize('length', [0.0, float('nan'), float('inf')])
    def test_a_correlation_length_that_is_no_length_is_refused(
            self, tmp_path, length):
        # OASSP's twin forms r_l = |CLEN(INTFCE)| for PV
        # (unoassp30.f:606-614): zero is degenerate, nan/inf no length.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, correlation_length=length)
        assert excinfo.value.code == 'correlation_length.not_positive'

    def test_a_kernel_deck_needs_a_positive_phase_speed(self, tmp_path):
        # unoass21.f:342-344 takes the `IF (.not.REVERB)` branch and forms
        # ETA=DSQ/CPHASE; gfortran does not trap the division, so CALSIN runs
        # on Inf rather than failing.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, options='I', phase_speed=0.0)
        assert excinfo.value.code == 'phase_speed.not_positive'


class TestWavenumberRecordIsExplicit:
    """Under REVERB the binary recomputes ``NWVNO`` from the ``.rhs`` file's
    own ``DLWVNO`` and forces ``ICUT1=1, ICUT2=NWVNO``
    (``unoass21.f:209-215``), so this record is inert *there*. It is written
    explicitly anyway: on a plots-only deck the branch is skipped and the
    siblings' ``-1`` auto sentinel would survive as a negative count."""

    def test_never_emits_the_auto_sentinel(self, tmp_path):
        for options in ('r', 'I'):
            nw = [ln for ln in _write(tmp_path, options=options,
                                      phase_speed=1500.0)
                  if len(ln.split()) == 3 and ln.split()[1] == '1'][0]
            assert all(int(t) > 0 for t in nw.split()), \
                f'-1 would be a negative wavenumber count for options={options!r}'

    def test_an_unset_count_is_the_manuals_worked_deck(self, tmp_path):
        # None writes OASS_N_WAVENUMBERS, oass.tex:425's "2048 1 2048"; a
        # set count is written as given.
        def nw(lines):
            return [ln for ln in lines
                    if len(ln.split()) == 3 and ln.split()[1] == '1'][0]
        assert nw(_write(tmp_path)).split() == ['2048', '1', '2048']
        assert nw(_write(tmp_path, n_wavenumbers=512)).split() == [
            '512', '1', '512']

    def test_c_low_is_honoured_because_it_is_the_live_knob(self, tmp_path):
        # CMIN/CMAX form WK0/WKMAX at :190-191 and survive the REVERB
        # override, which is why raising c_low moves the answer ~30 dB while
        # the NW record cannot move it at all.
        line = _write(tmp_path, c_low=1350.0)[14]
        assert float(line.split()[0]) == pytest.approx(1350.0)


# ─────────────────────────────────────────────────────────────────────────────
# The OASS class
#
# The two declared-contract classes below touch only the class objects; every
# other test constructs an OASS, which existence-checks the oass2 binary, so
# those classes are requires_oases. The chain is two binaries deep but cheap
# at these settings — one full run() is ~0.1 s at 100 Hz.
# ─────────────────────────────────────────────────────────────────────────────

from uacpy.core.exceptions import UnsupportedFeatureError    # noqa: E402
from uacpy.io.oases_reader import read_oases_rhs_header      # noqa: E402
from uacpy.models import OASS, OAST, OASN, OASP, OASES       # noqa: E402
from uacpy.core.run_settings import RunMode                        # noqa: E402
from uacpy.core.results import Covariance, Field          # noqa: E402
from uacpy.core.results._base import (                       # noqa: E402
    _DOCUMENTED_METADATA, _UNIVERSAL_METADATA,
)

#: 100 Hz keeps the wavenumber axis short: the chain runs in ~0.1 s where the
#: 250 Hz deck of the spec's worked example takes ~10 s.
_CLASS_SRC = uacpy.Source(depths=50.0, frequencies=100.0)
_CLASS_RCV = uacpy.Receiver(depths=[30.0, 70.0],
                            ranges=np.linspace(200.0, 2000.0, 8))


def _rhs_header(n_time_samples, freq_min):
    """A mean-field header with the two fields the OASS guard reads."""
    from uacpy.io import OasesRhsHeader
    return OasesRhsHeader(
        n_time_samples=n_time_samples, freq_min=freq_min, freq_max=freq_min,
        time_step=1.0, frequency=freq_min, source_layer=1, n_wavenumbers=1,
        interface=1)


def _oass(**kw):
    kw.setdefault('correlation_length', 10.0)
    kw.setdefault('rms_roughness', 0.5)
    return OASS(**kw)


def _options(model, run_mode):
    """The option line ``model``'s knobs give for ``run_mode``."""
    from uacpy.models.oases.oass import _oass_options
    return _oass_options(model.options, run_mode, model.roughness_spectrum,
                         model.multiple_scattering)


def _interface(model, env):
    """The scattering interface ``model`` resolves on ``env``."""
    from uacpy.models.oases.oass import _oass_interface
    return _oass_interface(env, model.interface)


def _layered_env(halfspace_roughness=0.3):
    """One sediment layer over a half-space: two bottom records, so INTFC has
    a choice the half-space-only environment cannot express."""
    return uacpy.Environment(
        bathymetry=100.0,
        ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                    sound_speed=[1500.0, 1500.0]),
        bottom=uacpy.Bottom(columns=[uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(
                thickness=10.0, sound_speed=1600.0, density=1.6,
                attenuation=0.2, roughness=0.5)],
            halfspace=uacpy.BoundaryProperties(
                sound_speed=1800.0, density=2.0, attenuation=0.5,
                roughness=halfspace_roughness))]))


class TestDeclaredCapabilities:
    """``spec`` is how this repo declares capability; a class whose declared
    modes drift from what ``run`` accepts is how a user discovers the gap at
    runtime instead of at import."""

    def test_oass_declares_the_scattered_field_products(self):
        assert set(uacpy.OASS.spec.modes) == {RunMode.REVERBERATION,
                                              RunMode.COVARIANCE}

    def test_oassp_declares_the_pulse_products(self):
        assert set(uacpy.OASSP.spec.modes) == {RunMode.BROADBAND,
                                               RunMode.TIME_SERIES}

    def test_both_are_oases_models(self):
        assert issubclass(uacpy.OASS, OASES)
        assert issubclass(uacpy.OASSP, OASES)

    @pytest.mark.parametrize('cls_name', ['OASS', 'OASSP'])
    def test_both_are_exported_on_the_package(self, cls_name):
        assert hasattr(uacpy, cls_name)


class TestSingleConfigRule:
    """Model knobs live on ``__init__``; ``run()`` has a fixed signature and
    no ``**kwargs``. A ``run(**kwargs)`` is what lets a misspelled knob be
    silently dropped instead of rejected."""

    @pytest.mark.parametrize('cls_name', ['OASS', 'OASSP'])
    def test_run_takes_no_var_keywords(self, cls_name):
        params = inspect.signature(getattr(uacpy, cls_name).run).parameters
        assert not any(p.kind is inspect.Parameter.VAR_KEYWORD
                       for p in params.values())

    @pytest.mark.parametrize('cls_name', ['OASS', 'OASSP'])
    def test_run_takes_no_var_positionals(self, cls_name):
        params = inspect.signature(getattr(uacpy, cls_name).run).parameters
        assert not any(p.kind is inspect.Parameter.VAR_POSITIONAL
                       for p in params.values())


@pytest.mark.requires_oases
class TestConstructor:
    def test_correlation_length_is_required(self):
        # oass.tex:182-183 — the roughness spectrum "must be specified. These
        # are not adopted from OASR or OAST", and there is nothing on the
        # Environment carrying a correlation length to fall back to.
        with pytest.raises(ConfigurationError, match='correlation_length'):
            OASS()

    @pytest.mark.parametrize('name', ['integration_offset', 'n_wavenumbers'])
    def test_the_mean_fields_integration_knobs_are_not_oass_knobs(self, name):
        # ICNTIN is initialised to 0 (unoass21.f:596) and GETOPT never sets
        # it, so Block III's COFF is unreachable; under every option OASS
        # supports, NWVNO comes from the .rhs (unoass21.f:209-215). Both are
        # the mean-field model's knobs.
        with pytest.raises(TypeError, match=name):
            _oass(**{name: 1})

    def test_raw_options_and_typed_flags_are_exclusive(self):
        with pytest.raises(ConfigurationError, match='replaces the whole'):
            _oass(options='r', multiple_scattering=True)

    def test_the_bare_spectrum_keyword_is_not_accepted(self):
        with pytest.raises(TypeError, match='spectrum'):
            _oass(spectrum='gaussian')

    def test_unknown_spectrum_is_refused(self):
        with pytest.raises(ConfigurationError, match='spectrum'):
            _oass(roughness_spectrum='von-karman')

    def test_mean_field_must_be_a_producer(self):
        # oass.tex:18-23 names OAST and OASR; an OASP .rhs is broadband and
        # would break the one-header-record contract (unoass21.f:123).
        with pytest.raises(ConfigurationError, match='mean_field'):
            _oass(mean_field=OASP())
        with pytest.raises(ConfigurationError, match='mean_field'):
            _oass(mean_field=OASN())

    def test_copy_round_trips_every_argument(self):
        model = _oass(spectral_exponent=2.5, multiple_scattering=True,
                      interface=3, c_low=1300.0)
        clone = model.copy(rms_roughness=0.9)
        for name in ('correlation_length', 'spectral_exponent', 'roughness_spectrum',
                     'interface', 'multiple_scattering', 'c_low', 'c_high'):
            assert getattr(clone, name) == getattr(model, name), name
        assert clone.rms_roughness == 0.9
        # ``executable`` is kept as passed (None) so copy() re-resolves.
        assert clone.executable is None and clone._exe.exists()


@pytest.mark.requires_oases
class TestOptionLine:
    def test_product_letter_follows_the_run_mode(self):
        model = _oass()
        assert _options(model, RunMode.REVERBERATION) == 'r'
        assert _options(model, RunMode.COVARIANCE) == 'a'

    def test_typed_flags_map_to_their_letters(self):
        model = _oass(roughness_spectrum='goff-jordan', multiple_scattering=True)
        assert _options(model, RunMode.REVERBERATION).split() == \
            ['r', 'g', 'p']

    def test_a_line_source_runs_both_decks_in_plane_geometry(self):
        # The Source decides the geometry of the chain: 'P' (ICDR=1,
        # unoass21.f:654-656) on the OASS deck and on the mean-field OAST.
        line = uacpy.Source(depths=50.0, frequencies=100.0,
                            source_type='line')
        assert set(OASS.spec.source_types) == {'point', 'line'}
        engine = _oass().run_settings(_env(), line, _CLASS_RCV).engine
        assert engine.options.split() == ['r', 'P']
        assert engine.mean_field.source_type == 'line'
        assert 'P' in engine.mean_field.engine.options.split()
        point = _oass().run_settings(_env(), _CLASS_SRC, _CLASS_RCV).engine
        assert 'P' not in point.options.split()
        assert 'P' not in point.mean_field.engine.options.split()

    def test_the_mean_field_deck_the_binary_reads_carries_the_geometry(
            self, tmp_path):
        # Measured on a 100 m guide over a rough 1700 m/s seabed at 100 Hz:
        # OASS in plane geometry over a cylindrical OAST mean field read
        # 11.76 dB less reverberation loss than the chain with 'P' on both
        # decks, which this run reproduces bit for bit.
        line = uacpy.Source(depths=50.0, frequencies=100.0,
                            source_type='line')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _oass(work_dir=tmp_path / 'wd', cleanup=False).run(
                _env(), line, _CLASS_RCV)
        for deck in ('oast_run.dat', 'oass_run.dat'):
            option_line = (tmp_path / 'wd' / deck).read_text().splitlines()[1]
            assert 'P' in option_line.split(), (deck, option_line)

    def test_the_roughness_notice_is_a_setting_the_preview_shows(self):
        """The small-roughness bound at the run's frequency is decided in
        stage 3: recorded in ``run_settings().engine.notices``, announced by
        ``run_settings``, not by ``validate_inputs``."""
        model = _oass(rms_roughness=3.0)
        with recorded_warnings() as caught:
            model.validate_inputs(_env(), _CLASS_SRC, _CLASS_RCV)
        assert not [w for w in caught if 'Rayleigh' in str(w.message)]
        with recorded_warnings() as caught:
            settings = model.run_settings(_env(), _CLASS_SRC, _CLASS_RCV)
        said = [str(w.message) for w in caught
                if 'Rayleigh' in str(w.message)]
        assert len(said) == 1 and said[0] in [n.message for n in settings.engine.notices]

    @pytest.mark.parametrize('run_mode',
                             [RunMode.REVERBERATION, RunMode.COVARIANCE])
    def test_one_receiver_range_is_refused_before_the_mean_field_runs(
            self, run_mode, monkeypatch):
        """Block VIII's RSTEP divides by NR - 1 (unoass21.f:269); the deck
        writer refused NR = 1 only after the OAST mean field had run. It is
        decided from the Receiver, so every entry point refuses it and no
        binary is launched."""
        model = _oass()
        launched = []
        monkeypatch.setattr(model, '_run_subprocess',
                            lambda *a, **k: launched.append(a))
        rcv = uacpy.Receiver(depths=[30.0, 70.0], ranges=[1000.0])
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(ConfigurationError) as excinfo:
                getattr(model, call)(_env(), _CLASS_SRC, rcv,
                                     run_mode=run_mode)
            assert excinfo.value.code == 'receiver.too_few_ranges'
        assert launched == []

    def test_a_raw_P_on_a_point_source_is_refused(self):
        model = _oass(options='r P')
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(ConfigurationError,
                               match=r"OASS\(options='r P'\) carries 'P'"):
                getattr(model, call)(_env(), _CLASS_SRC, _CLASS_RCV)

    @pytest.mark.parametrize('run_mode',
                             [RunMode.REVERBERATION, RunMode.COVARIANCE])
    def test_derived_line_asks_for_exactly_one_product(self, run_mode):
        # At the source: 'a' sharing a deck with 'r'/'C'/'D' returns a
        # SILENTLY zero covariance (oassun26.f:683-688 zeroes ROUGH2 before
        # :899-904 reads it). One product per run, chosen by run_mode.
        chars = set(_options(_oass(), run_mode))
        assert len(chars & set('arCD')) == 1

    @pytest.mark.parametrize('letters', ['r C', 'r D'])
    def test_contour_options_are_refused(self, letters):
        with pytest.raises(UnsupportedFeatureError) as excinfo:
            _oass(options=letters).run(_env(), _CLASS_SRC, _CLASS_RCV)
        assert excinfo.value.code == 'options.contours'

    @pytest.mark.parametrize('letters', ['r I', 'r S', 'r c'])
    def test_kernel_options_are_refused(self, letters):
        # Their curves carry the INTGR / SPECT tags; read_oast_tl selects on
        # TLRAN, so nothing would be found in the .plt.
        with pytest.raises(UnsupportedFeatureError, match='TLRAN'):
            _oass(options=letters).run(_env(), _CLASS_SRC, _CLASS_RCV)

    def test_svp_plot_option_is_refused(self):
        # 'Z' makes the binary read two more records (unoass21.f:319-320)
        # that write_oass_input does not emit.
        with pytest.raises(UnsupportedFeatureError, match="'Z'") as excinfo:
            _oass(options='r Z').run(_env(), _CLASS_SRC, _CLASS_RCV)
        assert excinfo.value.code == 'options.unwritten_block'

    def test_raw_line_must_carry_the_run_modes_product(self):
        with pytest.raises(ConfigurationError, match='product letter'):
            _oass(options='a').run(_env(), _CLASS_SRC, _CLASS_RCV,
                                   run_mode=RunMode.REVERBERATION)


@pytest.mark.requires_oases
class TestGuardsThatFireBeforeAnyBinaryRuns:
    """A multi-frequency Source, a smooth interface and the interface mapping
    are checked against the carriers, so
    they cost nothing and never leave a half-written work dir behind."""

    def test_multi_frequency_source_is_refused(self):
        # OASS pins nfreq=1 (unoass21.f:123) and reads the second
        # frequency's 5-word header as a 19-word boundary-operator record.
        src = uacpy.Source(depths=50.0, frequencies=[100.0, 200.0])
        with pytest.raises(ConfigurationError, match='single-frequency'):
            _oass().run(_env(), src, _CLASS_RCV)

    def test_smooth_interface_is_refused(self):
        # SCTRHS skips any interface with ROUGH2 < 1e-10
        # (oaseun31.f:2310, :379), so the mean field writes an empty .rhs and
        # OASS has no wavenumber step at all.
        with pytest.raises(ConfigurationError, match=r'oaseun31\.f:2310') as err:
            _oass().run(_env(roughness=0.0), _CLASS_SRC, _CLASS_RCV)
        assert err.value.code == 'interface.smooth'
        # Named in words, with the deck index the user never chose second.
        assert 'the seafloor (deck layer 3)' in str(err.value)

    def test_smooth_interface_is_judged_on_the_environment_not_the_override(self):
        # rms_roughness overrides the OASS deck only; the mean-field deck
        # always carries the environment's value (oass.tex:184-186).
        with pytest.raises(ConfigurationError, match='mean-field') as excinfo:
            _oass(rms_roughness=0.5).run(_env(roughness=0.0), _CLASS_SRC,
                                         _CLASS_RCV)
        assert excinfo.value.code == 'interface.smooth'

    def test_interface_defaults_to_the_seafloor(self):
        # Deck layers: 1 upper halfspace, 2 water, 3 bottom halfspace.
        assert _interface(_oass(), _env()) == 3

    def test_interface_default_tracks_the_water_layer_count(self):
        # A gradient profile emits one record per SSP row, so the seafloor
        # moves down the deck.
        env = uacpy.Environment(
            bathymetry=100.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0.0, 50.0, 100.0],
                                        sound_speed=[1500.0, 1490.0, 1495.0]),
            bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
                sound_speed=1700.0, density=1.8, attenuation=0.5,
                roughness=0.5)),
        )
        assert _interface(_oass(), env) == 5

    @pytest.mark.parametrize('env_factory,expected', [
        (lambda: _env(), 3),
        (None, 5),
    ])
    def test_default_interface_lands_on_the_nine_token_record(
            self, env_factory, expected, tmp_path):
        # The mapping is duplicated between the model (which defaults it) and
        # the writer (which places it), and a mismatch is SILENT: the named
        # interface then carries a positive RG, which OASES reads as an
        # infinite correlation length — no back-scatter, exit 0.
        if env_factory is None:
            env = uacpy.Environment(
                bathymetry=100.0,
                ssp=uacpy.SoundSpeedProfile(depths=[0.0, 50.0, 100.0],
                                            sound_speed=[1500.0, 1490.0, 1495.0]),
                bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
                    sound_speed=1700.0, density=1.8, attenuation=0.5,
                    roughness=0.5)),
            )
        else:
            env = env_factory()
        model = _oass()
        interface = _interface(model, env)
        assert interface == expected
        path = tmp_path / 'oass_run.dat'
        write_oass_input(path, env, _CLASS_SRC, _CLASS_RCV, 'r',
                         interface=interface, correlation_length=10.0,
                         spectral_exponent=2.0, rms_roughness=0.5)
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        record = lines[4 + interface - 1].split()   # layer records start at [4]
        assert len(record) == 9, f'INTFC={interface} record is {record}'
        assert float(record[6]) < 0.0

    def test_out_of_range_interface_is_refused(self):
        with pytest.raises(ConfigurationError) as excinfo:
            _oass(interface=7).run(_env(), _CLASS_SRC, _CLASS_RCV)
        assert excinfo.value.code == 'interface.not_in_deck'

    @pytest.mark.parametrize('interface,record_index', [(3, 6), (4, 7)])
    def test_a_layered_column_can_scatter_off_either_interface(
            self, interface, record_index, tmp_path):
        # With sediment layers the deck has more than one bottom record, so
        # INTFC has a real choice: 3 is the seafloor, 4 the base of the
        # sediment. Only the named one may carry the spectrum.
        env = _layered_env()
        assert _interface(_oass(), env) == 3      # default: seafloor
        path = tmp_path / 'oass_run.dat'
        write_oass_input(path, env, _CLASS_SRC, _CLASS_RCV, 'r',
                         interface=interface, correlation_length=10.0,
                         spectral_exponent=2.0)
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
        assert len(lines[record_index].split()) == 9
        assert float(lines[record_index].split()[6]) < 0.0
        others = {6, 7} - {record_index}
        for other in others:
            assert len(lines[other].split()) == 7

    def test_roughness_is_judged_at_the_named_interface_only(self):
        # A rough seafloor over a smooth sediment base: interface 4 has no
        # boundary operators in the .rhs even though interface 3 does.
        env = _layered_env(halfspace_roughness=0.0)
        assert _interface(_oass(), env) == 3
        with pytest.raises(ConfigurationError, match='is smooth') as err:
            _oass(interface=4).run(env, _CLASS_SRC, _CLASS_RCV)
        assert 'the top of seabed layer 2 (deck layer 4)' in str(err.value)

    def test_mean_field_without_option_s_is_refused(self, tmp_path):
        # SCTOUT gates the whole boundary-operator dump (oaseun31.f:1899-1900).
        model = _oass(mean_field=OAST(options='N J T'), work_dir=tmp_path)
        with pytest.raises(ConfigurationError, match="must contain 's'"):
            model.run(_env(), _CLASS_SRC, _CLASS_RCV)


class TestTheReverberationCitationNamesTheRoutineOnOptionRsPath:
    """``_reverberation_field`` explains the reverberation quantity by citing
    the OASES lines that convert it to dB. Two routines in ``oassun26.f``
    carry a byte-identical "CONVERT TO dB" block — ``REVRAN`` at :633-638 and
    ``REVINT`` at :853-858 — so a content check alone cannot tell them apart,
    and an address that names the wrong one reads as correct. Only the DATA
    PATH separates them, and that is what this pins.

    ``REVINT`` writes ``CFFs``, which ``unoass21.f:38`` equivalences to the
    ``XS`` that ``PLTLOS`` plots into the ``.plt`` this model reads.
    ``REVRAN`` writes ``CFF(1,1)`` (equivalenced to ``X``) and is reached only
    from the ``CCONTU`` contour branch, which option ``'r'`` does not enable.
    """

    @staticmethod
    def _src(name):
        from pathlib import Path
        path = (Path(__file__).resolve().parent.parent / 'third_party' /
                'oases' / 'src' / name)
        return path.read_text().splitlines()

    @staticmethod
    def _docstring():
        from uacpy.models.oases import OASS
        return inspect.getdoc(OASS._reverberation_field)

    @pytest.mark.requires_oases
    def test_the_cited_block_converts_to_dB(self):
        cited = '\n'.join(self._src('oassun26.f')[853 - 1:858])
        assert 'CONVERT TO dB' in cited
        assert 'CVMAGS' in cited          # magnitude squared
        assert 'VCLIP' in cited           # floored before the log
        assert 'VALG10' in cited          # log10
        assert '-5E0' in cited            # times -5 on an already-squared term

    @pytest.mark.requires_oases
    def test_the_cited_block_writes_the_array_pltlos_plots(self):
        # The discriminating half. REVRAN's block passes every assertion
        # above and still cannot be the source of these curves, because it
        # writes CFF(1,1) rather than CFFs.
        cited = '\n'.join(self._src('oassun26.f')[853 - 1:858])
        other = '\n'.join(self._src('oassun26.f')[633 - 1:638])
        assert 'CFFs(1)' in cited and 'CFFs(1)' not in other
        assert 'CFF(1,1),1,-5E0' in other
        driver = '\n'.join(self._src('unoass21.f'))
        assert '(XS(1),CFFS(1))' in driver      # so CFFs IS the plotted XS
        assert '(X(1,1),CFF(1,1))' in driver    # while CFF(1,1) is X

    @pytest.mark.requires_oases
    def test_the_cited_lines_sit_inside_revint_not_revran(self):
        lines = self._src('oassun26.f')
        starts = {}
        for i, ln in enumerate(lines, 1):
            up = ln.strip().upper()
            for name in ('REVRAN', 'REVINT', 'REVCOV'):
                if up.startswith(f'SUBROUTINE {name}('):
                    starts[name] = i
        assert set(starts) == {'REVRAN', 'REVINT', 'REVCOV'}
        assert starts['REVRAN'] < 638 < starts['REVINT']
        assert starts['REVINT'] < 853 and 858 < starts['REVCOV']

    @pytest.mark.requires_oases
    def test_option_r_reaches_revint_and_not_the_contour_branch(self):
        driver = self._src('unoass21.f')
        # option 'r' sets PLTL (and REVERB); it never sets CCONTU.
        i = next(k for k, ln in enumerate(driver)
                 if "OPT(I).EQ.'r'" in ln)
        branch = '\n'.join(driver[i:i + 8])
        assert 'PLTL=.TRUE.' in branch.replace(' ', '')
        assert 'CCONTU' not in branch
        # and the PLTL branch is the one that calls REVINT then PLTLOS.
        j = next(k for k, ln in enumerate(driver) if 'CALL REVINT(' in ln)
        assert any('PLTL' in ln for ln in driver[j - 5:j])
        assert any('CALL PLTLOS(' in ln for ln in driver[j:j + 30])
        # REVRAN sits under CCONTU instead.
        k = next(n for n, ln in enumerate(driver) if 'CALL REVRAN(' in ln)
        assert any('CCONTU' in ln for ln in driver[k - 5:k])

    def test_the_docstring_carries_the_corrected_address(self):
        doc = self._docstring()
        assert 'oassun26.f:853-858' in doc
        assert '876-880' not in doc
        # It must also say why the other block is not this one, or the next
        # reader re-derives the same wrong answer from a content match.
        assert 'REVRAN' in doc and '633-638' in doc


@pytest.mark.requires_oases
class TestTwoBinaryRoundTrip:
    """Driven through the real oast2 → oass2 chain."""

    def test_reverberation_field(self, tmp_path):
        result = _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert isinstance(result, Field)
        # -10*log10 E[|p_scat|^2] — REVINT's "CONVERT TO dB" block
        # (oassun26.f:853-858), reached because option 'r' sets PLTL
        # (unoass21.f:607-609) — is a reverberation LOSS: the leading minus
        # from VSMUL(-5E0) at :858 means a larger value is a weaker scattered
        # field. Same direction as transmission loss, different quantity, so
        # it must not read as pressure/dB.
        assert result.kind == 'reverberation' and result.unit == 'dB'
        assert result.shape == (len(_CLASS_RCV.depths),
                                len(_CLASS_RCV.ranges))
        assert np.allclose(result.coords['range'], _CLASS_RCV.ranges)
        assert np.allclose(result.coords['depth'], _CLASS_RCV.depths)
        assert np.isfinite(result.data).all()
        # Reverberation weakens with range, so the loss grows.
        assert (result.data[:, -1] > result.data[:, 0]).all()
        assert result.model == 'OASS' and result.backend == 'oass'
        assert 'interpolated' not in result.metadata
        # work_dir survives, so the curve file is reachable (DOCUMENTATION §8).
        assert result.metadata['plt_file'] == str(tmp_path / 'oass_run.plt')

    def test_field_max_is_the_smallest_stored_loss_not_the_largest(
            self, tmp_path):
        """``Field.max()`` slices the LOUDEST cell, and on a reverberation
        grid that is the SMALLEST stored number — driven through the real
        oast2 → oass2 chain rather than a hand-written array.

        This is the end-to-end half of the loss convention, and it is what
        the two existing direction tests do not cover:

        * ``test_multiple_scattering_lowers_the_reverberation_level``
          compares two real runs against each other (``oass.tex:163-166``), so
          it pins a RELATIVE bound between two kernels. A reader that negated
          every value would flip both runs together and keep the inequality.
        * ``test_reverberation_field`` above checks the near/far endpoints of
          one real run, but nothing downstream of the Field.
        * ``test_field.py`` pins ``Field.max()``, ``.dB`` and the axis
          label on Fields built from hand-written arrays, so it pins the
          CONSUMERS against a direction the test itself supplies.

        Nothing joined the two, so a reader that negated the payload would
        leave every consumer pin green. The direction is not uacpy's choice:
        ``REVINT``'s "CONVERT TO dB" block applies ``CVMAGS`` (square),
        ``VCLIP``, ``VALG10`` and then ``VSMUL(…, -5E0, …)``
        (``oassun26.f:855-858``), and that leading minus is what makes the
        stored quantity a loss.

        The ``max()`` assertion comes FIRST on purpose. Negating the reader
        breaks the range direction too, so an assertion order that checked
        growth first would never reach — and so never prove — the consumer
        this test exists for.
        """
        result = _oass(work_dir=tmp_path).run(_env(), _CLASS_SRC, _CLASS_RCV)
        data = np.asarray(result.data, dtype=float)
        assert result.kind == 'reverberation'

        peak = result.max()
        # A loss: least loss is loudest, so max() takes the global MINIMUM
        # branch. This is what fails if ``Field.max`` stops counting
        # reverberation among the inverted kinds — it then returns the other
        # end of a 15.5 dB spread (measured on this case), which the next
        # assertion pins as a real gap rather than a degenerate one.
        assert float(peak.data) == pytest.approx(float(data.min()))
        assert float(data.max()) - float(data.min()) > 10.0
        # The loudest scattering is the cell nearest the source. This is the
        # assertion that carries the SIGN: negating the whole payload flips
        # which value is smallest along with the values, so the comparison
        # above survives it, and only the cell the answer lands in moves
        # (measured: 200 m → 1742.9 m under a negated reader).
        assert peak.pinned['range'] == pytest.approx(
            float(result.coords['range'][0]))

        # The premise that makes those the same cell: the scattered field
        # weakens with range, so the stored LOSS grows. Every range beyond the
        # nearest is a larger number, at both receiver depths. The growth is
        # not monotone cell to cell (a 2.9 dB dip at 1.5 km here), so this is
        # stated against the nearest range rather than as a strict diff.
        assert (data[:, 1:] > data[:, :1]).all()

    def test_wavenumber_count_comes_from_the_rhs_not_the_deck(self, tmp_path):
        # The deck carries 2048 (write_oass_input's explicit value); the
        # binary re-derives NWVNO from the mean field's step
        # (unoass21.f:209-215) and echoes what it used.
        result = _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        deck = (tmp_path / 'oass_run.dat').read_text().splitlines()
        deck_nw = int([ln for ln in deck
                       if len(ln.split()) == 3 and ln.split()[1] == '1'][0]
                      .split()[0])
        assert deck_nw == 2048
        assert result.metadata['n_integrated_wavenumbers'] != deck_nw

    def test_both_decks_integrate_from_the_same_c_low(self, tmp_path):
        # The c_low contract, read off the two decks. CMIN truncates the OASS
        # integral over the .rhs — measured 30.15 dB for 1350 → 2000 m/s —
        # and the two writers derive their default independently, so a
        # divergence between them would move the answer with nothing said.
        _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV)

        def deck_c_low(name):
            # Block VII line 1 is CMIN CMAX; CMAX is the 1e8 "no limit" value.
            for line in (tmp_path / name).read_text().splitlines():
                tokens = line.split()
                if len(tokens) != 2:
                    continue
                try:
                    lo, hi = float(tokens[0]), float(tokens[1])
                except ValueError:
                    continue
                if hi >= 1e7:
                    return lo
            raise AssertionError(f'no CMIN CMAX line in {name}')

        assert deck_c_low('oass_run.dat') == pytest.approx(
            deck_c_low('oast_run.dat'))

    def test_the_mean_field_is_kept_as_a_component_and_is_not_a_carrier(
            self, tmp_path):
        result = _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        mean = result.components['mean_field']
        assert isinstance(mean, Field) and mean.model == 'OAST'
        assert 'mean_field_result' not in result.metadata
        for forbidden in ('env', 'environment', 'source', 'receiver'):
            assert not hasattr(result, forbidden)
            assert forbidden not in result.metadata
        assert result.metadata['rhs_file'].endswith('oast_run.045')

    def test_covariance(self, tmp_path):
        cov = _oass(work_dir=tmp_path, cleanup=False).compute_covariance(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert isinstance(cov, Covariance)
        n = len(_CLASS_RCV.depths)
        assert cov.covariance.shape == (1, n, n)
        C = cov.covariance[0]
        assert np.allclose(C, C.conj().T, atol=1e-5 * np.abs(C).max())
        # One product per deck, pinned: 'a' on a deck that also carries 'r' comes
        # back all zeros, and nothing downstream would notice.
        assert (np.real(np.diag(C)) > 0).all()
        assert cov.metadata['n_receivers'] == n

    def test_asking_for_two_products_in_one_deck_is_refused(self):
        # The other half: the wrapper never emits 'r a', and a raw
        # option line that does is refused before the deck is written.
        with pytest.raises(ConfigurationError) as excinfo:
            _oass(options='r a').run(_env(), _CLASS_SRC, _CLASS_RCV)
        assert excinfo.value.code == 'options.several_products'

    def test_covariance_title_carries_no_nul_bytes(self, tmp_path):
        # PUTXSM writes TITLE from a COMMON OASS never fills (unoass21.f:34
        # declares it locally), so the raw field is 32 NULs.
        cov = _oass(work_dir=tmp_path, cleanup=False).compute_covariance(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert '\x00' not in cov.metadata['title']

    def test_the_xsm_agrees_with_the_binarys_own_ascii_dump(self, tmp_path):
        # Two independent paths — the Fortran's normalised ASCII dump on unit
        # 24 (oassun26.f:1068) and uacpy's binary reader — establish the
        # record layout, endianness and column order at once.
        cov = _oass(work_dir=tmp_path, cleanup=False).compute_covariance(
            _env(), _CLASS_SRC, _CLASS_RCV)
        C = cov.covariance[0]
        d = np.sqrt(np.real(np.diag(C)))
        normalised = np.real(C / np.outer(d, d))
        rows = []
        for line in (tmp_path / 'oass_run.cor').read_text().splitlines():
            if line.strip().startswith('receiver'):
                continue
            values = [float(v) for v in line.split()]
            if values:
                rows.append(values)
        assert np.allclose(np.array(rows), normalised, atol=1e-5)

    @pytest.mark.parametrize('run_mode', [RunMode.REVERBERATION,
                                          RunMode.COVARIANCE])
    def test_every_metadata_key_is_documented(self, tmp_path, run_mode):
        result = _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV, run_mode=run_mode)
        documented = {k for (m, k) in _DOCUMENTED_METADATA if m == 'OASS'}
        documented |= set(_UNIVERSAL_METADATA)
        assert not set(result.metadata) - documented

    @pytest.mark.parametrize('run_mode', [RunMode.REVERBERATION,
                                          RunMode.COVARIANCE])
    def test_every_product_keeps_the_mean_field_as_a_component(
            self, tmp_path, run_mode):
        """The reverberation Field and the Covariance both carry the mean
        field they were scattered from as ``components['mean_field']``, not
        in ``metadata``."""
        result = _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV, run_mode=run_mode)
        assert isinstance(result.components['mean_field'], Field)
        assert 'mean_field_result' not in result.metadata

    def test_the_covariance_states_its_unit(self, tmp_path):
        """OASS's covariance is the variance of the field a source of
        level 1 Pa scatters (oass.tex:216-218): Pa², not OASN's Pa²/Hz."""
        result = _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV, run_mode=RunMode.COVARIANCE)
        assert result.unit == 'Pa²'

    def test_a_cleaned_work_dir_keeps_nothing_from_either_binary(self,
                                                                 tmp_path):
        # Both runs' scratch goes: the OASS deck and outputs, the producer's
        # deck and .rhs, and the bare fort.46 an option-'s' run drops
        # (oaseun31.f:1900 WRITEs unit 46 with no OPFILW).
        work = tmp_path / 'pinned'
        work.mkdir()
        (work / 'user_file.txt').write_text('mine')
        _oass(work_dir=work, cleanup=True).run(_env(), _CLASS_SRC, _CLASS_RCV)
        assert sorted(p.name for p in work.iterdir()) == ['user_file.txt']

    def test_a_kept_work_dir_holds_both_decks(self, tmp_path):
        # The other half of the two-axis table: cleanup=False keeps both
        # binaries' files, which is what makes the chain debuggable — the
        # producer's deck and .rhs as much as the consumer's.
        work = tmp_path / 'kept'
        _oass(work_dir=work, cleanup=False).run(_env(), _CLASS_SRC, _CLASS_RCV)
        names = {p.name for p in work.iterdir()}
        assert {'oast_run.dat', 'oast_run.045', 'oass_run.dat',
                'oass_run.plt'} <= names


@pytest.mark.requires_oases
class TestRhsContract:
    """The producer/consumer handshake, read off the bytes."""

    def test_header_record_is_nfreq_and_the_frequency(self, tmp_path):
        # A single-frequency OAST writes nfreq into the NX slot and its own
        # frequency into FR1 (unoast31.f:164-165), which is what OASS reads
        # back as nx_in_file / fr1_in_file (unoass21.f:126).
        _oass(work_dir=tmp_path, cleanup=False).run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        header = read_oases_rhs_header(tmp_path / 'oast_run.045')
        assert header.n_time_samples == 1
        assert header.freq_min == pytest.approx(
            float(_CLASS_SRC.frequencies[0]))
        assert header.frequency == pytest.approx(header.freq_min)

    def test_a_frequency_mismatch_is_refused_rather_than_substituted(
            self, tmp_path, monkeypatch):
        # unoass21.f:128-135 warns to stdout and then executes
        # ``freq=fr1_in_file``, so a mismatch silently moves the run to the
        # .rhs's frequency while the Field would still be labelled with the
        # deck's.
        # The mean-field launch is the shared chain's (_mean_field).
        import uacpy.models.oases._mean_field as oases_module
        monkeypatch.setattr(oases_module, 'read_oases_rhs_header',
                            lambda path: _rhs_header(1, 137.0))
        with pytest.raises(ConfigurationError, match='137'):
            _oass(work_dir=tmp_path).run(_env(), _CLASS_SRC, _CLASS_RCV)

    def test_a_multi_frequency_rhs_is_refused(self, tmp_path, monkeypatch):
        # The mean-field launch is the shared chain's (_mean_field).
        import uacpy.models.oases._mean_field as oases_module
        monkeypatch.setattr(oases_module, 'read_oases_rhs_header',
                            lambda path: _rhs_header(4, 100.0))
        with pytest.raises(ConfigurationError, match='frequency block'):
            _oass(work_dir=tmp_path).run(_env(), _CLASS_SRC, _CLASS_RCV)

    def test_the_frequency_match_tolerance_is_a_tenth_of_a_percent(
            self, tmp_path, monkeypatch):
        """The frequency-match boundary at 100 Hz: |Δf| > 0.1 Hz refuses, |Δf| ≤ 0.1 Hz
        passes the guard (the producer's real .rhs carries the exact
        frequency, so the passing chain then completes normally)."""
        # The mean-field launch is the shared chain's (_mean_field).
        import uacpy.models.oases._mean_field as oases_module
        monkeypatch.setattr(oases_module, 'read_oases_rhs_header',
                            lambda path: _rhs_header(1, 100.11))
        with pytest.raises(ConfigurationError, match='100.11'):
            _oass(work_dir=tmp_path / 'outside').run(
                _env(), _CLASS_SRC, _CLASS_RCV)
        monkeypatch.setattr(oases_module, 'read_oases_rhs_header',
                            lambda path: _rhs_header(1, 100.09))
        result = _oass(work_dir=tmp_path / 'inside').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert np.isfinite(np.asarray(result.data)).any()


@pytest.mark.requires_oases
class TestCLowDirectionOfHarm:
    """oases.md §3: ``c_low`` defaults to the mean field's own bound (1350
    m/s here, ``oases_wavenumber_bounds`` over 1500 m/s water and a faster
    fluid seabed — the same
    figure the doc's measured cases quote). Pinning it differently warns with
    the direction of harm — raising truncates the scattering integral
    (measured 30.15 dB), lowering is inert (measured 1e-4 dB: REVINT bounds
    its own buffer reads, so wavenumbers past the mean field's grid
    contribute nothing). No binary runs — ``run_settings`` says it before
    any launch."""

    @staticmethod
    def _settings(model):
        return model.run_settings(_env(), _CLASS_SRC, _CLASS_RCV)

    def test_lower_c_low_warns_it_does_not_extend(self):
        with pytest.warns(UserWarning, match='does not extend'):
            self._settings(_oass(c_low=900.0))

    def test_higher_c_low_warns_it_truncates(self):
        """2000 m/s is also above the 1500 m/s water at the source and the
        receivers, so the propagation-floor warning comes with it."""
        with pytest.warns(ValidityWarning, match='propagate at both'), \
                pytest.warns(UserWarning, match='truncates'):
            self._settings(_oass(c_low=2000.0))

    def test_unset_c_low_inherits_the_mean_fields_bound_silently(self):
        with recorded_warnings() as caught:
            engine = self._settings(_oass()).engine
        assert not [w for w in caught if 'c_low' in str(w.message)]
        assert engine.c_low == engine.mean_field.engine.c_low
        assert engine.c_low == pytest.approx(1350.0)

    def test_matching_c_low_is_silent(self):
        mean = self._settings(_oass()).engine.mean_field.engine.c_low
        with recorded_warnings() as caught:
            self._settings(_oass(c_low=mean))
        assert not [w for w in caught if 'differs' in str(w.message)]

    def test_the_record_carries_the_c_high_the_deck_carries(self, tmp_path):
        """An unset ``c_high`` is resolved in stage 3 to OASES' "no upper
        limit", the value the OASS deck's Block VII then carries."""
        engine = self._settings(_oass()).engine
        assert engine.c_high == 1e8
        assert engine.c_high_origin == (
            "1e8, OASES' no upper limit (oast.tex:487, :568)")
        pinned = self._settings(_oass(c_high=5000.0)).engine
        assert (pinned.c_high, pinned.c_high_origin) == (
            5000.0, 'OASS(c_high=…)')
        lines = _write(tmp_path, c_low=engine.c_low, c_high=engine.c_high)
        assert f"{engine.c_low!r} {engine.c_high!r}" in lines


@pytest.mark.requires_oases
class TestPhysics:
    """Numbers nothing in uacpy can produce by accident."""

    def test_doubling_rms_roughness_costs_exactly_10log10_4(self, tmp_path):
        # REVINT's integration constant is FF = RG2*DLWVNO*FNI5^2/(2 pi)^3
        # (oassun26.f:697), linear in RG^2, and the mean field is unchanged —
        # the OASS deck's roughness is independent of the producer's
        # (oass.tex:182-186). So the whole chain must move by 10*log10(4) and
        # by nothing else, at every depth and range.
        quiet = _oass(work_dir=tmp_path / 'a').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        loud = _oass(rms_roughness=1.0, work_dir=tmp_path / 'b').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        delta = loud.data - quiet.data
        assert np.allclose(delta, -10 * np.log10(4.0), atol=1e-3)

    def test_c_low_above_the_mean_fields_warns_because_it_moves_the_answer(
            self, tmp_path):
        # Measured on one .rhs, option 'r', only CMIN changed: 1350 →
        # 2000 m/s moved the field 30.15 dB; 1350 → 900 moved it 1e-4 dB.
        # 2000 m/s is also above the 1500 m/s water at the source and the
        # receivers, which the propagation-floor warning says.
        with pytest.warns(ValidityWarning, match='propagate at both'), \
                pytest.warns(UserWarning, match='physically significant'):
            _oass(c_low=2000.0, work_dir=tmp_path).run(
                _env(), _CLASS_SRC, _CLASS_RCV)

    def test_c_low_matching_the_mean_field_is_silent(self, tmp_path,
                                                     recwarn):
        # 0.9 * min(SSP) is what both writers derive.
        _oass(c_low=0.9 * 1500.0, work_dir=tmp_path).run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert not [w for w in recwarn
                    if 'physically significant' in str(w.message)]

    def test_multiple_scattering_lowers_the_reverberation_level(self,
                                                                tmp_path):
        # oass.tex:163-166: option 'p' "yields lower bound"; the default
        # single-scattering kernel yields the upper bound. The Field is a
        # loss, so a lower level is a larger number.
        single = _oass(work_dir=tmp_path / 'a').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        multiple = _oass(multiple_scattering=True,
                         work_dir=tmp_path / 'b').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert (multiple.data > single.data).all()

    def test_goff_jordan_backscatters_more_than_gaussian(self, tmp_path):
        gaussian = _oass(work_dir=tmp_path / 'a').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        goff = _oass(roughness_spectrum='goff-jordan', work_dir=tmp_path / 'b').run(
            _env(), _CLASS_SRC, _CLASS_RCV)
        assert (goff.data < gaussian.data).all()


@pytest.mark.requires_oases
class TestReceiverRangeAxis:
    def test_non_equispaced_ranges_are_refused_before_the_mean_field(
            self, tmp_path):
        """Block VIII is RMIN RMAX NR and the binary rebuilds the axis as
        R0+(i-1)*RSTEP (unoass21.f:262-271), so OASS evaluates that
        linspace and no other range; an irregular request is refused with
        the np.linspace remedy, before the mean field runs, rather than
        interpolated in dB."""
        rcv = uacpy.Receiver(depths=[30.0, 70.0],
                             ranges=np.array([200.0, 400.0, 900.0, 2000.0]))
        with pytest.raises(ConfigurationError,
                           match=r"(?s)OASS: OASS evaluates the equispaced "
                                 r"range axis.*np\.linspace") as excinfo:
            _oass(work_dir=tmp_path).run(_env(), _CLASS_SRC, rcv)
        assert excinfo.value.code == 'receiver.ranges_not_uniform'
        assert not list(tmp_path.glob('*.dat'))
        from uacpy.io.oases_writer import write_oass_input
        with pytest.raises(
                ConfigurationError,
                match='write_oass_input: OASS evaluates') as excinfo:
            write_oass_input(tmp_path / 'oass.dat', _env(), _CLASS_SRC, rcv,
                             'R', interface=3, correlation_length=10.0,
                             spectral_exponent=2.0)
        assert excinfo.value.code == 'receiver.ranges_not_uniform'

    def test_equispaced_ranges_are_kept_verbatim(self, tmp_path, recwarn):
        result = _oass(work_dir=tmp_path).run(_env(), _CLASS_SRC, _CLASS_RCV)
        assert np.allclose(result.coords['range'], _CLASS_RCV.ranges)
        assert 'native_ranges' not in result.metadata
        assert 'interpolated' not in result.metadata


class TestRoughnessMustSurviveTheRecordFormat:
    """A negative RG is the flag that CL and M follow, but only if it
    survives formatting. The layer record writes RG with ``%.4f``, so every
    ``|RG| < 5e-5 m`` renders as ``-0.0000`` and fails INENVI's
    ``rough(m).lt.-1e-10`` test (``oaseun31.f:72``).

    The deck still carries nine tokens, so nothing shifts and no parse error
    occurs: INENVI takes the seven-token read, sets ``clen(m)=0`` (``:102``)
    and promotes it to ``CLEN=1E6`` (``:111-114``) — an *infinite* correlation
    length. ``RG2`` is then 0 (``:379``) and the integration constant ``FF``
    is identically zero (``oassun26.f:697``), so the run exits 0 and returns a
    flat clipped level. Measured: 150.000 dB at every cell.

    The guard lives in ``_make_roughness_tail`` rather than in one writer, so
    OASS, OASSP and OASR cannot disagree about it.
    """

    @staticmethod
    def _tail(rg):
        from uacpy.io.oases_writer import _make_roughness_tail

        class _HS:
            roughness = 0.5

        class _B:
            is_layered = False
            is_range_dependent = False

            def halfspace_at(self, range=0.0):
                return _HS()

        class _E:
            bottom = _B()

        return _make_roughness_tail(_E(), {1: (rg, 10.0, 2.0)})(1)

    @pytest.mark.parametrize('rg', [0.0, 1e-6, 1e-5, 2e-5, 4.9e-5])
    def test_a_roughness_the_format_cannot_carry_is_refused(self, rg):
        with pytest.raises(ConfigurationError,
                           match='-0.0000|smallest') as excinfo:
            self._tail(rg)
        assert excinfo.value.code == 'roughness.below_resolution'

    @pytest.mark.parametrize('rg', [5e-5, 1e-4, 0.5])
    def test_a_representable_roughness_keeps_its_negative_flag(self, rg):
        # The discriminating counterpart: the guard must not creep upward and
        # refuse roughness the record can express.
        tail = self._tail(rg)
        assert float(tail.split()[0]) < 0.0, \
            f'RG rendered as {tail.split()[0]!r} — the CL/M flag is lost'

    def test_the_threshold_is_the_formats_own_resolution(self):
        # Pin the derivation, not a magic number: 5e-5 is exactly where
        # "%.4f" stops rounding to zero.
        assert float(f"{-abs(4.9e-5):.4f}") == 0.0
        assert float(f"{-abs(5e-5):.4f}") != 0.0


class TestTheSeaSurfaceIsAScatteringInterface:
    """Deck layer 2 is the first water record, whose RG is the sea surface:
    ``ROUGH(M)`` is the roughness at the top of layer M
    (``oaseun31.f:381-383``) and ``ROUGH(1)=ROUGH(2)`` at ``:377``. OASS
    scatters from it as readily as from the seabed — an ice keel or a
    wind-roughened surface is the usual case — so refusing it would have
    excluded a whole class of run the binary supports.

    Verified end to end: ``oass2`` exits 0 and echoes
    ``>>> Rough Interface <<< / Rms = 0.7 / L_x = 10 / Exp = 2``.
    """

    @staticmethod
    def _env(isovelocity=True, surface_roughness=0.7):
        data = [1500.0, 1500.0] if isovelocity else [1500.0, 1490.0]
        return uacpy.Environment(
            bathymetry=100.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=data),
            bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
                sound_speed=1700.0, density=1.8, attenuation=0.5,
                roughness=0.5)),
            surface=uacpy.BoundaryProperties(sound_speed=340.0, density=0.0012,
                                             roughness=surface_roughness))

    def _deck(self, tmp_path, isovelocity):
        path = tmp_path / f'surf{isovelocity}.dat'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            write_oass_input(path, self._env(isovelocity), _SRC, _RCV, 'r',
                             interface=2, correlation_length=10.0,
                             spectral_exponent=2.0, phase_speed=1500.0)
        return path.read_text().splitlines()

    @pytest.mark.parametrize('isovelocity', [True, False])
    def test_the_water_record_carries_the_spectrum(self, tmp_path,
                                                   isovelocity):
        water = self._deck(tmp_path, isovelocity)[5].split()
        assert len(water) == 9
        assert float(water[6]) < 0.0, 'the CL/M flag must survive'
        assert (float(water[7]), float(water[8])) == (10.0, 2.0)

    @pytest.mark.parametrize('isovelocity', [True, False])
    def test_the_seabed_keeps_its_plain_rms(self, tmp_path, isovelocity):
        # Only the named interface gets the spectrum; giving the seabed one
        # too would make it scatter as well and change the answer.
        lines = self._deck(tmp_path, isovelocity)
        bottom = [ln.split() for ln in lines
                  if ln.split() and ln.split()[0] == '100.00'][-1]
        assert len(bottom) == 7 and float(bottom[6]) > 0.0

    def test_an_interior_water_record_is_refused(self, tmp_path):
        # Only the FIRST water record carries an RG column INENVI re-reads;
        # an interior one does not, so naming it must still fail.
        with pytest.raises(ConfigurationError) as excinfo:
            write_oass_input(tmp_path / 'x.dat', self._env(False), _SRC, _RCV,
                             'r', interface=3, correlation_length=10.0,
                             spectral_exponent=2.0)
        assert excinfo.value.code == 'interface.not_in_deck'

    def test_the_surface_roughness_reaches_both_water_branches(self, tmp_path):
        # ROUGH(M) is the roughness at the TOP of layer M (oaseun31.f:381-383)
        # and ROUGH(1)=ROUGH(2) at :377, so the first water record carries the
        # sea surface even when the scattering interface is the seabed. The
        # isovelocity branch used to write a hardcoded 0.0.
        for isovelocity, interface in ((True, 3), (False, 4)):
            path = tmp_path / f'iso{isovelocity}.dat'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                write_oass_input(path, self._env(isovelocity), _SRC, _RCV, 'r',
                                 interface=interface, correlation_length=10.0,
                                 spectral_exponent=2.0, rms_roughness=0.5)
            water = path.read_text().splitlines()[5]
            assert float(water.split()[6]) == pytest.approx(0.7), \
                f'isovelocity={isovelocity}: surface roughness lost ({water!r})'


class TestCorrelationLengthMustSurviveTheRecordFormat:
    """The companion to ``TestRoughnessMustSurviveTheRecordFormat``: CL rides
    the same ``%.4f`` as RG, and its failure is worse than a lost flag.

    INENVI reads ``0.0`` and then **promotes it to an infinite correlation
    length** — ``oaseun31.f:111-113`` ``IF (CLEN(M).EQ.0.0) … CLEN(M)=1E6``.
    Measured: a ``CL=1e-5`` deck produces a ``.rco`` bit-identical to a
    hand-written ``CL=1e6`` deck. Eleven orders of magnitude, exit 0, no
    warning.

    A *negative* CL is the other half: it selects INENVI's twelve-token
    volume-scattering read (``:77-79``) from a nine-token record, so the
    list-directed read runs into the next record and the deck shifts.

    Both live in ``_make_roughness_tail``, the funnel OASR, OASS and OASSP
    share — OASR reaches it through the public ``interface_roughness=`` and
    had no CL check of its own at all.
    """

    @staticmethod
    def _tail(cl):
        from uacpy.io.oases_writer import _make_roughness_tail

        class _HS:
            roughness = 0.5

        class _B:
            is_layered = False
            is_range_dependent = False

            def halfspace_at(self, range=0.0):
                return _HS()

        class _E:
            bottom = _B()

        return _make_roughness_tail(_E(), {1: (0.5, cl, 3.0)})(1)

    @pytest.mark.parametrize('cl', [0.0, 1e-6, 1e-5, 4.9e-5])
    def test_a_cl_the_format_cannot_carry_is_refused(self, cl):
        with pytest.raises(ConfigurationError,
                           match='1e6|INFINITE|smallest') as excinfo:
            self._tail(cl)
        assert excinfo.value.code == 'correlation_length.below_resolution'

    def test_a_negative_cl_is_refused_before_it_shifts_the_deck(self):
        with pytest.raises(ConfigurationError) as excinfo:
            self._tail(-10.0)
        assert excinfo.value.code == 'correlation_length.negative'

    @pytest.mark.parametrize('cl', [5e-5, 1e-4, 0.01, 10.0])
    def test_a_representable_cl_is_written(self, cl):
        # The discriminating counterpart: the guard must not creep upward.
        # 0.01 m is the smallest CL with a measured reflection-loss delta
        # (6.23 dB against the promoted 1e6), so it must remain expressible.
        assert float(self._tail(cl).split()[1]) > 0.0

    def test_oasr_inherits_the_guard_through_its_public_knob(self):
        # OASR exposes interface_roughness=[(RG, CL, M)] and had no CL check
        # of its own; the funnel is what gives it one.
        with pytest.raises(ConfigurationError) as excinfo:
            self._tail(1e-5)
        assert excinfo.value.code == 'correlation_length.below_resolution'


class TestKernelPlotsCannotRideAReverbRun:
    """``oass.tex`` says three times (``:141``, ``:151``, ``:160``) that ``I``,
    ``S`` and ``c`` "cannot be applied together with the reverb options
    C,D,R,a,r", and ``:146`` that ``R`` cancels them. The mechanism is
    ``unoass21.f:342-344`` gating ``CALSIN`` on ``IF (.not.REVERB)``: with a
    reverberation letter present the kernel is never computed, so the deck is
    accepted, the run succeeds, and the requested plot simply never appears.
    """

    @pytest.mark.parametrize('kernel', ['I', 'S', 'c'])
    @pytest.mark.parametrize('reverb', ['r', 'R', 'a', 'C', 'D'])
    def test_the_combination_is_refused(self, tmp_path, kernel, reverb):
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, options=f'{kernel} {reverb}', phase_speed=1500.0)
        assert excinfo.value.code == 'options.kernel_with_reverberation'

    @pytest.mark.parametrize('options', ['r', 'a', 'I', 'S c'])
    def test_either_alone_is_fine(self, tmp_path, options):
        # The discriminating counterpart: neither group is refused on its own.
        _write(tmp_path, options=options, phase_speed=1500.0)


class TestOassOptionSetMatchesGetopt:
    """``_OASS_OPTIONS`` must be exactly the letters ``GETOPT`` branches on —
    no more (a letter uacpy accepts that OASES prints
    ``>>>> UNKNOWN OPTION <<<<`` for) and no fewer (a legal letter uacpy
    refuses). Pinned against the source: ``'d'`` is among them,
    ``unoass21.f:643`` carries ``else if (opt(i).eq.'d')``.
    """

    def test_the_set_is_exactly_getopts_branches(self):
        from uacpy.io.oases_writer import _OASS_OPTIONS
        # Enumerated from unoass21.f:557-698, opt(i).eq.'X' branches.
        assert _OASS_OPTIONS == set('crRICDdaPSkZGgpQ')


class TestSubMillimetreLayersDoNotVanishSilently:
    """The layer record's depth column is ``%.2f``, so a sediment layer
    thinner than 5 mm is written at the same formatted depth as the layer
    below it. ``INENVI`` rejects only a *decreasing* depth
    (``oaseun31.f:58-61``), so equal depths pass and ``THICK(I)`` comes out 0
    (``:1508``) — the layer is dropped.

    Nothing measurable is lost at that thickness (far below λ/100 in any
    usable band), so this warns rather than raises. It exists because the
    request otherwise vanishes without trace — the same silent-collapse class
    as the RG and CL truncations, on a different column.
    """

    @staticmethod
    def _write(tmp_path, thickness):
        from uacpy.io.oases_writer import write_oast_input
        col = uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(thickness=thickness,
                                        sound_speed=1600.0, density=1.7,
                                        attenuation=0.2)],
            halfspace=uacpy.BoundaryProperties(sound_speed=1800.0,
                                               density=2.0, attenuation=0.5))
        env = uacpy.Environment(
            bathymetry=100.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                        sound_speed=[1500.0, 1500.0]),
            bottom=uacpy.Bottom(columns=[col]))
        write_oast_input(tmp_path / 'x.dat', env, _SRC,
                         uacpy.Receiver(depths=[50.0],
                                        ranges=np.linspace(100.0, 1000.0, 5)))
        return (tmp_path / 'x.dat').read_text()

    @pytest.mark.parametrize('thickness', [0.001, 0.004])
    def test_a_collapsed_layer_warns(self, tmp_path, thickness):
        with pytest.warns(UserWarning, match='dropped'):
            self._write(tmp_path, thickness)

    @pytest.mark.parametrize('thickness', [0.0051, 0.5, 5.0])
    def test_a_representable_layer_is_silent(self, tmp_path, thickness):
        # The discriminating counterpart. The boundary is measured, not
        # assumed: 0.005 itself still collides because 100.005 is stored as
        # 100.00499… and formats to "100.00". The first thickness that
        # separates the records is 0.0051.
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            self._write(tmp_path, thickness)

    def test_the_boundary_is_the_formats_own_and_is_measured(self):
        # Pin the derivation so nobody "corrects" 0.0051 back to 0.005.
        assert f"{100.0:.2f}" == f"{100.0 + 0.005:.2f}"
        assert f"{100.0:.2f}" != f"{100.0 + 0.0051:.2f}"

    def test_the_two_records_really_do_collide(self, tmp_path):
        # Pin the mechanism, not just the message.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            deck = self._write(tmp_path, 0.001)
        depths = [ln.split()[0] for ln in deck.splitlines()
                  if ln.split() and ln.split()[0] == '100.00']
        assert len(depths) >= 2, 'the sediment and halfspace records collide'


# ─────────────────────────────────────────────────────────────────────────────
# What the .rhs contract actually admits
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.requires_oases
class TestOasrIsNotAUsableMeanField:
    """``oass.tex:18-23`` names OASR alongside OAST as a producer, but the
    pairing divides by zero inside oass2 for the decks uacpy writes.

    ``unoass21.f:200-211`` keeps only the ``.rhs`` records whose interface
    index equals ``INTFC``, takes ``DLWVNO`` from the gap between the first
    two it keeps, and then computes ``NWVNO=(WKMAX-WK0)/DLWVNO+1``. An OASR
    deck's layer 1 is the water half-space, so ``SCTRHS`` stamps ``IN1 = 2``
    (``oaseun31.f:2308-2309``) on every record, while ``INTFC`` here is a
    bottom deck layer, 3 or deeper — nothing matches, ``KCNT`` stays 0 and
    ``DLWVNO`` is never assigned. Independently, OASR calls ``SCTRHS`` from
    inside its angle loop with ``WVNO = Re(AK(1,1))*cos(ANG)``
    (``oasjun21.f:70,108``), so its wavenumber grid is cosine-spaced and the
    two-record ``DLWVNO`` inference does not describe it."""

    def test_an_oasr_mean_field_is_refused(self):
        from uacpy.models import OASR
        with pytest.raises(ConfigurationError,
                           match='divides by zero inside oass2') as ei:
            OASS(correlation_length=10.0, mean_field=OASR())
        message = str(ei.value)
        assert 'IN1=2' in message, message
        assert 'cos(ANG)' in message, message

    def test_an_oast_mean_field_is_accepted(self):
        assert OASS(correlation_length=10.0,
                    mean_field=OAST(options='N J T s')).mean_field is not None

    def test_a_producer_that_writes_no_rhs_is_refused_by_type(self):
        with pytest.raises(ConfigurationError, match='oass.tex:18-23'):
            OASS(correlation_length=10.0, mean_field=OASN())


@pytest.mark.requires_oases
class TestSeaSurfaceIsALegalScatteringInterface:
    """Deck layer 2 is the first water record and ``ROUGH(M)`` is the
    roughness of the interface at the TOP of layer M (``oaseun31.f:377-383``),
    so layer 2's RG is the sea surface; ``SCTRHS`` writes its operators under
    ``IN1 = 2`` like any other interface, and ``write_oass_input`` already
    carries a ``surface_is_target`` branch that routes the nine-token
    roughness tail to the water record. ``OASS.spec.supports`` advertises
    ``'rough_surface'``. Only the model-side interface check refused it."""

    @staticmethod
    def _env(surface_roughness, bottom_roughness):
        return uacpy.Environment(
            bathymetry=100.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0.0, 100.0],
                                        sound_speed=[1500.0, 1500.0]),
            surface=uacpy.BoundaryProperties(acoustic_type='vacuum',
                                             roughness=surface_roughness),
            bottom=uacpy.BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0, density=1.8,
                attenuation=0.5, roughness=bottom_roughness))

    def test_interface_2_resolves_against_the_surface_roughness(self):
        model = OASS(correlation_length=10.0, interface=2)
        assert _interface(model, self._env(0.5, 0.0)) == 2

    def test_a_smooth_surface_is_named_as_the_reason(self):
        model = OASS(correlation_length=10.0, interface=2)
        with pytest.raises(ConfigurationError, match='sea surface'):
            _interface(model, self._env(0.0, 0.5))

    def test_the_default_interface_resolves_to_the_seabed(self):
        model = OASS(correlation_length=10.0)
        assert _interface(model, self._env(0.0, 0.5)) == 3

    def test_an_interface_below_the_stack_is_refused(self):
        model = OASS(correlation_length=10.0, interface=9)
        with pytest.raises(ConfigurationError, match='not a scattering'):
            _interface(model, self._env(0.5, 0.5))

    @pytest.mark.slow
    def test_the_chain_runs_and_answers(self, tmp_path):
        model = OASS(correlation_length=10.0, rms_roughness=0.5, interface=2,
                     work_dir=tmp_path, cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = model.run(self._env(0.5, 0.0), _CLASS_SRC, _CLASS_RCV,
                               run_mode=RunMode.REVERBERATION)
        data = np.asarray(result.data)
        assert data.shape == (len(_CLASS_RCV.depths), len(_CLASS_RCV.ranges))
        assert np.isfinite(data).all()
        # A real reverberation loss, not a saturated sentinel.
        assert 0.0 < float(np.min(data)) < 200.0


@pytest.mark.requires_oases
def test_oass_accepts_the_same_spectrum_spellings_as_oassp():
    """OASS compared ``roughness_spectrum`` exactly while OASSP lower-cased it, so
    ``'Gaussian'`` raised on one and ran on the other. Both normalise now, so
    the stored value — which the option letter and the options-exclusivity
    check both read — is the canonical spelling."""
    assert OASS(correlation_length=10.0,
                roughness_spectrum='Gaussian').roughness_spectrum == 'gaussian'
    assert OASS(correlation_length=10.0,
                roughness_spectrum='Goff-Jordan').roughness_spectrum == 'goff-jordan'
    # The canonical value is what reaches the option line.
    assert 'g' in _options(OASS(correlation_length=10.0,
                                roughness_spectrum='Goff-Jordan'),
                           RunMode.REVERBERATION).split()
    # A default spelled with a capital must not read as a pinned non-default.
    assert OASS(correlation_length=10.0, roughness_spectrum='Gaussian',
                options='r').roughness_spectrum == 'gaussian'
    with pytest.raises(ConfigurationError, match='von-karman'):
        OASS(correlation_length=10.0, roughness_spectrum='von-karman')


@pytest.mark.requires_oases  # constructs OASS / OAST (resolves their binaries)
class TestOassMeanFieldOptionLine:
    """OASS runs a producer for the mean field and consumes only its ``.rhs``,
    but it runs that producer through the producer's own wrapper — which
    requires the table ``'T'`` writes (OAST's FOR020 ``.plt``, OASR's
    ``.rco``/``.trc``). ``options='N J s'`` is documented as legal and does
    write the ``.rhs``, so the run died on a missing table nothing here reads,
    after the binary had already been spent. Both letters are refused by the
    checking stage, before any deck is written. OAST's constructor refuses a
    line without 'T' itself, so the line is assigned after construction —
    the path OASS's own check is left to catch."""

    @staticmethod
    def _rig(tmp_path, options):
        producer = OAST(verbose=False)
        producer.options = options
        model = OASS(correlation_length=10.0, verbose=False,
                     work_dir=tmp_path, cleanup=False, mean_field=producer)
        env = Environment(
            name='rough', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1600.0, density=1.6,
                                      attenuation=0.2, roughness=0.5))
        return (model, env, Source(depths=50.0, frequencies=100.0),
                Receiver(depths=np.array([50.0]),
                         ranges=np.linspace(500.0, 2500.0, 5)))

    def _validate(self, tmp_path, options):
        model, env, source, receiver = self._rig(tmp_path, options)
        model.validate_inputs(env, source, receiver)

    def test_a_producer_without_s_is_refused(self, tmp_path):
        with pytest.raises(ConfigurationError, match="must contain 's'"):
            self._validate(tmp_path, 'N J T')

    def test_a_producer_without_T_is_refused(self, tmp_path):
        with pytest.raises(ConfigurationError, match="must also"):
            self._validate(tmp_path, 'N J s')

    def test_the_refusal_names_a_line_that_works(self, tmp_path):
        with pytest.raises(ConfigurationError,
                           match="option line must also contain 'T'") as excinfo:
            self._validate(tmp_path, 'N J s')
        assert excinfo.value.code == 'options.no_table_letter'
        assert "'K J T s'" in str(excinfo.value)

    def test_the_default_producer_carries_both_letters(self):
        # The default mean field is built by _build_mean_field, so a
        # missing letter there would refuse every default OASS run.
        from uacpy.models.oases.oast import _oast_options
        producer = _oass()._build_mean_field()
        chars = set(_oast_options(producer.options, producer.complex_contour,
                                  producer.compute_depth_average))
        assert {'s', 'T'} <= chars

    def test_a_supplied_mean_field_keeps_its_verbose_and_timeout(self):
        """The user's producer runs with its own verbose and timeout; its
        cleanup is OASS's, whose directory holds the .rhs oass2 reads."""
        model = _oass(verbose=False, timeout=456.0, cleanup=False,
                      mean_field=OAST(options='N J T s', verbose=True,
                                      timeout=123.0, cleanup=True))
        producer = model._build_mean_field()
        assert (producer.verbose, producer.timeout) == (True, 123.0)
        assert producer.cleanup is False

    def test_the_default_mean_field_takes_the_hosts_verbose_and_timeout(
            self):
        producer = _oass(verbose=True, timeout=456.0,
                         cleanup=False)._build_mean_field()
        assert (producer.verbose, producer.timeout) == (True, 456.0)
        assert producer.cleanup is False


@pytest.mark.requires_oases
class TestTheMeanFieldsFilesFollowTheScatterersCleanup:
    """The mean field's files share the scatterer's work directory, which
    the scatterer's ``cleanup`` keeps or wipes, so the mean field's result
    records their paths exactly when they survive (DOCUMENTATION.md §8):
    never a path to a file the cleanup has deleted."""

    @staticmethod
    def _mean(**kw):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            result = _oass(**kw).run(_env(), _CLASS_SRC, _CLASS_RCV)
        return result, result.components['mean_field']

    def test_a_cleaned_run_records_no_mean_field_path(self):
        result, mean = self._mean()
        assert not [k for k in mean.metadata if k.endswith('_file')]
        assert not [k for k in result.metadata if k.endswith('_file')]

    def test_a_kept_run_records_mean_field_paths_that_exist(self, tmp_path):
        result, mean = self._mean(work_dir=tmp_path / 'wd', cleanup=False)
        paths = [v for k, v in mean.metadata.items() if k.endswith('_file')]
        assert paths and all(pathlib.Path(p).exists() for p in paths)


@pytest.mark.requires_oases
class TestTheSpectralExponentResolvesFromNone:
    """As OASSP: ``None`` is OASES' own Goff-Jordan exponent 2.5, and a pin
    under the Gaussian spectrum is said to be unused."""

    @staticmethod
    def _engine(**kw):
        with recorded_warnings() as caught:
            engine = _oass(**kw).run_settings(_env(), _CLASS_SRC,
                                              _CLASS_RCV).engine
        return engine, [str(w.message) for w in caught
                        if 'spectral_exponent' in str(w.message)]

    def test_unset_is_oases_own_exponent(self):
        assert OASS.__init__.__kwdefaults__['spectral_exponent'] is None
        engine, said = self._engine()
        assert engine.spectral_exponent == 2.5 and said == []

    @pytest.mark.parametrize('spectrum, said', [('gaussian', True),
                                                ('goff-jordan', False)])
    def test_a_pin_is_said_unused_only_under_the_gaussian_spectrum(
            self, spectrum, said):
        engine, messages = self._engine(spectral_exponent=2.0,
                                        roughness_spectrum=spectrum)
        assert engine.spectral_exponent == 2.0
        assert bool(messages) is said, messages

