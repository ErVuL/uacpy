"""OASSP (OASES scattered-field realizations) writer, guard and chain tests.

OASSP is a post-processor: it consumes the ``.rhs`` an OASP run with option
``'s'`` writes and returns one realization of the scattered field, in OASP's
own ``.trf`` format. Everything a wrapper can get wrong here fails *silently* —
``GETOPT``'s closing ``ELSE`` is empty (``unoassp30.f:1050``), Block VIII is
overwritten from the ``.rhs`` with a warning covering only two of its four
fields (``:181-188``), and a roughness spectrum attached to the wrong layer
leaves ``CLEN = 0`` on the one that scatters (``oaseun31.f:102``). So the
writer tests below parse the deck off disk rather than re-deriving it, and the
chain tests read the binary's own echo.
"""

import io
import os
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import (
    ConfigurationError, ModelExecutionError, NumericsWarning,
    UnsupportedFeatureError, ValidityWarning,
)
from uacpy.models.oases._programs import _reject_wavenumber_overrun
from uacpy.models.oases._sampling import (
    _oassp_wavenumber_count, _oassp_wavenumber_sampling,
)
from uacpy.models.oases.oassp import (
    _deck_sampling, _deck_wavenumber_count, _oassp_options,
    _oassp_wavenumber_echo_scale, _reject_roughness_wavenumber_overflow,
    _require_single_rough_interface, _write_oassp_deck,
)
from uacpy.io.oases_writer import write_oassp_input
from uacpy.io.oases_reader import read_oases_rhs_header
from uacpy.core import BoundaryProperties, Environment
from uacpy.core.environment import SeabedColumn, SedimentLayer
from uacpy.core.surface import Surface
from uacpy.models import OASS, OASSP
from uacpy.core.run_settings import RunMode
from uacpy.tests.conftest import make_pekeris
from uacpy.tests.conftest import recorded_warnings


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures — the §5.4 geometry of the OASS/OASSP spec, kept small
# ─────────────────────────────────────────────────────────────────────────────

def _env(roughness=0.5):
    return make_pekeris(
        bathymetry=128.0,
        ssp=uacpy.SoundSpeedProfile(depths=[0, 128], sound_speed=[1500, 1500]),
        sound_speed=2300.0, density=2.65, roughness=roughness)


def _source():
    return uacpy.Source(depths=100.0, frequencies=500.0)


def _line_source():
    return uacpy.Source(depths=100.0, frequencies=500.0, source_type='line')


def _receiver(n_depths=4):
    return uacpy.Receiver(depths=np.linspace(60.0, 127.0, n_depths),
                          ranges=np.array([500.0, 1000.0]))


#: Block VIII values a mean-field run would hand over. Only their arrival in
#: the deck is under test here; the chain tests take the real ones.
_BLOCK_VIII = dict(n_time_samples=512, freq_min=400.0, freq_max=600.0,
                   time_step=0.000833)

#: The deck this environment produces has one upper half-space + two water
#: layers, so the seabed record is deck layer 4.
_SEABED_LAYER = 4


def _write(tmp_path, env=None, receiver=None, **kwargs):
    """Write a deck and return its non-empty lines."""
    path = tmp_path / 'oassp_run.dat'
    kw = dict(interface=_SEABED_LAYER, correlation_length=5.0,
              spectral_exponent=2.5, **_BLOCK_VIII)
    kw.update(kwargs)
    write_oassp_input(path, env if env is not None else _env(), _source(),
                      receiver if receiver is not None else _receiver(),
                      kw.pop('options', None), **kw)
    return [ln for ln in path.read_text().splitlines() if ln.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Deck structure, parsed back off disk
# ─────────────────────────────────────────────────────────────────────────────

class TestDeckStructure:
    """The deck is OASP's token for token except where it is not."""

    def test_block_vii_has_four_tokens_and_the_fourth_is_the_realization(
            self, tmp_path):
        # unoassp30.f:169 READ(1,*) NWVNO,ICW1,ICW2,INTF — four, like OASP and
        # unlike OASS, which reads three (unoass21.f:189). :170 then assigns
        # msft_0=intf and :535 forms ISEED = -123 - msft_0.
        lines = _write(tmp_path, realization=7)
        block_vii = lines[-2].split()
        assert len(block_vii) == 4, block_vii
        assert block_vii[3] == '7'

    def test_block_vi_has_three_tokens_not_oasts_four(self, tmp_path):
        # INREC picks the arity from PROGNM, not from the option line: only
        # 'OASTL' reads a 4th token IDINC (oaseun31.f:1156); OASSP's PROGNM is
        # 'OASP17' (unoassp30.f:1156) so it takes the 3-token form at :1165.
        lines = _write(tmp_path)
        assert len(lines[-4].split()) == 3, lines[-4]

    def test_block_viii_carries_the_mean_fields_grid_verbatim(self, tmp_path):
        lines = _write(tmp_path)
        nt, fr1, fr2, dt, r0, dr, nr = lines[-1].split()
        assert int(nt) == 512
        assert float(fr1) == pytest.approx(400.0)
        assert float(fr2) == pytest.approx(600.0)
        assert float(dt) == pytest.approx(0.000833)
        # R0/DR are km on disk; the receiver asked for 500 m and 1000 m.
        assert float(r0) == pytest.approx(0.5)
        assert float(dr) == pytest.approx(0.5)
        assert int(nr) == 2

    def test_scattering_interface_carries_the_nine_token_form(self, tmp_path):
        # oaseun31.f:72-93: a negative RG makes INENVI backspace and re-read
        # the record as V(1..6) + RG + CL + M. Without it CLEN stays 0 (:102)
        # and unoassp30.f:606 hands PV a zero correlation length.
        lines = _write(tmp_path, correlation_length=5.0, spectral_exponent=2.5)
        seabed = lines[_SEABED_LAYER + 3].split()   # title, opts, freq, NL
        assert len(seabed) == 9, seabed
        assert float(seabed[6]) == pytest.approx(-0.5)   # -|RG|
        assert float(seabed[7]) == pytest.approx(5.0)    # CL
        assert float(seabed[8]) == pytest.approx(2.5)    # M

    def test_water_records_keep_the_seven_token_form(self, tmp_path):
        # Only the scattering interface may go negative; a nine-token water
        # record would shift every read below it.
        lines = _write(tmp_path)
        for row in lines[5:_SEABED_LAYER + 3]:
            assert float(row.split()[6]) >= 0.0, row

    @pytest.mark.parametrize('interface', [4, 5, 6])
    def test_layered_bottom_keys_the_spectrum_on_the_named_deck_layer(
            self, tmp_path, interface):
        # The suffix_fn _emit_bottom_layers calls counts from its own first
        # bottom record, not from deck layer 1, so the offset has to track the
        # water-layer count. Two sediment layers + a halfspace here, on top of
        # one upper half-space and two water records: deck layers 4, 5, 6.
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        env = uacpy.Environment(
            bathymetry=128.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0, 128], sound_speed=[1500, 1500]),
            bottom=SeabedColumn(
                layers=[SedimentLayer(thickness=5.0, sound_speed=1600.0,
                                      density=1.6, attenuation=0.2,
                                      roughness=0.3),
                        SedimentLayer(thickness=5.0, sound_speed=1700.0,
                                      density=1.8, attenuation=0.3,
                                      roughness=0.4)],
                halfspace=uacpy.BoundaryProperties(
                    acoustic_type='half-space', sound_speed=2300.0,
                    density=2.65, attenuation=0.5, roughness=0.5)),
        )
        lines = _write(tmp_path, env=env, interface=interface)
        assert int(lines[3]) == 6                     # NL
        # Deck layer L is line L+3 (title, options, frequency, NL).
        bottom = {L: lines[L + 3].split() for L in (4, 5, 6)}
        # Exactly the named record goes negative, i.e. carries CL and M; the
        # other two keep the environment's own RMS on the seven-token form.
        assert [L for L, r in bottom.items() if float(r[6]) < 0.0] == [
            interface], lines
        assert len(bottom[interface]) == 9
        assert float(bottom[interface][7]) == 5.0
        for L, record in bottom.items():
            if L != interface:
                assert len(record) == 7, record

    def test_default_option_line(self, tmp_path):
        # 'K' (bulk pressure) single component, 'J' holds ICNTIN=1 so
        # automatic sampling takes the complex wavenumber contour rather than
        # OMEGIM = -ln(50)*df (unoassp30.f:281-289), 's' zeroes the sources
        # (:628-635).
        assert set(_write(tmp_path)[1].split()) == {'K', 'J', 's'}


# ─────────────────────────────────────────────────────────────────────────────
# Writer guards
# ─────────────────────────────────────────────────────────────────────────────

class TestWriterGuards:

    def test_unknown_option_letter_raises(self, tmp_path):
        # OASSP's GETOPT closes with an empty ELSE (unoassp30.f:1050-1051),
        # so a typo'd letter produces no diagnostic anywhere.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, options='N J s W')
        assert excinfo.value.code == 'options.unknown_letter'

    def test_option_letters_needing_unwritten_blocks_raise(self, tmp_path):
        # The letter is valid OASES; what is missing is a deck block this
        # writer emits, so the refusal is a capability of the writer rather
        # than an illegal argument — unlike the unknown letter above, which
        # stays a ConfigurationError.
        for letter in ('d', 'G', 'T', 'Z', 'l', 'v', 'b'):
            with pytest.raises(UnsupportedFeatureError) as excinfo:
                _write(tmp_path, options=f'N J s {letter}')
            assert excinfo.value.code == 'options.unwritten_block'

    @pytest.mark.parametrize('letter', ['t', 'U', 'V', 'H', 'R', 'S', 'N'])
    def test_a_valid_letter_the_trf_reader_cannot_read_is_written_and_the_model_refuses_it(
            self, tmp_path, letter):
        """tau-p ('t'), the output letters other than the pressure, and 'N'
        beside 'K' write a valid OASSP deck, which the public writer writes;
        the OASSP model refuses them, its .trf being one uacpy cannot read
        back as one pressure."""
        from uacpy.models.oases._programs import _reject_unreadable_trf_options
        lines = _write(tmp_path, options=f'K J s {letter}')
        assert letter in lines[1]
        with pytest.raises(ConfigurationError,
                           match={'t': "tau-p",
                                  'N': "both 'N' \\(normal stress\\)"}.get(
                               letter, "other than the pressure")):
            _reject_unreadable_trf_options('OASSP', f'K J s {letter}', None)

    @pytest.mark.parametrize('opts, said', [
        ('K J s V', 'other than the pressure'),
        ('K J s t', 'tau-p'),
        ('K J s O', "option 'O'"),
        ('K s', "without 'J'"),
        ('N K J s', "both 'N'"),
    ])
    @pytest.mark.requires_oases
    def test_the_model_refuses_an_option_line_its_reader_cannot_read(
            self, opts, said):
        """The OASSP model itself runs the check, before any binary: a run
        with these letters would return a .trf uacpy would mislabel."""
        with pytest.raises(ConfigurationError, match=said):
            uacpy.OASSP(options=opts, correlation_length=5.0).run_settings(
                _env(), _source(), _receiver(n_depths=2),
                run_mode=RunMode.BROADBAND)

    def test_volume_scattering_is_refused_by_name(self, tmp_path):
        # A negative CL is OASES' switch to the twelve-token record
        # (oaseun31.f:76-90); SKW / M / RMS / GAM have no carrier field.
        with pytest.raises(UnsupportedFeatureError) as exc:
            _write(tmp_path, correlation_length=-5.0)
        assert exc.value.code == 'correlation_length.volume_scattering'
        for name in ('SKW', 'M', 'RMS', 'GAM'):
            assert name in str(exc.value)

    @pytest.mark.parametrize('length', [0.0, float('nan'), float('inf')])
    def test_a_correlation_length_that_is_no_length_raises(self, tmp_path,
                                                          length):
        # OASSP forms r_l = |CLEN(INTFCE)| for PV (unoassp30.f:606-614): zero
        # is degenerate, and nan/inf would be written into the layer record.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, correlation_length=length)
        assert excinfo.value.code == 'correlation_length.not_positive'

    @pytest.mark.parametrize('exponent', [1.2, 1.5, float('inf')])
    def test_spectral_exponent_below_the_integrability_bound_raises(
            self, tmp_path, exponent):
        # oassp.tex:356-362: the power spectrum is not integrable; an
        # infinite exponent is no exponent the deck can carry.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, spectral_exponent=exponent)
        assert excinfo.value.code == 'spectral_exponent.not_integrable'

    def test_smooth_interface_raises(self, tmp_path):
        # pow = |ROUGH(INTFCE)| comes from this deck (unoassp30.f:601,
        # :613), and SCTRHS skips ROUGH2 < 1e-10 in the producer
        # (oaseun31.f:2310), so the whole chain returns zero.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, env=_env(roughness=0.0))
        assert excinfo.value.code == 'interface.smooth'

    def test_interface_outside_the_bottom_stack_raises(self, tmp_path):
        # The sea surface is deck layer 2 here: _emit_water_layers cannot emit
        # the nine-token form, so pointing at it must not be silently accepted.
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, interface=2)
        assert excinfo.value.code == 'interface.not_bottom'
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, interface=_SEABED_LAYER + 1)
        assert excinfo.value.code == 'interface.not_bottom'

    def test_negative_realization_raises(self, tmp_path):
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, realization=-1)
        assert excinfo.value.code == 'realization.negative'

    def test_non_uniform_ranges_raise(self, tmp_path):
        rcv = uacpy.Receiver(depths=[60.0, 100.0],
                             ranges=np.array([500.0, 1000.0, 3000.0]))
        with pytest.raises(ConfigurationError) as excinfo:
            _write(tmp_path, receiver=rcv)
        assert excinfo.value.code == 'receiver.ranges_not_uniform'

    def test_c_high_without_plane_geometry_warns(self, tmp_path):
        # unoassp30.f:205-217 forces CMAXIN = 1e12 in cylindrical
        # geometry, so the deck's value never reaches the integration.
        with pytest.warns(UserWarning, match="Full Hankel"):
            _write(tmp_path, c_high=1.0e5)

    def test_c_high_of_the_no_upper_limit_value_is_warned_too(self, tmp_path):
        """1e8 writes the deck an unset ``c_high`` writes, and it is a
        given value the cylindrical run replaces all the same
        (unoassp30.f:205-217), so it is warned as unused."""
        with pytest.warns(UserWarning, match=r"c_high=1e\+08 m/s has no "
                                             r"effect without option 'P'"):
            lines = _write(tmp_path, c_high=1.0e8)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert lines == _write(tmp_path)

    def test_c_high_with_plane_geometry_is_silent_and_reaches_the_deck(
            self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            lines = _write(tmp_path, options='N J s P', c_high=1.0e5)
        assert float(lines[-3].split()[1]) == pytest.approx(1.0e5)

    def test_warn_false_writes_the_same_deck_and_says_none_of_its_warnings(
            self, tmp_path):
        """``warn=False`` (OASSP's stage-3 wavenumber count writes the deck
        for its text alone) reaches the helpers that warn: the deck below
        warns from write_oassp_input itself (c_high without 'P') and from
        _check_ssp_layer_count (an SSP longer than OASES' layer budget) with
        ``warn=True``, and says nothing with ``warn=False``, byte for byte
        the same deck."""
        z = np.linspace(0.0, 128.0, 1200)
        env = make_pekeris(
            bathymetry=128.0,
            ssp=uacpy.SoundSpeedProfile(depths=z, sound_speed=1500.0 + 0.1 * z),
            sound_speed=2300.0, density=2.65, roughness=0.5)
        decks, said = {}, {}
        for warn in (True, False):
            folder = tmp_path / str(warn)
            folder.mkdir()
            # One upper half-space + the 999 water rows the 1001-layer
            # budget leaves: the seabed record is deck layer 1001.
            with recorded_warnings() as caught:
                _write(folder, env=env, warn=warn, c_high=1.0e5,
                       interface=1001)
            decks[warn] = (folder / 'oassp_run.dat').read_bytes()
            said[warn] = [str(w.message) for w in caught]
        # Each said once: the interface check computes the layer geometry
        # too, silently, before the deck write announces the decimation.
        assert sorted(m.split(' ')[:3] for m in said[True]) == [
            ['env.ssp', 'has', '1200'],
            ['write_oassp_input:', 'c_high=100000', 'm/s']]
        assert said[False] == []
        assert decks[False] == decks[True]

    def test_c_low_reaches_the_deck(self, tmp_path):
        lines = _write(tmp_path, c_low=1200.0)
        assert float(lines[-3].split()[0]) == pytest.approx(1200.0)


# ─────────────────────────────────────────────────────────────────────────────
# The shared body — OASSP must not drift from OASP
# ─────────────────────────────────────────────────────────────────────────────

class TestSharedDeckBody:
    """``grep -n 'READ(1,\\*)' unoasp22.f unoassp30.f`` gives the same record
    sequence with the same arities, so the two decks may differ only in Block
    VII's fourth token and the scattering interface's roughness columns."""

    def test_only_the_two_documented_records_differ_from_oasp(self, tmp_path):
        from uacpy.io.oases_writer import write_oasp_input
        env, src, rcv = _env(), _source(), _receiver()
        oasp = tmp_path / 'oasp.dat'
        write_oasp_input(oasp, env, src, rcv, 'N J s',
                         n_time_samples=512, freq_min=400.0, freq_max=600.0,
                         time_step=0.000833, integrand_plot_step=0,
                         integration_offset=0.0)
        a = [ln for ln in oasp.read_text().splitlines() if ln.strip()]
        b = _write(tmp_path, options='N J s', realization=3)
        assert len(a) == len(b)
        differing = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        # The scattering interface's roughness columns, and Block VII's
        # fourth token — nothing else.
        assert differing == [_SEABED_LAYER + 3, len(a) - 2], (differing, a, b)


# ─────────────────────────────────────────────────────────────────────────────
# .rhs header reader
# ─────────────────────────────────────────────────────────────────────────────

class TestRhsHeaderReader:

    def test_empty_file_raises(self, tmp_path):
        # OPFILB opens unit 45 with STATUS='UNKNOWN' (oashun21.f:634), so a
        # producer that wrote nothing still leaves a zero-length file.
        path = tmp_path / 'empty.045'
        path.write_bytes(b'')
        with pytest.raises(uacpy.core.exceptions.FileFormatError,
                           match="empty or truncated"):
            read_oases_rhs_header(path)

    def test_a_header_without_scattering_records_raises(self, tmp_path):
        import struct
        path = tmp_path / 'short.045'
        with open(path, 'wb') as f:
            for payload in (struct.pack('<ifff', 512, 400.0, 600.0, 8.3e-4),
                            struct.pack('<fiiif', 500.0, 2, 2048, 0, 1.0)):
                f.write(struct.pack('<i', len(payload)) + payload
                        + struct.pack('<i', len(payload)))
        with pytest.raises(uacpy.core.exceptions.FileFormatError,
                           match="no 76-byte SCTRHS record"):
            read_oases_rhs_header(path)


# ─────────────────────────────────────────────────────────────────────────────
# Model construction — single-config rule
# ─────────────────────────────────────────────────────────────────────────────

class TestScatteringOptionContracts:
    """The OASS/OASSP scattering options map onto what the binaries actually
    honour. Each test pins the *mechanism*, not the symptom."""

    @pytest.mark.requires_oases
    @pytest.mark.parametrize('spectrum', ['gaussian', 'goff-jordan'])
    def test_the_two_real_spectra_are_accepted(self, spectrum):
        # The discriminating counterpart to test_bad_spectrum_raises: the
        # guard must not refuse the spectra OASES actually implements.
        uacpy.OASSP(correlation_length=10.0, roughness_spectrum=spectrum)

    @pytest.mark.requires_oases
    @pytest.mark.parametrize('options, noticed', [('K J s p', True),
                                                  ('K J s', False)])
    def test_a_raw_rescattering_letter_is_noticed_as_unused(
            self, options, noticed):
        # A raw 'p' reaches the deck as given; oassp2 then zeroes ROUGH2
        # whatever RESCAT holds (oasvun31.f:76-80 and three siblings), so the
        # run says the letter is not used, and a line without it says nothing.
        with recorded_warnings() as caught:
            uacpy.OASSP(correlation_length=5.0, options=options,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0,
                        verbose=False).run_settings(
                _env(), _source(), _receiver(n_depths=2))
        hits = [w for w in caught
                if "option 'p' (re-scattering) is not used" in str(w.message)]
        assert bool(hits) is noticed
        assert all(issubclass(w.category, uacpy.FallbackWarning)
                   for w in hits)

    @pytest.mark.requires_oases
    def test_oass_honours_multiple_scattering(self):
        # The discriminating counterpart — the asymmetry is real, not a
        # blanket refusal. oassun26.f:491, :685, :901 all test .not.rescat.
        assert uacpy.OASS(interface=3, correlation_length=10.0,
                          multiple_scattering=True).multiple_scattering


@pytest.mark.requires_oases
class TestModelConfiguration:

    def test_supported_run_modes(self):
        m = uacpy.OASSP(correlation_length=5.0)
        assert set(m.spec.modes) == {RunMode.BROADBAND, RunMode.TIME_SERIES}
        with pytest.raises(UnsupportedFeatureError,
                           match='does not support: RunMode.COHERENT_TL'):
            m._resolve_run_mode(RunMode.COHERENT_TL)

    def test_correlation_length_is_required(self):
        with pytest.raises(ConfigurationError, match="correlation_length"):
            uacpy.OASSP()

    def test_negative_correlation_length_raises_at_construction(self):
        # OASES reads a negative CL as the volume-scattering record switch,
        # whose extra fields no uacpy carrier holds; fail at construction
        # like every other constructor knob, not at deck-write time.
        with pytest.raises(UnsupportedFeatureError) as excinfo:
            uacpy.OASSP(correlation_length=-5.0)
        assert excinfo.value.code == 'correlation_length.volume_scattering'

    @pytest.mark.parametrize('length', [0.0, float('nan'), float('inf')])
    def test_a_correlation_length_that_is_no_length_raises_at_construction(
            self, length):
        # Refused before the mean-field OASP runs: a nan/inf CL used to run
        # both binaries and return an all-NaN Field.
        with pytest.raises(ConfigurationError) as excinfo:
            uacpy.OASSP(correlation_length=length)
        assert excinfo.value.code == 'correlation_length.not_positive'

    def test_a_small_positive_correlation_length_is_taken(self):
        assert uacpy.OASSP(correlation_length=1e-3).correlation_length == 1e-3

    def test_copy_round_trips_every_knob(self):
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        roughness_spectrum='goff-jordan', realization=3,
                        n_time_samples=256)
        c = m.copy(realization=4)
        assert (c.realization, c.correlation_length, c.spectral_exponent,
                c.roughness_spectrum, c.n_time_samples) == (
                    4, 5.0, 2.5, 'goff-jordan', 256)
        # executable stays None so copy() re-resolves rather than re-pinning.
        assert c.executable is None

    def test_options_is_exclusive_with_the_typed_flags(self):
        with pytest.raises(ConfigurationError, match="discarded"):
            uacpy.OASSP(correlation_length=5.0, options='N J s',
                        roughness_spectrum='goff-jordan')

    def test_mean_field_is_exclusive_with_the_fft_grid_knobs(self):
        # OASSP reads NT/FR1/FR2/DT back out of the .rhs, so a value set
        # here and a mean field that disagrees cannot both be honoured.
        with pytest.raises(ConfigurationError, match="mean_field"):
            uacpy.OASSP(correlation_length=5.0, n_time_samples=256,
                        mean_field=uacpy.OASP(n_time_samples=512))

    @pytest.mark.parametrize('own', [True, False])
    def test_a_pinned_count_beside_output_duration_is_refused_naming_both(
            self, own):
        """OASSP's own n_time_samples, or its mean field's, fixes the
        TIME_SERIES record (the mean field owns the FFT grid), as
        output_duration= does: the two together are refused naming both."""
        from uacpy.tests.conftest import make_pekeris
        model = (uacpy.OASSP(correlation_length=10.0, n_time_samples=1024,
                             verbose=False) if own else
                 uacpy.OASSP(correlation_length=10.0, verbose=False,
                             mean_field=uacpy.OASP(n_time_samples=1024,
                                                   options='K J s')))
        setting = ('OASSP(n_time_samples=1024)' if own
                   else "the mean field's OASP(n_time_samples=1024)")
        fs = 2000.0
        t = np.arange(27) / fs
        with pytest.raises(ConfigurationError,
                           match='both set the record') as info:
            model.run_settings(
                make_pekeris(roughness=0.5),
                uacpy.Source(depths=10.0, frequencies=300.0),
                uacpy.Receiver(depths=[30.0], ranges=[1000.0, 2000.0]),
                run_mode=uacpy.RunMode.TIME_SERIES,
                source_waveform=np.sin(2 * np.pi * 300.0 * t)
                * np.hanning(t.size),
                sample_rate=fs, output_duration=2.0)
        assert str(info.value).startswith(
            "OASSP.run(run_mode=TIME_SERIES): output_duration=2 s and "
            f"{setting} both set the record.")

    def test_typed_flags_reach_the_option_line(self):
        # 'p' is deliberately absent: OASSP refuses multiple_scattering
        # because the vendor disabled re-scattering in its integration path
        # (oasvun31.f:76-80 and three siblings), so the letter would be
        # parsed and then do nothing.
        m = uacpy.OASSP(correlation_length=5.0, roughness_spectrum='goff-jordan')
        assert set(_oassp_options(m.options, m.scattered_only,
                                  m.roughness_spectrum).split()) == \
            {'K', 'J', 's', 'g'}
        m = uacpy.OASSP(correlation_length=5.0, scattered_only=False)
        assert 's' not in _oassp_options(m.options, m.scattered_only,
                                         m.roughness_spectrum)

    @pytest.mark.parametrize('options', [None, 'K J', 'N J'])
    def test_a_mean_field_without_s_is_refused(self, options):
        """Without 's' OASP never calls opfilb(45) (unoasp22.f:250-254) and
        no .rhs is written; the producer's option line is the caller's, so
        it is refused, naming a line that works, as on OASS."""
        with pytest.raises(ConfigurationError,
                           match=r"(?s)must contain 's' or it writes no "
                                 r"\.rhs.*OASP\(options='K J s'\)"):
            uacpy.OASSP(correlation_length=5.0,
                        mean_field=uacpy.OASP(options=options))

    def test_a_mean_field_with_s_is_run_as_given(self):
        m = uacpy.OASSP(correlation_length=5.0,
                        mean_field=uacpy.OASP(options='N J s'))
        assert m._build_mean_field().options == 'N J s'
        assert uacpy.OASSP(
            correlation_length=5.0)._build_mean_field().options == 'K J s'

    @pytest.mark.parametrize('options', ['K J s', 'N J s'])
    def test_a_supplied_mean_field_keeps_its_verbose_and_timeout(
            self, options):
        """The user's producer runs with its own verbose and timeout; its
        cleanup is OASSP's, whose directory holds the .rhs oassp2 reads."""
        m = uacpy.OASSP(correlation_length=5.0, verbose=False, timeout=456.0,
                        cleanup=False,
                        mean_field=uacpy.OASP(options=options, verbose=True,
                                              timeout=123.0, cleanup=True))
        producer = m._build_mean_field()
        assert (producer.verbose, producer.timeout) == (True, 123.0)
        assert producer.cleanup is False

    def test_the_default_mean_field_takes_the_hosts_verbose_and_timeout(
            self):
        m = uacpy.OASSP(correlation_length=5.0, verbose=True, timeout=456.0,
                        cleanup=False)
        producer = m._build_mean_field()
        assert (producer.verbose, producer.timeout) == (True, 456.0)
        assert producer.cleanup is False

    def test_bad_spectrum_raises(self):
        with pytest.raises(ConfigurationError, match="spectrum"):
            uacpy.OASSP(correlation_length=5.0, roughness_spectrum='von-karman')

    def test_collapse_defaults(self):
        # A single spectral solve over one stack, as for OASP.
        from uacpy.models._projection import DEFAULT_COLLAPSE
        m = uacpy.OASSP(correlation_length=5.0, verbose=False)
        expected = dict(DEFAULT_COLLAPSE, ssp='mean')
        assert {k: m._collapse[k] for k in expected} == expected


@pytest.mark.requires_oases
class TestScatteringInterfacePreflight:
    """OASSP's ``.rhs`` reader consumes one record per wavenumber with no
    interface filter, taking the scattering interface from the file's first
    record (``oasvun31.f:66-70``, ``unoassp30.f:549``) — so exactly one
    interface may be rough, and it must be a bottom one. Each violation is
    named up front, before a mean-field run is spent producing a ``.rhs``
    the post-processor cannot use (measured: with a rough surface the binary
    scatters from the water record's empty spectrum, derives a zero
    wavenumber step from the interleaved records and stops on
    '>>> ERROR: Frequency mismatch in rhs file <<<')."""

    @staticmethod
    def _model():
        return uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                           n_time_samples=256, freq_min=400.0,
                           freq_max=600.0)

    @staticmethod
    def _run(model, env):
        return model.run(env, _source(), _receiver(n_depths=2))

    def test_an_interface_that_is_not_the_rough_one_is_refused_first(
            self, monkeypatch):
        """The .rhs names the environment's one rough bottom interface
        (deck layer 4 here); a pinned ``interface=`` that is not it would
        leave that layer with CLEN = 0 (oaseun31.f:102) and the run would
        exit 0 with no back-scatter. Decided from the environment, so every
        entry point refuses it and no mean field is run."""
        model = uacpy.OASSP(interface=_SEABED_LAYER + 3, correlation_length=5.0,
                            spectral_exponent=2.5, n_time_samples=256,
                            freq_min=400.0, freq_max=600.0)
        monkeypatch.setattr(model, '_run_subprocess',
                            lambda *a, **k: pytest.fail('launched'))
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(ConfigurationError,
                               match=r"OASSP\(interface=7\) disagrees .* 4"):
                getattr(model, call)(_env(), _source(), _receiver(n_depths=2))

    def test_the_rough_interface_is_the_one_the_settings_record(self):
        settings = self._model().run_settings(_env(), _source(),
                                              _receiver(n_depths=2))
        assert settings.engine.interface == _SEABED_LAYER

    def test_rough_sea_surface_is_refused_by_name(self):
        env = uacpy.Environment(
            bathymetry=128.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0, 128], sound_speed=[1500, 1500]),
            surface=uacpy.BoundaryProperties(acoustic_type='vacuum',
                                             roughness=0.5),
            bottom=uacpy.BoundaryProperties(
                sound_speed=2300.0, density=2.65, attenuation=0.5,
                roughness=0.5))
        with pytest.raises(UnsupportedFeatureError,
                           match='rough sea surface'):
            self._run(self._model(), env)

    def test_smooth_environment_is_refused_before_the_mean_field(self,
                                                                 tmp_path):
        # The raise happens before any binary launches: the pinned work dir
        # stays empty rather than holding a spent mean-field run.
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0,
                        work_dir=tmp_path, cleanup=False)
        with pytest.raises(ConfigurationError) as excinfo:
            self._run(m, _env(roughness=0.0))
        assert excinfo.value.code == 'interface.smooth'
        assert not any(tmp_path.iterdir())

    def test_rms_roughness_does_not_rescue_a_smooth_environment(self):
        # rms_roughness= overrides only the OASSP deck; the mean field still
        # writes an empty .rhs, so the same refusal applies.
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        rms_roughness=0.5,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0)
        with pytest.raises(ConfigurationError,
                           match='rms_roughness') as excinfo:
            self._run(m, _env(roughness=0.0))
        assert excinfo.value.code == 'interface.smooth'

    @pytest.mark.parametrize('freq_max, expected', [
        (600.0, 600.0),   # the mean field's band top above the source
        (500.0, 500.0),   # a band that ends at the source frequency
    ])
    def test_rayleigh_check_runs_at_the_band_top_the_deck_computes(
            self, monkeypatch, freq_max, expected):
        # P = 2 k sigma sin(theta) grows with k, so the small-roughness
        # check must see the highest frequency OASSP computes: FR2 of the
        # mean field's .rhs, not the 500 Hz source frequency. It is decided
        # in stage 3, from the grid the mean field's settings give.
        import uacpy.models.oases.oassp as oassp_module
        seen = {}

        def capture(_name, _env, _interface, frequency_hz, *_a, **_k):
            seen['f'] = frequency_hz
            return None

        monkeypatch.setattr(oassp_module, '_roughness_notice', capture)
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        n_time_samples=256, freq_min=400.0,
                        freq_max=freq_max)
        m.run_settings(_env(), _source(), _receiver(n_depths=2))
        assert seen['f'] == pytest.approx(expected)

    def test_the_roughness_notice_is_a_setting_the_preview_shows(self):
        """A roughness past the small-roughness theory at the band top is
        recorded in ``run_settings().engine.notices`` and announced by
        ``run_settings``, not by ``validate_inputs``."""
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        rms_roughness=3.0, n_time_samples=256,
                        freq_min=400.0, freq_max=600.0)
        with recorded_warnings() as caught:
            m.validate_inputs(_env(), _source(), _receiver(n_depths=2))
        assert not [w for w in caught if 'Rayleigh' in str(w.message)]
        with recorded_warnings() as caught:
            settings = m.run_settings(_env(), _source(),
                                      _receiver(n_depths=2))
        said = [str(w.message) for w in caught if 'Rayleigh' in str(w.message)]
        assert len(said) == 1 and said[0] in [n.message for n in settings.engine.notices]

    def test_the_settings_preview_leaves_the_decks_warnings_to_the_launch(
            self):
        """Stage 3 writes the deck for its wavenumber count only, so the
        writer's warnings (c_high without 'P') are not said by
        ``run_settings``; the launch writes the deck again and says them."""
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        c_high=1.0e5, n_time_samples=256, freq_min=400.0,
                        freq_max=600.0)
        with recorded_warnings() as caught:
            m.run_settings(_env(), _source(), _receiver(n_depths=2))
        assert not [w for w in caught if 'Full Hankel' in str(w.message)]

    def test_the_integration_window_reaches_the_oassp_deck(self):
        """``OASSP(integration_window=)`` is the OASSP deck's IC1/IC2 under
        a pinned count (oassp.tex:490-500), recorded as written."""
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0,
                        n_wavenumbers=2048, integration_window=(5, 2000))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            engine = m.run_settings(_env(), _source(),
                                    _receiver(n_depths=2)).engine
        assert engine.integration_window == (5, 2000)
        deck = io.StringIO()
        _write_oassp_deck(deck, _env(), _source(), _receiver(n_depths=2),
                          engine, warn=False)
        assert deck.getvalue().splitlines()[-2].split()[:3] == [
            '2048', '5', '2000']

    def test_an_unset_c_high_is_recorded_and_its_deck_says_nothing(self):
        """Stage 3 resolves an unset ``c_high`` to OASES' "no upper limit",
        noting the 1e12 cylindrical geometry puts in its place; the deck the
        launch writes from that record carries it and warns nothing."""
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            engine = m.run_settings(_env(), _source(),
                                    _receiver(n_depths=2)).engine
        assert engine.c_high == 1e8
        assert engine.c_high_origin == (
            "1e8, OASES' no upper limit (oast.tex:487, :568); without 'P' "
            "OASSP replaces it with 1e12 (unoassp30.f:205-217)")
        deck = io.StringIO()
        with recorded_warnings() as caught:
            _write_oassp_deck(deck, _env(), _source(), _receiver(n_depths=2),
                              engine, c_high_given=False, warn=True)
        assert not [w for w in caught if 'c_high' in str(w.message)]
        assert (f"{engine.c_low!r} {engine.c_high!r}"
                in deck.getvalue().splitlines())

    @pytest.mark.parametrize('c_high, told', [(None, 0), (1e8, 1)])
    def test_a_run_tells_a_set_c_high_without_plane_geometry_once(
            self, c_high, told):
        """Without 'P' oassp2 replaces CMAX by 1e12 (unoassp30.f:205-217):
        a run whose caller set ``c_high`` — the "no upper limit" 1e8
        included — says once that it is unused, and an unset one says
        nothing (the launch hands the writer ``None``)."""
        kw = {} if c_high is None else {'c_high': c_high}
        with recorded_warnings() as caught:
            _run(**kw)
        assert len([w for w in caught if "has no effect without option 'P'"
                    in str(w.message)]) == told

    def test_two_rough_bottom_interfaces_are_refused(self):
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        env = uacpy.Environment(
            bathymetry=128.0,
            ssp=uacpy.SoundSpeedProfile(depths=[0, 128], sound_speed=[1500, 1500]),
            bottom=SeabedColumn(
                layers=[SedimentLayer(thickness=10.0, sound_speed=1700.0,
                                      density=1.8, attenuation=0.5,
                                      roughness=0.3)],
                halfspace=uacpy.BoundaryProperties(
                    acoustic_type='half-space', sound_speed=2300.0,
                    density=2.65, attenuation=0.5, roughness=0.5)))
        with pytest.raises(UnsupportedFeatureError,
                           match='rough bottom interfaces'):
            self._run(self._model(), env)


# ─────────────────────────────────────────────────────────────────────────────
# Round trips against the real binaries
# ─────────────────────────────────────────────────────────────────────────────

def _run(work_dir=None, cleanup=None, run_mode=None, run_kwargs=None,
         **kwargs):
    kw = dict(correlation_length=5.0, spectral_exponent=2.5,
              n_time_samples=256, freq_min=400.0, freq_max=600.0)
    kw.update(kwargs)
    m = uacpy.OASSP(work_dir=work_dir, cleanup=cleanup, **kw)
    return m.run(_env(), _source(), _receiver(n_depths=2), run_mode,
                 **(run_kwargs or {}))


@pytest.mark.slow
@pytest.mark.requires_oases
class TestChain:

    def test_broadband_returns_the_scattered_field_on_the_mean_fields_grid(
            self, tmp_path):
        # Whatever band was asked for, the .trf's frequency axis is the
        # mean field's, because OASSP substitutes Block VIII from the .rhs
        # (unoassp30.f:181-188). Asking for the substitution to be a no-op is
        # the whole point of reading the header back.
        result = _run(work_dir=tmp_path, cleanup=False)
        mean = result.components['mean_field']
        assert result.data.shape == mean.data.shape
        assert np.array_equal(result.coords['frequency'],
                              mean.coords['frequency'])
        assert np.iscomplexobj(result.data)
        assert np.all(np.isfinite(result.data))
        # The scattered field is not the mean field.
        assert not np.array_equal(result.data, mean.data)
        assert result.run_settings.engine.interface == _SEABED_LAYER
        # Stamped as the enum member, like every other wrapper's result:
        # models._extract.result_kwargs coerces, so ``str()`` renders
        # 'PhaseReference.TRAVELLING_WAVE' and the value still compares equal
        # to the plain string.
        from uacpy.core.results import PhaseReference
        assert result.phase_reference is PhaseReference.TRAVELLING_WAVE
        assert result.phase_reference == 'travelling_wave'

    def test_a_two_depth_mean_field_carries_the_whole_stacks_record(self):
        """Each source depth runs its own mean-field sub-run; joined on the
        source_depth axis, the component's record is the multi-depth one
        (both depths, depth_loop 'per_depth'), not the first depth's, and
        is that depth's own one-depth record otherwise."""
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0)
        source = uacpy.Source(depths=[80.0, 100.0], frequencies=500.0)
        result = m.run(_env(), source, _receiver(n_depths=2))
        mean = result.components['mean_field']
        np.testing.assert_array_equal(mean.coords['source_depth'],
                                      [80.0, 100.0])
        np.testing.assert_array_equal(mean.run_settings.source_depths,
                                      result.source_depths)
        assert mean.run_settings.depth_loop == 'per_depth'
        alone = m.run(_env(), uacpy.Source(depths=100.0, frequencies=500.0),
                      _receiver(n_depths=2)).components['mean_field']
        assert mean.run_settings == alone.run_settings._replace(
            source_depths=np.array([80.0, 100.0]), depth_loop='per_depth')

    def test_a_weighted_two_depth_mean_field_sums_with_the_runs_weights(self):
        """The mean field of a weighted two-depth run carries the Source
        weights its outer field carries, so its superpose() is the weighted
        sum of its planes."""
        m = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                        n_time_samples=256, freq_min=400.0, freq_max=600.0)
        source = uacpy.Source(depths=[80.0, 100.0], frequencies=500.0,
                              weights=[1.0, 0.5])
        result = m.run(_env(), source, _receiver(n_depths=2))
        mean = result.components['mean_field']
        np.testing.assert_array_equal(mean.source_weights,
                                      result.source_weights)
        np.testing.assert_allclose(mean.superpose().data,
                                   mean.data[0] + 0.5 * mean.data[1])

    def test_the_binary_reports_no_frequency_sampling_mismatch(self, tmp_path):
        # unoassp30.f:182-188 warns on NT/DT only; a band mismatch is silent.
        # Re-run the deck the wrapper wrote and read the binary's own echo.
        import subprocess
        _run(work_dir=tmp_path, cleanup=False)
        model = uacpy.OASSP(correlation_length=5.0)
        env = os.environ | {
            'FOR001': 'oassp_run.dat', 'FOR019': 'oassp_run.plp',
            'FOR020': 'oassp_run.plt', 'FOR045': 'oasp_run.045',
            'FOR046': 'oasp_run.046',
        }
        echo = subprocess.run([str(model._exe)], cwd=tmp_path, env=env,
                              capture_output=True, text=True).stdout
        assert 'Frequency sampling mismatch' not in echo
        # And the roughness spectrum landed on the interface the .rhs names.
        assert 'Roughness scattering Layer:' in echo
        layer = int(echo.split('Roughness scattering Layer:')[1].split()[0])
        assert layer == _SEABED_LAYER
        assert 'volume= F' in echo
        assert 'Random number generator seed:        -123' in echo

    def test_total_field_shares_the_mean_fields_sign_convention(self):
        # scattered_only=False leaves the source arrays live, so the .trf is
        # the total field; with the OASSP deck's rms roughness dialled to
        # near-nothing the realization's contribution vanishes and the total
        # converges to the mean field — the elementwise ratio then exposes
        # the relative sign of the two Fields. Both ride the same
        # travelling-wave convention, so the ratio is +1, not -1.
        result = _run(rms_roughness=0.01, scattered_only=False)
        mean = result.components['mean_field']
        tot = np.asarray(result.data)
        mf = np.asarray(mean.data)
        sel = np.abs(mf) > np.percentile(np.abs(mf), 60)
        ratio = tot[sel] / mf[sel]
        assert np.median(np.abs(np.angle(ratio, deg=True))) < 20.0, (
            "total/mean angle far from 0 deg — the two .trf payloads no "
            "longer share a sign convention")
        # Magnitude is only a sanity bound: the OASSP deck's 0.01-m rms
        # differs from the mean-field deck's environment value, so the two
        # runs see different coherent scattering loss (measured ratio ~1.35
        # here); the convention discriminator is the angle above.
        assert 0.3 < float(np.median(np.abs(ratio))) < 3.0

    def test_the_decks_warning_is_said_once_per_run(self):
        """The deck is written twice (the stage-3 wavenumber count, then the
        launch) and its warning is said once, by the launch."""
        with recorded_warnings() as caught:
            _run(c_high=1.0e5)
        assert len([w for w in caught
                    if 'Full Hankel' in str(w.message)]) == 1

    def test_realization_is_reproducible_and_distinct(self, tmp_path):
        # The seed: unoassp30.f:535 ISEED = -123 - msft_0.
        a = _run(realization=0)
        b = _run(realization=0)
        c = _run(realization=1)
        assert np.array_equal(a.data, b.data)
        assert not np.array_equal(a.data, c.data)
        assert a.data.shape == c.data.shape

    def test_time_series_mode(self, tmp_path):
        fs = 4000.0
        t = np.arange(int(0.02 * fs)) / fs
        waveform = np.sin(2 * np.pi * 500.0 * t) * np.hanning(len(t))
        result = _run(run_mode=RunMode.TIME_SERIES,
                      run_kwargs=dict(source_waveform=waveform,
                                      sample_rate=fs))
        assert 'time' in result.coords
        assert np.isrealobj(result.data)
        assert np.all(np.isfinite(result.data))

    def test_work_dir_hygiene(self, tmp_path):
        # No fort.68/69/70/71/85, no dum.dum, no .045/.046 survive a
        # cleanup=True run, and the user's own files do.
        keep = tmp_path / 'keepme.txt'
        keep.write_text('x')
        result = _run(work_dir=tmp_path, cleanup=True)
        assert sorted(p.name for p in tmp_path.iterdir()) == ['keepme.txt']
        assert not [k for k in result.metadata if k.endswith('_file')]

    def test_pinned_work_dir_keeps_both_decks(self, tmp_path):
        result = _run(work_dir=tmp_path, cleanup=False)
        names = {p.name for p in tmp_path.iterdir()}
        assert {'oasp_run.dat', 'oasp_run.045', 'oasp_run.046',
                'oassp_run.dat', 'oassp_run.trf'} <= names
        assert result.metadata['rhs_file'].endswith('oasp_run.045')
        assert result.metadata['vol_file'].endswith('oasp_run.046')

    def test_the_rhs_is_held_to_the_resolved_interface(self, monkeypatch):
        # The deck is written from the settings; a .rhs naming another
        # interface is a resolution this wrapper got wrong, and is said so.
        model = uacpy.OASSP(correlation_length=5.0, spectral_exponent=2.5,
                            n_time_samples=256, freq_min=400.0,
                            freq_max=600.0)
        real = model._read_mean_field

        def other_interface(inputs, deck):
            run = real(inputs, deck)
            import dataclasses
            return run._replace(rhs_header=dataclasses.replace(
                run.rhs_header, interface=_SEABED_LAYER + 1))
        monkeypatch.setattr(model, '_read_mean_field', other_interface)
        with pytest.raises(ModelExecutionError, match='names interface 5'):
            model.run(_env(), _source(), _receiver(n_depths=2))

    def test_rms_roughness_scales_the_scattered_field(self, tmp_path):
        # unoassp30.f:601, :613: pow = |ROUGH(INTFCE)|, and CALSRC scales the
        # realized perturbation by it, so the scattered field is linear in the
        # rms roughness. This exercises carrier → writer → binary → reader.
        base = _run(rms_roughness=0.5)
        doubled = _run(rms_roughness=1.0)
        ratio = np.abs(doubled.data) / np.abs(base.data)
        assert np.allclose(ratio, 2.0, rtol=2e-2), (
            float(ratio.min()), float(ratio.max()))


# ─────────────────────────────────────────────────────────────────────────────
# The NP guard has to count what the binary integrates, not what it echoes
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.requires_oases
class TestPlaneGeometryDoublesTheWavenumberCount:
    """``unoassp30.f:327`` prints ``NO. OF WAVENUMBERS`` straight out of
    AUTSAM, and the plane-geometry branch immediately below (``:337-341``)
    then doubles it — "scattering kernels not symmetric", so the integration
    also runs over negative wavenumbers: ``nwvno = 2*nwvno`` with
    ``ICUT2 = NWVNO``. Reading the echo verbatim under-counted by 2x, so an
    echoed 40000 (80000 integrated, already past ``NP = 2**16``) passed the
    guard and left the meaningless full-size ``.trf`` its own docstring
    warns about. Cylindrical geometry keeps ``icut2 = nwvno`` and is
    unaffected; OASP prints its count after the branch that would have
    doubled it (``unoasp22.f:340-349``) and never doubles at all."""

    class _Proc:
        """Echo from a run whose real grid is 80000 in plane geometry."""
        stdout = ('    >>> Automatic Sampling <<<\n'
                  '    NO. OF WAVENUMBERS:       40000\n')
        stderr = ''
        returncode = 0

    @staticmethod
    def _model(**kw):
        kw.setdefault('correlation_length', 5.0)
        return uacpy.OASSP(**kw)

    def test_the_scale_follows_the_option_letter(self):
        assert _oassp_wavenumber_echo_scale('N J s') == 1
        assert _oassp_wavenumber_echo_scale('N J s P') == 2
        assert _oassp_wavenumber_echo_scale('NJP') == 2

    def test_a_line_source_writes_the_P_the_guard_reads(self):
        # n_wavenumbers pinned under the roughness branch's bound, which the
        # automatic count of this plane-geometry grid passes (stage 3).
        settings = self._model(n_wavenumbers=2048).run_settings(
            _env(), uacpy.Source(depths=100.0, frequencies=500.0,
                                 source_type='line'), _receiver())
        assert _oassp_wavenumber_echo_scale(settings.engine.options) == 2

    def test_plane_geometry_is_caught_at_half_the_echoed_bound(self):
        with pytest.raises(ConfigurationError,
                           match='80000 wavenumbers') as excinfo:
            _reject_wavenumber_overrun(
                self._model().model_name, self._Proc(),
                _oassp_wavenumber_echo_scale('N J s P'))
        assert excinfo.value.code == 'wavenumbers.above_bound'

    def test_cylindrical_geometry_under_np_is_accepted_silently(self):
        # 40000 is under NP, and in cylindrical geometry that is the real
        # count — the guard must stay silent.
        _reject_wavenumber_overrun(self._model().model_name, self._Proc(),
                                   _oassp_wavenumber_echo_scale('N J s'))

    def test_oasp_never_doubles(self):
        # OASP's launch reads the echo at scale 1, whatever its geometry.
        _reject_wavenumber_overrun(uacpy.OASP().model_name, self._Proc(), 1)


@pytest.mark.requires_oases
def test_oassp_spectrum_spelling_is_normalised_before_the_options_check():
    """``roughness_spectrum`` was lower-cased for validation but compared literally
    against ``'gaussian'`` by the options-exclusivity check, so
    ``OASSP(roughness_spectrum='Gaussian', options=…)`` was rejected as if a
    non-default spectrum had been pinned. Normalising on the way in makes
    both comparisons exact, and matches OASS."""
    assert uacpy.OASSP(correlation_length=5.0,
                       roughness_spectrum='Gaussian').roughness_spectrum == 'gaussian'
    assert uacpy.OASSP(correlation_length=5.0,
                       roughness_spectrum='Goff-Jordan').roughness_spectrum == 'goff-jordan'
    # The default spelled with a capital is still the default.
    model = uacpy.OASSP(correlation_length=5.0, roughness_spectrum='Gaussian',
                        options='N J s')
    assert model.roughness_spectrum == 'gaussian'
    m = uacpy.OASSP(correlation_length=5.0, roughness_spectrum='Goff-Jordan')
    assert 'g' in _oassp_options(m.options, m.scattered_only,
                                 m.roughness_spectrum).split()
    with pytest.raises(ConfigurationError, match='von-karman'):
        uacpy.OASSP(correlation_length=5.0, roughness_spectrum='von-karman')


class TestScatteringSpectralExponent:
    """``M <= 1.5`` leaves the roughness power spectrum unintegrable
    (``oassp.tex:356-362``; the exponent reaches ``amod(m) = fac(3+…)`` at
    ``oaseun31.f:99``). The deck writer refuses it, but the scattering models
    reach their writer only after the mean-field binary has run, so the check
    also belongs on a constructor argument that cannot change in between."""

    @pytest.mark.parametrize('model_cls', [OASS, OASSP])
    @pytest.mark.parametrize('exponent', [1.5, 1.0, 0.0, -1.0,
                                          float('inf'), float('nan')])
    def test_an_unintegrable_exponent_is_refused(self, model_cls, exponent):
        with pytest.raises(ConfigurationError) as excinfo:
            model_cls(correlation_length=10.0, spectral_exponent=exponent,
                      verbose=False)
        assert excinfo.value.code == 'spectral_exponent.not_integrable'

    @pytest.mark.requires_oases
    @pytest.mark.parametrize('model_cls', [OASS, OASSP])
    @pytest.mark.parametrize('exponent', [1.51, 2.0, 3.5])
    def test_an_integrable_exponent_is_kept(self, model_cls, exponent):
        model = model_cls(correlation_length=10.0,
                          spectral_exponent=exponent, verbose=False)
        assert model.spectral_exponent == pytest.approx(exponent)

    @pytest.mark.requires_oases
    @pytest.mark.parametrize('model_cls', [OASS, OASSP])
    def test_the_default_exponent_is_unset(self, model_cls):
        assert model_cls(correlation_length=10.0,
                         verbose=False).spectral_exponent is None


@pytest.mark.requires_oases
class TestOasspTakesExactlyOneRoughBottomInterface:
    """``SCTRHS`` writes one ``.rhs`` record per rough interface per
    wavenumber, the sea surface's first (``oaseun31.f:2306-2310``, ``:2395``),
    and ``oassp2`` reads back one record per wavenumber with **no** interface
    filter, taking its scattering interface from the first record
    (``unoassp30.f:549``, ``oasvun31.f:66-70``) — unlike OASS, whose binary
    filters records by the deck's ``INTFC`` (``oassun26.f:360-362``). So a
    rough surface makes OASSP scatter from the water record's empty spectrum,
    and two rough bottoms interleave records the reader cannot separate. A
    mean field with no rough interface writes no SCTRHS records at all
    (skipped below ``ROUGH2 < 1e-10``, ``oaseun31.f:2310``), which is equally
    unusable.

    The check runs before the mean-field binary, because that is the run whose
    cost it saves.
    """

    @staticmethod
    def _model():
        return OASSP(correlation_length=5.0, spectral_exponent=2.5,
                     verbose=False)

    @staticmethod
    def _env(surface_roughness, *bottom_roughnesses):
        """Deepest roughness is the half-space; any earlier ones are layers."""
        layers = [SedimentLayer(thickness=5.0, sound_speed=1600.0,
                                density=1.6, attenuation=0.2, roughness=r)
                  for r in bottom_roughnesses[:-1]]
        return Environment(
            bathymetry=100.0, ssp=1500.0,
            surface=Surface(nodes=[BoundaryProperties(
                acoustic_type='vacuum', roughness=surface_roughness)]),
            bottom=SeabedColumn(layers=layers, halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=2300.0, density=2.65,
                attenuation=0.5, roughness=bottom_roughnesses[-1])))

    def test_one_rough_bottom_under_a_smooth_surface_is_accepted(self):
        _require_single_rough_interface(self._env(0.0, 0.5))

    def test_a_rough_sea_surface_is_refused(self):
        with pytest.raises(UnsupportedFeatureError, match='rough sea surface'):
            _require_single_rough_interface(self._env(0.5, 0.5))

    def test_two_rough_bottom_interfaces_are_refused(self):
        with pytest.raises(UnsupportedFeatureError,
                           match='2 rough bottom interfaces'):
            _require_single_rough_interface(self._env(0.0, 0.3, 0.5))

    def test_an_entirely_smooth_environment_is_refused(self):
        # No SCTRHS record is written at all, so the .rhs the scattering run
        # reads back has nothing in it.
        with pytest.raises(ConfigurationError, match='smooth'):
            _require_single_rough_interface(self._env(0.0, 0.0))

    def test_a_rough_sea_surface_refusal_names_routes_that_give_a_pulse(self):
        """OASSP scatters from one rough bottom interface only. Its refusal
        of a rough sea surface names OASS for what OASS gives
        (reverberation, a covariance; no time series) and, for a pulse over
        a rough surface, a realised surface on the TIME_SERIES engines that
        take altimetry."""
        with pytest.raises(UnsupportedFeatureError,
                           match='a rough sea surface') as info:
            _require_single_rough_interface(self._env(0.4, 0.5))
        routes = info.value.alternatives
        assert 'OASS, for the reverberation or the covariance' in routes[0]
        assert 'it gives no time series' in routes[0]
        assert ('Altimetry.from_sea_state(...)) on Bellhop or RAM, both of '
                'which run RunMode.TIME_SERIES') in routes[1]
        assert 'a different scatterer' in routes[2]


class TestRoughnessBranchWavenumberBound:
    """oassp2's roughness branch rounds NWVNO up to a power of two
    (``unoassp30.f:542-544``) and PV indexes ``cfk``/``sqrtp(nnkr = 8192)`` up
    to twice that (``oasvun31.f:2273``, ``:2532-2533``), so NWVNO > 4096
    crashes the binary (SIGSEGV in ``pv_``) or corrupts the ``.trf``. The
    automatic count grows with ``min(cref*NX*DT + 2*r_max, 6*r_max)``.

    The fixture is the measured case: 200 m of 1500-1520 m/s water over a
    rough 1600 m/s half-space, receivers at 30/60 m. oassp2 printed
    ``NO. OF WAVENUMBERS: 2243`` for ranges 500-1500 m and crashed for
    500-3000 m."""

    RCV_DEPTHS = [30.0, 60.0]

    @staticmethod
    def _rough_env():
        return uacpy.Environment(
            bathymetry=200.0,
            ssp=uacpy.SoundSpeedProfile.from_pairs([(0, 1500), (200, 1520)]),
            bottom=uacpy.BoundaryProperties(
                acoustic_type='half-space', sound_speed=1600.0, density=1.8,
                attenuation=0.5, roughness=0.5))

    def _deck(self, tmp_path, ranges, n_wavenumbers=None):
        rcv = uacpy.Receiver(depths=self.RCV_DEPTHS,
                             ranges=np.asarray(ranges, dtype=float))
        path = tmp_path / 'oassp_run.dat'
        write_oassp_input(
            path, self._rough_env(),
            uacpy.Source(depths=50.0, frequencies=200.0), rcv, 'N J s',
            interface=4, correlation_length=5.0, spectral_exponent=2.0,
            n_time_samples=256, freq_min=0.0, freq_max=500.0,
            time_step=0.0010000000475, c_low=1350.0, n_wavenumbers=n_wavenumbers)
        return path.read_text(), rcv

    @pytest.mark.parametrize('ranges, expected', [
        ([500.0, 1000.0, 1500.0], 2243),        # printed by oassp2 itself
        (np.linspace(500.0, 3000.0, 3), 4216),  # the grid that crashed
    ])
    def test_the_predictor_reproduces_the_binarys_count(self, tmp_path,
                                                        ranges, expected):
        text, rcv = self._deck(tmp_path, ranges)
        assert _deck_wavenumber_count(text, rcv) == expected

    @pytest.mark.requires_oases
    def test_the_crashing_grid_is_refused_before_launch(self, tmp_path):
        text, rcv = self._deck(tmp_path, np.linspace(500.0, 3000.0, 3))
        with pytest.raises(ConfigurationError, match='4216') as err:
            _reject_roughness_wavenumber_overflow(
                text, rcv, shorter_record='fewer n_time_samples')
        assert err.value.code == 'wavenumbers.above_bound'
        assert 'n_wavenumbers=4096' in str(err.value.remediation)

    @pytest.mark.requires_oases
    def test_the_running_grid_passes(self, tmp_path):
        text, rcv = self._deck(tmp_path, [500.0, 1000.0, 1500.0])
        _reject_roughness_wavenumber_overflow(
                text, rcv, shorter_record='fewer n_time_samples')

    @pytest.mark.requires_oases
    @pytest.mark.parametrize('nw, refused', [(4096, False), (4097, True)])
    def test_a_pinned_count_is_judged_at_the_4096_bound(self, tmp_path, nw,
                                                        refused):
        text, rcv = self._deck(tmp_path, np.linspace(500.0, 3000.0, 3),
                               n_wavenumbers=nw)
        guard = _reject_roughness_wavenumber_overflow
        if refused:
            with pytest.raises(ConfigurationError, match='4097'):
                guard(text, rcv, shorter_record='fewer n_time_samples')
        else:
            guard(text, rcv, shorter_record='fewer n_time_samples')

    @pytest.mark.requires_oases
    def test_the_overflow_is_refused_by_every_entry_point_before_a_launch(
            self, monkeypatch):
        """The count is predicted in stage 3 from the deck the settings
        write, so validate_inputs and run_settings refuse the crashing grid
        as run does, and no mean field is run for it."""
        rcv = uacpy.Receiver(depths=self.RCV_DEPTHS,
                             ranges=np.linspace(500.0, 3000.0, 3))
        src = uacpy.Source(depths=50.0, frequencies=200.0)
        model = OASSP(correlation_length=5.0, n_time_samples=256)
        monkeypatch.setattr(model, '_run_subprocess',
                            lambda *a, **k: pytest.fail('launched'))
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(ConfigurationError, match='wavenumbers'):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    getattr(model, call)(self._rough_env(), src, rcv)

    @pytest.mark.requires_oases
    def test_the_settings_record_the_count(self):
        rcv = uacpy.Receiver(depths=self.RCV_DEPTHS,
                             ranges=[500.0, 1000.0, 1500.0])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            engine = OASSP(correlation_length=5.0, n_time_samples=256,
                           n_wavenumbers=4096).run_settings(
                self._rough_env(), uacpy.Source(depths=50.0,
                                                frequencies=200.0),
                rcv).engine
        assert engine.n_integrated_wavenumbers == (4096,)

    @pytest.mark.requires_oases
    def test_each_source_depth_gets_the_count_of_its_own_deck(self):
        """Each source depth is its own deck and launch, and the count
        depends on the source-receiver separation: one count per depth."""
        rcv = uacpy.Receiver(depths=self.RCV_DEPTHS,
                             ranges=[500.0, 1000.0, 1500.0])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            engine = OASSP(correlation_length=5.0, n_time_samples=256
                           ).run_settings(
                self._rough_env(), uacpy.Source(depths=[50.0, 120.0],
                                                frequencies=200.0),
                rcv).engine
        assert len(engine.n_integrated_wavenumbers) == 2
        assert engine.n_integrated_wavenumbers[0] == 2243

    @pytest.mark.slow
    @pytest.mark.requires_oases
    def test_the_advertised_remedy_runs_on_the_crashing_grid(self):
        # Without the pin the run is refused before oassp2 launches; with
        # n_wavenumbers=4096 it runs and returns a finite scattered field.
        rcv = uacpy.Receiver(depths=self.RCV_DEPTHS,
                             ranges=np.linspace(500.0, 3000.0, 3))
        src = uacpy.Source(depths=50.0, frequencies=200.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ConfigurationError, match='wavenumbers'):
                OASSP(correlation_length=5.0, n_time_samples=256).run(
                    self._rough_env(), src, rcv)
            field = OASSP(correlation_length=5.0, n_time_samples=256,
                          n_wavenumbers=4096).run(self._rough_env(), src, rcv)
        assert field.data.shape == (2, 3, 127)
        assert np.all(np.isfinite(field.data))
        assert np.nanmax(np.abs(field.data)) > 0.0


class TestAnUnpinnedCLowFitsTheRoughnessBranchOverAShearSeabed:
    """Over a shear seabed the documented ``c_low`` (0.90 × the 353.05 m/s
    Scholte wave of the 400 m/s shear seabed: 317.748 m/s,
    ``default_c_low``) can make oassp2 integrate
    on more than the 4096 wavenumbers its roughness branch holds. An
    unpinned ``c_low`` then takes the lowest whole m/s whose count fits,
    at most 0.90 × the slowest compressional speed (1350 m/s here), and the
    mean field OASSP builds takes it too; a pinned ``c_low`` or
    ``n_wavenumbers`` is written as given.

    Case: 100 m of 1500 m/s water over a rough elastic half-space (1700 m/s,
    shear 400 m/s), source 50 m, receivers 20/50/80 m, 256 samples. Out to
    1.8 km, 317.748 m/s needs 6006 wavenumbers, 340 m/s 5663, 500 m/s 4098
    and 501 m/s 4091;
    out to 4 km, 1350 m/s needs 3974; out to 5 km, 4870."""

    @staticmethod
    def _env():
        return uacpy.Environment(
            bathymetry=100.0, ssp=1500.0,
            bottom=uacpy.BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0, density=1.8,
                attenuation=0.5, roughness=0.5, shear_speed=400.0,
                shear_attenuation=1.0))

    SRC = uacpy.Source(depths=50.0, frequencies=100.0)

    @staticmethod
    def _receiver(range_max=1800.0):
        return uacpy.Receiver(depths=[20.0, 50.0, 80.0],
                              ranges=np.linspace(200.0, range_max, 5))

    def _settings(self, range_max=1800.0, **knobs):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter('always')
            settings = OASSP(correlation_length=5.0, n_time_samples=256,
                             **knobs).run_settings(
                self._env(), self.SRC, self._receiver(range_max))
        return settings.engine, said

    def _count(self, engine, c_low, range_max=1800.0):
        deck = io.StringIO()
        _write_oassp_deck(deck, self._env(), self.SRC,
                          self._receiver(range_max), engine, warn=False)
        sampling = _deck_sampling(deck.getvalue(), self._receiver(range_max))
        return _oassp_wavenumber_count(**{**sampling, 'c_low': c_low})

    @pytest.mark.requires_oases
    def test_the_documented_value_passes_the_bound(self):
        engine, _ = self._settings()
        assert self._count(engine, 340.0) == 5663

    @pytest.mark.requires_oases
    def test_the_run_takes_the_lowest_whole_value_whose_count_fits(self):
        engine, _ = self._settings()
        assert engine.c_low == 501.0
        assert engine.n_integrated_wavenumbers == (4091,)
        assert self._count(engine, 500.0) == 4098
        assert 'the documented 317.748 m/s' in engine.c_low_origin
        assert 'needs 6006' in engine.c_low_origin

    @pytest.mark.requires_oases
    def test_the_fit_is_said_naming_the_bound_and_the_scholte_wave(self):
        """The window stops at WKMAX = 2π·FREQM/CMIN for the whole band
        (unoassp30.f:351-352): 406.7 m/s at the 248.05 Hz band top, so the
        353.1 m/s Scholte wave is in below 248.05 × 353.1/406.7 ≈ 215.3 Hz
        — at the 100 Hz source frequency among them."""
        _, said = self._settings()
        fits = [str(w.message) for w in said
                if issubclass(w.category, NumericsWarning)
                and 'c_low = 501 m/s' in str(w.message)]
        assert len(fits) == 1
        for token in ('4096', 'unoassp30.f:542-544',
                      'WKMAX = 2π·FREQM/CMIN (unoassp30.f:351-352)',
                      'at FREQM = 248.05 Hz it reaches down to 406.7 m/s',
                      'the Scholte wave at 353.1 m/s is inside the window '
                      'below 215.3 Hz and left out above it', 'eq. 3.4.29',
                      'n_wavenumbers=4096', 'env.without_shear()',
                      'from_preset(name, elastic=False)',
                      'takes its documented c_low, 1350 m/s, which fits'):
            assert token in fits[0], token
        assert 'between 317.748 and 501 m/s are left out' not in fits[0]

    @pytest.mark.requires_oases
    def test_the_fluid_seabed_the_notice_names_runs_its_documented_c_low(self):
        """The notice's fluid route keeps the documented c_low: over
        ``env.without_shear()`` it is 1350 m/s and the deck fits."""
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter('always')
            settings = OASSP(correlation_length=5.0,
                             n_time_samples=256).run_settings(
                self._env().without_shear(), self.SRC, self._receiver())
        assert settings.engine.c_low == 1350.0
        assert not [w for w in said if 'past oassp2' in str(w.message)]

    @pytest.mark.requires_oases
    def test_the_fitted_window_stops_where_oassp2_prints_cmin(self):
        """oassp2 run on the fitted deck printed ``Cmin,Cmax=
        406.675507`` (unoassp30.f:326, measured) and 4091 wavenumbers."""
        engine, _ = self._settings()
        deck = io.StringIO()
        _write_oassp_deck(deck, self._env(), self.SRC, self._receiver(),
                          engine, warn=False)
        window = _oassp_wavenumber_sampling(
            **_deck_sampling(deck.getvalue(), self._receiver()))
        assert window.count == 4091
        assert window.freq_top == pytest.approx(248.046875)
        assert 2 * np.pi * window.freq_top / window.k_max == \
            pytest.approx(406.675507, abs=1e-3)

    @pytest.mark.requires_oases
    def test_the_mean_field_oassp_builds_takes_the_fitted_value(self):
        engine, said = self._settings()
        assert engine.mean_field.engine.c_low == 501.0
        assert engine.mean_field.engine.c_low_origin == engine.c_low_origin
        assert not [w for w in said if issubclass(w.category, ValidityWarning)
                    and 'differs from the mean' in str(w.message)]

    @pytest.mark.requires_oases
    def test_a_pinned_c_low_past_the_bound_is_refused(self):
        with pytest.raises(ConfigurationError, match='5663 wavenumbers'):
            self._settings(c_low=340.0)

    @pytest.mark.requires_oases
    def test_a_pinned_count_keeps_the_documented_c_low(self):
        engine, said = self._settings(n_wavenumbers=4096)
        assert engine.c_low == pytest.approx(317.748, abs=0.001)
        assert engine.n_integrated_wavenumbers == (4096,)
        assert not [w for w in said if 'past the 4096' in str(w.message)]

    def test_the_ceiling_is_the_rule_on_the_compressional_speeds(self):
        from uacpy.core.engine_defaults import default_c_low
        from uacpy.models.oases.oassp import _compressional_c_low
        assert _compressional_c_low(self._env()) == pytest.approx(1350.0)
        fluid = TestRoughnessBranchWavenumberBound._rough_env()
        assert _compressional_c_low(fluid) == default_c_low(fluid)[0]

    @pytest.mark.requires_oases
    def test_the_fit_stays_under_the_compressional_c_low(self):
        engine, _ = self._settings(range_max=4000.0)
        assert 340.0 < engine.c_low <= 1350.0
        assert self._count(engine, engine.c_low - 1.0, 4000.0) > 4096

    @pytest.mark.requires_oases
    def test_past_the_compressional_c_low_the_run_is_refused(self):
        with pytest.raises(ConfigurationError, match='wavenumbers'):
            self._settings(range_max=5000.0)

    @pytest.mark.slow
    @pytest.mark.requires_oases
    def test_the_fitted_run_completes_with_a_finite_field(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = OASSP(correlation_length=5.0, n_time_samples=256).run(
                self._env(), self.SRC, self._receiver())
        assert field.run_settings.engine.c_low == 501.0
        assert np.all(np.isfinite(field.data))
        assert np.nanmax(np.abs(field.data)) > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# The mean field describes the problem the OASSP deck describes
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.requires_oases
class TestTheMeanFieldDescribesTheScatterersProblem:
    """"The input files for OASSP are virtually identical to the ones used
    for computing the mean field using OASP" (``oassp.tex:36-37``), and the
    manual's worked example (``:559-600``) carries 'P' and the same
    CMIN/CMAX on both decks. oassp2 takes its incident spectrum from the
    mean field's ``.rhs`` alone (``oasvun31.f:313-332``, ``:55-74``), so the
    geometry and the Block VII knobs must reach the mean field. Measured
    (100 m guide over a rough 1600 m/s seabed, 80-120 Hz): a plane-geometry
    OASSP driven by a cylindrical mean field was 11.8 dB off the manual's
    chain, with nothing said."""

    @staticmethod
    def _settings(model, source=None, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return model.run_settings(_env(), source or _source(),
                                      _receiver(n_depths=2), **kw)

    @staticmethod
    def _model(**kw):
        kw.setdefault('correlation_length', 5.0)
        kw.setdefault('spectral_exponent', 2.5)
        return uacpy.OASSP(**kw)

    @pytest.mark.parametrize('order', [[4, 3, 2, 1, 0], [2, 0, 4, 1, 3]],
                             ids=['descending', 'shuffled'])
    def test_a_source_band_in_any_order_is_the_ascending_bands_chain(
            self, order):
        """The run lists a Source's band ascending before either deck is
        resolved (``models._band.source_with_ascending_band``), so the mean
        field and the scattered field are the ascending band's."""
        band = np.linspace(450.0, 550.0, 5)
        given, ascending = (
            self._settings(self._model(n_time_samples=256),
                           source=uacpy.Source(depths=100.0,
                                               frequencies=frequencies),
                           run_mode=RunMode.BROADBAND)
            for frequencies in (band[order], band))
        assert given == ascending
        assert np.all(np.diff(given.engine.mean_field.frequencies) > 0)

    def test_a_line_source_runs_both_decks_in_plane_geometry(self):
        assert set(OASSP.spec.source_types) == {'point', 'line'}
        # n_wavenumbers pinned under the roughness branch's bound, which the
        # automatic count of this plane-geometry grid passes (stage 3).
        engine = self._settings(self._model(n_time_samples=256,
                                            n_wavenumbers=2048),
                                source=_line_source()).engine
        assert 'P' in engine.options.split()
        assert engine.mean_field.source_type == 'line'
        assert 'P' in engine.mean_field.engine.options.split()

    def test_a_point_source_runs_both_decks_cylindrical(self):
        engine = self._settings(self._model(n_time_samples=256)).engine
        assert 'P' not in engine.options.split()
        mean = engine.mean_field
        assert mean.source_type == 'point'
        assert 'P' not in mean.engine.options.split()

    def test_the_block_vii_knobs_reach_the_default_mean_field(self):
        engine = self._settings(self._model(
            n_time_samples=256, c_low=1400.0, c_high=4000.0,
            n_wavenumbers=2048, integration_offset=0.5)).engine
        mean = engine.mean_field.engine
        assert (mean.c_low, mean.c_high, mean.n_wavenumbers,
                mean.integration_offset) == (1400.0, 4000.0, 2048, 0.5)
        assert engine.c_low == 1400.0

    def test_a_plane_mean_field_under_a_point_source_is_refused(self):
        # The Source decides both decks' geometry: a supplied mean field's
        # raw 'P' with a point Source is refused by the mean field's own
        # check, from every entry point, before anything runs.
        model = self._model(mean_field=uacpy.OASP(options='N J s P'))
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(ConfigurationError,
                               match=r"OASP\(options='N J s P'\) carries 'P'"):
                getattr(model, call)(_env(), _source(), _receiver(n_depths=2))

    def test_a_raw_P_on_a_point_source_is_refused(self):
        model = self._model(options='N J s P')
        for call in ('validate_inputs', 'run_settings', 'run'):
            with pytest.raises(ConfigurationError,
                               match=r"OASSP\(options='N J s P'\) carries 'P'"):
                getattr(model, call)(_env(), _source(), _receiver(n_depths=2))

    @pytest.mark.parametrize('nw, refused', [(8192, False), (8193, True)])
    def test_the_mean_fields_pinned_count_is_bounded_by_nnkr(self, nw,
                                                             refused):
        # OASSP's own count pinned under its roughness bound: the mean
        # field's 4096-sample default window sets 8142 automatically.
        model = self._model(n_wavenumbers=4096,
                            mean_field=uacpy.OASP(options='N J s',
                                                  n_wavenumbers=nw))
        if refused:
            with pytest.raises(ConfigurationError, match='NKMEAN'):
                self._settings(model)
        else:
            assert self._settings(model).engine.mean_field.engine \
                .n_wavenumbers == nw

    def test_a_mean_field_cmin_other_than_the_decks_is_named(self):
        # OASSP's own count pinned under its roughness bound, which the
        # mean field's 4096-sample default window passes (stage 3).
        model = self._model(n_wavenumbers=4096,
                            mean_field=uacpy.OASP(options='N J s',
                                                  c_low=1300.0))
        with pytest.warns(UserWarning, match="differs from the mean field"):
            model.run_settings(_env(), _source(), _receiver(n_depths=2))
        same = self._model(n_wavenumbers=4096,
                           mean_field=uacpy.OASP(options='N J s',
                                                 c_low=1350.0),
                           c_low=1350.0)
        with recorded_warnings() as caught:
            same.run_settings(_env(), _source(), _receiver(n_depths=2))
        assert not [w for w in caught
                    if 'differs from the mean field' in str(w.message)]

    @pytest.mark.slow
    def test_the_mean_field_deck_the_binary_reads_carries_the_geometry(
            self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self._model(n_time_samples=256, freq_min=400.0, freq_max=600.0,
                        work_dir=tmp_path, cleanup=False).run(
                _env(), _line_source(), _receiver(n_depths=2))
        option_line = (tmp_path / 'oasp_run.dat').read_text().splitlines()[1]
        assert 'P' in option_line.split()


@pytest.mark.slow
@pytest.mark.requires_oases
def test_oassps_mean_field_records_paths_only_when_the_directory_survives(
        tmp_path):
    """The mean field's files share OASSP's directory, so its result
    records their paths exactly when OASSP's ``cleanup`` keeps them."""
    cleaned = _run().components['mean_field']
    assert not [k for k in cleaned.metadata if k.endswith('_file')]
    kept = _run(work_dir=tmp_path / 'wd', cleanup=False).components[
        'mean_field']
    paths = [v for k, v in kept.metadata.items() if k.endswith('_file')]
    assert paths and all(os.path.exists(p) for p in paths)


@pytest.mark.requires_oases
class TestThePinnedSweepEdgesFollowTheCallsBand:
    """The mean field runs one sweep (FR1 FR2, unoasp22.f:176): pinned edges
    beside a Source band state it twice and are refused, naming both;
    beside the band a TIME_SERIES waveform derives they are not used, and the
    run says so; with no band in the call they set the sweep."""

    @staticmethod
    def _model(**kw):
        return uacpy.OASSP(correlation_length=5.0, n_time_samples=256, **kw)

    def test_both_edges_beside_a_source_band_are_refused(self):
        band_source = uacpy.Source(depths=100.0,
                                   frequencies=np.linspace(450.0, 550.0, 5))
        with pytest.raises(ConfigurationError) as exc:
            self._model(freq_min=400.0, freq_max=600.0).run_settings(
                _env(), band_source, _receiver(n_depths=2),
                run_mode=RunMode.BROADBAND)
        assert exc.value.code == 'band_knob.beside_source_band'
        assert exc.value.parameter == 'freq_min'
        assert 'OASSP(freq_min=400, freq_max=600)' in str(exc.value)

    def test_edges_beside_a_multi_frequency_source_are_refused_by_oassp(self):
        """A multi-frequency Source names a BROADBAND band (as on OASP), so
        the refusal is OASSP's own, naming the call the user made, not the
        producer OASP's."""
        band_source = uacpy.Source(depths=100.0,
                                   frequencies=np.linspace(450.0, 550.0, 5))
        with pytest.raises(ConfigurationError) as exc:
            self._model(freq_min=400.0).run_settings(
                _env(), band_source, _receiver(n_depths=2),
                run_mode=RunMode.BROADBAND)
        assert exc.value.code == 'band_knob.beside_source_band'
        assert 'OASSP(freq_min=400)' in str(exc.value)
        assert 'OASP(freq_min' not in str(exc.value).replace('OASSP(', '')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mean = self._model().run_settings(
                _env(), band_source, _receiver(n_depths=2),
                run_mode=RunMode.BROADBAND).engine.mean_field.engine
        assert mean.freq_min <= 450.0 and mean.freq_max >= 550.0

    def test_edges_beside_a_pulse_band_are_said_unused(self):
        """The record is the one the pinned n_time_samples fixes (an
        output_duration= beside it is refused, naming both)."""
        fs = 4000.0
        t = np.arange(80) / fs
        pulse = np.hanning(80) * np.sin(2 * np.pi * 500.0 * t)
        with recorded_warnings() as caught:
            self._model(freq_min=400.0).run_settings(
                _env(), _source(), _receiver(n_depths=2),
                run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
                sample_rate=fs)
        said = [str(w.message) for w in caught
                if 'OASSP(freq_min=400) is not used' in str(w.message)]
        assert len(said) == 1, said

    def test_edges_without_a_band_set_the_mean_fields_sweep(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mean = self._model(freq_min=400.0, freq_max=600.0).run_settings(
                _env(), _source(), _receiver(n_depths=2),
                run_mode=RunMode.BROADBAND).engine.mean_field.engine
        assert mean.freq_min == 400.0


@pytest.mark.requires_oases
class TestAPinnedMeanFieldRecordIsTheRecord:
    """The mean field owns the FFT grid, so a pinned NX — OASSP's
    ``n_time_samples`` or the supplied ``mean_field``'s — fixes the
    TIME_SERIES record and the run does not estimate it from the inputs;
    unpinned, it does (as OASP, test_oases.py::
    TestAPinnedOaspRecordIsTheRecord)."""

    FS = 4000.0

    def _time(self, model, receiver=None):
        t = np.arange(80) / self.FS
        pulse = np.hanning(80) * np.sin(2 * np.pi * 500.0 * t)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return model.run_settings(
                _env(), _source(),
                _receiver(n_depths=2) if receiver is None else receiver,
                run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
                sample_rate=self.FS).time

    @pytest.mark.parametrize('model', [
        lambda: OASSP(correlation_length=5.0, n_time_samples=512),
        lambda: OASSP(correlation_length=5.0, mean_field=uacpy.OASP(
            options='K J s', n_time_samples=512))],
        ids=['own_knob', 'mean_field_knob'])
    def test_a_pinned_fft_length_leaves_the_record_unsized(self, model):
        time = self._time(model())
        assert time.output_duration is None
        assert time.output_duration_origin is None
        assert np.asarray(time.source_waveform).size == 80

    def test_the_fold_warning_names_the_knob_that_pins_the_record(self):
        """The fold warning's remedy names the knob that fixes the record:
        OASSP's own ``n_time_samples``, else the supplied mean field's;
        ``None`` (the ``output_duration=`` remedy) when neither pins it."""
        assert OASSP(correlation_length=5.0,
                     n_time_samples=512)._record_knob() == 'n_time_samples'
        assert OASSP(correlation_length=5.0, mean_field=uacpy.OASP(
            options='K J s', n_time_samples=512))._record_knob() == (
            "the mean field's n_time_samples")
        assert OASSP(correlation_length=5.0)._record_knob() is None

    def test_the_wavenumber_bound_refusal_names_the_knob_that_sets_the_record(
            self):
        """The refusal's remedy names what shortens the mean field's NX·DT:
        ``output_duration=`` on a TIME_SERIES record the run estimated
        (three times the arrival estimate, here past 4096 wavenumbers at
        1 km), ``n_time_samples`` when that knob pins the record."""
        t = np.arange(80) / self.FS
        pulse = np.hanning(80) * np.sin(2 * np.pi * 500.0 * t)
        rcv = uacpy.Receiver(depths=np.linspace(60.0, 127.0, 2),
                             ranges=np.array([1000.0]))
        said = {}
        for key, model in (
                ('estimated', OASSP(correlation_length=5.0)),
                ('pinned', OASSP(correlation_length=5.0,
                                 n_time_samples=4096))):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with pytest.raises(ConfigurationError,
                                   match='past the 4096') as err:
                    model.run_settings(
                        _env(), _source(), rcv,
                        run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
                        sample_rate=self.FS)
            said[key] = str(err.value.remediation)
        assert 'output_duration=' in said['estimated']
        assert 'times the arrival estimate' in said['estimated']
        assert 'n_time_samples' not in said['estimated']
        assert 'fewer n_time_samples' in said['pinned']
        assert 'output_duration' not in said['pinned']

    def test_an_unpinned_fft_length_estimates_the_record(self):
        # One range: at 1 km the estimated record's NX·DT takes the
        # automatic count past the 4096 wavenumbers the roughness branch
        # holds, which the run refuses.
        time = self._time(OASSP(correlation_length=5.0), uacpy.Receiver(
            depths=np.linspace(60.0, 127.0, 2), ranges=np.array([500.0])))
        assert time.output_duration > 80 / self.FS
        assert time.output_duration_origin.startswith(
            'estimated from the inputs')


@pytest.mark.requires_oases
class TestTheSpectralExponentResolvesFromNone:
    """``None`` is OASES' own Goff-Jordan exponent 2.5 (oaseun31.f:103-104);
    a pinned exponent under the Gaussian spectrum, which reads only the
    correlation length (oaseun31.f:3689-3692), is said to be unused."""

    @staticmethod
    def _engine(**kw):
        with recorded_warnings() as caught:
            engine = uacpy.OASSP(correlation_length=5.0, n_time_samples=256,
                                 **kw).run_settings(
                _env(), _source(), _receiver(n_depths=2),
                run_mode=RunMode.BROADBAND).engine
        return engine, [str(w.message) for w in caught
                        if 'spectral_exponent' in str(w.message)]

    def test_unset_is_oases_own_exponent(self):
        assert OASSP.__init__.__kwdefaults__['spectral_exponent'] is None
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


# ── OASSP refuses the complex frequency contour ───────────────────────────────

@pytest.mark.requires_binary
@pytest.mark.requires_oases
def test_oassp_rejects_complex_contour_options():
    """A custom options string that leaves the complex frequency contour on
    ('O', or no 'J' under automatic sampling — unoassp30.f:285-290, :983,
    :382-385) writes a spectrum the time-series synthesis cannot undo."""
    from uacpy.models.oases import OASSP
    from uacpy.models.oases._programs import _reject_unreadable_trf_options

    def check(model):
        _reject_unreadable_trf_options('OASSP', model.options,
                                       model.n_wavenumbers)

    with pytest.raises(ConfigurationError, match="'O'"):
        check(OASSP(correlation_length=5.0, options='N J s O'))
    with pytest.raises(ConfigurationError, match="'J'"):
        check(OASSP(correlation_length=5.0, options='N s'))
    # The typed-flag default path always carries 'J' and never 'O'.
    check(OASSP(correlation_length=5.0))
