"""Property-based coverage of the io layer's Fortran text/binary contracts.

Each class pins one property over a *generated* input space rather than a
hand-written corpus: random legal Fortran spellings and record layouts
(cross-validated during exploration against gfortran's own list-directed
READ via compiled oracles), random writer->reader round-trips, and random
corruptions of valid files. ``hypothesis`` is not available in this
environment, so every test draws a **fixed number of examples from a
fixed-seed ``numpy.random.default_rng``** — deterministic, order-independent
under xdist, and bounded in runtime by construction.

The exploration campaign behind these bounds ran ~40k scalar spellings,
~3k whole-vector layouts, ~1.8k round-trips per writer/reader pair, ~10k
garbage/truncation probes on the text readers and ~12k on the binary
readers. Three defects it found are pinned as skipped repros (see the
``skip`` reasons naming them) rather than silently avoided.
"""

import io
import struct

import numpy as np
import pytest

from uacpy.core.exceptions import UACPYError
from uacpy.core.exceptions import FileFormatError
import io as _io
from uacpy.models.ram import _grid as ram_grid


# ---------------------------------------------------------------------------
# Generators (seeded-numpy stand-ins for hypothesis strategies)
# ---------------------------------------------------------------------------

def _spell_float(rng):
    """One random legal Fortran list-directed real spelling -> (text, value).

    Covers D/d/E/e exponents, ``E+000``-style 3-digit exponents, all sign
    placements, missing leading zero (``.5``), trailing dot (``1.``) and
    exponent-less forms. Letterless exponents (``1.5+3``), which gfortran
    also accepts, are excluded: fortran_float rejects them (see the skipped
    repro in TestFortranFloatSpellings).
    """
    sign = rng.choice(['', '+', '-'])
    digits = list('0123456789')
    int_part = ''.join(rng.choice(digits, size=rng.integers(1, 9)))
    frac_part = ''.join(rng.choice(digits, size=rng.integers(1, 12)))
    mant = [int_part, int_part + '.', '.' + frac_part,
            int_part + '.' + frac_part][rng.integers(0, 4)]
    exp_txt, exp_val = '', 0
    if rng.random() < 0.6:
        exp_val = int(rng.integers(-120, 121))
        letter = rng.choice(['E', 'e', 'D', 'd'])
        style = rng.integers(0, 3)
        if style == 0:
            exp_txt = f"{letter}{exp_val:+d}"
        elif style == 1:
            exp_txt = f"{letter}{exp_val:+04d}"      # E+000 style
        else:
            exp_txt = f"{letter}{exp_val}"
    return sign + mant + exp_txt, float(f"{sign}{mant}E{exp_val}")


def _spell_value(rng, v):
    """A random legal spelling near value ``v`` -> (text, denoted_value)."""
    style = rng.integers(0, 6)
    if style == 0:
        text = f"{v:.6f}"
    elif style == 1:
        text = f"{v:.17g}"
    elif style == 2:
        text = f"{v:.9E}"
    elif style == 3:
        text = f"{v:.9E}".replace('E', str(rng.choice(['D', 'd', 'e'])))
    elif style == 4:
        m, e = f"{v:.9E}".split('E')
        text = f"{m}E{int(e):+04d}"
    else:
        text = f"{v:.9f}"
        if text.startswith('0.'):
            text = text[1:]
        elif text.startswith('-0.'):
            text = '-' + text[2:]
    return text, float(text.replace('D', 'E').replace('d', 'e'))


def _encode_layout(rng, tokens, comments=True, remainder=True):
    """A random legal list-directed encoding of a token list.

    Random separators (spaces / tabs / commas / line breaks), blank lines,
    optional trailing ``! comments`` and optional remainder junk after the
    final token — every layout a whole-vector list-directed READ consumes
    (``misc/RefCoef.f90:53``, ``Bellhop/sspMod.f90:417,428``).
    """
    parts = []
    for i, tok in enumerate(tokens):
        parts.append(tok)
        if i == len(tokens) - 1:
            break
        sep = rng.integers(0, 10)
        if sep < 4:
            parts.append(' ' * int(rng.integers(1, 4)))
        elif sep < 6:
            parts.append(str(rng.choice([', ', ' , ', ',', ',  '])))
        elif sep == 6:
            parts.append('\t')
        else:
            if comments and rng.random() < 0.3:
                parts.append('   ! trailing comment')
            parts.append('\n')
            if rng.random() < 0.2:
                parts.append('\n')
            if rng.random() < 0.15:
                parts.append('   ')
    if remainder and rng.random() < 0.5:
        parts.append(str(rng.choice(['  9e9 9e9', '  remainder junk',
                                     ' ! comment', ',  777'])))
    parts.append('\n')
    return ''.join(parts)


def _increasing(rng, n, lo, hi, min_gap):
    """n strictly increasing values in [lo, hi] with gaps >= min_gap."""
    gaps = rng.uniform(min_gap, (hi - lo) / n, size=n)
    return rng.uniform(lo, hi - gaps.sum()) + np.cumsum(gaps)


class TestFortranFloatSpellings:
    """``fortran_float`` must accept every real spelling a list-directed
    READ accepts, at the exact value gfortran parses. Explored against a
    gfortran oracle over 40k spellings: agreement is bit-exact on every
    lettered form; the only divergence is the letterless 3-digit exponent."""

    def test_every_generated_spelling_parses_to_the_exact_value(self):
        from uacpy.io._fortran_records import fortran_float
        rng = np.random.default_rng(0x5EED01)
        for _ in range(400):
            text, value = _spell_float(rng)
            assert fortran_float(text) == value, text

    #: Every spelling below was read by gfortran 14.2 itself
    #: (``read(token, *) x``) and the value is what it returned.
    LETTERLESS = [
        ('0.123457-118', 1.2345700000000000e-119),   # G15.6 drops the E at 3
        ('0.200000+121', 2.0000000000000000e+120),   # digits of exponent
        ('1.5+7', 1.5e7),                            # any width, in fact
        ('1.5-2', 1.4999999999999999e-02),
        ('-1.5-2', -1.4999999999999999e-02),
        ('+2.5+003', 2.5e3),
        ('1.-3', 1.0e-3),                            # mantissa may end in '.'
        ('.5+2', 5.0e1),                             # or start with it
        ('1+7', 1.0e7),                              # or carry no point
    ]

    @pytest.mark.parametrize('text,value', LETTERLESS)
    def test_letterless_exponent_spelling(self, text, value):
        """A ``Gw.d`` WRITE drops the ``E`` once the exponent needs three
        digits, and SPARC writes its ``.rts`` with ``'( 12G15.6 )'``
        (``Scooter/sparc.f90:294``) — so uacpy could not read a file the
        toolbox produced at its own request whenever a sample fell below
        ~1e-99. gfortran's list-directed READ takes the form at any exponent
        width; the sign is what marks it."""
        from uacpy.io._fortran_records import fortran_float
        assert fortran_float(text) == value

    @pytest.mark.parametrize('text', [
        'abc', '', '1e5-2', '--3', '1.5+', '+', '1.5+e2',
    ])
    def test_a_signed_tail_does_not_make_junk_parseable(self, text):
        """The letterless branch is a last resort, not a loosening: anything
        gfortran itself rejects still raises."""
        from uacpy.io._fortran_records import fortran_float
        with pytest.raises(ValueError,
                           match='could not convert string to float'):
            fortran_float(text)

    def test_an_rts_with_a_letterless_exponent_reads(self, tmp_path):
        """The end the gap was felt at: SPARC writes ``.rts`` with
        ``'( 12G15.6 )'`` (``Scooter/sparc.f90:294``), so a sample below
        ~1e-99 arrives with no ``E`` and the whole file failed to parse —
        a file uacpy asked the toolbox to produce."""
        from uacpy.io.oalib_reader import read_rts_file
        p = tmp_path / 's.rts'
        p.write_text("'SPARC RTS'\n"
                     "   1\n"
                     "   50.000000\n"
                     "   0.500000       0.100000E-02\n"
                     "   0.100000E-01   0.123457-118\n")
        out = read_rts_file(p)
        assert out.times.tolist() == [0.5, 0.01]
        assert out.pressure.ravel().tolist() == [1.0e-3, 1.23457e-119]


class TestListDirectedRecovery:
    """``list_directed_int`` takes the first token of any legal count
    record (bdryMod.f90:71/:171); ``read_list_directed_values`` recovers
    exactly N values from ANY legal layout of those N values."""

    def test_count_records(self):
        from uacpy.io._fortran_records import list_directed_int
        rng = np.random.default_rng(0x5EED02)
        tails = ['', ',', ' ,', '\t! M', '   ! npts', ',   ! count',
                 '  NUMBER OF ELEMENTS', ' 42 17', ', 3, 4', '  words']
        for _ in range(200):
            n = int(rng.integers(-5, 100000))
            rec = (str(rng.choice(['', ' ', '   ', '\t'])) + str(n)
                   + str(rng.choice(tails)) + '\n')
            assert list_directed_int(rec) == n, rec

    def test_any_legal_layout_recovers_the_exact_values(self):
        from uacpy.io._fortran_records import read_list_directed_values
        rng = np.random.default_rng(0x5EED03)
        for _ in range(30):
            n = int(rng.integers(1, 30))
            vals = (rng.uniform(-1e4, 1e4, size=n)
                    * 10.0 ** rng.integers(-8, 9, size=n))
            toks, denoted = [], []
            for v in vals:
                t, d = _spell_value(rng, v)
                toks.append(t)
                denoted.append(d)
            text = _encode_layout(rng, toks)
            got = read_list_directed_values(io.StringIO(text), n, 'vals',
                                            'generated')
            assert np.array_equal(got, np.array(denoted)), text


class TestListDirectedSlashAndCommentTolerance:
    """The two documented departures from a Fortran list-directed READ.

    Both have been re-filed as defects once, so they are pinned here as
    well as stated in ``read_list_directed_values``' docstring.
    """

    @staticmethod
    def _read(text, n):
        from uacpy.io._fortran_records import read_list_directed_values
        return read_list_directed_values(io.StringIO(text), n, 'vals', 'gen')

    def test_a_trailing_slash_on_a_satisfied_record_is_accepted(self):
        """The form every AT ``.bty``/``.ati`` row is written in.

        The loop stops the moment it holds ``n`` values, so the ``/`` is
        never converted.
        """
        assert self._read('0.0 100.0 /\n', 2).tolist() == [0.0, 100.0]

    def test_a_slash_before_the_list_is_satisfied_is_refused(self):
        """Fortran would leave the unread items *undefined*; uacpy has no
        value to hand the caller, so it raises rather than invent one."""
        with pytest.raises(ValueError, match='/'):
            self._read('0.0 100.0 /\n1.0 2.0\n', 3)

    def test_a_trailing_comment_on_a_satisfied_record_is_accepted(self):
        """``!`` is a comment in free-form source, not to a list-directed
        READ — this leniency is a superset of gfortran, and is what lets
        uacpy read the annotated decks its own writers emit."""
        assert self._read('0.0 100.0 ! depth\n', 2).tolist() == [0.0, 100.0]

    def test_a_comment_that_truncates_the_record_is_refused(self):
        """The leniency does not invent missing values: the count is short
        and the read runs on to the end of file."""
        from uacpy.core.exceptions import FileFormatError
        with pytest.raises(FileFormatError, match='found 1'):
            self._read('0.0 ! the rest went missing\n', 2)


class TestWriterReaderRoundTrips:
    """Writer->reader numeric round-trips on random physically-sane inputs:
    every numeric field must come back within the written format's own
    precision (the defect class of the RAM dz bug)."""

    def test_bty_and_ati_round_trip(self, tmp_path):
        from uacpy.io.bathy_io import (
            read_altimetry, read_bathymetry, write_ati_file, write_bty_file)
        rng = np.random.default_rng(0x5EED04)
        pairs = ((write_bty_file, read_bathymetry, 'bty'),
                 (write_ati_file, read_altimetry, 'ati'))
        for case in range(12):
            n = int(rng.integers(2, 60))
            r_m = _increasing(rng, n, 0.0, 2e5, 0.1)
            z = rng.uniform(-50.0, 6000.0, size=n)
            interp = str(rng.choice(['L', 'C']))
            for writer, reader, tag in pairs:
                p = tmp_path / f'c{case}.{tag}'
                writer(p, np.column_stack([r_m, z]), interp_type=interp)
                back = reader(p)
                assert back.interpolation == interp
                # %.6f on a km axis: half-ulp = 5e-7 km = 5e-4 m.
                assert np.max(np.abs(back.ranges - r_m)) <= 5.1e-4
                # %.6f on the metre column: half-ulp = 5e-7 m.
                assert np.max(np.abs(back.depths - z)) <= 5.1e-7

    def test_sbp_round_trip(self, tmp_path):
        from uacpy.io.refl_io import (
            read_source_beam_pattern, write_source_beam_pattern)
        rng = np.random.default_rng(0x5EED05)
        for case in range(12):
            # From 2: the writer refuses a table the engines cannot interpolate
            # between (bellhop.f90:270 reads adjacent rows as a pair).
            n = int(rng.integers(2, 40))
            ang = _increasing(rng, n, -90.0, 90.0, 1e-4)
            lvl = rng.uniform(-60.0, 0.0, size=n)
            p = tmp_path / f'c{case}.sbp'
            write_source_beam_pattern(p, ang, lvl)
            back = read_source_beam_pattern(p)
            assert np.max(np.abs(back.angles_deg - ang)) <= 5.1e-7   # %12.6f
            assert np.max(np.abs(back.levels_dB - lvl)) <= 5.1e-7

    def test_reflection_table_any_layout(self, tmp_path):
        """RefCoef.f90:53 reads the whole (theta, R, phi) table with ONE
        list-directed READ, so packed and wrapped layouts are the same
        table; the values must come back exactly as spelled."""
        from uacpy.io.refl_io import read_reflection_coefficient
        from uacpy.core.units import deg_to_rad
        rng = np.random.default_rng(0x5EED06)
        for case in range(12):
            n = int(rng.integers(1, 30))
            table = np.column_stack([np.sort(rng.uniform(0.0, 90.0, size=n)),
                                     rng.uniform(0.0, 1.0, size=n),
                                     rng.uniform(-180.0, 180.0, size=n)])
            toks, denoted = [], []
            for v in table.ravel():
                t, d = _spell_value(rng, v)
                toks.append(t)
                denoted.append(d)
            denoted = np.array(denoted).reshape(n, 3)
            if np.any(np.diff(denoted[:, 0]) < 0):
                continue  # spelling precision reordered theta; not a table
            layouts = [_encode_layout(rng, toks),
                       ' '.join(toks) + '\n',               # fully packed
                       '\n'.join(toks) + '\n']              # fully wrapped
            for j, body in enumerate(layouts):
                p = tmp_path / f'c{case}_{j}.brc'
                p.write_text(f"{n}\n" + body)
                d = read_reflection_coefficient(p)
                assert len(d.angles_deg) == n
                assert np.array_equal(d.angles_deg, denoted[:, 0])
                assert np.array_equal(d.magnitude, denoted[:, 1])
                assert np.array_equal(d.phase, deg_to_rad(denoted[:, 2]))

    def test_ssp_round_trip(self, tmp_path):
        from uacpy.io.oalib_writer import write_ssp
        from uacpy.io.oalib_reader import read_ssp_2d
        rng = np.random.default_rng(0x5EED07)
        for case in range(10):
            nr = int(rng.integers(2, 12))
            nd = int(rng.integers(1, 30))
            r_m = _increasing(rng, nr, 0.0, 1e5, 0.5)
            c = rng.uniform(1400.0, 1700.0, size=(nd, nr))
            p = tmp_path / f'c{case}.ssp'
            write_ssp(p, r_m, c)
            d = read_ssp_2d(p)
            assert d.ranges.size == nr and d.sound_speed.shape == (nd, nr)
            assert np.max(np.abs(d.ranges - r_m)) <= 5.1e-4      # %.6f km
            assert np.max(np.abs(d.sound_speed - c)) <= 5.1e-5   # %8.4f

    def test_ramin_seafloor_node_survives_the_deck(self, tmp_path):
        """The invariant the dz bug violated: with ``dz`` from
        ``ram._grid.snap_dz_to_seafloor(h, n)`` and both ``h`` and ``dz``
        round-tripped through write_ram_in's %.12g deck, the binaries'
        seafloor node (``iz = int(1 + zb/dz)`` at ramgeo1.5.f:133 and
        ramsurf1.5.f:118, ``iz = z/dz`` at rams0.5.f:135) must land at
        ``1 + n`` (``n`` for rams) exactly,
        with ``zb/dz`` never below ``n``."""
        from uacpy.io.ramsurf_writer import write_ram_in
        rng = np.random.default_rng(0x5EED08)
        for case in range(24):
            n = int(rng.integers(5, 2000))
            # 12-significant-digit depths: what any hand-specified or
            # %.6f-quantised bathymetry carries. Full-precision doubles
            # break this identity — see the skipped repro below.
            h = float(f"{rng.uniform(10.0, 5000.0):.6f}")
            dz = ram_grid.snap_dz_to_seafloor(h, n)
            kind = str(rng.choice(['ramgeo', 'ramsurf', 'rams']))
            seg = {'range': 0.0,
                   'water_ssp': [(0.0, 1500.0), (h, 1520.0)],
                   'bottom_c': [(h, 1700.0)], 'bottom_rho': [(h, 1.8)],
                   'bottom_attn': [(h, 0.5)]}
            if kind == 'rams':
                seg['bottom_cs'] = [(h, 400.0)]
                seg['bottom_attns'] = [(h, 1.0)]
            p = tmp_path / f'c{case}.in'
            write_ram_in(p, kind=kind, frequency=100.0, zs=h / 3, zr_line=h / 2,
                         rmax_march=5000.0, dr=10.0, range_decimation=1,
                         zmax=h * float(rng.uniform(1.2, 2.0)), dz=dz, depth_decimation=1,
                         zmplt=h, c0=1500.0, n_pade=6,
                         bathymetry=[(0.0, h), (5000.0, h)],
                         range_segments=[seg],
                         surface=[(0.0, 0.0)] if kind == 'ramsurf' else None)
            lines = p.read_text().splitlines()
            # Deck tokens parse to the same doubles gfortran READ produces
            # (verified bit-exact against a gfortran oracle in exploration).
            dz_deck = float(lines[3].split()[1])
            bathy_row = 5 + (2 if kind == 'ramsurf' else 0)
            zb_deck = float(lines[bathy_row].split()[1])
            ratio = zb_deck / dz_deck
            assert int(1.0 + ratio) == 1 + n, (kind, h, n, ratio)
            assert 0.0 <= ratio - n < 5e-8, (kind, h, n, ratio)

    def test_full_precision_depth_seafloor_node(self):
        """A depth carrying all 17 digits aligns as well as a quantised one.

        The test above feeds ``%.6f`` depths, which is what a hand-written or
        quantised bathymetry carries. A depth straight out of a computation
        does not round-trip so kindly: the deck writes ``%.12g`` and the
        binaries divide the *read-back* depth by the *read-back* ``dz``, so
        both spellings of each have to clear ``n``.
        ``ram._grid.snap_dz_to_seafloor`` is what guarantees it, by lowering
        ``dz`` until every spelling pair does.
        """
        h, n = 36.56550087062047, 2000
        dz = ram_grid.snap_dz_to_seafloor(h, n)
        for hs in (h, float(f"{h:.12g}")):
            for dzs in (dz, float(f"{dz:.12g}")):
                ratio = hs / dzs
                assert ratio >= n, (hs, dzs, ratio)
                assert int(1.0 + ratio) == 1 + n, (hs, dzs, ratio)

    def test_every_spelling_pair_clears_the_seafloor_node(self):
        """The same property over full-precision depths, swept.

        One seed proves nothing about a rounding cliff: this walks 2000
        random ``(h, n)`` pairs and checks all four spelling combinations,
        which is the shape of the guarantee ``iz = int(1 + zb/dz)`` needs.
        """
        rng = np.random.default_rng(0x5EED0B)
        for _ in range(2000):
            h = float(rng.uniform(5.0, 6000.0))
            n = int(rng.integers(2, 4000))
            dz = ram_grid.snap_dz_to_seafloor(h, n)
            for hs in (h, float(f"{h:.12g}")):
                for dzs in (dz, float(f"{dz:.12g}")):
                    assert int(1.0 + hs / dzs) == 1 + n, (h, n, hs, dzs)


# Valid seed files for the totality properties: one per text format, small
# enough that every byte-truncation can be probed.
_TEXT_SEEDS = {
    'bty': b"'L'\n3\n0.0 100.0\n1.5 250.5\n3.0 180.25\n",
    'ati': b"'L'\n3\n0.0 0.0\n1.5 -2.5\n3.0 1.25\n",
    'brc': b"3\n0.0 1.0 180.0\n45.0 0.5 90.0\n90.0 0.1 0.0\n",
    'sbp': b"3\n-45.0 -10.0\n0.0 0.0\n45.0 -10.0\n",
    'ssp': b"3\n0.0 5.0 10.0\n1500.0 1510.0 1520.0\n1490.0 1495.0 1500.0\n",
    'flp': (b"'title'\n'RA'\n9999\n1\n0.0 /\n11\n0.0 10.0 /\n1\n25.0 /\n"
            b"5\n0.0 100.0 /\n1\n0.0 /\n"),
    'ts': b"my title\n2 10.0 20.0\n0.0 1.0 2.0\n0.1 3.0 4.0\n",
    'rts': (b"'SPARC title'\n2 100.0 200.0\n"
            b"0.0 1.0 2.0\n0.1 3.0 4.0\n0.2 5.0 6.0\n"),
}


def _text_readers():
    from uacpy.io.bathy_io import read_altimetry, read_bathymetry
    from uacpy.io.refl_io import (
        read_reflection_coefficient, read_source_beam_pattern)
    from uacpy.io.oalib_reader import (
        read_flp, read_rts_file, read_ssp_2d)
    return [('bty', read_bathymetry), ('ati', read_altimetry),
            ('brc', read_reflection_coefficient),
            ('sbp', read_source_beam_pattern), ('ssp', read_ssp_2d),
            ('flp', read_flp), ('rts', read_rts_file)]


def _assert_total(reader, path, payload: bytes):
    """A reader fed arbitrary bytes must return data or raise a typed
    uacpy error — never a bare ValueError/IndexError/etc."""
    path.write_bytes(payload)
    try:
        reader(path)
    except UACPYError:
        pass
    except Exception as exc:   # pragma: no cover - the failure being pinned
        pytest.fail(f"{reader.__name__} leaked {type(exc).__name__}: {exc} "
                    f"on {payload[:80]!r}")


class TestTextReaderTotality:
    """Total robustness: whatever the bytes, the eight text readers either
    return valid data or raise a typed uacpy error. Explored over ~10k
    probes (random bytes, token soup, mutations, all truncations); the one
    escape found — ``read_vector`` returning non-finite axis values parsed
    from ``NaN``/``1e999`` tokens — is refused by ``read_vector``'s finite
    guard, pinned below."""

    def test_seeds_parse(self, tmp_path):
        for tag, reader in _text_readers():
            p = tmp_path / f'seed.{tag}'
            p.write_bytes(_TEXT_SEEDS[tag])
            reader(p)   # must not raise

    def test_every_truncation_of_a_valid_file(self, tmp_path):
        """Truncation-of-valid-file is the highest-yield corruption: cover
        every byte position of every seed."""
        for tag, reader in _text_readers():
            seed = _TEXT_SEEDS[tag]
            p = tmp_path / f't.{tag}'
            for cut in range(len(seed)):
                _assert_total(reader, p, seed[:cut])

    def test_random_bytes_and_token_soup(self, tmp_path):
        rng = np.random.default_rng(0x5EED09)
        vocab = ['0', '-1', '1e9', 'NaN', 'Inf', 'abc', '!', '/', "'", ',',
                 '*', '3*2.0', '1.5D+00', '9' * 40, '-', '+', '.', 'E5',
                 '1e999', '2147483648', '99999999999999999999']
        for tag, reader in _text_readers():
            p = tmp_path / f'g.{tag}'
            for i in range(15):
                n = int(rng.integers(0, 300))
                _assert_total(reader, p, rng.integers(
                    0, 256, size=n, dtype=np.uint8).tobytes())
            for i in range(15):
                toks = rng.choice(vocab, size=int(rng.integers(0, 40)))
                text = ''.join(t + str(rng.choice([' ', '\n', ',', '\t']))
                               for t in toks)
                _assert_total(reader, p, text.encode())

    def test_token_mutations_of_valid_files(self, tmp_path):
        rng = np.random.default_rng(0x5EED0A)
        vocab = ['-1', 'NaN', 'abc', '/', "'", '*', '1e999', '2147483648',
                 '', '!', '9' * 40]
        for tag, reader in _text_readers():
            words = _TEXT_SEEDS[tag].decode().split(' ')
            p = tmp_path / f'm.{tag}'
            for i in range(15):
                w = list(words)
                w[int(rng.integers(0, len(w)))] = str(rng.choice(vocab))
                _assert_total(reader, p, ' '.join(w).encode())

    def test_non_finite_vector_values_raise_a_typed_error(self, tmp_path):
        """``0.0 1e999 /`` (the generated branch would spread inf/nan over
        all ``Nx`` slots via ``np.linspace``) and an explicit ``NaN`` token
        both raise ``FileFormatError`` from ``read_vector``'s finite guard
        instead of returning non-finite axis values."""
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io._fortran_records import read_vector
        p = tmp_path / 'v.txt'
        for deck in ('5\n0.0 1e999 /\n', '3\n0.0 NaN 2.0\n'):
            p.write_text(deck)
            with p.open() as fh, pytest.raises(FileFormatError,
                                               match='not finite'):
                read_vector(fh)

    def test_flp_count_bomb(self, tmp_path):
        """A 40-byte deck declaring ``Nx=999999999`` is refused, not allocated.

        ``read_vector``'s generated branches are the one place a small record
        can demand a large array — that is what the ``N`` / ``first last /``
        shorthand is *for* — so the file-size bound ``_bound_counts`` applies
        to the binary readers cannot be used. AT allocates and reports failure
        (``SourceReceiverPositions.f90:215-216``), which on a large-memory host
        means the 8 GB request simply succeeds.
        """
        from uacpy.io.oalib_reader import read_flp
        p = tmp_path / 'bomb.flp'
        p.write_text("'t'\n'RA'\n9\n999999999\n0.0 100.0 /\n")
        _assert_total(read_flp, p, p.read_bytes())

    def test_the_generated_vector_ceiling_names_the_count_and_the_size(self,
                                                                      tmp_path):
        from uacpy.io.oalib_reader import read_flp
        p = tmp_path / 'bomb.flp'
        p.write_text("'t'\n'RA'\n9\n999999999\n0.0 100.0 /\n")
        from uacpy.core.exceptions import FileFormatError
        with pytest.raises(FileFormatError, match=r'999999999 generated'):
            read_flp(p)

    def test_the_largest_deck_the_toolbox_ships_expands(self, tmp_path):
        """The bound must not clip a legal deck.

        ``tests/Noise/ATOC/aet_VLA_C.flp:6`` is the largest generated vector
        in any deck the Acoustics Toolbox ships — ``10001`` then
        ``0.0 500.0 /`` — three orders of magnitude below the ceiling.
        """
        from uacpy.io._fortran_records import read_vector
        p = tmp_path / 'v.txt'
        p.write_text('10001\n0.0 500.0 /\n')
        with p.open() as fh:
            x, nx = read_vector(fh)
        assert nx == 10001 and x.size == 10001
        assert x[0] == 0.0 and x[-1] == 500.0


class TestTypedFormatErrorWrapsParseErrorsOnly:
    """The ``typed_format_error`` conversion set is deliberately narrow
    (docs/guide/io.md §8): ``AttributeError`` / ``TypeError`` / ``NameError``
    raised inside a reader signal a uacpy defect, not a bad file, so they
    surface with their original type — never dressed as ``FileFormatError``.
    Pinned on synthetic decorated readers, the same registration every real
    reader in ``uacpy.io`` uses."""

    def test_code_bugs_surface_unwrapped(self, tmp_path):
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io._fortran_records import typed_format_error

        p = tmp_path / 'wellformed.dat'
        p.write_text('3\n0.0 100.0\n')
        for bug_type in (AttributeError, TypeError, NameError):
            @typed_format_error
            def read_raising_a_code_defect(path, _bug=bug_type):
                path.read_text()
                raise _bug(f'synthetic reader defect: {_bug.__name__}')

            with pytest.raises(bug_type) as ei:
                read_raising_a_code_defect(p)
            assert type(ei.value) is bug_type
            assert not isinstance(ei.value, FileFormatError)

    def test_parse_errors_from_the_same_reader_stay_wrapped(self, tmp_path):
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io._fortran_records import typed_format_error

        p = tmp_path / 'wellformed.dat'
        p.write_text('3\n0.0 100.0\n')

        @typed_format_error
        def read_with_parse_error(path):
            path.read_text()
            raise ValueError('invalid literal')

        with pytest.raises(FileFormatError, match='could not parse') as ei:
            read_with_parse_error(p)
        assert isinstance(ei.value.__cause__, ValueError)


@pytest.mark.requires_binary
class TestBinaryReaderTotality:
    """Binary readers on truncated / bit-flipped copies of REAL model
    outputs: typed errors or valid data only. One tiny run per engine
    produces the seed files; corruption points are deterministic. Explored
    over ~12k random truncations/flips/int-stomps with zero escapes."""

    @pytest.fixture(scope='class')
    def real_outputs(self, tmp_path_factory):
        import uacpy
        from uacpy import Environment, Receiver, Source
        env = Environment(name='fuzz-seed', bathymetry=100.0, ssp=1500.0)
        src = Source(depths=25.0, frequencies=100.0)
        rcv = Receiver(depths=np.linspace(5.0, 95.0, 4),
                       ranges=np.linspace(200.0, 2000.0, 5))
        out = {}
        for name, cls, kw in [('kraken', uacpy.Kraken, {}),
                              ('scooter', uacpy.Scooter, {}),
                              ('ramgeo', uacpy.RAM, {'backend': 'ramgeo'})]:
            wd = tmp_path_factory.mktemp(name)
            cls(work_dir=wd, cleanup=False, timeout=300, **kw).run(
                env, src, rcv)
            out[name] = wd
        find = lambda wd, pat: next(iter(sorted(wd.rglob(pat))))
        return {
            'shd': find(out['kraken'], '*.shd'),
            'mod': find(out['kraken'], '*.mod'),
            'grn': find(out['scooter'], '*.grn'),
            'tlgrid': find(out['ramgeo'], 'tl.grid'),
            'pcomplex': find(out['ramgeo'], 'pcomplex.bin'),
        }

    @staticmethod
    def _calls():
        from uacpy.io.grn_reader import read_grn_file
        from uacpy.io.modes_reader import _read_modes_payload
        from uacpy.io.oalib_reader import read_shd_bin
        from uacpy.io.ramsurf_reader import read_pcomplex_grid, read_tl_grid
        ram_kw = dict(dr=25.0, range_decimation=1, dz=1.0, depth_decimation=2)
        return {
            'shd': lambda p: read_shd_bin(str(p)),
            'mod': lambda p: _read_modes_payload(str(p), frequency=100.0),
            'grn': read_grn_file,
            'tlgrid': lambda p: read_tl_grid(p, **ram_kw),
            'pcomplex': lambda p: read_pcomplex_grid(p, **ram_kw),
        }

    def test_real_seeds_parse(self, real_outputs):
        for tag, call in self._calls().items():
            call(real_outputs[tag])   # must not raise

    def test_truncations(self, real_outputs, tmp_path):
        """Deterministic truncation points spanning header, first record
        and mid-data of each format."""
        for tag, call in self._calls().items():
            data = real_outputs[tag].read_bytes()
            n = len(data)
            p = tmp_path / f't.{tag}'
            for cut in (0, 1, 3, 4, 7, 11, n // 16, n // 4, n // 2,
                        3 * n // 4, n - 3, n - 1):
                _assert_total(call, p, data[:cut])

    def test_bit_flips_and_count_stomps(self, real_outputs, tmp_path):
        for tag, call in self._calls().items():
            data = real_outputs[tag].read_bytes()
            n = len(data)
            p = tmp_path / f'b.{tag}'
            for pos, mask in ((5, 0x80), (n // 3, 0x01), (n - 2, 0x10)):
                b = bytearray(data)
                b[pos] ^= mask
                _assert_total(call, p, bytes(b))
            # Hostile header counts: the readers bound every allocation by
            # the file size (_bound_counts), so a stomped int32 must give a
            # typed error, not a multi-GB allocation.
            for pos, val in ((0, 2 ** 31 - 1), (8, 999999999), (12, -1)):
                b = bytearray(data)
                b[pos:pos + 4] = int(val).to_bytes(4, 'little', signed=True)
                _assert_total(call, p, bytes(b))


# ─────────────────────────────────────────────────────────────────────────────
# io/_fortran_records.py — record framing and list-directed parsing boundaries
# ─────────────────────────────────────────────────────────────────────────────


class TestBoundCountsBoundary:
    """``_bound_counts`` rejects header counts whose *product* exceeds
    ``file_size // min_item_bytes`` — a product exactly equal to it is the
    densest legal file and must pass."""

    def test_product_exactly_at_capacity_is_accepted(self):
        from uacpy.io._fortran_records import _bound_counts
        # 64 bytes at 8 bytes/item -> at most 8 items; 2 x 4 = 8 exactly.
        _bound_counts('f.bin', 64, 8, n_rcv=2, n_freq=4)

    def test_product_one_past_capacity_is_rejected(self):
        from uacpy.io._fortran_records import _bound_counts
        with pytest.raises(FileFormatError, match="implausible"):
            _bound_counts('f.bin', 64, 8, n_rcv=3, n_freq=3)


class TestTakeTokensExhaustsTheStream:
    """A read of exactly the remaining tokens is satisfiable; only asking
    for one more is a truncation."""

    def test_consuming_the_whole_stream_succeeds(self):
        from uacpy.io._fortran_records import take_tokens
        vals, cursor = take_tokens(['1.0', '2.0'], 0, 2, 'amps', 'x.rts')
        assert vals == ['1.0', '2.0'] and cursor == 2

    def test_one_past_the_stream_raises(self):
        from uacpy.io._fortran_records import take_tokens
        with pytest.raises(FileFormatError, match="token stream ended"):
            take_tokens(['1.0', '2.0'], 0, 3, 'amps', 'x.rts')


class TestStripFortranQuotes:
    """AT writes titles as ``'…'`` character literals, often with trailing
    annotation; the quoted content — including an empty title — comes back
    bare."""

    def test_quoted_title_with_trailing_comment(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("'PEKERIS' ! title\n") == 'PEKERIS'

    def test_empty_quoted_string_is_empty(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("''\n") == ''


class TestFortranRecordFraming:
    """Record-marker edge cases of ``read_fortran_record``: the zero-length
    record a Fortran WRITE with an empty I/O list produces, and both sides
    of the 2**28-byte sanity cap."""

    def test_zero_length_record_is_valid(self):
        import struct
        from uacpy.io._fortran_records import read_fortran_record
        f = _io.BytesIO(struct.pack('<i', 0) + struct.pack('<i', 0))
        assert read_fortran_record(f, raw=True) == b''

    def test_length_at_the_cap_reads_rather_than_rejects(self):
        import struct
        from uacpy.io._fortran_records import read_fortran_record
        # A marker of exactly 2**28 is within the cap: the reader proceeds
        # and then reports the truncated payload, not an unreasonable length.
        f = _io.BytesIO(struct.pack('<i', 1 << 28) + b'xyz')
        with pytest.raises(FileFormatError, match="Short read"):
            read_fortran_record(f, raw=True)

    def test_length_past_the_cap_is_rejected_before_reading(self):
        import struct
        from uacpy.io._fortran_records import read_fortran_record
        f = _io.BytesIO(struct.pack('<i', (1 << 28) + 1) + b'xyz')
        with pytest.raises(FileFormatError, match="Unreasonable"):
            read_fortran_record(f, raw=True)


class TestDetectEndianResolution:
    """``detect_endian`` picks the byte order whose record marker is a
    plausible length, preferring little-endian on a tie (the CI-validated
    order), rejecting markers implausible both ways at the 2**28 cap, and
    warning only for big-endian files."""

    def test_marker_implausible_both_ways_raises(self):
        from uacpy.io._fortran_records import detect_endian
        # little: 0x10000080 >= 2**28; big: 0x80000010 < 0 — no valid order.
        with pytest.raises(FileFormatError, match="cannot resolve"):
            detect_endian(b'\x80\x00\x00\x10')

    def test_a_probe_shorter_than_one_marker_is_refused(self):
        from uacpy.io._fortran_records import detect_endian
        with pytest.raises(FileFormatError, match='need 4 bytes'):
            detect_endian(b'\x00\x01\x02')

    def test_palindromic_marker_prefers_little_endian(self):
        from uacpy.io._fortran_records import detect_endian
        # Reads as 65792 in both orders; the documented tie-break is '<'.
        assert detect_endian(b'\x00\x01\x01\x00') == '<'

    def test_warns_for_big_endian_only(self):
        import struct
        import warnings as _w
        import uacpy.io._fortran_records as fh
        emitted = fh._ENDIAN_WARN_EMITTED
        try:
            fh._ENDIAN_WARN_EMITTED = False
            with _w.catch_warnings():
                _w.simplefilter('error', UserWarning)
                assert fh.detect_endian(struct.pack('<i', 128)) == '<'
            fh._ENDIAN_WARN_EMITTED = False
            with pytest.warns(UserWarning, match="big-endian"):
                assert fh.detect_endian(struct.pack('>i', 128)) == '>'
        finally:
            fh._ENDIAN_WARN_EMITTED = emitted


class TestReadVectorGeneratesAtMinimumLength:
    """SubTab's two-value (equally spaced) branch generates for every
    Nx >= 3 — including Nx = 3 itself, the shortest generatable vector."""

    def test_two_value_shorthand_at_nx_3(self):
        from uacpy.io._fortran_records import read_vector
        x, nx = read_vector(_io.StringIO("3\n0 100 /\n"))
        assert nx == 3
        np.testing.assert_allclose(x, [0.0, 50.0, 100.0])


# ─────────────────────────────────────────────────────────────────────────────
# io/_fortran_records.py — endian probe values, raw records, SubTab replicate
# ─────────────────────────────────────────────────────────────────────────────


class TestBoundCountsUnitItemBytes:
    """``min_item_bytes=1`` means one byte per item — the capacity is the
    file size itself, not half of it."""

    def test_byte_sized_items_fill_the_file(self):
        from uacpy.io._fortran_records import _bound_counts
        _bound_counts('f.bin', 64, 1, n=64)


class TestDetectEndianUnitMarkers:
    """A record marker of exactly 1 is a plausible length on the side that
    reads it as 1 — not on the side that reads it as 16777216-and-warns."""

    def test_little_endian_one_is_little(self):
        import struct
        from uacpy.io._fortran_records import detect_endian
        assert detect_endian(struct.pack('<i', 1)) == '<'

    def test_big_endian_one_is_big(self):
        import struct
        import uacpy.io._fortran_records as fh
        emitted = fh._ENDIAN_WARN_EMITTED
        try:
            fh._ENDIAN_WARN_EMITTED = False
            with pytest.warns(UserWarning, match="big-endian"):
                assert fh.detect_endian(struct.pack('>i', 1)) == '>'
        finally:
            fh._ENDIAN_WARN_EMITTED = emitted


class TestDirectAccessByteOrderIsConfirmedByTheHeader:
    """A direct-access record length that reads plausibly both ways —
    65536 words little-endian is ``00 00 01 00``, 256 big-endian — is
    settled by the header's counts: the order under which they lie in
    ``1..file_size`` is kept, in either byte order; with no counts to
    consult the smaller reading still wins."""

    WORDS = 65536

    def _file(self, tmp_path, order):
        # Record 1: the word count; record 3 (byte 2 * 4 * WORDS): seven
        # counts, as a .shd header holds them.
        rec = 4 * self.WORDS
        data = bytearray(3 * rec)
        data[0:4] = struct.pack(order + 'i', self.WORDS)
        data[2 * rec:2 * rec + 28] = struct.pack(order + '7i',
                                                 1, 1, 1, 1, 1, 2, 3)
        path = tmp_path / f'header{"LE" if order == "<" else "BE"}.bin'
        path.write_bytes(bytes(data))
        return path

    @staticmethod
    def _counts(daf):
        daf.seek(2)
        return [daf.integer() for _ in range(7)]

    @pytest.mark.parametrize('order', ['<', '>'])
    def test_the_order_whose_counts_fit_is_kept(self, tmp_path, order):
        import uacpy.io._fortran_records as fh
        emitted = fh._ENDIAN_WARN_EMITTED
        try:
            fh._ENDIAN_WARN_EMITTED = True
            with open(self._file(tmp_path, order), 'rb') as fid:
                daf = fh.DirectAccessFile(fid, 'test',
                                          header_counts=self._counts)
                assert daf.endian == order
                assert daf.record_words == self.WORDS
        finally:
            fh._ENDIAN_WARN_EMITTED = emitted

    def test_without_counts_the_smaller_reading_wins(self, tmp_path):
        import uacpy.io._fortran_records as fh
        emitted = fh._ENDIAN_WARN_EMITTED
        try:
            fh._ENDIAN_WARN_EMITTED = True
            with open(self._file(tmp_path, '<'), 'rb') as fid:
                daf = fh.DirectAccessFile(fid, 'test')
                assert (daf.endian, daf.record_words) == ('>', 256)
        finally:
            fh._ENDIAN_WARN_EMITTED = emitted


class TestEndianWarningFiresOnce:
    """The big-endian warning is emitted once per process, then latched."""

    def test_second_detect_is_silent(self):
        import struct
        import warnings as _w
        import uacpy.io._fortran_records as fh
        emitted = fh._ENDIAN_WARN_EMITTED
        try:
            fh._ENDIAN_WARN_EMITTED = False
            with pytest.warns(UserWarning, match="big-endian"):
                fh.detect_endian(struct.pack('>i', 128))
            with _w.catch_warnings():
                _w.simplefilter('error', UserWarning)
                fh.detect_endian(struct.pack('>i', 128))
        finally:
            fh._ENDIAN_WARN_EMITTED = emitted


class TestRawRecordIgnoresFmt:
    """``raw=True`` returns the payload bytes even when a ``fmt`` is also
    given."""

    def test_raw_with_fmt_returns_bytes(self):
        import struct
        from uacpy.io._fortran_records import read_fortran_record
        payload = struct.pack('<i', 7)
        f = _io.BytesIO(struct.pack('<i', 4) + payload + struct.pack('<i', 4))
        assert read_fortran_record(f, fmt='i', raw=True) == payload


class TestReadVectorReplicateBranch:
    """SubTab's replicate branch: one value with ``/`` at Nx >= 3 fills
    the vector with that value — including at Nx = 3 exactly."""

    def test_single_value_replicates_at_nx_3(self):
        from uacpy.io._fortran_records import read_vector
        x, nx = read_vector(_io.StringIO("3\n5.0 /\n"))
        assert nx == 3
        np.testing.assert_allclose(x, [5.0, 5.0, 5.0])


class TestReadVectorRefusesANonPositiveCount:
    """``Nx <= 0`` is refused, as AT's ``ReadVector`` stops on it."""

    @pytest.mark.parametrize('count', ['0', '-3'])
    def test_a_non_positive_count_is_refused_as_readvector_refuses_it(
            self, count, tmp_path):
        """ReadVector stops on Nx <= 0 ('Number of … must be positive',
        misc/SourceReceiverPositions.f90:212), so the reader refuses it
        rather than return an empty axis; a count of one reads."""
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io._fortran_records import read_vector
        p = tmp_path / 'v.txt'
        p.write_text(f'{count}\n100.0 /\n')
        with p.open() as fh, pytest.raises(
                FileFormatError, match=f'the source depth count is {count}'):
            read_vector(fh, 'source depth')
        p.write_text('1\n100.0 /\n')
        with p.open() as fh:
            x, nx = read_vector(fh)
        assert nx == 1 and x.tolist() == [100.0]

    @pytest.mark.parametrize('deck, vector', [
        ("'t'\n'RA'\n9\n0\n", 'profile ranges'),
        ("'t'\n'RA'\n9\n1\n0.0 /\n0\n", 'receiver ranges'),
        ("'t'\n'RA'\n9\n1\n0.0 /\n1\n1.0 /\n0\n", 'source depths'),
        ("'t'\n'RA'\n9\n1\n0.0 /\n1\n1.0 /\n1\n50.0 /\n0\n",
         'receiver depths'),
        ("'t'\n'RA'\n9\n1\n0.0 /\n1\n1.0 /\n1\n50.0 /\n1\n50.0 /\n0\n",
         'receiver range offsets')])
    def test_read_flp_names_the_vector_as_field_exe_names_it(
            self, deck, vector, tmp_path):
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io.oalib_reader import read_flp
        p = tmp_path / 'f.flp'
        p.write_text(deck)
        with pytest.raises(FileFormatError,
                           match=f'the {vector} count is 0; ReadVector'):
            read_flp(p)

    def test_a_3d_boundary_states_bellhop3ds_own_reading_of_the_count(
            self, tmp_path):
        """BELLHOP3D reads the 3-D grid's counts itself, unchecked
        (bdry3DMod.f90:261, :276), not through ReadVector."""
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io.bathy_io import read_boundary_3d
        p = tmp_path / 'g.bty'
        p.write_text("'R'\n0\n0.0 1.0 /\n")
        with pytest.raises(FileFormatError,
                           match='the x boundary point count is 0') as err:
            read_boundary_3d(p)
        text = str(err.value)
        assert 'bdry3DMod.f90:261' in text and 'ReadVector' not in text


class TestReadVectorFortranSemantics:
    """``read_vector`` mirrors AT's ``ReadVector`` + ``SubTab``
    (SourceReceiverPositions.f90:221, subtabulate.f90)."""

    @staticmethod
    def _read(text):
        import io as _io
        from uacpy.io._fortran_records import read_vector
        return read_vector(_io.StringIO(text))

    def test_explicit_vector_wrapped_across_records(self):
        """A list-directed READ continues across records until Nx values are
        consumed; Fortran-written files wrap at the runtime column width."""
        x, nx = self._read("5\n10.0 20.0 30.0\n40.0 50.0\n")
        assert nx == 5
        assert np.allclose(x, [10.0, 20.0, 30.0, 40.0, 50.0])

    def test_replicate_idiom_does_not_warn(self):
        """``write_fieldflp`` emits ``N`` / ``0.0 /`` for the Rro block."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            x, nx = self._read("9\n0.0 /\n")
        assert nx == 9 and np.allclose(x, np.zeros(9))

    def test_two_value_shorthand_is_equally_spaced(self):
        x, _ = self._read("5\n0 1000 /\n")
        assert np.allclose(x, [0.0, 250.0, 500.0, 750.0, 1000.0])

    def test_truncated_record_raises_fileformaterror(self):
        from uacpy.core.exceptions import FileFormatError
        with pytest.raises(
                FileFormatError,
                match='expected 5 values but the file ended after 2'):
            self._read("5\n10 20\n")

    def test_ungeneratable_slash_record_raises_fileformaterror(self):
        """3 values before the '/' — SubTab does not generate for this, and AT
        leaves x(4:Nx) uninitialised."""
        from uacpy.core.exceptions import FileFormatError
        with pytest.raises(FileFormatError,
                           match="record was terminated by '/'"):
            self._read("5\n10 20 30 /\n")

    @pytest.mark.parametrize('text', [
        "1\n/\n",        # Nx=1, no value: AT leaves x(1) uninitialised
        "2\n10 /\n",     # Nx=2, one value: x(2) stays at the -999.9 pre-fill
        "2\n/\n",        # Nx=2, no values
        "5\n/\n",        # Nx>=3, no values: x(1) uninitialised, no SubTab
    ])
    def test_underfull_slash_record_raises_fileformaterror(self, text):
        """SubTab generates only for Nx >= 3 with 1 or 2 values given
        (subtabulate.f90:3-5,24-28); every other slash-terminated shortfall
        leaves AT slots at the -999.9 pre-fill or uninitialised, so no value
        may be fabricated for it."""
        from uacpy.core.exceptions import FileFormatError
        with pytest.raises(FileFormatError,
                           match="record was terminated by '/'"):
            self._read(text)


class TestReadVectorRepeatCounts:
    """``r*c`` is ``r`` copies of the constant ``c`` to a list-directed
    READ, so an AT vector record may carry it; the expansion is bounded
    by its own ceiling, since a repeat count breaks the
    file-size-to-item-count relation the way SubTab's generated vectors
    do."""

    @staticmethod
    def _read(text):
        import io as _io
        from uacpy.io._fortran_records import read_vector
        return read_vector(_io.StringIO(text))

    def test_repeat_counts_expand_in_a_vector_record(self):
        x, nx = self._read("5\n2*0.0 3*1.5\n")
        assert nx == 5
        assert np.allclose(x, [0.0, 0.0, 1.5, 1.5, 1.5])

    def test_a_repeat_count_at_the_ceiling_expands_lazily(self):
        from uacpy.io._fortran_records import (
            _MAX_REPEAT_EXPANSION, expand_repeat_counts)
        first = next(expand_repeat_counts([f"{_MAX_REPEAT_EXPANSION}*0.25"]))
        assert first == "0.25"

    def test_a_repeat_count_over_the_ceiling_is_a_typed_error(self):
        from uacpy.core.exceptions import FileFormatError
        from uacpy.io._fortran_records import (
            _MAX_REPEAT_EXPANSION, expand_repeat_counts)
        with pytest.raises(FileFormatError,
                           match="ceiling on one record's repeat groups"):
            next(expand_repeat_counts(
                [f"{_MAX_REPEAT_EXPANSION + 1}*0.25"]))


class TestSplitFortranTokensKeepsLiteralsWhole:
    """``split_fortran_tokens`` is ``str.split`` for a list-directed record.

    A list-directed READ takes a whole delimited literal as ONE value, so a
    CHARACTER item may hold blanks. ``field3d.f90:192`` reads a mode-file
    name that way. Whitespace splitting truncated such a name to its first
    word and silently discarded the tail.
    """

    @staticmethod
    def _split(line):
        from uacpy.io._fortran_records import split_fortran_tokens
        return split_fortran_tokens(line)

    def test_a_quoted_item_holding_blanks_is_one_token(self):
        assert self._split("0.0 1.0 'my modes'") == ["0.0", "1.0",
                                                     "'my modes'"]

    def test_a_doubled_delimiter_does_not_end_the_literal(self):
        assert self._split("1.0 'a''b' z") == ["1.0", "'a''b'", "z"]

    def test_double_quotes_delimit_too(self):
        assert self._split('1.0 "d q" 2.0') == ["1.0", '"d q"', "2.0"]

    def test_commas_and_tabs_separate_items(self):
        assert self._split("1.0,\t2.0 ,3.0") == ["1.0", "2.0", "3.0"]

    def test_delimiters_are_kept_so_numeric_items_are_unchanged(self):
        """Items keep their quotes: that is what lets a caller tell a
        literal from a bare word, and what keeps ``expand_repeat_counts``
        and ``fortran_float`` seeing exactly what ``str.split`` gave
        them for every non-CHARACTER item."""
        assert self._split("3*1.0 2.0") == ["3*1.0", "2.0"]

    def test_an_unterminated_literal_runs_to_the_end_of_the_record(self):
        assert self._split("0.0 'unterminated") == ["0.0", "'unterminated"]

    def test_a_blank_record_yields_no_tokens(self):
        assert self._split("   \n") == []

    def test_the_result_undelimits_through_strip_fortran_quotes(self):
        """The two helpers compose: split into items, then undelimit the
        CHARACTER one, honouring the doubled-quote escape."""
        from uacpy.io._fortran_records import strip_fortran_quotes
        tokens = self._split("0.0 1.0 'It''s a mode file'")
        assert strip_fortran_quotes(tokens[2]) == "It's a mode file"


class TestStripFortranQuotesDecodesDoubledApostrophes:

    def test_doubled_apostrophe_reads_as_one_apostrophe(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("'It''s a title'") == "It's a title"

    def test_doubled_apostrophe_does_not_end_the_literal(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("'a''b' ! comment") == "a'b"

    def test_literal_holding_only_an_escaped_apostrophe(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("''''") == "'"

    def test_empty_literal_returns_empty_string(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("''") == ''

    def test_plain_literal_returns_its_contents(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("'CVW'  ! options") == 'CVW'

    def test_unquoted_line_falls_back_to_comment_stripping(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes('CVW ! options') == 'CVW'

    @pytest.mark.parametrize('line, text', [
        ('"PEKERIS" ! title', 'PEKERIS'),
        ('"say ""hi"""', 'say "hi"'),
        ('"It\'s"', "It's"),
        ("'a \"quoted\" word'", 'a "quoted" word')])
    def test_a_double_quoted_literal_reads_as_a_list_directed_read_does(
            self, line, text):
        # A list-directed READ takes "…" as it takes '…' (the token splitter
        # already does); the other kind of quote inside is plain text.
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes(line) == text

    def test_unclosed_literal_falls_back_to_comment_stripping(self):
        from uacpy.io._fortran_records import strip_fortran_quotes
        assert strip_fortran_quotes("'unclosed") == "'unclosed"
