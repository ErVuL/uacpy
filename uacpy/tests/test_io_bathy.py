"""The bathymetry and altimetry files (``uacpy.io.bathy_io``)."""

import numpy as np
import pytest
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.environment import Bottom


class TestBathyIOTypedErrors:
    """``bathy_io``'s failure typing: a malformed file is a parse error, a bad
    user-supplied interpolation code is a configuration error."""

    def test_malformed_bty_row_raises_fileformaterror(self, tmp_path):
        from uacpy.io.bathy_io import read_bathymetry
        from uacpy.core.exceptions import FileFormatError
        bad = tmp_path / 'bad.bty'
        bad.write_text("'L'\n2\n0.0 100.0\nqqq qqq\n")
        with pytest.raises(FileFormatError, match='could not parse'):
            read_bathymetry(str(bad))

    @pytest.mark.parametrize('writer', ['bty', 'bty_long', 'ati'])
    def test_bad_interp_type_raises_configurationerror(self, tmp_path, writer):
        from uacpy.core.bottom import Bottom
        from uacpy.io.bathy_io import (
            write_bty_file, write_bty_long_format, write_ati_file)
        pairs = np.array([[0.0, 100.0], [1000.0, 120.0]])
        path = tmp_path / 'x.bty'
        with pytest.raises(ConfigurationError,
                           match='Invalid interpolation type'):
            if writer == 'bty':
                write_bty_file(path, pairs, interp_type='bogus')
            elif writer == 'ati':
                write_ati_file(path, pairs, interp_type='bogus')
            else:
                rd = Bottom.from_halfspaces(
                    np.array([0.0, 1000.0]),
                    sound_speed=np.array([1600.0, 1700.0]),
                    density=np.array([1.7, 1.9]),
                    attenuation=np.array([0.4, 0.6]))
                write_bty_long_format(path, pairs, rd, interp_type='bogus')

    @pytest.mark.parametrize('writer', ['bty', 'ati'])
    @pytest.mark.parametrize('given, letter', [
        ('curvilinear', 'C'), ('linear', 'L'), ('Curvilinear', 'C'),
        ('C', 'C'), ('l', 'L')])
    def test_the_interpolation_name_writes_its_letter(self, tmp_path, writer,
                                                      given, letter):
        """The names the models take (GEOMETRY_INTERP_CODES) are accepted
        as well as the deck letters."""
        from uacpy.io.bathy_io import (
            read_altimetry, read_bathymetry, write_ati_file, write_bty_file)
        pairs = np.array([[0.0, 100.0], [1000.0, 120.0]])
        path = tmp_path / f'x.{writer}'
        write, read = ((write_bty_file, read_bathymetry) if writer == 'bty'
                       else (write_ati_file, read_altimetry))
        write(path, pairs, interp_type=given)
        assert read(path).interpolation == letter

    def test_long_format_bty_round_trips_geoacoustics(self, tmp_path):
        from uacpy.core.bottom import Bottom
        from uacpy.io.bathy_io import write_bty_long_format, read_bathymetry
        bathy = np.array([[0.0, 100.0], [5000.0, 150.0], [10000.0, 120.0]])
        rd = Bottom.from_halfspaces(
            np.array([0.0, 10000.0]),
            sound_speed=np.array([1600.0, 1700.0]),
            density=np.array([1.7, 1.9]),
            attenuation=np.array([0.4, 0.6]))
        path = tmp_path / 'long.bty'
        write_bty_long_format(path, bathy, rd, interp_type='L')
        bty = read_bathymetry(path)
        assert bty.interpolation == 'L'
        assert bty.is_long_format, "long format must return the geoacoustics"
        # Rows: the bathymetry nodes plus the switch midway between the two
        # bottom nodes (here coinciding with the 5 km bathymetry node). The
        # seabed steps there: the first column up to the switch row, the
        # second from it — nothing blended.
        assert np.allclose(bty.ranges, [0.0, 5000.0, 10000.0])
        assert np.allclose(bty.depths, [100.0, 150.0, 120.0])
        assert np.allclose(bty.sound_speed, [1600.0, 1700.0, 1700.0])
        assert np.allclose(bty.density, [1.7, 1.9, 1.9])
        assert np.allclose(bty.attenuation, [0.4, 0.6, 0.6])


class TestAltimetryLongFormat:
    """``ReadATI`` accepts the same long format as ``ReadBTY``
    (``bdryMod.f90:80-110``), so ``read_altimetry`` must not truncate a
    ``TYPE(2:2) == 'L'`` ``.ati`` to two columns."""

    LONG_ATI = (
        "'LL'\n3\n"
        "0.000000 0.000000 3500.000 1800.000 0.900 0.100000 0.200000\n"
        "2.500000 2.000000 3400.000 1750.000 0.910 0.110000 0.210000\n"
        "5.000000 0.000000 3300.000 1700.000 0.920 0.120000 0.220000\n"
    )

    def test_long_format_returns_the_geoacoustic_rows(self, tmp_path):
        from uacpy.io.bathy_io import read_altimetry
        p = tmp_path / 'ice.ati'
        p.write_text(self.LONG_ATI)
        ati = read_altimetry(p)
        assert ati.interpolation == 'L'
        assert ati.ranges.shape == (3,)
        assert np.allclose(ati.ranges, [0.0, 2500.0, 5000.0]), "km -> m"
        assert np.allclose(ati.sound_speed, [3500.0, 3400.0, 3300.0])
        assert np.allclose(ati.shear_speed, [1800.0, 1750.0, 1700.0])
        assert np.allclose(ati.density, [0.9, 0.91, 0.92])
        assert np.allclose(ati.shear_attenuation, [0.2, 0.21, 0.22])

    def test_the_repr_states_no_unit_for_the_attenuations(self, tmp_path):
        """The attenuations are in whatever unit the env deck's TopOpt(3)
        names, which the file does not record: the repr labels the speeds
        and the density, never the attenuations as dB/λ."""
        from uacpy.io.bathy_io import read_altimetry
        p = tmp_path / 'ice.ati'
        p.write_text(self.LONG_ATI)
        text = repr(read_altimetry(p))
        assert 'm/s' in text and 'dB/λ' not in text

    def test_short_format_yields_two_rows(self, tmp_path):
        from uacpy.io.bathy_io import read_altimetry, write_ati_file
        pairs = np.array([[0.0, 0.0], [2500.0, 2.0], [5000.0, 0.0]])
        p = tmp_path / 'flat.ati'
        write_ati_file(p, pairs, interp_type='C')
        ati = read_altimetry(p)
        assert ati.interpolation == 'C'
        assert not ati.is_long_format and ati.density is None
        assert np.allclose(ati.ranges, pairs[:, 0])
        assert np.allclose(ati.depths, pairs[:, 1])

    def test_truncated_long_row_raises_fileformaterror(self, tmp_path):
        """A long row may wrap across lines (one list-directed READ per
        point), so the typed error fires only when the file ends short of
        the row's 7 values."""
        from uacpy.io.bathy_io import read_altimetry
        from uacpy.core.exceptions import FileFormatError
        p = tmp_path / 'bad.ati'
        p.write_text("'LL'\n1\n0.0 0.0 3500.0\n")
        with pytest.raises(FileFormatError, match='file ended'):
            read_altimetry(p)

    def test_unknown_interp_type_raises_fileformaterror(self, tmp_path):
        from uacpy.io.bathy_io import read_altimetry
        from uacpy.core.exceptions import FileFormatError
        p = tmp_path / 'bad.ati'
        p.write_text("'ZS'\n1\n0.0 0.0\n")
        with pytest.raises(FileFormatError, match='altimetry type'):
            read_altimetry(p)


class TestATableBuildsOnlyTheCarrierItCanHold:
    """``read_bathymetry`` / ``read_altimetry`` keep every file Bellhop reads;
    ``to_bathymetry`` / ``to_altimetry`` refuse, naming the file, whatever
    the carrier cannot hold — never a silent approximation."""

    @staticmethod
    def _bty(tmp_path, body, name='t.bty'):
        p = tmp_path / name
        p.write_text(body)
        return p

    def test_a_linear_table_builds_the_carrier(self, tmp_path):
        from uacpy.core.bathymetry import Bathymetry
        from uacpy.io.bathy_io import read_bathymetry
        p = self._bty(tmp_path, "'L'\n2\n0.0 100.0\n1.0 150.0\n")
        bathy = read_bathymetry(p).to_bathymetry()
        assert type(bathy) is Bathymetry
        assert bathy.ranges.tolist() == [0.0, 1000.0]
        assert bathy.depths.tolist() == [100.0, 150.0]

    def test_curvilinear_interpolation_is_refused_by_name(self, tmp_path):
        from uacpy.io.bathy_io import read_bathymetry
        p = self._bty(tmp_path, "'C'\n2\n0.0 100.0\n1.0 150.0\n", 'curvy.bty')
        table = read_bathymetry(p)
        assert table.interpolation == 'C'
        with pytest.raises(ConfigurationError,
                           match=r"curvy\.bty: interpolation 'C'"):
            table.to_bathymetry()

    def test_a_long_format_table_is_refused(self, tmp_path):
        from uacpy.io.bathy_io import read_bathymetry
        p = self._bty(tmp_path, "'LL'\n2\n0.0 100.0 1600 0 1.8 0.5 0\n"
                                "1.0 150.0 1600 0 1.8 0.5 0\n", 'long.bty')
        with pytest.raises(ConfigurationError, match=r'long\.bty is a '
                                                     r'long-format'):
            read_bathymetry(p).to_bathymetry()

    def test_a_negative_range_is_kept_in_the_table_and_refused_by_the_carrier(
            self, tmp_path):
        from uacpy.io.bathy_io import read_bathymetry
        p = self._bty(tmp_path, "'L'\n2\n-1.0 100.0\n1.0 150.0\n", 'neg.bty')
        table = read_bathymetry(p)
        assert table.ranges.tolist() == [-1000.0, 1000.0]
        with pytest.raises(ConfigurationError, match=r'neg\.bty: '):
            table.to_bathymetry()

    def test_an_altimetry_table_is_not_a_bathymetry(self, tmp_path):
        from uacpy.io.bathy_io import read_altimetry
        p = self._bty(tmp_path, "'L'\n2\n0.0 1.0\n1.0 -2.0\n", 's.ati')
        table = read_altimetry(p)
        with pytest.raises(ConfigurationError, match='altimetry table'):
            table.to_bathymetry()
        alt = table.to_altimetry()
        # The file is positive down; the carrier's heights are positive up.
        assert alt.heights.tolist() == [-1.0, 2.0]

    def test_an_altimetry_carrier_writes_its_crests_as_crests(self, tmp_path):
        """An Altimetry is positive up and the .ati positive down, so
        write_ati_file negates a carrier's heights: a 2 m crest is written
        as -2 (above MSL on Bellhop's z axis) and reads back as +2."""
        from uacpy.core.altimetry import Altimetry
        from uacpy.io.bathy_io import read_altimetry, write_ati_file
        alt = Altimetry(ranges=[0.0, 1000.0, 2000.0], heights=[0.0, 2.0, 0.0])
        p = tmp_path / 'crest.ati'
        write_ati_file(p, alt)
        assert p.read_text().splitlines()[3].split() == ['1.000000',
                                                         '-2.000000']
        back = read_altimetry(p).to_altimetry()
        np.testing.assert_array_equal(back.heights, [0.0, 2.0, 0.0])
        np.testing.assert_array_equal(alt.heights, [0.0, 2.0, 0.0])

    def test_the_table_is_one_row_per_point(self, tmp_path):
        pytest.importorskip('pandas')
        from uacpy.io.bathy_io import read_bathymetry
        p = self._bty(tmp_path, "'L'\n2\n0.0 100.0\n1.0 150.0\n")
        frame = read_bathymetry(p).to_dataframe()
        assert list(frame.columns) == ['range', 'depth']
        assert frame['depth'].tolist() == [100.0, 150.0]


# ── the long-format .bty rows ─────────────────────────────────────────────────

def test_bty_long_format_rows_are_bathymetry_nodes_plus_column_switches(tmp_path):
    """The written rows are the union of the bathymetry nodes and the switch
    midway between the bottom's columns; the switch row carries the next
    column (Bellhop holds a row's geoacoustics to its right), depth is
    interpolated onto every row, and there is no other row."""
    from uacpy.io.bathy_io import write_bty_long_format

    bathy = np.array([[0.0, 100.0],
                      [3_000.0, 130.0],
                      [9_000.0, 200.0]])
    rd_bot = Bottom.from_halfspaces(
        np.array([0.0, 6_000.0]),
        sound_speed=np.array([1600.0, 1800.0]),
        density=np.array([1.5, 1.9]),
        attenuation=np.array([0.3, 0.5]),
        acoustic_type='half-space',
    )
    out = tmp_path / 'test.bty'
    write_bty_long_format(out, bathy, rd_bot)
    lines = [ln.split() for ln in out.read_text().splitlines() if ln.strip()
             and not ln.strip().startswith("'")]
    n_rows = int(lines[0][0])
    rows = [list(map(float, row)) for row in lines[1:1 + n_rows]]
    # Bathymetry nodes 0, 3, 9 km; the one switch (midway 0 -> 6 km) is the
    # 3 km node itself; the 6 km bottom node is not a row.
    assert [r[0] for r in rows] == [0.0, 3.0, 9.0]
    assert n_rows == 3
    by_range = {r[0]: r for r in rows}
    assert by_range[0.0][2] == pytest.approx(1600.0)    # first column
    assert by_range[3.0][2] == pytest.approx(1800.0)    # switch row: next column
    assert by_range[3.0][1] == pytest.approx(130.0)     # depth at its node
    assert by_range[9.0][2] == pytest.approx(1800.0)    # still the second column
