"""Held-out check of the sound-speed continuation on the installed WOA23 grid.

A WOA23 column that ends above the seafloor is continued from the nearby
cells that hold deeper levels (``uacpy.data.sound_speed``,
``_continued_from_deeper_cells``). ``test_data_ssp_deeper_cells.py`` pins
that rule on synthetic grids; here a real deep-water cell plays the short
one. Its own annual column is cut at 175 m, the fetch continues it to
2000 m from its neighbours, and the result is compared with the 43 levels
that were cut away.

The neighbours are tried nearest first from the point, so the cell that
continues a column depends on where the point sits in its own cell. Each
cell is therefore fetched from five positions, its centre and four points
0.3° north or south and 0.2° east or west of it, and every bound is one
that holds at all of them.

What the bounds do not establish. They are distances of several m/s
between neighbouring cells' water, so they pass a continuation that is
1 m/s off throughout, one that searches the outer ring of cells before the
adjacent one, and one whose neighbours' speeds come from the Mackenzie
equation instead of TEOS-10: this is a check that the continuation follows
real water, not a validation of the profile to a fraction of a m/s.

The test reads the offline cache (``data_cache/woa23`` in a checkout, or
``$UACPY_DATA_CACHE``) and is skipped where the annual 1° grids are not
installed. It reads through the ``'local'`` backend only: nothing is
downloaded.
"""

import warnings

import numpy as np
import pytest

from uacpy.core.acoustics.seawater import sound_speed_at_depth
from uacpy.data import _cache
from uacpy.data import sound_speed as ss

#: Depth (m) each column is cut at, a shelf cell's reach, and the depth the
#: fetch is asked to reach.
CUT, REACH = 175.0, 2000.0

#: Where the point sits in its cell, degrees north and east of the centre.
POSITIONS = ((0.0, 0.0), (0.3, 0.2), (0.3, -0.2), (-0.3, 0.2), (-0.3, -0.2))

#: Centres of the twelve 1° cells, each holding water to 2000 m or deeper:
#: quiet basins, a marginal sea, and the fronts where neighbouring cells
#: hold different water.
CELLS = {
    (45.5, -20.5): 'north-east Atlantic',
    (50.5, -15.5): 'Porcupine abyssal plain',
    (39.5, -69.5): 'slope water north of the Gulf Stream',
    (34.5, -74.5): 'Gulf Stream off Cape Hatteras',
    (31.5, 133.5): 'Kuroshio south of Shikoku',
    (32.5, 136.5): 'Kuroshio south of Honshu',
    (-37.5, 20.5): 'Agulhas retroflection',
    (-5.5, -155.5): 'equatorial Pacific',
    (-2.5, 127.5): 'Molucca Sea',
    (35.5, 18.5): 'Ionian Sea',
    (-10.5, 80.5): 'tropical Indian Ocean',
    (70.5, 0.5): 'Norwegian Sea',
}

#: The two cells whose nearest neighbour lies across a front.
FRONT_CELLS = ((34.5, -74.5), (32.5, 136.5))


def _column_of(profile):
    """``(z, c)`` of a single-column profile."""
    z = np.asarray(profile.depths, dtype=float)
    return z, np.asarray(profile.sound_speed, dtype=float).reshape(
        z.size, -1)[:, 0]


@pytest.fixture(scope='module')
def held_out():
    """``(continued, pressure_only)``. ``continued[position][cell]`` is the
    largest absolute error (m/s), over the cell's own levels between 175 m
    and 2000 m, of the column the fetch continues from the neighbours for
    the point at ``position`` in ``cell``. ``pressure_only[cell]`` is that
    error for the same cut column extended along the pressure term alone,
    which no neighbour enters and the position does not change."""
    pytest.importorskip('netCDF4')
    if not all(_cache.is_installed('woa23', f'woa23_decav_{var}00_01.nc')
               for var in 'ts'):
        pytest.skip("the annual 1-degree WOA23 grids are not in the offline "
                    "cache (./install.sh --data woa23, or $UACPY_DATA_CACHE); "
                    "this test downloads nothing")
    from uacpy.data import woa23_local
    read = ss._get_column
    grid = dict(resolution='1.00', decade=ss.DEFAULT_DECADE,
                base_url=ss.DEFAULT_BASE_URL, timeout=1.0, verbose=False)
    continued = {position: {} for position in POSITIONS}
    pressure_only = {}
    try:
        for centre in CELLS:
            cell = ss._grid_index(*centre, '1.00')[:2]
            z, t, s = read('local', 0, *cell, **grid)
            assert z[-1] >= REACH, (centre, z[-1])
            held = (z > CUT) & (z <= REACH)
            assert held.sum() == 43

            def cut_own(source, period, lat_idx, lon_idx, **kwargs):
                column = read(source, period, lat_idx, lon_idx, **kwargs)
                if (lat_idx, lon_idx) != cell:
                    return column
                keep = column[0] <= CUT
                return tuple(axis[keep] for axis in column)

            for position in POSITIONS:
                lat, lon = centre[0] + position[0], centre[1] + position[1]
                assert ss._grid_index(lat, lon, '1.00')[:2] == cell
                own = np.asarray(sound_speed_at_depth(
                    t, s, z, formula='teos10', latitude=lat), dtype=float)

                def error(profile):
                    return float(np.max(np.abs(
                        np.interp(z[held], *_column_of(profile))
                        - own[held])))

                with pytest.MonkeyPatch.context() as patch, \
                        warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    patch.setattr(ss, '_get_column', cut_own)
                    profile = ss._fetch_ssp_backend(
                        (lat, lon), backend='local', reach=REACH)
                    if centre not in pressure_only:
                        short = ss._fetch_ssp_backend(
                            (lat, lon), backend='local')
                        assert short.depths[-1] == CUT
                        pressure_only[centre] = error(
                            ss.extend_ssp_below_data(short, REACH,
                                                     latitude=lat))
                # The fetch read deeper levels from at least one other
                # cell, down to the depth asked for.
                assert len(profile.data_sources) >= 2, (centre, position)
                assert profile.depths[-1] >= REACH, (centre, position)
                continued[position][centre] = error(profile)
    finally:
        woa23_local.close()
        _cache.invalidate_grids()
    return continued, pressure_only


@pytest.mark.parametrize('position', POSITIONS)
def test_on_average_the_continued_column_is_within_a_few_metres_per_second(
        held_out, position):
    """Largest error per cell between 175 m and 2000 m, averaged over the
    twelve cells: 2.03, 2.21, 2.57, 2.16 and 2.50 m/s at the five
    positions, and 1.62 to 2.57 m/s over a 5 x 5 lattice of positions
    within 0.4° of the centres, measured on the 1955-2022 annual 1° grids.
    The bound is 1.25 times the largest of them. A continuation from the
    nearest deeper cell, whatever its water, averages 3.82 and 4.20 m/s at
    the two northern positions and passes this bound at the other three
    (2.07 to 2.77 m/s), where the front cells below tell it."""
    errors = held_out[0][position]
    assert np.mean(list(errors.values())) < 3.2, errors


def test_the_worst_cell_depends_on_where_the_point_sits_in_it(held_out):
    """The largest single error is a property of the position, not of the
    cell alone. In the Agulhas retroflection the cell to the east continues
    the column to 4.72 m/s and the cell to the west to 9.01 m/s, and which
    of the two stands nearer changes within the cell: 9.01 m/s from three
    of the five positions, 4.72 from the other two (4.02 to 9.01 over the
    lattice). The slope water north of the Gulf Stream reads 4.70 m/s from
    every position, the Kuroshio south of Shikoku 1.95 to 4.59, the
    equatorial Pacific 0.56 to 4.51, and no other cell passes 1.8 m/s. The
    bound is 1.2 times the worst position."""
    worst = {position: max(errors.values())
             for position, errors in held_out[0].items()}
    assert max(worst.values()) < 11.0, held_out[0]
    # Both neighbours of the Agulhas cell are met among the positions.
    agulhas = [errors[(-37.5, 20.5)] for errors in held_out[0].values()]
    assert min(agulhas) < 6.0 < max(agulhas), agulhas


@pytest.mark.parametrize('centre', FRONT_CELLS)
def test_across_a_front_the_cell_of_the_same_water_continues_the_column(
        held_out, centre):
    """Off Cape Hatteras and south of Honshu the nearest deeper cell can
    lie on the other side of the front: continued from it the column is
    11.8 and 11.9 m/s off below 175 m from the two northern positions, and
    south of Honshu 6.4 m/s from the two southern ones (only from the
    centre does the nearest cell stay under this bound in both). The cell
    the fetch takes, the nearest whose water agrees with the column's
    deepest levels, leaves 0.78 and 1.27 m/s, from every position."""
    for position, errors in held_out[0].items():
        assert errors[centre] < 4.0, (position, errors[centre])


def test_the_pressure_term_alone_misses_what_the_neighbours_supply(held_out):
    """The same cut columns extended along the pressure term alone, which
    holds the 175 m temperature all the way down, are 42 m/s off on average
    and 64 m/s at worst (4.3 m/s in the Ionian Sea, nearly isothermal below
    175 m): the continued column is the closer one in every cell, from
    every position."""
    continued, pressure_only = held_out
    for position, errors in continued.items():
        for centre, error in errors.items():
            assert error < pressure_only[centre], (position, centre)
    assert np.mean(list(pressure_only.values())) > 20.0, pressure_only
