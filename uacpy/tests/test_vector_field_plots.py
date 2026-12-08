"""The views of a :class:`~uacpy.core.results.VectorField`, drawn as the
books draw these quantities: one level map per part, particle-velocity
vectors at phase snapshots (Fahy, *Sound Intensity*, Fig. 3.11), intensity
vectors and power-flux streamlines over a level map (Fahy Figs 4.13-4.16,
10.15), and a vector sensor's stacked traces beside their hodographs
(Akal & Berkson, *Ocean Seismo-Acoustics*, p.630, Fig. 2). The views name
the axes of a vector in north, east and down, draw the traces in pascals by
the medium the vector records, and draw a specific impedance as magnitude
beside phase."""

import warnings

import matplotlib.collections as mcoll
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import FancyArrowPatch
from matplotlib.quiver import Quiver

import uacpy
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import VectorField
from uacpy.plot import plot_vector_field, plot_vector_traces
from uacpy.tests.test_vector_field import (
    BAND, _BURST, _FS, _SOURCE_DEPTH, _band, _derived, _env_and_ned,
    _on_transect, _spherical, _trace, _traces, _velocity)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _quiver(ax) -> Quiver:
    """The one set of arrows drawn on ``ax``."""
    found = [c for c in ax.collections if isinstance(c, Quiver)]
    assert len(found) == 1, found
    return found[0]


def _arrows(ax):
    """``(range km, depth m, U, V)`` of every arrow drawn on ``ax``, the
    masked (undrawn) ones left out."""
    q = _quiver(ax)
    u, v = np.ma.filled(q.U, np.nan), np.ma.filled(q.V, np.nan)
    keep = np.isfinite(u) & np.isfinite(v)
    return q.X[keep], q.Y[keep], u[keep], v[keep]


def _cells(part, x_km, y):
    """``part``'s values at the cells the arrows at ``(x_km, y)`` sit on."""
    i = np.abs(part.coords['depth'][:, None] - y[None, :]).argmin(axis=0)
    j = np.abs(part.coords['range'][:, None] / 1e3
               - x_km[None, :]).argmin(axis=0)
    return part.data[i, j]


def _on_screen(ax, x, y, u, v):
    """The screen direction ``(dx, dy)`` (pixels, y up) of the arrows at
    ``(x, y)`` whose data direction is ``(u, v)``."""
    start = ax.transData.transform(np.column_stack([x, y]))
    step = 1e-6
    end = ax.transData.transform(np.column_stack([x + step * u,
                                                  y + step * v]))
    return (end - start).T


def _colorbar_labels(fig, panels):
    return [a.get_ylabel() for a in fig.axes if a not in list(panels)]


# ── plot_vector_field ──────────────────────────────────────────────────────

def test_levels_style_draws_one_panel_per_part():
    """Asked for on a velocity section, and what the default style draws of
    a vector that is no section (a range cut over a band)."""
    for vector, style in ((_velocity(), 'levels'),
                          (_band().at(depth=50.0), None)):
        fig, axes = uacpy.plot.plot_vector_field(vector, style=style)
        assert len(axes) == 3
        assert [ax.get_title() for ax in axes] == [
            'Acoustic pressure', 'Radial particle velocity',
            'Vertical (down) particle velocity']
        assert all(ax.collections for ax in axes)
        assert not any(isinstance(c, Quiver) for ax in axes
                       for c in ax.collections)


def test_the_default_style_is_chosen_by_what_the_vector_holds():
    """One default for one thing: ``plot_vector_field(vf)`` draws what
    ``vf.plot()`` draws — the arrows of a velocity section, at one frequency
    or one time sample, and the level maps of any other velocity."""
    snapshot = _band().synthesize_time_series(
        source_waveform=_BURST, sample_rate=_FS).at(time=0.6)
    for vector, arrows in ((_velocity(), True), (snapshot, True),
                           (_velocity().to_sensor_axes(20.0), False),
                           (_band().at(depth=50.0), False)):
        drawn = []
        for draw in (vector.plot,
                     lambda: uacpy.plot.plot_vector_field(vector)):
            fig, axes = draw()
            drawn.append(([a.get_title() for a in axes],
                          [_arrows(a) for a in axes] if arrows else None))
            assert any(isinstance(c, Quiver) for a in axes
                       for c in a.collections) == arrows
            plt.close(fig)
        assert drawn[0][0] == drawn[1][0]
        if arrows:
            for got, want in zip(drawn[0][1][0], drawn[1][1][0]):
                np.testing.assert_array_equal(got, want)


def test_arrows_at_eight_phases_draw_eight_panels():
    """Fahy's eight snapshots, 45° apart: each panel draws
    ``Re(V·exp(iφ))`` at its phase over the velocity level, all on one
    arrow scale and one colour scale."""
    vf = _velocity()
    phases = tuple(range(0, 360, 45))
    fig, axes = uacpy.plot.plot_vector_field(vf, style='arrows',
                                             phase_deg=phases)
    assert len(axes) == 8
    assert [ax.get_title() for ax in axes] == [f'φ = {p}°' for p in phases]
    labels = _colorbar_labels(fig, axes)
    assert len(labels) == 1
    assert labels[0].startswith('Velocity level (dB re 1 nm/s)')
    longest = []
    for phase, ax in zip(phases, axes):
        x, y, u, v = _arrows(ax)
        snapshot = np.exp(1j * np.radians(phase))
        v_r = np.real(_cells(vf.radial, x, y) * snapshot)
        v_z = np.real(_cells(vf.vertical, x, y) * snapshot)
        # The drawn direction is the snapshot's, in the drawn coordinates
        # (range in km, depth in m).
        want = np.arctan2(v_z, v_r / 1e3)
        np.testing.assert_allclose(
            np.angle(np.exp(1j * (np.arctan2(v, u) - want))), 0.0,
            atol=1e-9)
        longest.append(np.hypot(u, v).max())
    # One scale for the eight panels: only the loudest snapshot reaches the
    # full length.
    assert max(longest) == pytest.approx(1.0)
    assert min(longest) < 1.0


def test_velocity_arrows_point_the_way_the_particles_move():
    """At phase 0 the arrows are ``Re(V)``: the vertical component, positive
    down, is drawn down the screen, as depth is."""
    vf = _velocity()
    fig, axes = uacpy.plot.plot_vector_field(vf, style='arrows')
    ax = axes[0]
    x, y, u, v = _arrows(ax)
    v_z = np.real(_cells(vf.vertical, x, y))
    _, screen_dy = _on_screen(ax, x, y, u, v)
    moving = np.abs(v_z) > 1e-3 * np.abs(v_z).max()
    assert np.all(np.sign(screen_dy[moving]) == -np.sign(v_z[moving]))
    assert ax.yaxis_inverted()


@pytest.mark.parametrize('arrow_scale, power, law', [
    ('fourth_root', 0.25, '1/4'), ('sqrt', 0.5, '1/2'),
    ('linear', 1.0, '|$I$|,')])
def test_arrow_lengths_follow_the_fourth_root_of_the_magnitude(
        arrow_scale, power, law):
    """Fahy draws intensity maps at a length ∝ |I|^¼, so a field over
    several decades stays readable; ½ and linear are his other scales. The
    law is written in the caption."""
    iv = _velocity().intensity()
    fig, ax = uacpy.plot.plot_intensity(iv, arrow_scale=arrow_scale)
    x, y, u, v = _arrows(ax)
    magnitude = np.hypot(_cells(iv.radial, x, y), _cells(iv.vertical, x, y))
    np.testing.assert_allclose(np.hypot(u, v),
                               (magnitude / magnitude.max()) ** power,
                               rtol=1e-9)
    caption = _colorbar_labels(fig, [ax])[0]
    assert law in caption.splitlines()[-1]


def test_dB_arrow_scale_drops_vectors_below_the_dynamic_range():
    """Williams' visible length: linear in level over ``dynamic_range_dB``
    below the strongest vector, none drawn below it. The grid is coarse
    enough that every cell has its arrow."""
    iv = _velocity(depths=np.linspace(5.0, 95.0, 10),
                   ranges=np.linspace(20.0, 400.0, 12)).intensity()
    fig, ax = uacpy.plot.plot_intensity(iv, arrow_scale='dB',
                                        dynamic_range_dB=10.0)
    x, y, u, v = _arrows(ax)
    magnitude = np.hypot(iv.radial.data, iv.vertical.data)
    level = 10 * np.log10(magnitude / magnitude.max())
    assert x.size == np.count_nonzero(level > -10.0) < magnitude.size
    drawn = 10 * np.log10(np.hypot(_cells(iv.radial, x, y),
                                   _cells(iv.vertical, x, y))
                          / magnitude.max())
    np.testing.assert_allclose(np.hypot(u, v), 1 + drawn / 10.0, rtol=1e-9)
    assert '10 dB' in _colorbar_labels(fig, [ax])[0]


def test_arrows_are_decimated_to_a_legible_grid():
    iv = _velocity(depths=np.linspace(5.0, 95.0, 91),
                   ranges=np.linspace(20.0, 400.0, 120)).intensity()
    fig, ax = uacpy.plot.plot_intensity(iv)
    x, y, _, _ = _arrows(ax)
    assert 10 <= np.unique(x).size <= 25
    assert 10 <= np.unique(y).size <= 25


def _steps(values):
    """The distinct steps between the sorted distinct ``values``."""
    return np.unique(np.round(np.diff(np.unique(values)), 9))


@pytest.mark.parametrize('draw', [
    lambda vf, **kw: uacpy.plot.plot_vector_field(vf, **kw)[1][0],
    lambda vf, **kw: uacpy.plot.plot_intensity(vf.intensity(), **kw)[1],
    lambda vf, **kw: vf.plot(**kw)[1][0],
    lambda vf, **kw: vf.intensity().plot(**kw)[1]],
    ids=['plot_vector_field', 'plot_intensity', 'velocity.plot',
         'intensity.plot'])
@pytest.mark.parametrize('depth_every, range_every', [(2, 3), (3, 2)])
def test_arrow_decimation_keeps_every_nth_computed_point(draw, depth_every,
                                                         range_every):
    """``arrow_depth_decimation=n`` / ``arrow_range_decimation=m`` draw an
    arrow on every n-th computed depth and every m-th computed range: on
    the samples themselves, evenly spaced, whatever the panel's size."""
    vf = _velocity(depths=np.linspace(2.0, 98.0, 49),
                   ranges=np.linspace(10.0, 400.0, 40))
    ax = draw(vf, arrow_depth_decimation=depth_every,
              arrow_range_decimation=range_every)
    x, y, _, _ = _arrows(ax)
    np.testing.assert_allclose(_steps(y), [2.0 * depth_every])
    np.testing.assert_allclose(_steps(x * 1e3), [10.0 * range_every])
    assert set(np.round(y, 9)) <= set(np.round(vf.coords['depth'], 9))
    assert (set(np.round(x * 1e3, 6))
            <= set(np.round(vf.coords['range'], 6)))


def test_a_decimation_of_one_draws_every_computed_point():
    """The automatic lattice holds at most 25 arrows an axis; a decimation
    of 1 overrides it and draws every sample of that axis."""
    vf = _velocity(depths=np.linspace(2.0, 98.0, 49),
                   ranges=np.linspace(10.0, 400.0, 40))
    fig, ax = uacpy.plot.plot_intensity(vf.intensity(),
                                        arrow_depth_decimation=1)
    _, y, _, _ = _arrows(ax)
    np.testing.assert_allclose(np.unique(y), vf.coords['depth'])


def test_an_axis_left_undecimated_keeps_the_automatic_lattice():
    vf = _velocity(depths=np.linspace(2.0, 98.0, 49),
                   ranges=np.linspace(10.0, 400.0, 80))
    fig, ax = uacpy.plot.plot_intensity(vf.intensity())
    auto_x, auto_y, _, _ = _arrows(ax)
    fig, ax = uacpy.plot.plot_intensity(vf.intensity(),
                                        arrow_depth_decimation=3)
    x, y, _, _ = _arrows(ax)
    np.testing.assert_array_equal(np.unique(x), np.unique(auto_x))
    np.testing.assert_allclose(_steps(y), [6.0])
    assert not np.array_equal(np.unique(y), np.unique(auto_y))


@pytest.mark.parametrize('bad', [0, -2, 1.5, True, 'two', np.nan])
@pytest.mark.parametrize('name', ['arrow_depth_decimation',
                                  'arrow_range_decimation'])
def test_a_decimation_is_a_whole_number_of_samples(name, bad):
    for draw in (lambda: uacpy.plot.plot_vector_field(_velocity(),
                                                      **{name: bad}),
                 lambda: uacpy.plot.plot_intensity(_velocity().intensity(),
                                                   **{name: bad})):
        with pytest.raises(ConfigurationError) as excinfo:
            draw()
        assert excinfo.value.code == 'count.not_whole'
        assert excinfo.value.parameter == name


@pytest.mark.parametrize('name', ['arrow_depth_decimation',
                                  'arrow_range_decimation'])
def test_a_decimation_is_refused_where_no_arrow_is_drawn(name):
    for draw in (lambda: uacpy.plot.plot_vector_field(
                     _velocity(), style='levels', **{name: 2}),
                 lambda: uacpy.plot.plot_vector_field(
                     _velocity().intensity(), **{name: 2}),
                 lambda: uacpy.plot.plot_intensity(
                     _velocity().intensity(), style='streamlines',
                     **{name: 2})):
        with pytest.raises(ConfigurationError) as excinfo:
            draw()
        assert excinfo.value.code == 'plot.keyword_unused'
        assert excinfo.value.parameter == name
        assert f'Drop {name}= (the arrows read it).' in str(excinfo.value)


def test_intensity_arrows_and_streamlines_draw_over_a_level_map():
    """The mean intensity of a point source flows away from it, down below
    it and up above it; the streamlines are its rays, straight lines from
    the source in metres, whatever the km range axis does to their look."""
    vf = _velocity()
    iv = vf.intensity()
    fig, ax = uacpy.plot.plot_intensity(iv)
    assert any(isinstance(c, mcoll.QuadMesh) for c in ax.collections)
    assert _colorbar_labels(fig, [ax])[0].startswith(
        'Intensity level (dB re 1 pW/m²)')
    x, y, u, v = _arrows(ax)
    screen_dx, screen_dy = _on_screen(ax, x, y, u, v)
    assert np.all(screen_dx > 0)
    below = y > _SOURCE_DEPTH + 1.0
    above = y < _SOURCE_DEPTH - 1.0
    assert np.all(screen_dy[below] < 0) and np.all(screen_dy[above] > 0)
    # A velocity is accepted, and its active intensity drawn.
    fig2, ax2 = uacpy.plot.plot_intensity(vf)
    for got, want in zip(_arrows(ax2), (x, y, u, v)):
        np.testing.assert_allclose(got, want)

    fig, ax = uacpy.plot.plot_intensity(iv, style='streamlines')
    assert any(isinstance(c, mcoll.QuadMesh) for c in ax.collections)
    assert not any(isinstance(c, Quiver) for c in ax.collections)
    assert any(isinstance(p, FancyArrowPatch) for p in ax.patches)
    lines = [c for c in ax.collections if type(c) is mcoll.LineCollection]
    paths = [np.asarray(s) for c in lines for s in c.get_segments()]
    assert paths
    step = np.concatenate([np.diff(path, axis=0) for path in paths])
    middle = np.concatenate([(path[1:] + path[:-1]) / 2 for path in paths])
    # Each streamline runs the way the energy flows: out in range, and
    # along the ray from the source.
    assert np.all(step[:, 0] >= -1e-12)
    ray = np.arctan2(middle[:, 1] - _SOURCE_DEPTH, middle[:, 0] * 1e3)
    drawn = np.arctan2(step[:, 1], step[:, 0] * 1e3)
    assert np.median(np.abs(drawn - ray)) < 0.05


def test_reactive_intensity_is_drawn_as_its_own_level():
    iv = _velocity().reactive_intensity()
    fig, ax = uacpy.plot.plot_intensity(iv)
    assert _colorbar_labels(fig, [ax])[0].startswith(
        'Reactive intensity level (dB re 1 pW/m²)')
    _arrows(ax)


def test_tl_background_needs_the_pressure_part():
    vf = _velocity()
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.plot.plot_intensity(vf.intensity(), background='tl')
    assert excinfo.value.code == 'vector.no_pressure'
    assert not plt.get_fignums()
    fig, ax = uacpy.plot.plot_intensity(vf, background='tl')
    assert _colorbar_labels(fig, [ax])[0].startswith('TL (dB)')
    mesh = next(c for c in ax.collections if isinstance(c, mcoll.QuadMesh))
    np.testing.assert_allclose(np.ma.filled(mesh.get_array(), np.nan)
                               .reshape(vf.pressure.data.shape),
                               vf.pressure.dB)
    _arrows(ax)


def test_no_background_draws_the_arrows_and_their_caption_alone():
    fig, ax = uacpy.plot.plot_intensity(_velocity().intensity(),
                                        background=None)
    assert not any(isinstance(c, mcoll.QuadMesh) for c in ax.collections)
    assert len(fig.axes) == 1
    assert '1/4' in ax.get_legend().get_texts()[0].get_text()
    assert ax.yaxis_inverted()
    assert ax.get_xlabel() == 'Range (km)'


def _page_pitch(ax, x, y):
    """The spacing (inches) of the arrow lattice at ``(x, y)`` on the page:
    the smaller of its median steps across and down."""
    dpi = ax.figure.dpi

    def step(values, column):
        values = np.unique(values)
        if values.size < 2:
            return np.inf
        points = np.zeros((values.size, 2))
        points[:, column] = values
        points[:, 1 - column] = (y if column == 0 else x)[0]
        return np.median(np.abs(np.diff(
            ax.transData.transform(points)[:, column]))) / dpi

    return min(step(x, 0), step(y, 1))


def test_the_longest_arrow_spans_nine_tenths_of_the_arrow_spacing():
    iv = _velocity(depths=np.linspace(2.0, 98.0, 49),
                   ranges=np.linspace(10.0, 400.0, 80)).intensity()
    fig, ax = uacpy.plot.plot_intensity(iv)
    q = _quiver(ax)
    x, y, u, v = _arrows(ax)
    assert q.scale_units == 'inches'
    longest = np.hypot(u, v).max() / q.scale
    assert longest == pytest.approx(0.9 * _page_pitch(ax, x, y), rel=1e-6)


def _arrows_inside(fig, ax):
    """Whether every arrow on ``ax`` lies whole inside the panel, its
    length on the page centred on its cell, once ``fig`` is laid out."""
    fig.canvas.draw()
    q = _quiver(ax)
    x, y, u, v = _arrows(ax)
    dpi = fig.dpi
    centre = ax.transData.transform(np.column_stack([x, y]))
    ahead = ax.transData.transform(np.column_stack([x + 1e-6 * u,
                                                    y + 1e-6 * v]))
    heading = ahead - centre
    heading /= np.hypot(*heading.T)[:, None]
    half = (np.hypot(u, v) / q.scale * dpi / 2)[:, None]
    box = ax.get_window_extent()
    ends = np.concatenate([centre - half * heading, centre + half * heading])
    return (np.all(ends[:, 0] >= box.x0 - 0.5)
            and np.all(ends[:, 0] <= box.x1 + 0.5)
            and np.all(ends[:, 1] >= box.y0 - 0.5)
            and np.all(ends[:, 1] <= box.y1 + 0.5))


def test_every_arrow_lies_whole_inside_its_panel():
    """The lattice is inset half a pitch from each edge, so an arrow
    centred on the outermost cells is not cut by the frame."""
    vf = _velocity(depths=np.linspace(2.0, 98.0, 49),
                   ranges=np.linspace(10.0, 400.0, 80))
    fig, axes = uacpy.plot.plot_vector_field(
        vf, style='arrows', phase_deg=tuple(range(0, 360, 45)))
    assert all(_arrows_inside(fig, ax) for ax in axes)
    for vector in (vf.intensity(), _velocity().reactive_intensity()):
        for background in ('level', None):
            fig, ax = uacpy.plot.plot_intensity(vector,
                                                background=background)
            assert _arrows_inside(fig, ax)
            plt.close(fig)
    # A decimated lattice is inset as the automatic one is.
    for depth_every, range_every in ((1, 1), (2, 2), (3, 5), (8, 13)):
        decimation = dict(arrow_depth_decimation=depth_every,
                          arrow_range_decimation=range_every)
        fig, axes = uacpy.plot.plot_vector_field(
            vf, style='arrows', phase_deg=(0, 90), **decimation)
        assert all(_arrows_inside(fig, ax) for ax in axes), decimation
        plt.close(fig)
        fig, ax = uacpy.plot.plot_intensity(vf.intensity(), **decimation)
        assert _arrows_inside(fig, ax), decimation
        plt.close(fig)
    # On an unevenly sampled axis the inset is measured in its own units,
    # and a decimation longer than the axis leaves one arrow, sized to fit.
    uneven = _velocity(depths=np.linspace(48.0, 52.0, 5),
                       ranges=np.geomspace(10.0, 4000.0, 60))
    for vector, decimation in ((uneven, {}), (vf, dict(
            arrow_depth_decimation=60, arrow_range_decimation=100))):
        fig, ax = uacpy.plot.plot_intensity(vector.intensity(), **decimation)
        assert _arrows_inside(fig, ax), decimation
        plt.close(fig)
        fig, axes = uacpy.plot.plot_vector_field(vector, style='arrows',
                                                 **decimation)
        assert all(_arrows_inside(fig, a) for a in axes), decimation
        plt.close(fig)


def test_a_sample_with_just_enough_room_keeps_the_lattice_even():
    """A sample whose room from the panel's edge equals what its arrow
    needs is far enough in, whatever the rounding: 81 ranges 7.45 m apart
    against a cap of 10 take every 8th sample, from the 5th to the 77th."""
    from uacpy.visualization.plots.vectors import _arrow_lattice
    ranges = np.arange(300.0, 2100.0, 1490.0 / 50.0 / 4.0)
    ranges = ranges[ranges <= 900.0]
    assert ranges.size == 81
    np.testing.assert_array_equal(_arrow_lattice(ranges, 10, None),
                                  np.arange(4, 77, 8))


def test_a_decimation_longer_than_the_axis_draws_its_middle_sample():
    vf = _velocity(depths=np.linspace(2.0, 98.0, 49),
                   ranges=np.linspace(10.0, 400.0, 80))
    fig, ax = uacpy.plot.plot_intensity(vf.intensity(),
                                        arrow_depth_decimation=60,
                                        arrow_range_decimation=100)
    x, y, _, _ = _arrows(ax)
    assert np.unique(y).tolist() == [50.0]
    assert np.unique(x).size == 1
    assert abs(float(np.unique(x)[0]) * 1e3 - 205.0) <= 5.0


def test_the_default_figure_grows_with_the_phase_panels():
    """3.5 inches a panel across (one more for the colour scale, 10 at
    least) and 4 a row, unless ``figsize=`` is given."""
    vf = _velocity()
    phases = tuple(range(0, 360, 45))
    for kwargs, size in ((dict(style='arrows', phase_deg=phases), (15, 8)),
                         (dict(style='arrows', phase_deg=(0, 90)), (10, 4)),
                         (dict(style='arrows'), (10, 4)),
                         (dict(style='levels'), (11.5, 4)),
                         (dict(style='arrows', phase_deg=phases,
                               figsize=(9, 5)), (9, 5))):
        fig, _ = uacpy.plot.plot_vector_field(vf, **kwargs)
        np.testing.assert_allclose(fig.get_size_inches(), size)
        plt.close(fig)


def test_no_arrow_is_drawn_below_the_seafloor():
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (400.0, 60.0)],
                            ssp=1500.0)
    vf = _velocity()
    for fig, ax in (uacpy.plot.plot_intensity(vf, env=env),
                    uacpy.plot.plot_intensity(vf, env=env, background=None),
                    (lambda f, a: (f, a[0]))(*vf.plot(env=env))):
        x, y, _, _ = _arrows(ax)
        assert np.all(y <= env.bathymetry.eval(range=x * 1e3))
        # The cells under the slope have none.
        assert x.size < np.unique(x).size * np.unique(y).size
        plt.close(fig)


def test_the_intensity_map_is_captioned_alike_over_every_background():
    """``plot_field``'s caption of the map, whatever is drawn under the
    arrows: the coordinates the section is pinned at."""
    vf = _velocity(frequencies=(200.0, 250.0)).at(frequency=200.0)
    for background in ('level', 'tl', None):
        fig, ax = uacpy.plot.plot_intensity(vf, background=background)
        assert ax.get_title() == 'Frequency = 200 Hz', background
        plt.close(fig)


@pytest.mark.parametrize('depths, ranges', [
    (np.array([60.0]), np.linspace(20.0, 400.0, 20)),
    (np.linspace(5.0, 95.0, 19), np.array([200.0])),
], ids=['one depth', 'one range'])
def test_a_row_or_a_profile_is_drawn_as_levels(depths, ranges):
    """A vector at one receiver depth or one range is no section: its own
    view, its intensity's and the plotter's default are the level cuts of
    its parts, and the arrows are refused when asked for."""
    vf = _velocity(depths=depths, ranges=ranges)
    for vector, count in ((vf, 3), (vf.intensity(), 2)):
        assert vector._plotter_name() == '_plot_vector_field'
        for draw in (vector.plot,
                     lambda: uacpy.plot.plot_vector_field(vector)):
            fig, axes = draw()
            assert len(axes) == count and all(a.lines for a in axes)
            assert not any(isinstance(c, Quiver) for a in axes
                           for c in a.collections)
            plt.close(fig)
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.plot.plot_vector_field(vf, style='arrows')
    assert excinfo.value.code == 'plot.not_a_section'


def test_a_length_one_frequency_axis_is_drawn_as_its_section():
    """One rule for the default and the forced view: a section that keeps a
    frequency axis of one bin is drawn as its arrows either way, and its
    intensity as its intensity map."""
    vf = _velocity(frequencies=(200.0, 250.0)).window(
        frequency=(190.0, 210.0))
    assert vf.axes == ['depth', 'range', 'frequency']
    drawn = []
    for draw in (vf.plot, lambda: uacpy.plot.plot_vector_field(vf),
                 lambda: uacpy.plot.plot_vector_field(vf, style='arrows')):
        fig, axes = draw()
        drawn.append(_arrows(axes[0]))
        plt.close(fig)
    for other in drawn[1:]:
        for got, want in zip(other, drawn[0]):
            np.testing.assert_array_equal(got, want)
    assert vf.intensity()._plotter_name() == '_plot_intensity'


def test_a_refused_keyword_is_named_with_what_reads_it():
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.plot.plot_intensity(_velocity(), style='streamlines',
                                  arrow_scale='dB')
    assert excinfo.value.code == 'plot.keyword_unused'
    assert 'Drop arrow_scale= (the arrows read it).' in str(excinfo.value)
    assert 'phase_deg' not in str(excinfo.value)
    row = _velocity(depths=np.array([60.0]))
    for vector, cause in (
            (_velocity().to_sensor_axes(20.0), "sensor's axes"),
            (_band().at(depth=50.0), 'no (depth, range) section'),
            (_velocity().intensity(), 'this vector is an intensity, whose '
                                      'vectors plot_intensity draws'),
            (_velocity().reactive_intensity(), 'this vector is a reactive '
                                               'intensity, whose vectors '
                                               'plot_intensity draws'),
            # An intensity plot_intensity refuses is no reason to point
            # there: the clause names why it is no section.
            (row.intensity(), 'no (depth, range) section'),
            (_velocity().intensity().to_sensor_axes(20.0),
             "sensor's axes")):
        with pytest.raises(ConfigurationError) as excinfo:
            uacpy.plot.plot_vector_field(vector, phase_deg=90.0)
        assert excinfo.value.code == 'plot.keyword_unused'
        assert cause in str(excinfo.value), (cause, str(excinfo.value))
        if 'plot_intensity' not in cause:
            assert 'plot_intensity' not in str(excinfo.value)
    assert not plt.get_fignums()


def test_an_all_nan_section_draws_without_a_warning():
    """A section that holds no number (a model that returned none there)
    draws its empty panels with no stray numpy warning."""
    vf = _velocity()
    empty = VectorField({name: part.replace(data=part.data * np.nan)
                         for name, part in vf.parts.items()},
                        frame='cylindrical')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for draw in (lambda: uacpy.plot.plot_vector_field(empty,
                                                          style='arrows'),
                     lambda: uacpy.plot.plot_vector_field(
                         empty, style='arrows', phase_deg=(0, 90)),
                     lambda: uacpy.plot.plot_intensity(empty)):
            fig, _ = draw()
            plt.close(fig)


# ── plot_vector_traces ─────────────────────────────────────────────────────

def test_traces_with_hodographs_draw_three_planes_in_the_sensor_frame():
    """Akal & Berkson's vector-sensor figure: the hydrophone then the three
    velocity channels on one time axis, and the particle motion seen from
    the top (x across, y down), the side (x across, z down) and the front
    (y across, z down)."""
    trace = _trace(_band().to_sensor_axes(30.0))
    fig, axes = uacpy.plot.plot_vector_traces(trace, show_hodograph=True)
    assert len(axes) == 7
    traces, planes = axes[:4], axes[4:]
    assert [a.get_ylabel() for a in traces] == [
        'p (Pa)', '$v_x$ (m/s)', '$v_y$ (m/s)', '$v_z$ (m/s)']
    assert all(traces[0].get_shared_x_axes().joined(traces[0], a)
               for a in traces[1:])
    np.testing.assert_array_equal(traces[1].lines[0].get_ydata(),
                                  trace.x.data)
    assert [a.get_title() for a in planes] == [
        'Top (x–y)', 'Side (x–z)', 'Front (y–z)']
    for plane, (across, down) in zip(planes, [('x', 'y'), ('x', 'z'),
                                              ('y', 'z')]):
        line = plane.lines[0]
        np.testing.assert_array_equal(line.get_xdata(),
                                      trace.parts[across].data)
        np.testing.assert_array_equal(line.get_ydata(),
                                      trace.parts[down].data)
        assert plane.yaxis_inverted() and not plane.xaxis_inverted()
        assert plane.get_aspect() == 1.0
    # The three views share one scale.
    assert len({tuple(sorted(p.get_xlim())) for p in planes}
               | {tuple(sorted(p.get_ylim())) for p in planes}) == 1
    # Laid out as the drawing of a part is: the top view over the side
    # view, the front view beside it, all to the right of the traces.
    fig.canvas.draw()
    top, side, front = (p.get_window_extent() for p in planes)
    near = 0.02 * fig.bbox.width
    assert top.y0 > side.y1 and front.x0 > side.x1
    assert abs((top.x0 + top.x1) - (side.x0 + side.x1)) / 2 < near
    assert abs((front.y0 + front.y1) - (side.y0 + side.y1)) / 2 < near
    assert all(t.get_window_extent().x1 < side.x0 for t in traces)


def test_traces_with_hodographs_draw_one_plane_in_the_cylindrical_frame():
    trace = _trace(_band())
    fig, axes = uacpy.plot.plot_vector_traces(trace, show_hodograph=True)
    assert len(axes) == 4
    plane = axes[3]
    assert plane.get_title() == 'Side (r–z)'
    np.testing.assert_array_equal(plane.lines[0].get_xdata(),
                                  trace.radial.data)
    np.testing.assert_array_equal(plane.lines[0].get_ydata(),
                                  trace.vertical.data)
    assert plane.yaxis_inverted()
    fig, axes = uacpy.plot.plot_vector_traces(trace)
    assert len(axes) == 3


# ── dispatch and refusals ──────────────────────────────────────────────────

def test_plot_dispatches_by_what_the_vector_field_holds():
    vf = _velocity()
    held = {
        'intensity map': (vf.intensity(), '_plot_intensity'),
        'reactive intensity map': (vf.reactive_intensity(),
                                   '_plot_intensity'),
        'velocity map': (vf, '_plot_vector_field'),
        'velocity snapshot': (_band().synthesize_time_series(
            source_waveform=_BURST, sample_rate=_FS).at(time=0.6),
            '_plot_vector_field'),
        'one sensor': (_trace(_band()), '_plot_vector_traces'),
        'range cut over frequency': (_band().at(depth=50.0),
                                     '_plot_vector_field'),
        'velocity over a band': (_band(), '_plot_vector_field'),
    }
    for label, (vector, view) in held.items():
        assert vector._plotter_name() == view, label
    fig, axes = vf.plot()
    assert [a.get_title() for a in axes] == ['φ = 0°']
    _arrows(axes[0])
    fig, ax = vf.intensity().plot()
    _arrows(ax)
    fig, axes = _trace(_band()).plot()
    assert len(axes) == 3 and all(a.lines for a in axes)
    fig, axes = _band().at(depth=50.0).plot()
    assert len(axes) == 3
    assert not any(isinstance(c, Quiver) for a in axes for c in a.collections)
    # Any view is reached by its keywords through .plot().
    fig, axes = vf.plot(style='levels')
    assert len(axes) == 3


def test_env_is_refused_on_the_trace_view():
    env = uacpy.Environment(bathymetry=80.0, ssp=1500.0)
    trace = _trace(_band())
    with pytest.raises(ConfigurationError,
                       match='env= has no effect on the trace view'):
        trace.plot(env=env)
    assert not plt.get_fignums()
    for vector in (_velocity(), _velocity().intensity()):
        fig, _ = vector.plot(env=env)
        plt.close(fig)


@pytest.mark.parametrize('call, code', [
    (lambda: uacpy.plot.plot_vector_field(_band(), style='arrows'),
     'plot.not_a_section'),
    (lambda: uacpy.plot.plot_intensity(_band().at(depth=50.0)),
     'plot.not_a_section'),
    (lambda: uacpy.plot.plot_vector_field(
        _velocity().to_sensor_axes(20.0), style='arrows'),
     'plot.sensor_frame'),
    (lambda: uacpy.plot.plot_vector_field(_velocity().intensity(),
                                          style='arrows'),
     'plot.not_velocity'),
    (lambda: uacpy.plot.plot_vector_field(
        _band().synthesize_time_series(source_waveform=_BURST,
                                       sample_rate=_FS).at(time=0.6),
        style='arrows', phase_deg=90.0),
     'plot.time_domain_phase'),
    (lambda: uacpy.plot.plot_vector_field(_velocity(), style='levels',
                                          phase_deg=90.0),
     'plot.keyword_unused'),
    (lambda: uacpy.plot.plot_vector_field(_band().at(depth=50.0),
                                          arrow_scale='dB'),
     'plot.keyword_unused'),
    (lambda: uacpy.plot.plot_intensity(_velocity(), style='streamlines',
                                       arrow_scale='dB'),
     'plot.keyword_unused'),
    (lambda: uacpy.plot.plot_vector_traces(_velocity()),
     'plot.not_traces'),
], ids=['arrows over a band', 'intensity off a section', 'sensor frame',
        'arrows of an intensity', 'phase of a time sample',
        'phase on the level maps', 'arrow scale on the default levels',
        'arrow scale on streamlines',
        'traces of a map'])
def test_each_view_refuses_what_it_cannot_draw(call, code):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ConfigurationError) as excinfo:
            call()
    assert excinfo.value.code == code
    assert not plt.get_fignums()


# ── north, east and down ───────────────────────────────────────────────────

def _in_water(vf):
    """``vf`` recording the free fields' medium: water of 1 g/cm³ and
    1500 m/s."""
    return VectorField(dict(vf.parts), frame=vf.frame, average=vf.average,
                       orientation=vf.orientation, density=1.0,
                       sound_speed=1500.0)


def test_the_level_maps_draw_every_part_of_a_spectrum():
    spectrum = _on_transect(_velocity()).to_north_east_down()
    fig, axes = uacpy.plot.plot_vector_field(spectrum)
    assert [a.get_title() for a in axes] == [
        'Acoustic pressure', 'North particle velocity',
        'East particle velocity', 'Down particle velocity']
    assert all(a.collections for a in axes)
    plt.close(fig)
    fig, axes = uacpy.plot.plot_vector_field(spectrum, style='levels')
    assert len(axes) == 4


@pytest.mark.parametrize('draw', [
    lambda vf: uacpy.plot.plot_vector_field(vf, style='arrows'),
    lambda vf: uacpy.plot.plot_intensity(vf.intensity()),
    lambda vf: uacpy.plot.plot_intensity(vf.intensity(), style='arrows'),
])
def test_the_arrow_plots_refuse_a_vector_in_north_east_down(draw):
    _, ned = _env_and_ned()
    with pytest.raises(ConfigurationError) as excinfo:
        draw(ned)
    assert excinfo.value.code == 'plot.sensor_frame'
    assert excinfo.value.parameter == 'vf'
    assert 'to_north_east_down()' in str(excinfo.value)
    assert 'to_sensor_axes()' in str(excinfo.value)
    assert not plt.get_fignums()


def test_the_traces_of_a_vector_in_north_east_down_draw_with_hodographs():
    traces = _trace(_on_transect(_band()).to_north_east_down())
    fig, axes = uacpy.plot.plot_vector_traces(traces)
    assert len(axes) == 4
    plt.close(fig)
    fig, axes = uacpy.plot.plot_vector_traces(traces, show_hodograph=True)
    assert [a.get_title() for a in axes[4:]] == [
        'Top (north–east)', 'Side (north–down)', 'Front (east–down)']
    np.testing.assert_array_equal(axes[5].lines[0].get_xdata(),
                                  traces.x.data)
    np.testing.assert_array_equal(axes[5].lines[0].get_ydata(),
                                  traces.z.data)


def test_plot_draws_the_vector_and_the_fields_derived_from_it():
    _, ned = _env_and_ned()
    intensity = ned.intensity()
    drawn = {
        'vector': (ned, 4),
        'intensity': (intensity, 3),
    }
    for vector, panels in drawn.values():
        fig, axes = vector.plot()
        assert len(axes) == panels
        plt.close(fig)
    for field in (ned.norm(), intensity.azimuth(), intensity.declination(),
                  _in_water(ned).energy_density()):
        fig, _ = field.plot()
        plt.close(fig)


def test_the_angle_maps_of_a_vector_in_north_east_down_use_the_linear_view():
    """On north, east, down axes the azimuth is a compass bearing, so its
    cyclic map spans [0, 360) as the bearing does."""
    _, ned = _env_and_ned()
    intensity = ned.intensity()
    expected = {'azimuth': ('twilight', (0.0, 360.0)),
                'declination': ('RdBu_r', (-90.0, 90.0))}
    for name, (cmap, limits) in expected.items():
        fig, axes = getattr(intensity, name)().plot()
        mesh = [c for c in axes.collections + axes.images
                if hasattr(c, 'get_cmap')]
        assert [(m.get_cmap().name, m.get_clim()) for m in mesh] == [
            (cmap, limits)]
        plt.close(fig)


def test_the_traces_of_a_vector_in_north_east_down_draw_as_one_sensor():
    traces = _trace(_on_transect(_band()).to_north_east_down())
    fig, axes = traces.plot()
    assert len(axes) == 4
    plt.close(fig)
    for field in (traces.norm(), _in_water(traces).energy_density()):
        fig, _ = field.plot()
        plt.close(fig)
    fig, _ = traces.intensity().plot()
    plt.close(fig)


# ── north, east and down: the names of the axes ────────────────────────────

def _texts(fig):
    """Every title and axis label drawn on ``fig``."""
    found = []
    for ax in fig.axes:
        found += [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()]
    return found


def _every_colorbar_label(fig):
    """The label of every colourbar of ``fig``, panel by panel."""
    return [bar.ax.get_ylabel() or bar.ax.get_xlabel()
            for ax in fig.axes for artist in (*ax.collections, *ax.images)
            if (bar := getattr(artist, 'colorbar', None)) is not None]


def _levels(vector):
    fig, _ = uacpy.plot.plot_vector_field(vector, style='levels')
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    return fig, titles[-3:], _every_colorbar_label(fig)[-3:]


@pytest.mark.parametrize('quantity', [
    'velocity', 'intensity', 'reactive_intensity'])
def test_the_level_panels_of_a_north_east_down_vector_are_titled_by_axis(
        quantity):
    vf = _velocity()

    def derive(vector):
        return {'velocity': lambda: vector,
                'intensity': vector.intensity,
                'reactive_intensity': vector.reactive_intensity}[quantity]()

    fig, titles, bars = _levels(derive(_on_transect(vf).to_north_east_down()))
    for texts in (titles, bars):
        assert all(text.startswith(word) for text, word in zip(
            texts, ('North', 'East', 'Down')))
    plt.close(fig)
    fig, titles, bars = _levels(derive(vf.to_sensor_axes(30.0)))
    assert all(t.startswith(w) for t, w in zip(titles, ('X', 'Y', 'Z')))
    assert all(b.startswith(w) for b, w in zip(
        bars, ('x ', 'y ', 'z (down) ')))


def test_the_level_titles_of_a_north_east_down_velocity_are_exactly_named():
    fig, titles, bars = _levels(_on_transect(_velocity()).to_north_east_down())
    assert titles == ['North particle velocity', 'East particle velocity',
                      'Down particle velocity']
    assert bars == ['North velocity level (dB re 1 nm/s)',
                    'East velocity level (dB re 1 nm/s)',
                    'Down velocity level (dB re 1 nm/s)']


@pytest.mark.parametrize('turn', [
    lambda v: v,
    lambda v: v.rotate_axes(yaw_deg=10.0).rotate_axes(yaw_deg=-10.0)],
    ids=['north_east_down', 'turned_and_back'])
def test_the_traces_and_hodographs_of_a_north_east_down_vector_are_named(
        turn):
    ned = turn(_trace(_on_transect(_band()).to_north_east_down()))
    fig, _ = uacpy.plot.plot_vector_traces(ned, show_hodograph=True)
    texts = _texts(fig)
    for symbol in ('$v_N$', '$v_E$', '$v_D$'):
        assert any(symbol in t for t in texts), symbol
    for title in ('Top (north–east)', 'Side (north–down)',
                  'Front (east–down)'):
        assert title in texts
    assert not any('$v_x$' in t or 'Top (x–y)' in t for t in texts)


def test_the_traces_of_an_intensity_of_a_north_east_down_vector_are_named():
    traces = _trace(_on_transect(_band()).to_north_east_down()).intensity()
    fig, _ = uacpy.plot.plot_vector_traces(traces)
    texts = _texts(fig)
    for symbol in ('$I_N$', '$I_E$', '$I_D$'):
        assert any(symbol in t for t in texts), symbol


def test_every_other_orientation_keeps_the_x_y_z_labels():
    for vf in (_trace(_band().to_sensor_axes(30.0)),
               _trace(_band().to_sensor_axes(0.0))):
        fig, _ = uacpy.plot.plot_vector_traces(vf, show_hodograph=True)
        texts = _texts(fig)
        assert any('$v_x$' in t for t in texts)
        assert 'Top (x–y)' in texts
        assert not any('$v_N$' in t for t in texts)
        plt.close(fig)


def test_a_tilted_vector_keeps_the_x_y_z_labels():
    for rotate in (lambda v: v.to_north_east_down(),
                   lambda v: v.to_sensor_axes(30.0)):
        vf = _trace(rotate(_on_transect(_band())).rotate_axes(pitch_deg=10.0))
        fig, _ = uacpy.plot.plot_vector_traces(vf, show_hodograph=True)
        texts = [t for ax in fig.axes for t in (
            ax.get_title(), ax.get_xlabel(), ax.get_ylabel())]
        assert any('$v_x$' in t for t in texts)
        assert 'Top (x–y)' in texts
        assert not any('$v_N$' in t for t in texts)
        plt.close(fig)


# ── the units the traces are drawn in ──────────────────────────────────────

def _sensor():
    """The traces of a sensor at 3 km and 40 m, which records the medium
    around it."""
    return _traces(_derived(frequencies=BAND)).at(range=3000.0, depth=40.0)


def test_the_traces_draw_what_the_parts_hold():
    """A velocity is drawn in m/s, on a value axis of its own beside the
    pressure's, whatever medium it records; a velocity in pressure units
    in Pa, on the pressure's one value axis."""
    sensor = _sensor()
    fig, axes = plot_vector_traces(sensor)
    assert [a.get_ylabel() for a in axes] == [
        'p (Pa)', '$v_r$ (m/s)', '$v_z$ (m/s)']
    np.testing.assert_array_equal(axes[1].lines[0].get_ydata(),
                                  sensor.radial.view('real').squeeze())
    assert not axes[0].get_shared_y_axes().joined(axes[0], axes[1])
    plt.close(fig)
    q = sensor.in_pressure_units()
    fig, axes = plot_vector_traces(q)
    assert [a.get_ylabel() for a in axes] == [
        'p (Pa)', 'ρc·$v_r$ (Pa)', 'ρc·$v_z$ (Pa)']
    np.testing.assert_array_equal(axes[1].lines[0].get_ydata(),
                                  q.radial.view('real').squeeze())
    assert all(axes[0].get_shared_y_axes().joined(axes[0], panel)
               for panel in axes[1:])


def test_the_traces_and_hodographs_name_each_part_in_its_own_unit():
    sensor = _sensor()
    fig, axes = sensor.plot()
    assert axes[1].get_ylabel() == '$v_r$ (m/s)'
    plt.close(fig)
    fig, axes = plot_vector_traces(sensor, show_hodograph=True)
    assert axes[3].get_xlabel() == '$v_r$ (m/s)'
    plt.close(fig)
    ned = sensor.to_north_east_down()
    fig, axes = plot_vector_traces(ned)
    assert [a.get_ylabel() for a in axes[1:]] == [
        '$v_N$ (m/s)', '$v_E$ (m/s)', '$v_D$ (m/s)']
    plt.close(fig)
    fig, axes = plot_vector_traces(ned.in_pressure_units())
    assert [a.get_ylabel() for a in axes[1:]] == [
        'ρc·$v_N$ (Pa)', 'ρc·$v_E$ (Pa)', 'ρc·$v_D$ (Pa)']


# ── a velocity in pressure units ───────────────────────────────────────────

def test_a_velocity_in_pressure_units_is_drawn_as_level_maps():
    q = _derived().in_pressure_units()
    fig, axes = q.plot()
    assert len(axes) == 3
    plt.close(fig)
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.plot.plot_intensity(q)
    assert excinfo.value.code == 'plot.not_an_intensity'
    assert excinfo.value.parameter == 'iv'


def test_the_levels_figure_of_a_velocity_keeps_its_three_panels():
    vs = _spherical(50.0, np.linspace(10.0, 90.0, 12),
                    np.linspace(20.0, 400.0, 30))
    fig, axes = plot_vector_field(vs, style='levels')
    assert [a.get_title() for a in axes] == [
        'Acoustic pressure', 'Radial particle velocity',
        'Vertical (down) particle velocity']
