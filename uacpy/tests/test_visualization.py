"""Smoke tests for the canonical visualization surface.

Each canonical plot function is exercised with synthetic data to confirm
it produces a figure without raising. Numerical correctness of the plots
is not asserted — that's :mod:`uacpy.metrics` and the model
regression tests' job.
"""

import inspect
import warnings
from pathlib import Path

import re

import numpy as np
import pytest
import matplotlib.collections as mcoll
import matplotlib.contour as mcontour
import matplotlib.figure as mfig
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

import uacpy
from uacpy import (Bathymetry, Bottom, BoundaryProperties, Environment,
                   SeabedColumn, SedimentLayer, Source)
from uacpy.core.bottom import Bottom as _Bottom
from uacpy.core.acoustics.levels import no_energy_mask
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.exceptions import ConfigurationError
from uacpy.visualization.plots.environment import _seabed_property_grid
from uacpy.core.results import (
    Field, Modes, Arrivals, Rays, ReflectionCoefficient,
    Covariance, Replicas, GreensFunction,
)
from uacpy.acoustic_signal.spectral import ProbabilisticSpectralEstimate
from uacpy.acoustic_signal._results import squared_reference_text
from uacpy.noise import WenzNoise
from uacpy.visualization import plots
from uacpy.visualization.plots import plot_beam_pattern, plot_field
from uacpy.visualization.plots import fields as _fields
from uacpy.visualization.plots.fields import (compare,
                                              plot_detection_probability,
                                              plot_signal_excess)
from uacpy.data._geo import lon_linspace
from uacpy.visualization.plots.maps import (_lon_label_value,
                                            _unwrap_lon_axis,
                                            plot_overview)
from uacpy.visualization.plots.noise import plot_source_level, plot_wenz
from uacpy.visualization.plots.rays_modes import plot_rays, plot_modes_heatmap
from uacpy.visualization.plots.signal import (_clamped_freq_limits,
                                              _log_freq_xlim,
                                              plot_constant_q_spectrogram,
                                              plot_band_levels,
                                              plot_frf, plot_ppsd, plot_psd,
                                              plot_spectrogram)
from uacpy.visualization.plots.fields import compare_models
from uacpy.tests.conftest import recorded_warnings


@pytest.fixture
def env():
    return uacpy.Environment(name='Test', bathymetry=100.0, ssp=1500.0)


@pytest.fixture
def tl_field():
    d = np.linspace(5, 95, 12)
    r = np.linspace(100, 5000, 40)
    data = 50.0 + 10.0 * np.log10(np.maximum(r, 1.0)[None, :])
    return Field(
        data=np.broadcast_to(data, (12, 40)).copy(),
        coords={'depth': d, 'range': r},
        model='Synth', frequencies=100.0,
    )


@pytest.fixture
def complex_field():
    d = np.linspace(5, 95, 12)
    r = np.linspace(100, 5000, 40)
    rng = np.random.default_rng(0)
    p = (rng.standard_normal((12, 40)) + 1j * rng.standard_normal((12, 40))) * 1e-3
    return Field(
        data=p, coords={'depth': d, 'range': r},
        model='Synth', frequencies=100.0,
    )


@pytest.fixture
def broadband_field():
    d = np.linspace(5, 95, 8)
    r = np.linspace(100, 5000, 20)
    f = np.linspace(50, 500, 10)
    rng = np.random.default_rng(1)
    data = (rng.standard_normal((8, 20, 10))
            + 1j * rng.standard_normal((8, 20, 10))) * 1e-3
    return Field(
        data=data,
        coords={'depth': d, 'range': r, 'frequency': f},
        phase_reference='travelling_wave',
        model='Synth', frequencies=f,
    )


@pytest.fixture
def time_field():
    """Real 2-D ``(range, time)`` field — the stacked-traces / time-heatmap input."""
    r = np.linspace(100.0, 2000.0, 6)
    t = np.linspace(0.0, 0.1, 5)
    data = np.random.default_rng(2).standard_normal((6, 5))
    return Field(
        data=data, coords={'range': r, 'time': t},
        model='Synth', frequencies=100.0,
    )


class TestCompareModelsDrawsGeometry:
    """Every other field plotter takes source= / receiver= and draws them.

    Without it a side-by-side model comparison loses the one thing that
    says what is listening to what, and a reader cannot tell a coverage map
    from a propagation map.
    """

    @staticmethod
    def _fields():
        from uacpy.core.results import Field
        z = np.linspace(5.0, 195.0, 12)
        r = np.linspace(200.0, 20000.0, 20)
        base = 60.0 + 10.0 * np.log10(r)[None, :] + 0.0 * z[:, None]
        return [Field(data=base, coords={'depth': z, 'range': r}, model='A'),
                Field(data=base + 1.0, coords={'depth': z, 'range': r},
                      model='B')]

    def test_receiver_markers_reach_every_panel(self):
        import uacpy
        from uacpy.plot import compare_models
        rx = uacpy.Receiver(depths=[80.0, 120.0], ranges=[0.0])
        fig, axes = compare_models(self._fields(), labels=['A', 'B'],
                                   receiver=rx)
        panels = np.atleast_1d(axes).ravel()[:2]
        for ax in panels:
            assert len(ax.get_lines()) > 0, 'no receiver markers drawn'
        plt.close(fig)

    def test_the_source_marker_reaches_every_panel(self):
        import uacpy
        from uacpy.plot import compare_models
        from uacpy.visualization.style import SOURCE_MARKER_STYLE
        src = uacpy.Source(depths=60.0, frequencies=200.0)
        fig, axes = compare_models(self._fields(), labels=['A', 'B'],
                                   source=src)
        marker = SOURCE_MARKER_STYLE.get('marker')
        for ax in np.atleast_1d(axes).ravel()[:2]:
            assert any(ln.get_marker() == marker for ln in ax.get_lines())
        plt.close(fig)

    def test_no_geometry_draws_no_markers(self):
        from uacpy.plot import compare_models
        fig, axes = compare_models(self._fields(), labels=['A', 'B'])
        for ax in np.atleast_1d(axes).ravel()[:2]:
            assert not ax.get_lines()
        plt.close(fig)


class TestEnvironmentPlotCanMoveTheSource:
    """The source is not always at r = 0.

    When the ARRAY is the anchored end — the construction a range-dependent
    detection map needs — the source is the thing at range, and a scene
    drawing it at 0 shows the mirror-image geometry.
    """

    @staticmethod
    def _env():
        import uacpy
        return uacpy.Environment(
            name='slope', bathymetry=[(0.0, 200.0), (20000.0, 120.0)],
            ssp=[(0.0, 1520.0), (200.0, 1498.0)],
            bottom=uacpy.Bottom.from_halfspace(uacpy.BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0,
                density=1.9, attenuation=0.5)))

    def _source_x(self, **kw):
        import uacpy
        from uacpy.visualization.style import SOURCE_MARKER_STYLE
        fig, ax = self._env().plot(source=uacpy.Source(depths=60.0,
                                                       frequencies=200.0),
                                   **kw)
        marker = SOURCE_MARKER_STYLE.get('marker')
        xs = [ln.get_xdata()[0] for a in fig.axes for ln in a.get_lines()
              if ln.get_marker() == marker and len(ln.get_xdata()) == 1]
        plt.close(fig)
        return xs

    def test_the_source_defaults_to_the_origin(self):
        assert self._source_x() == pytest.approx([0.0])

    def test_source_marker_range_moves_the_star(self):
        assert self._source_x(
            source_marker_range=5000.0) == pytest.approx([5.0])


class TestPlotField:
    """``plot_field`` auto-shapes based on what survives in
    :attr:`Field.coords` after slicing."""

    def test_2d_heatmap_complex(self, complex_field, env):
        fig, ax = plots.plot_field(complex_field, env=env)
        assert fig is not None and ax is not None
        plt.close(fig)

    def test_2d_heatmap_real_dB(self, tl_field, env):
        fig, ax = plots.plot_field(tl_field, env=env)
        # Physical contract of the 2-D TL heatmap (not just "a fig came back"):
        # depth increases downward, the y-label names depth, and the colour
        # limits are fitted to the 70-87 dB the map holds.
        assert ax.yaxis_inverted()
        assert ax.get_ylabel() == 'Depth (m)'
        mesh = ax.collections[0]
        assert mesh.get_clim() == (70.0, 90.0)
        plt.close(fig)

    def test_1d_range_cut_via_at(self, tl_field):
        fig, ax = plots.plot_field(tl_field.at(depth=50.0))
        plt.close(fig)

    def test_1d_depth_cut_via_at(self, tl_field):
        fig, ax = plots.plot_field(tl_field.at(range=2000.0))
        plt.close(fig)

    def test_broadband_at_frequency_drops_to_2d(self, broadband_field):
        narrow = broadband_field.at(frequency=200.0)
        assert list(narrow.coords) == ['depth', 'range']
        fig, ax = plots.plot_field(narrow)
        plt.close(fig)

    def test_broadband_spectrum_1d(self, broadband_field):
        spec = broadband_field.at(depth=50.0, range=2500.0)
        assert list(spec.coords) == ['frequency']
        fig, ax = plots.plot_field(spec)
        plt.close(fig)

    def test_phase_value(self, complex_field):
        fig, ax = plots.plot_field(complex_field, value='phase')
        # Phase heatmaps draw on the cyclic 'twilight' colormap with the
        # fixed ±π colour scale.
        mesh = ax.collections[0]
        assert mesh.get_cmap().name == 'twilight'
        assert mesh.get_clim() == pytest.approx((-np.pi, np.pi))
        plt.close(fig)

    def test_three_axis_field_raises_slice_first(self, broadband_field):
        # No axis of broadband_field is singleton, so nothing auto-squeezes:
        # three surviving axes have no picture and the error says to slice.
        with pytest.raises(ConfigurationError) as excinfo:
            broadband_field.plot()
        assert excinfo.value.code == 'plot.too_many_axes'
        assert excinfo.value.parameter == 'field'
        assert 'slice it first' in excinfo.value.message

    def test_a_refusal_names_the_call_the_user_made(self, broadband_field):
        """The same refusal names Field.plot, plot_result or plot_field,
        whichever was called, and leaves no figure; a ResultStack's names
        ResultStack.plot or plot_result."""
        from uacpy.core.results import Rays, ResultStack
        from uacpy.plot import plot_result
        before = plt.get_fignums()
        for call, who in ((broadband_field.plot, 'Field.plot'),
                          (lambda: plot_result(broadband_field),
                           'plot_result'),
                          (lambda: plot_field(broadband_field),
                           'plot_field')):
            with pytest.raises(
                    ConfigurationError,
                    match=rf"^{who}: cannot plot a 3-axis") as excinfo:
                call()
            assert excinfo.value.code == 'plot.too_many_axes'
        assert plt.get_fignums() == before
        stack = ResultStack([Rays(rays=[], model='T', frequencies=100.0,
                                  source_depths=[z]) for z in (10.0, 20.0)],
                            [10.0, 20.0])
        for call, who in ((stack.plot, 'ResultStack.plot'),
                          (lambda: plot_result(stack), 'plot_result')):
            with pytest.raises(ConfigurationError,
                               match=rf"^{who}: this ResultStack holds Rays"):
                call()

    def test_a_multi_depth_field_with_a_third_axis_names_its_own_axes(
            self, broadband_field):
        """A panel per source depth shows two axes: a field with a third
        is refused naming the field's own four axes and the selection,
        not the panel's three."""
        from uacpy.core.results import stack_fields
        pair = stack_fields([broadband_field, broadband_field], [10.0, 20.0])
        before = plt.get_fignums()
        with pytest.raises(ConfigurationError,
                           match=r"(?s)^Field\.plot: a field over "
                                 r"\['source_depth', 'depth', 'range', "
                                 r"'frequency'\].*field\.at\(frequency="
                           ) as excinfo:
            pair.plot()
        assert excinfo.value.code == 'plot.too_many_axes'
        assert plt.get_fignums() == before
        fig, _ = pair.at(frequency=50.0).plot()
        plt.close(fig)

    def test_a_multi_depth_field_at_one_receiver_depth_draws_a_panel_each(
            self, broadband_field):
        """One receiver depth leaves each source a (range, frequency)
        plane: a panel each, with no source marker (no cross-section to put
        it on), whether the depth axis is a one-sample axis or pinned; a
        source= the caller passes on such a plane is refused naming the
        call."""
        from uacpy.core.results import stack_fields
        z = float(broadband_field.depths[2])
        pair = stack_fields([broadband_field.window(depth=(z, z))] * 2,
                            [10.0, 20.0])
        for field in (pair, pair.at(depth=z)):
            fig, axes = field.plot()
            assert [ax.get_title() for ax in axes.ravel()[:2]] == [
                'Source depth = 10 m', 'Source depth = 20 m']
            plt.close(fig)
        with pytest.raises(ConfigurationError,
                           match=r"^Field\.plot: source= has no effect"):
            pair.plot(source=[10.0])


class TestValueModeDefaults:
    """``value=`` defaults to ``'real'`` if and only if the field carries a
    ``time`` axis, and ``'dB'`` otherwise; each default brings its own colour
    treatment."""

    def test_time_field_defaults_to_real_with_seismic_rms_clim(self, time_field):
        fig, ax = plots.plot_field(time_field)
        mesh = ax.collections[0]
        # The drawn array is the raw real data — the 'real' default.
        assert np.allclose(np.asarray(mesh.get_array()).ravel(),
                           time_field.data.ravel())
        # Real time-domain pressure gets the diverging 'seismic' colormap
        # clipped symmetrically to ±RMS.
        assert mesh.get_cmap().name == 'seismic'
        rms = float(np.sqrt(np.mean(time_field.data ** 2)))
        assert mesh.get_clim() == pytest.approx((-rms, rms))
        plt.close(fig)

    def test_non_time_field_defaults_to_dB(self, complex_field):
        fig, ax = plots.plot_field(complex_field)
        mesh = ax.collections[0]
        # The drawn array is the dB view, on limits fitted to it: multiples
        # of 10 dB that hold its 1st to 99th percentiles.
        assert np.allclose(np.asarray(mesh.get_array()).ravel(),
                           complex_field.dB.ravel())
        lo, hi = mesh.get_clim()
        p01, p99 = np.percentile(complex_field.dB, [1.0, 99.0])
        assert lo % 10.0 == 0.0 and hi % 10.0 == 0.0
        assert p01 - 10.0 < lo <= p01 and p99 <= hi < p99 + 10.0
        plt.close(fig)


class TestStackedTraces:
    """``stacked=True`` draws one vertically offset trace per row of a 2-D
    field carrying a ``time`` axis, and is rejected anywhere else."""

    def test_the_stack_takes_the_caption_the_other_views_draw(self):
        """``title=None`` draws the pinned axes, as the line and map views
        of the same field do; ``''`` draws none."""
        t = np.linspace(0.0, 0.1, 50)
        field = Field(data=np.ones((3, t.size)),
                      coords={'range': [1e3, 2e3, 3e3], 'time': t},
                      pinned={'depth': 50.0}, model='Synth',
                      frequencies=100.0)
        line_fig, line_ax = plots.plot_field(field.at(range=1e3))
        assert line_ax.get_title() == 'Depth = 50 m, Range = 1 km'
        plt.close(line_fig)
        for title, drawn in ((None, 'Depth = 50 m'), ('', '')):
            fig, ax = plots.plot_field(field, stacked=True, title=title)
            assert ax.get_title() == drawn
            plt.close(fig)

    def test_rejected_on_a_field_without_a_time_axis(self, tl_field):
        with pytest.raises(ConfigurationError,
                           match=r"stacked=True.*requires a 2-D field with "
                                 r"a 'time' axis"):
            plots.plot_field(tl_field, stacked=True)

    @staticmethod
    def _pulse_stack(axis):
        """Five identical positive pulses on a ``(axis, time)`` grid, drawn
        stacked; returns the figure, and per trace the display heights of
        its baseline (first sample) and of its peak."""
        t = np.linspace(0.0, 0.1, 200)
        pulse = np.exp(-((t - 0.05) / 0.005) ** 2)
        field = Field(data=np.tile(pulse, (5, 1)),
                      coords={axis: np.linspace(10.0, 90.0, 5), 'time': t},
                      model='Synth', frequencies=100.0)
        fig, ax = plots.plot_field(field, stacked=True)
        fig.canvas.draw()
        k = int(np.argmax(pulse))
        heights = [(ax.transData.transform((line.get_xdata()[0],
                                            line.get_ydata()[0]))[1],
                    ax.transData.transform((line.get_xdata()[k],
                                            line.get_ydata()[k]))[1])
                   for line in ax.lines]
        return fig, heights

    @pytest.mark.parametrize('axis', ['depth', 'range'])
    def test_a_positive_pulse_points_up_in_a_depth_and_a_range_stack(
            self, axis):
        """Display heights grow upward: every trace's positive peak is drawn
        above its own baseline, whichever way the stack runs."""
        fig, heights = self._pulse_stack(axis)
        assert len(heights) == 5
        assert all(peak > base for base, peak in heights)
        plt.close(fig)

    @pytest.mark.parametrize('axis, first_on_top', [('depth', True),
                                                    ('range', False)])
    def test_a_depth_stack_runs_downward_and_a_range_stack_upward(
            self, axis, first_on_top):
        """The shallowest trace sits at the top, as on the heatmap of the
        same field; a range stack keeps the record-section convention, the
        nearest range at the bottom."""
        fig, heights = self._pulse_stack(axis)
        baselines = [base for base, _ in heights]
        steps = np.diff(baselines)
        assert np.all(steps < 0) if first_on_top else np.all(steps > 0)
        plt.close(fig)

    def test_a_runs_single_receiver_depth_leaves_the_range_stack(self):
        """A TIME_SERIES run at one receiver depth holds (depth=1, range,
        time); the stacked view draws its range traces, and a field with
        two axes besides time is refused naming the slice to take."""
        t = np.arange(64) / 1000.0
        data = np.zeros((1, 3, 64))
        data[0, :, 10] = 1.0
        field = Field(data=data, coords={'depth': np.array([15.0]),
                                         'range': np.array([500.0, 2e3,
                                                            5e3]),
                                         'time': t})
        fig, ax = field.plot(stacked=True)
        assert len(ax.lines) == 3
        plt.close(fig)
        two = Field(data=np.zeros((2, 3, 64)),
                    coords={'depth': np.array([15.0, 30.0]),
                            'range': np.array([500.0, 2e3, 5e3]), 'time': t})
        with pytest.raises(ConfigurationError,
                           match=r"requires a 2-D field with a 'time' "
                                 r"axis") as info:
            two.plot(stacked=True)
        assert 'field.at(depth=...)' in info.value.remediation

    def test_per_trace_vertical_offsets(self, time_field):
        fig, ax = plots.plot_field(time_field, stacked=True, stack_offset=1.5,
                                   normalize='global')
        # One Line2D per range row, each lifted by i · stack_offset.
        assert len(ax.lines) == time_field.coords['range'].size
        for i, line in enumerate(ax.lines):
            np.testing.assert_allclose(
                line.get_ydata() - time_field.data[i], i * 1.5)
        plt.close(fig)

    @staticmethod
    def _spreading():
        """Three ranges, the same pulse at 1/r amplitude: the far trace is
        a fifth of the near one."""
        t = np.linspace(0.0, 0.1, 200)
        r = np.array([100.0, 250.0, 500.0])
        pulse = np.exp(-((t - 0.05) / 0.005) ** 2)
        return Field(data=pulse[None, :] / r[:, None],
                     coords={'range': r, 'time': t}, model='Synth')

    def test_each_trace_is_scaled_to_its_own_peak_by_default(self):
        """The record-section reading: every trace peaks at 1 above its
        baseline (offset 2), so the far traces of a spreading field show
        their arrivals; one colour draws them all."""
        f = self._spreading()
        fig, ax = plots.plot_field(f, stacked=True)
        for i, line in enumerate(ax.lines):
            np.testing.assert_allclose(np.max(line.get_ydata()) - 2.0 * i,
                                       1.0)
        assert {line.get_color() for line in ax.lines} == {'k'}
        assert 'each trace to its peak' in ax.get_ylabel()
        plt.close(fig)

    def test_the_stack_labels_share_one_number_of_decimals(self):
        """0.1, 0.5983, 1.097 km on one axis is read as three precisions:
        the labels take one number of decimals, the fewest at which every
        value reads back to itself."""
        from uacpy.visualization.plots.fields import _stack_tick_labels
        assert _stack_tick_labels([0.1, 0.5983, 1.097, 3.09]) == [
            '0.1000', '0.5983', '1.0970', '3.0900']
        assert _stack_tick_labels([10.0, 20.0, 30.0]) == ['10', '20', '30']
        assert _stack_tick_labels([1.04, 1.06, 1.15]) == [
            '1.04', '1.06', '1.15']

    @pytest.mark.parametrize('ranges_km, labels', [
        # A 0.25 km grid: one decimal would read 1.2 / 1.8 / 2.2 / 2.8.
        ([1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75],
         ['1.25', '1.50', '1.75', '2.00', '2.25', '2.50', '2.75']),
        # A 1.125 km grid: no decimal would read 0 / 2 / 3 / 4 / 5.
        ([0.5, 1.625, 2.75, 3.875, 5.0],
         ['0.500', '1.625', '2.750', '3.875', '5.000']),
    ])
    def test_every_stack_label_reads_its_trace_back(self, ranges_km, labels):
        from uacpy.visualization.plots.fields import _stack_tick_labels
        assert _stack_tick_labels(ranges_km) == labels

    def test_a_grid_of_no_short_decimal_takes_the_spacing_rule(self):
        """A 0.409 km step needs more than four decimals to read back, so its
        labels take the decimals the spacing needs, all alike and distinct."""
        from uacpy.visualization.plots.fields import _stack_tick_labels
        ranges = np.linspace(0.5, 5.0, 12)
        labels = _stack_tick_labels(ranges)
        assert labels[:3] == ['0.5', '0.9', '1.3']
        assert len(set(labels)) == len(labels)

    def test_a_grid_a_deck_rounded_to_the_millimetre_reads_as_its_spacing(
            self):
        """A range axis written at six decimals of km (the AT vector record)
        reads back at six decimals; it is no short decimal, so it takes the
        spacing rule as the unrounded grid does, not six-digit labels."""
        from uacpy.visualization.plots.fields import _stack_tick_labels
        exact = np.linspace(0.2, 1.2, 24)
        labels = _stack_tick_labels(np.round(exact, 6))
        assert labels == _stack_tick_labels(exact)
        assert labels[:3] == ['0.20', '0.24', '0.29']

    def test_global_keeps_the_true_amplitudes(self):
        f = self._spreading()
        fig, ax = plots.plot_field(f, stacked=True, normalize='global')
        heights = [np.max(line.get_ydata()) - i * 2.0 * f.data.max()
                   for i, line in enumerate(ax.lines)]
        np.testing.assert_allclose(heights, f.data.max(axis=1))
        plt.close(fig)

    def test_normalize_belongs_to_the_stacked_view(self, time_field, tl_field):
        with pytest.raises(ConfigurationError, match='normalize= has no '
                                                     'effect'):
            plots.plot_field(tl_field, normalize='trace')
        with pytest.raises(ConfigurationError, match="'peak' is not one of"):
            plots.plot_field(time_field, stacked=True, normalize='peak')
        assert not plt.get_fignums()


class TestKwargOwnershipRejections:
    """Every ``plot_field`` knob is owned by one render branch; a knob handed
    to a branch that cannot read it raises before any figure exists."""

    @pytest.mark.parametrize('case, match', [
        ('vmin_on_line_cut',
         r"vmin= has no effect on a 1-D line cut"),
        ('label_on_heatmap',
         r"label= has no effect on a 2-D heatmap"),
        ('env_on_time_heatmap',
         r"env= has no effect on a heatmap that is not a "
         r"\(depth, range\) cross-section"),
    ])
    def test_foreign_kwarg_rejected(self, case, match, tl_field, time_field,
                                    env):
        calls = {
            'vmin_on_line_cut': (tl_field.at(depth=50.0), {'vmin': 20.0}),
            'label_on_heatmap': (tl_field, {'label': 'cut'}),
            'env_on_time_heatmap': (time_field, {'env': env}),
        }
        field, kwargs = calls[case]
        with pytest.raises(ConfigurationError, match=match):
            plots.plot_field(field, **kwargs)
        assert not plt.get_fignums()


class TestCompare:
    """``compare`` overlays 1-D sliced fields on one axes."""

    def test_overlay_two_range_cuts(self, tl_field):
        a = tl_field.at(depth=50.0)
        b = Field(
            data=tl_field.data + 2.0,
            coords=dict(tl_field.coords),
        ).at(depth=50.0)
        fig, ax = plots.compare([a, b], labels=['A', 'B'])
        plt.close(fig)

    def test_rejects_2d_input(self, tl_field):
        with pytest.raises(ConfigurationError, match="1 surviving axis"):
            plots.compare([tl_field, tl_field])

    def test_a_cut_passed_to_compare_itself_is_named(self, tl_field):
        """``compare(fields, depth=…)`` cuts nothing: the refusal names the
        stray keyword and shows the cut that works."""
        with pytest.raises(ConfigurationError,
                           match=r"\(depth= reached compare as a matplotlib "
                                 r"keyword, which cuts nothing\)\.") as caught:
            plots.compare([tl_field, tl_field], depth=30.0)
        assert 'f1.at(depth=20.0)' in caught.value.remediation
        assert not plt.get_fignums()

    def test_rejects_empty_input(self):
        with pytest.raises(ConfigurationError, match="no fields to plot"):
            plots.compare([])


class TestCompareModels:
    def test_grid_of_heatmaps(self, tl_field, env):
        fig, axes = plots.compare_models(
            [tl_field, Field(data=tl_field.data + 1.0,
                             coords=dict(tl_field.coords),
                             model='B')],
            labels=['A', 'B'], env=env,
        )
        plt.close(fig)

    def test_grid_mismatch_warns(self, tl_field):
        # Two fields on different range grids share one colourbar, so the
        # mismatch is announced as a UserWarning naming the odd axis.
        shifted = Field(
            data=tl_field.data.copy(),
            coords={'depth': tl_field.coords['depth'],
                    'range': tl_field.coords['range'] + 250.0},
            model='B', frequencies=100.0,
        )
        with pytest.warns(UserWarning,
                          match=r"'B' is not on 'A''s grid"):
            fig, _ = plots.compare_models([tl_field, shifted],
                                          labels=['A', 'B'])
        plt.close(fig)


class TestAFieldOverSourceDepthsPlotsOnePanelPerDepth:
    """``field.plot()`` on a multi-depth run's field renders one titled
    ``depth``-by-``range`` heatmap panel per source depth."""

    @staticmethod
    def _slab(amp, z=50.0):
        d = np.linspace(10.0, 90.0, 5)
        r = np.linspace(100.0, 3000.0, 8)
        return Field(data=np.full((5, 8), amp),
                     coords={'depth': d, 'range': r},
                     model='Synth', frequencies=100.0,
                     source_depths=[z])

    def _field(self, depths=(10.0, 20.0, 30.0)):
        from uacpy.core.results import stack_fields
        return stack_fields([self._slab(40.0 + 20.0 * i, z)
                             for i, z in enumerate(depths)],
                            list(depths))

    def test_panel_grid_one_axes_per_source_depth(self):
        field = self._field()
        fig, axes = field.plot()
        axes = np.asarray(axes)
        assert axes.shape == (1, 3)
        # Every grid cell holds a drawn mesh — panel count == depth count.
        drawn = [a for a in axes.ravel()
                 if any(hasattr(c, 'get_coordinates') for c in a.collections)]
        assert len(drawn) == 3
        assert [a.get_title() for a in axes.ravel()] == [
            'Source depth = 10 m', 'Source depth = 20 m',
            'Source depth = 30 m']
        plt.close(fig)

    def test_panels_on_one_fixed_scale_share_one_bar(self):
        """Three panels of one TL window drew three identical bars, each
        narrowing its own panel; they share one bar beside the grid, inside
        the canvas. Panels whose scales differ (``value='level'`` autoscales
        each) keep a bar each."""
        field = self._field()
        fig, axes = field.plot()
        try:
            bars = _colorbars(fig)
            assert len(bars) == 1 and bars[0].ax.get_ylabel() == 'TL (dB)'
            widths = {round(ax.get_position().width, 6)
                      for ax in np.ravel(axes)}
            assert len(widths) == 1
            fig.canvas.draw()
            box = bars[0].ax.get_tightbbox(fig.canvas.get_renderer())
            assert box.x1 <= fig.bbox.width + 0.5
        finally:
            plt.close(fig)
        complex_field = Field(
            data=np.ones((3, 5, 8), dtype=complex) / np.arange(1, 4)[:, None, None],
            coords=field.coords, model='Synth', frequencies=100.0,
            source_depths=[10.0, 20.0, 30.0])
        fig, axes = complex_field.plot(value='level')
        try:
            assert len(_colorbars(fig)) == 3
        finally:
            plt.close(fig)

    def test_the_grid_draws_into_a_callers_figure(self):
        """``fig=`` places the grid in a SubFigure the caller lays out, as
        compare_models does: the panels and their one shared bar sit in it,
        a field with no model provenance writes no footnote, and
        ``figsize=`` beside it is refused."""
        parent = plt.figure(figsize=(14, 5), layout='constrained')
        left, _right = parent.subfigures(1, 2)
        try:
            fig, axes = uacpy.plot.plot_source_depth_panels(self._field(),
                                                            fig=left)
            assert fig is left and axes.shape == (1, 3)
            assert all(ax in left.axes for ax in axes.ravel())
            assert len(_colorbars(left)) == 1
            assert parent.texts == [] and left.texts == []
            with pytest.raises(ConfigurationError, match='figsize='):
                uacpy.plot.plot_source_depth_panels(
                    self._field(), fig=_right, figsize=(4, 3))
        finally:
            plt.close(parent)

    def test_env_is_a_keyword(self):
        """An Axes in the second slot is not taken for the environment:
        ``env`` is keyword-only, as on every other result plotter."""
        with pytest.raises(TypeError, match='positional'):
            uacpy.plot.plot_source_depth_panels(
                self._field(), mfig.Figure().add_subplot())
        assert not plt.get_fignums()

    def test_a_weighted_field_says_its_panels_carry_no_weights(self):
        field = self._field()
        field.source_weights = np.array([1.0, -1.0, 1.0])
        with pytest.warns(UserWarning, match=r'Field\.plot: .*superpose'):
            fig, _ = field.plot()
        plt.close(fig)

    def test_a_source_depth_by_range_map_is_one_panel(self):
        """Without a ``depth`` axis the field is one map with source depth
        down the side, which ``plot_field`` draws."""
        field = Field(data=np.full((3, 8), 60.0),
                      coords={'source_depth': [10.0, 20.0, 30.0],
                              'range': np.linspace(100.0, 3000.0, 8)},
                      model='Synth', frequencies=100.0)
        fig, ax = field.plot()
        assert not isinstance(ax, np.ndarray)
        plt.close(fig)

    def test_captions_read_in_the_unit_the_axes_are_drawn_in(self):
        from uacpy.visualization.plots._values import _coordinate_caption
        assert _coordinate_caption('range', 12500.0) == 'Range = 12.5 km'
        assert _coordinate_caption('source_depth', 20.0) == \
            'Source depth = 20 m'


class TestPlotRays:
    def test_ray_fan_plot_smoke(self, env):
        rays = Rays(
            rays=[
                {'r': np.linspace(0, 5000, 50),
                 'z': 50 + 20 * np.sin(np.linspace(0, 5, 50)),
                 'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0},
                {'r': np.linspace(0, 5000, 50),
                 'z': 50 + 30 * np.cos(np.linspace(0, 6, 50)),
                 'launch_angle_deg': 5.0, 'n_top_bounces': 1, 'n_bot_bounces': 0},
            ],
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        plt.close(fig)

    def test_a_geometry_overlay_is_refused_naming_the_switches(self):
        """The ray plot draws the run's own source and receivers, so a
        ``source=`` / ``receiver=`` meant as an overlay is refused by name,
        before any figure, pointing at ``show_source`` / ``show_receivers``."""
        rays = Rays(rays=[{'r': np.linspace(0, 100, 5), 'z': np.full(5, 10.0),
                           'launch_angle_deg': 0.0}], model='Bellhop')
        with pytest.raises(ConfigurationError,
                           match=r"^Rays\.plot: source=, receiver= is not a "
                                 r"keyword of the ray plot") as caught:
            rays.plot(source=object(), receiver=object())
        assert 'show_source=False' in caught.value.remediation
        assert not plt.get_fignums()

    def test_edge_receiver_visible_via_xlim_margin(self, env):
        # A single receiver at the max range must be visible — not clipped to
        # the spine. Solved by an x-axis right margin (NOT clip_on=False, which
        # would paint out-of-view receivers across a later zoom). Markers keep
        # default clipping so a zoom hides them correctly.
        from uacpy.visualization.plots._overlays import (ZORDER_RECEIVERS,
                                                         ZORDER_SOURCE)
        rays = Rays(
            rays=[{'r': np.linspace(0, 2000, 50),
                   'z': 50 + 10 * np.sin(np.linspace(0, 5, 50)),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            source_depths=np.array([10.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        by_z = {line.get_zorder(): line for line in ax.lines}
        # zoom-safe: default clipping on both markers
        assert by_z[ZORDER_RECEIVERS].get_clip_on() is True
        assert by_z[ZORDER_SOURCE].get_clip_on() is True
        # edge receiver at 2.0 km sits inside the axis (right margin past it)
        assert ax.get_xlim()[1] > 2.0
        plt.close(fig)

    def test_markers_clipped_on_user_zoom(self, env):
        # Regression (example_11b): a wide receiver grid must NOT paint
        # markers outside a user-set zoom window — they carry clip_on so
        # matplotlib clips them to the axes.
        from uacpy.visualization.plots._overlays import ZORDER_RECEIVERS
        rays = Rays(
            rays=[{'r': np.linspace(0, 100000, 60),
                   'z': 500 + 100 * np.sin(np.linspace(0, 8, 60)),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([500.0]),
            receiver_ranges=np.linspace(0.0, 100000.0, 21),  # 0–100 km
            source_depths=np.array([50.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        ax.set_xlim(20, 40)                       # user zoom, as in example_11b
        rcv = next(ln for ln in ax.lines
                   if ln.get_zorder() == ZORDER_RECEIVERS)
        assert rcv.get_clip_on() is True          # → far markers stay hidden
        plt.close(fig)

    def test_marker_sizes_visible(self, env):
        # Source/receiver markers are bumped in ray plots (receiver more) so
        # they read clearly against the ray fan.
        from uacpy.visualization.plots._overlays import (ZORDER_RECEIVERS,
                                                         ZORDER_SOURCE)
        rays = Rays(
            rays=[{'r': np.linspace(0, 2000, 50),
                   'z': 50 + 10 * np.sin(np.linspace(0, 5, 50)),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            source_depths=np.array([10.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        by_z = {line.get_zorder(): line for line in ax.lines}
        assert by_z[ZORDER_RECEIVERS].get_markersize() >= 6
        assert by_z[ZORDER_SOURCE].get_markersize() >= 16
        plt.close(fig)

    def test_receiver_lattice_decimated(self):
        # A 40-range × 30-depth lattice against caps of 20 range and 10 depth
        # dots: 39 = 13 × 3 gives every 3rd range (14 dots); 29 is prime, so
        # depth takes 10 rounded-linspace dots. Each axis ends on its last
        # receiver.
        from uacpy.visualization.plots._overlays import ZORDER_RECEIVERS
        rays = Rays(
            rays=[{'r': np.linspace(0, 2000, 10),
                   'z': np.linspace(10, 60, 10),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.linspace(5.0, 25.0, 30),
            receiver_ranges=np.linspace(100.0, 2000.0, 40),
            model='Bellhop',
        )
        fig, ax = rays.plot()
        rcv = next(ln for ln in ax.lines
                   if ln.get_zorder() == ZORDER_RECEIVERS)
        assert len(rcv.get_xdata()) == 14 * 10
        assert max(rcv.get_xdata()) == pytest.approx(2.0)     # km
        assert max(rcv.get_ydata()) == pytest.approx(25.0)
        plt.close(fig)

    @pytest.mark.parametrize('n, cap, expected, even', [
        (20, 20, 20, True), (21, 20, 11, True), (39, 20, 20, True),
        (40, 20, 14, True), (41, 20, 11, True), (21, 10, 6, True),
        (30, 10, 10, False), (38, 20, 19, False), (30, 20, 15, False)])
    def test_lattice_is_even_within_the_cap_and_keeps_the_last_receiver(
            self, n, cap, expected, even):
        """A floor stride stayed 1 below twice the cap, so 39 ranges drew 39
        dots against a cap of 20; a fixed stride with the last index appended
        put the last two dots one sample apart (41 ranges: 4.0 and 4.1 km).
        The indices stay within the cap and run first to last; an exact
        stride makes every gap equal, and otherwise gaps differ by at most one
        sample and none is a single sample."""
        from uacpy.visualization.plots._overlays import _lattice_indices
        idx = _lattice_indices(n, cap)
        assert idx.size == expected <= cap
        assert idx[0] == 0 and idx[-1] == n - 1
        gaps = np.diff(idx)
        assert gaps.max() - gaps.min() == (0 if even else 1)
        if n > cap:
            assert gaps.min() >= 2

    @staticmethod
    def _classed_rays(classes):
        def ray(z_peak, n_top, n_bot):
            return {'r': np.linspace(0, 1500, 10),
                    'z': np.linspace(10, z_peak, 10),
                    'launch_angle_deg': 0.0, 'n_top_bounces': n_top,
                    'n_bot_bounces': n_bot}
        bounces = {'direct': (0, 0), 'surface': (1, 0),
                   'bottom': (0, 1), 'both': (2, 3)}
        return Rays(rays=[ray(40.0 + 10.0 * i, *bounces[k])
                          for i, k in enumerate(classes)],
                    receiver_depths=np.array([50.0]),
                    receiver_ranges=np.array([1500.0]),
                    model='Bellhop')

    def test_ray_class_colours_and_legend_counts(self):
        # Multipath class mapping: direct = red, surface-reflected = green,
        # bottom-reflected = blue, both = black; the legend counts each class.
        from uacpy.visualization.plots._overlays import ZORDER_RAYS
        rays = self._classed_rays(['direct', 'surface', 'bottom', 'both'])
        fig, ax = rays.plot()
        ray_lines = [ln for ln in ax.lines if ln.get_zorder() == ZORDER_RAYS]
        assert [ln.get_color() for ln in ray_lines] == [
            '#e53935', '#43a047', '#1e88e5', '#000000']
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'direct (1)', 'surface (1)', 'bottom (1)', 'both (1)']
        plt.close(fig)

    def test_the_fan_is_coloured_by_the_rays_own_classes(self, monkeypatch):
        """The plotter reads ``Rays.kinds``, the one class rule, rather than
        classifying the bounce counts itself: a ``kinds`` answering 'both'
        for every ray paints the whole fan black and counts it as 'both'."""
        from uacpy.visualization.plots._overlays import ZORDER_RAYS
        rays = self._classed_rays(['direct', 'surface', 'bottom'])
        monkeypatch.setattr(Rays, 'kinds', property(
            lambda self: np.array(['both'] * self.n_rays, dtype=object)))
        fig, ax = rays.plot()
        ray_lines = [ln for ln in ax.lines if ln.get_zorder() == ZORDER_RAYS]
        assert [ln.get_color() for ln in ray_lines] == ['#000000'] * 3
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'both (3)']
        plt.close(fig)

    def test_rays_draw_over_the_seafloor_fill_and_line(self, env):
        # A ray 0.5 m above a 100 m seabed lies inside the seafloor line's
        # own drawn width, so it shows only if it is painted after that line
        # and the sediment fill; it must still sit under the receiver marker.
        rays = Rays(
            rays=[{'r': np.linspace(0, 1500, 10),
                   'z': np.full(10, 99.5),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([99.5]),
            receiver_ranges=np.array([1500.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        ray = next(ln for ln in ax.lines
                   if len(ln.get_ydata()) == 10
                   and np.all(np.asarray(ln.get_ydata()) == 99.5))
        seafloor_line = next(ln for ln in ax.lines
                             if np.array_equal(ln.get_ydata(), [100.0, 100.0]))
        seafloor_fill = next(c for c in ax.collections
                             if isinstance(c, mcoll.PolyCollection))
        receiver = next(ln for ln in ax.lines if len(ln.get_ydata()) == 1)
        assert ray.get_zorder() > seafloor_fill.get_zorder()
        assert ray.get_zorder() > seafloor_line.get_zorder()
        assert ray.get_zorder() < receiver.get_zorder()
        plt.close(fig)

    def test_the_seafloor_stroke_lies_in_the_sediment_not_the_water(self, env):
        # The boundary line is 2 pt wide. Centred on the seabed, 1 pt of it
        # would lie in the water and cover a ray 0.5 m above a 100 m bottom
        # even when the ray is drawn on top. The stroke's upper edge must be
        # the boundary itself, so the ray's stroke clears it entirely.
        rays = Rays(
            rays=[{'r': np.linspace(0, 1500, 10),
                   'z': np.full(10, 99.5),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([99.5]),
            receiver_ranges=np.array([1500.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        fig.canvas.draw()
        px_per_pt = fig.dpi / 72.0
        ray = next(ln for ln in ax.lines
                   if len(ln.get_ydata()) == 10
                   and np.all(np.asarray(ln.get_ydata()) == 99.5))
        floor = next(ln for ln in ax.lines
                     if np.array_equal(ln.get_ydata(), [100.0, 100.0]))
        boundary_px = ax.transData.transform((0.0, 100.0))[1]
        # axhline: x in axes fraction, y in data — evaluate the line's own
        # transform at its own y to find where the stroke centre lands.
        floor_centre_px = floor.get_transform().transform((0.5, 100.0))[1]
        floor_top_px = floor_centre_px + floor.get_linewidth() / 2 * px_per_pt
        assert floor_top_px == pytest.approx(boundary_px, abs=1e-6)
        ray_px = ray.get_transform().transform((0.0, 99.5))[1]
        ray_bottom_px = ray_px - ray.get_linewidth() / 2 * px_per_pt
        # Display y grows upward: the ray's lower edge sits on or above the
        # seafloor stroke's upper edge.
        assert ray_bottom_px >= floor_top_px
        plt.close(fig)

        rays = self._classed_rays(['direct', 'surface'])
        fig, ax = rays.plot()
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'direct (1)', 'surface (1)']
        plt.close(fig)

    def test_axis_span_without_env(self):
        # Deepest ray point 80 m, receiver at 2 km. With no env= the depth
        # axis spans the fan itself — 8 % headroom below, 4 % above z = 0 —
        # and the x axis spans the receivers with a 3 % right margin.
        rays = Rays(
            rays=[{'r': np.linspace(0, 1500, 10),
                   'z': np.linspace(10, 80, 10),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot()
        assert ax.get_ylim() == pytest.approx((80.0 * 1.08, -80.0 * 0.04))
        assert ax.get_xlim() == pytest.approx((0.0, 2.0 * 1.03))
        plt.close(fig)

    @staticmethod
    def _shallow_fan_deep_receiver():
        # Ray fan bottoms out at 80 m; the receiver hangs at 150 m.
        return Rays(
            rays=[{'r': np.linspace(0, 1500, 10),
                   'z': np.linspace(10, 80, 10),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([150.0]),
            receiver_ranges=np.array([2000.0]),
            model='Bellhop',
        )

    def test_ylim_reaches_a_receiver_below_the_ray_fan(self):
        # With show_receivers on and no env=, drawn receiver markers below
        # the deepest ray must sit inside the depth axis — the same
        # guarantee the x-limit gives an at-max-range receiver.
        fig, ax = self._shallow_fan_deep_receiver().plot()
        assert ax.get_ylim() == pytest.approx((150.0 * 1.08, -150.0 * 0.04))
        plt.close(fig)

    def test_ylim_ignores_receivers_when_not_drawn(self):
        # show_receivers=False draws no markers, so the depth axis spans
        # only the fan itself.
        fig, ax = self._shallow_fan_deep_receiver().plot(show_receivers=False)
        assert ax.get_ylim() == pytest.approx((80.0 * 1.08, -80.0 * 0.04))
        plt.close(fig)

    def test_ylim_with_env_spans_the_water_column(self, env):
        # env= keeps sizing the axis from env.depth when the receivers sit
        # inside the water column.
        rays = Rays(
            rays=[{'r': np.linspace(0, 1500, 10),
                   'z': np.linspace(10, 80, 10),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot(env=env)
        assert ax.get_ylim() == pytest.approx((100.0 * 1.08, -100.0 * 0.04))
        plt.close(fig)

    def test_ylim_reaches_a_receiver_below_the_seafloor(self, env):
        # A receiver deeper than env.depth is still a drawn marker, so the
        # axis reaches it rather than sizing on the water column alone.
        fig, ax = self._shallow_fan_deep_receiver().plot(env=env)
        assert ax.get_ylim() == pytest.approx((150.0 * 1.08, -150.0 * 0.04))
        plt.close(fig)


#: A receiver grid denser than the automatic receiver lattice draws: 49
#: depths 2 m apart and 40 ranges 100 m apart.
_DENSE_DEPTHS = np.linspace(2.0, 98.0, 49)
_DENSE_RANGES = np.linspace(100.0, 4000.0, 40)


def _flat_env():
    return uacpy.Environment(name='flat', bathymetry=100.0, ssp=1500.0)


def _dense_receiver():
    return uacpy.Receiver(depths=_DENSE_DEPTHS, ranges=_DENSE_RANGES)


def _dense_field():
    from uacpy.analytic import free_field
    return free_field(uacpy.Source(depths=50.0, frequencies=100.0),
                      _dense_receiver(), sound_speed=1500.0)


def _dense_map(kind, unit, data):
    return Field(data=data.reshape(_DENSE_DEPTHS.size, _DENSE_RANGES.size),
                 coords={'depth': _DENSE_DEPTHS, 'range': _DENSE_RANGES},
                 kind=kind, unit=unit, model='test')


def _dense_rays():
    return Rays(rays=[{'r': np.linspace(0.0, 4000.0, 20),
                       'z': np.linspace(10.0, 60.0, 20),
                       'launch_angle_deg': 0.0, 'n_top_bounces': 0,
                       'n_bot_bounces': 0}],
                receiver_depths=_DENSE_DEPTHS, receiver_ranges=_DENSE_RANGES,
                source_depths=np.array([50.0]), model='Bellhop')


def _overview_env_panel(**kw):
    from uacpy.data import BathyGrid
    grid = BathyGrid(lats=np.linspace(36, 44, 8),
                     lons=np.linspace(0, 10, 10),
                     depths=np.full((8, 10), 1000.0))
    _, axes = plots.plot_overview(
        _flat_env(), grid, map_kwargs=dict(basemap=False, relief=False), **kw)
    return axes[2]


#: Each plotter that draws the receiver lattice, called with its receivers
#: and the keywords given, returning the panel they are drawn on.
_RECEIVER_DRAWERS = {
    'plot_field': lambda **kw: uacpy.plot.plot_field(
        _dense_field(), env=_flat_env(), receiver=_dense_receiver(), **kw)[1],
    'Field.plot': lambda **kw: _dense_field().plot(
        env=_flat_env(), receiver=_dense_receiver(), **kw)[1],
    'compare_models': lambda **kw: uacpy.plot.compare_models(
        [_dense_field(), _dense_field()], env=_flat_env(),
        receiver=_dense_receiver(), **kw)[1].ravel()[0],
    'plot_signal_excess': lambda **kw: uacpy.plot.plot_signal_excess(
        _dense_map('signal_excess', 'dB', np.linspace(
            -20.0, 40.0, _DENSE_DEPTHS.size * _DENSE_RANGES.size)),
        env=_flat_env(), receiver=_dense_receiver(), **kw)[1],
    'plot_detection_probability':
        lambda **kw: uacpy.plot.plot_detection_probability(
            _dense_map('probability_of_detection', '1', np.linspace(
                0.0, 1.0, _DENSE_DEPTHS.size * _DENSE_RANGES.size)),
            env=_flat_env(), receiver=_dense_receiver(), **kw)[1],
    'plot_environment': lambda **kw: uacpy.plot.plot_environment(
        _flat_env(), receiver=_dense_receiver(), **kw)[1],
    'Environment.plot': lambda **kw: _flat_env().plot(
        receiver=_dense_receiver(), **kw)[1],
    'plot_overview': lambda **kw: _overview_env_panel(
        receiver=_dense_receiver(), **kw),
    'plot_rays': lambda **kw: uacpy.plot.plot_rays(_dense_rays(), **kw)[1],
}


def _receiver_dots(ax):
    """``(ranges km, depths m)`` of the receiver markers on ``ax``."""
    from uacpy.visualization.plots._overlays import ZORDER_RECEIVERS
    line = next(ln for ln in ax.lines if ln.get_zorder() == ZORDER_RECEIVERS)
    return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


class TestReceiverMarkerDecimation:
    """``receiver_depth_decimation`` / ``receiver_range_decimation`` keep
    every n-th receiver from the first, on every plotter that draws the
    receiver lattice, by the rule the vector plotters' arrows take
    (``arrow_depth_decimation`` / ``arrow_range_decimation``); unset, each
    axis is thinned to what the panel holds, first and last receiver
    included."""

    @pytest.mark.parametrize('name', _RECEIVER_DRAWERS)
    @pytest.mark.parametrize('depth_every, range_every', [(3, 4), (2, 5)])
    def test_a_decimation_keeps_every_nth_receiver(self, name, depth_every,
                                                   range_every):
        ax = _RECEIVER_DRAWERS[name](receiver_depth_decimation=depth_every,
                                     receiver_range_decimation=range_every)
        x_km, y = _receiver_dots(ax)
        np.testing.assert_allclose(np.unique(y), _DENSE_DEPTHS[::depth_every])
        np.testing.assert_allclose(np.unique(x_km),
                                   _DENSE_RANGES[::range_every] / 1e3)

    @pytest.mark.parametrize('name', _RECEIVER_DRAWERS)
    def test_an_axis_left_unset_keeps_the_automatic_lattice(self, name):
        """An axis left unset is thinned by the automatic lattice while the
        other takes its decimation."""
        auto_x, auto_y = _receiver_dots(_RECEIVER_DRAWERS[name]())
        x_km, y = _receiver_dots(
            _RECEIVER_DRAWERS[name](receiver_depth_decimation=1))
        np.testing.assert_allclose(np.unique(y), _DENSE_DEPTHS)
        np.testing.assert_allclose(np.unique(x_km), np.unique(auto_x))
        assert np.unique(auto_y).size < _DENSE_DEPTHS.size

    @pytest.mark.parametrize('bad', [0, -1, 2.5, True, 'two', np.nan])
    @pytest.mark.parametrize('keyword', ['receiver_depth_decimation',
                                         'receiver_range_decimation'])
    def test_a_decimation_is_a_whole_number_of_receivers(self, keyword, bad):
        for name, draw in _RECEIVER_DRAWERS.items():
            with pytest.raises(ConfigurationError) as excinfo:
                draw(**{keyword: bad})
            assert excinfo.value.code == 'count.not_whole', name
            assert excinfo.value.parameter == keyword, name

    @pytest.mark.parametrize('keyword', ['receiver_depth_decimation',
                                         'receiver_range_decimation'])
    def test_a_decimation_with_no_receiver_drawn_is_refused(self, keyword):
        env = _flat_env()
        cells = _DENSE_DEPTHS.size * _DENSE_RANGES.size
        for draw in (
                lambda: uacpy.plot.plot_field(_dense_field(), env=env,
                                              **{keyword: 2}),
                lambda: uacpy.plot.compare_models(
                    [_dense_field(), _dense_field()], env=env,
                    **{keyword: 2}),
                lambda: uacpy.plot.plot_signal_excess(
                    _dense_map('signal_excess', 'dB',
                               np.linspace(-20.0, 40.0, cells)),
                    **{keyword: 2}),
                lambda: uacpy.plot.plot_detection_probability(
                    _dense_map('probability_of_detection', '1',
                               np.linspace(0.0, 1.0, cells)),
                    **{keyword: 2}),
                lambda: uacpy.plot.plot_environment(env, **{keyword: 2}),
                lambda: _overview_env_panel(**{keyword: 2}),
                lambda: uacpy.plot.plot_rays(_dense_rays(),
                                             show_receivers=False,
                                             **{keyword: 2})):
            with pytest.raises(ConfigurationError) as excinfo:
                draw()
            assert excinfo.value.code == 'plot.keyword_unused'
            assert excinfo.value.parameter == keyword
            assert f'{keyword}=' in str(excinfo.value)

    def test_a_line_cut_refuses_a_decimation_with_a_code(self):
        """A field cut to one axis draws no receiver lattice; the decimation
        is refused with the receiver it would thin, under the code every
        unused plot keyword carries."""
        with pytest.raises(ConfigurationError) as excinfo:
            uacpy.plot.plot_field(_dense_field().at(depth=50.0),
                                  receiver=_dense_receiver(),
                                  receiver_depth_decimation=2)
        assert excinfo.value.code == 'plot.keyword_unused'
        assert excinfo.value.parameter in ('receiver',
                                           'receiver_depth_decimation')

    def test_the_ray_plot_names_its_own_switch(self):
        with pytest.raises(ConfigurationError) as excinfo:
            _dense_rays().plot(show_receivers=False,
                               receiver_range_decimation=2)
        assert excinfo.value.code == 'plot.keyword_unused'
        assert 'show_receivers=True' in str(excinfo.value)


class TestPlotArrivals:
    def test_stem_plot(self):
        arr = Arrivals(
            arrivals=[
                {'delay': 0.5, 'amplitude': 1.0, 'phase': 0.0,
                 'n_top_bounces': 0, 'n_bot_bounces': 0, 'source_angle_deg': 0,
                 'receiver_angle_deg': 0, 'kind': 'direct',
                 'src_idx': 0, 'depth_idx': 0, 'range_idx': 0},
                {'delay': 0.7, 'amplitude': 0.5, 'phase': 1.0,
                 'n_top_bounces': 1, 'n_bot_bounces': 0, 'source_angle_deg': 0,
                 'receiver_angle_deg': 0, 'kind': 'surface',
                 'src_idx': 0, 'depth_idx': 0, 'range_idx': 0},
            ],
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            model='Bellhop',
        )
        fig, ax = arr.plot()
        plt.close(fig)


class TestPlotCovariance:
    def test_dispatch_draws_csdm_image(self):
        rng = np.random.default_rng(0)
        C = rng.standard_normal((1, 4, 4)) + 1j * rng.standard_normal((1, 4, 4))
        cov = Covariance(covariance=C, model='OASN', frequencies=200.0)
        fig, ax = cov.plot()
        # One imshow image of |C|, titled with the slice frequency.
        assert len(ax.images) == 1
        assert ax.get_title() == 'Covariance at 200.0 Hz'
        plt.close(fig)

    def test_without_a_frequency_the_default_caption_is_drawn(self):
        cov = Covariance(covariance=np.eye(3)[None].astype(complex))
        for title, drawn in ((None, 'Covariance'), ('', ''), ('C', 'C')):
            fig, ax = cov.plot(title=title)
            assert ax.get_title() == drawn
            plt.close(fig)

    def test_the_covariance_and_replica_maps_take_a_colormap(self):
        """Every other heatmap view takes ``cmap=``; these two had their
        map hard-coded. ``None`` keeps the colours named in style.py."""
        from uacpy.visualization.style import (MAGNITUDE_COLORMAP,
                                               REPLICA_COLORMAP)
        cov = Covariance(covariance=np.eye(3)[None].astype(complex),
                         frequencies=200.0)
        rep = Replicas(replicas=np.ones((1, 3, 4, 2), dtype=complex),
                       candidates={'depth': np.linspace(10.0, 50.0, 3),
                                   'range': np.linspace(1e3, 4e3, 4)},
                       frequencies=200.0)
        for result, default in ((cov, MAGNITUDE_COLORMAP),
                                (rep, REPLICA_COLORMAP)):
            fig, ax = result.plot()
            assert (ax.images + ax.collections)[0].get_cmap().name == default
            plt.close(fig)
            fig, ax = result.plot(cmap='cividis')
            assert (ax.images + ax.collections)[0].get_cmap().name == 'cividis'
            plt.close(fig)


class TestPlotReplicas:
    def test_dispatch_draws_replica_field(self):
        rng = np.random.default_rng(1)
        R = (rng.standard_normal((1, 3, 4, 1, 2))
             + 1j * rng.standard_normal((1, 3, 4, 1, 2)))
        rep = Replicas(replicas=R,
                       candidates={'depth': np.linspace(10.0, 50.0, 3),
                                   'x': np.linspace(100.0, 400.0, 4),
                                   'y': [0.0]},
                       model='OASN', frequencies=200.0)
        fig, ax = rep.plot()
        # One (z, x) pcolormesh of |R| with the depth axis pointing down.
        meshes = [c for c in ax.collections if hasattr(c, 'get_coordinates')]
        assert len(meshes) == 1
        assert ax.yaxis_inverted()
        plt.close(fig)

    def test_a_depth_range_bank_draws_without_a_y_plane(self):
        """A vertical-array replica bank (``sonar.replica_bank``) is a
        ``(depth, range)`` grid: it draws with no ``y`` cut in its title."""
        R = np.ones((1, 3, 4, 2), dtype=complex)
        rep = Replicas(replicas=R,
                       candidates={'depth': np.linspace(10.0, 50.0, 3),
                                   'range': np.linspace(1000.0, 4000.0, 4)},
                       frequencies=200.0)
        fig, ax = rep.plot()
        assert ax.get_title() == 'Replica |R|, element 0, 200 Hz'
        assert ax.get_xlim()[1] < 10.0          # km, not m
        plt.close(fig)

    def test_the_candidate_grid_is_drawn_on_the_ambiguity_surfaces_axes(self):
        """Range in km, depth in m, as plot_matched_field draws the surface
        built from these replicas; the default title names the y plane cut,
        and ``y_idx`` picks another."""
        R = np.zeros((1, 3, 4, 2, 2), dtype=complex)
        R[..., 1, :] = 1.0
        rep = Replicas(replicas=R,
                       candidates={'depth': np.linspace(10.0, 50.0, 3),
                                   'x': np.linspace(1000.0, 4000.0, 4),
                                   'y': [0.0, 250.0]},
                       model='OASN', frequencies=200.0)
        fig, ax = rep.plot()
        assert ax.get_xlabel() == 'Candidate x (km)'
        assert ax.get_ylabel() == 'Candidate depth (m)'
        assert ax.get_xlim()[1] < 10.0          # km, not m
        assert ax.get_title() == 'Replica |R|, element 0, 200 Hz, y = 0 m'
        assert np.all(ax.collections[0].get_array() == 0.0)
        plt.close(fig)
        fig, ax = rep.plot(y_index=1)
        assert ax.get_title().endswith('y = 250 m')
        assert np.all(ax.collections[0].get_array() == 1.0)
        plt.close(fig)
        with pytest.raises(ConfigurationError, match='y_index=2'):
            rep.plot(y_index=2)


class TestPlotEnvironment:
    def test_flat_env(self, env):
        fig, _ = env.plot()
        plt.close(fig)


class TestDataAttributionFootnote:
    """An environment plot stamps the environment's data attribution as a
    ``Data:`` footnote on the figure it is drawn in, its own or the caller's
    (``ax=``); ``show_data_credit=False`` leaves the figure unstamped."""

    @pytest.fixture
    def fetched_env(self, env):
        # A fetched env carries data_sources; give this hand-built one a
        # record directly.
        from uacpy.data.sources import SOURCES, DataProvenance
        env.extra_data_sources = (DataProvenance(source=SOURCES['gebco']),)
        return env

    @staticmethod
    def _data_texts(fig):
        return [t for t in fig.texts if t.get_text().startswith('Data:')]

    def test_footnote_drawn_from_env_data_sources(self, fetched_env):
        fig, _ = fetched_env.plot()
        notes = self._data_texts(fig)
        assert len(notes) == 1
        assert 'GEBCO' in notes[0].get_text()
        plt.close(fig)

    def test_data_source_false_suppresses(self, fetched_env):
        fig, _ = fetched_env.plot(show_data_credit=False)
        assert not self._data_texts(fig)
        plt.close(fig)

    def test_explicit_ax_credits_the_callers_figure(self, fetched_env):
        fig, ax = plt.subplots()
        fetched_env.plot(ax=ax)
        notes = self._data_texts(fig)
        assert len(notes) == 1 and 'GEBCO' in notes[0].get_text()
        plt.close(fig)

    def test_a_fetched_sound_speed_profile_credits_its_dataset(self):
        """plot_ssp credits the profile's own data sources, on its own
        figure and in a caller's; a hand-built profile credits nothing."""
        from uacpy.data.sources import SOURCES, DataProvenance
        woa = SOURCES['woa23'].attribution
        ssp = uacpy.SoundSpeedProfile.from_pairs(
            np.array([[0.0, 1500.0], [100.0, 1490.0]]))
        ssp.data_sources = (DataProvenance(source=SOURCES['woa23']),)
        own, _ = ssp.plot()
        caller, ax = plt.subplots()
        plots.plot_ssp(ssp, ax=ax)
        bare, _ = plots.plot_ssp(np.array([1500.0, 1490.0]),
                                 depths=np.array([0.0, 100.0]))
        try:
            for fig in (own, caller):
                assert fig.get_supxlabel() == f'Data: {woa}'
            assert not self._data_texts(bare)
        finally:
            for fig in (own, caller, bare):
                plt.close(fig)

    def test_a_fetched_absorption_credits_its_water(self):
        """plot_absorption credits the water a fetched law was built from,
        on its own figure and in a caller's; water typed by hand credits
        nothing."""
        from uacpy.data.sources import SOURCES, DataProvenance
        woa = SOURCES['woa23'].attribution
        law = uacpy.FrancoisGarrison(
            temperature=10.0, salinity=35.0, pH=8.0,
            data_sources=(DataProvenance(source=SOURCES['woa23']),))
        own, _ = law.table([1000.0, 10000.0]).plot()
        caller, ax = plt.subplots()
        plots.plot_absorption(law.table([1000.0, 10000.0]), ax=ax)
        typed, _ = uacpy.Thorp().table([1000.0, 10000.0]).plot()
        try:
            for fig in (own, caller):
                assert fig.get_supxlabel() == f'Data: {woa}'
            assert not self._data_texts(typed)
        finally:
            for fig in (own, caller, typed):
                plt.close(fig)

    def test_a_fetched_range_profile_credits_its_dataset(self):
        from uacpy.data.sources import SOURCES, DataProvenance
        bathymetry = Bathymetry(
            ranges=np.array([0.0, 5000.0]), depths=np.array([100.0, 120.0]),
            data_sources=(DataProvenance(source=SOURCES['gebco']),))
        fig, _ = bathymetry.plot()
        try:
            assert fig.get_supxlabel() == (
                f"Data: {SOURCES['gebco'].attribution}")
        finally:
            plt.close(fig)


class TestBottomTitles:
    """The default bottom titles must name the bottom's *shape*. A class name
    no longer discriminates — ``core.bottom`` declares one ``Bottom``."""

    @staticmethod
    def _layer(**kw):
        from uacpy.core.environment import SedimentLayer
        return SedimentLayer(thickness=15, sound_speed=1650, density=1.6,
                             attenuation=0.4, **kw)

    @staticmethod
    def _column(layers):
        from uacpy.core import BoundaryProperties
        from uacpy.core.environment import SeabedColumn
        return SeabedColumn(
            layers=layers,
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=2000, density=2.0,
                                         attenuation=0.2))

    def _env(self, bottom):
        return uacpy.Environment(name='bt', bathymetry=[(0, 100), (5000, 120)],
                                 ssp=[(0, 1500), (120, 1490)], bottom=bottom)

    @pytest.fixture
    def bottoms(self):
        from uacpy.core.bottom import Bottom
        return {
            'half-space': Bottom.from_column(self._column([])),
            'layered': Bottom.from_column(self._column([self._layer()])),
            'range-dependent half-space, 2 ranges': Bottom.from_columns(
                [self._column([]), self._column([])], ranges=[0.0, 5000.0]),
            'range-dependent layered, 2 ranges': Bottom.from_columns(
                [self._column([self._layer()]), self._column([self._layer()])],
                ranges=[0.0, 5000.0]),
        }

    def test_environment_title_names_the_shape(self, bottoms):
        """The panel is the whole cross-section, so the title names the
        environment first and the seabed's shape after it."""
        for expected, bottom in bottoms.items():
            fig, ax = self._env(bottom).plot(show_data_credit=None)
            assert ax.get_title() == f"bt — seabed: {expected}"
            plt.close(fig)
        env = self._env(bottoms['half-space'])
        env.name = 'unnamed'
        fig, ax = env.plot(show_data_credit=None)
        assert ax.get_title() == "Environment — seabed: half-space"
        plt.close(fig)

    def test_bottom_properties_title_names_the_shape(self, bottoms):
        for expected, bottom in bottoms.items():
            fig, _ = plots.plot_bottom_properties(self._env(bottom),
                                                  show_data_credit=None)
            assert fig._suptitle.get_text() == f"Seabed properties — {expected}"
            plt.close(fig)

    @pytest.mark.parametrize('title, drawn', [('Custom', 'Custom'), ('', '')])
    def test_bottom_properties_draws_the_title_given(self, bottoms, title,
                                                     drawn):
        """As its docstring says: a title replaces the caption, ``''``
        draws none."""
        fig, _ = plots.plot_bottom_properties(
            self._env(bottoms['half-space']), title=title,
            show_data_credit=None)
        assert fig._suptitle.get_text() == drawn
        plt.close(fig)

    def test_explicit_title_wins(self, env):
        fig, ax = env.plot(title='Custom')
        assert ax.get_title() == 'Custom'
        plt.close(fig)


def test_every_bar_beside_one_axes_takes_one_width():
    """A TL map, a spectrogram, a Wigner-Ville image, a scalogram and a
    modes heatmap drawn into same-sized axes keep plot areas of one size:
    each bar takes the house share of its axes (style.COLORBAR_FRACTION),
    where matplotlib's default took three times plot_field's."""
    from uacpy.visualization.style import COLORBAR_FRACTION, COLORBAR_PAD
    f = np.linspace(10.0, 400.0, 40)
    t = np.linspace(0.0, 1.0, 30)
    tl = Field(data=np.full((5, 6), 70.0),
               coords={'depth': np.linspace(0.0, 100.0, 5),
                       'range': np.linspace(100.0, 600.0, 6)}, unit='dB')
    modes = Modes(k=np.array([0.8 + 1e-5j, 0.7 + 1e-5j]),
                  phi=np.ones((3, 2)), depths=np.array([0.0, 50.0, 100.0]),
                  model='Kraken', frequencies=[100.0])
    draw = {
        'field': lambda ax: plots.plot_field(tl, ax=ax),
        'spectrogram': lambda ax: plots.plot_spectrogram(
            f, t, np.ones((f.size, t.size)), ax=ax),
        'wigner_ville': lambda ax: plots.plot_wigner_ville(
            f, t, np.ones((f.size, t.size)), ax=ax),
        'cwt': lambda ax: plots.plot_cwt(f, np.ones((f.size, 64)), 128.0,
                                         ax=ax),
        'modes_heatmap': lambda ax: plots.plot_modes_heatmap(modes, ax=ax),
    }
    widths = {}
    try:
        for name, call in draw.items():
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                call(ax)
            fig.canvas.draw()
            widths[name] = ax.get_position().width
        assert max(widths.values()) - min(widths.values()) < 1e-6, widths
        # matplotlib's default axes is 0.775 of the figure wide; the bar
        # and its gap take their fractions of it.
        assert widths['field'] == pytest.approx(
            0.775 * (1.0 - COLORBAR_FRACTION - COLORBAR_PAD), rel=1e-6)
    finally:
        plt.close('all')


def test_the_environment_section_shows_water_above_z0_and_a_rough_surface():
    """A profile starting above z = 0 (a sensor offset; the AT engines put
    the surface there) is drawn from its first depth, not cut at 0 m, and a
    rough surface is named with its RMS roughness."""
    env = uacpy.Environment(bathymetry=80.0,
                            ssp=[(-0.5, 1500.0), (40.0, 1495.0), (80.0, 1490.0)],
                            bottom=1650.0,
                            surface=uacpy.BoundaryProperties(roughness=0.4))
    fig, ax = env.plot(show_data_credit=None)
    try:
        assert min(ax.get_ylim()) == pytest.approx(-0.5)
        assert any(t.get_text() == 'rough surface, σ = 0.4 m RMS'
                   for t in ax.texts)
    finally:
        plt.close(fig)
    fig, ax = uacpy.Environment(bathymetry=80.0, ssp=1500.0,
                                bottom=1650.0).plot(show_data_credit=None)
    try:
        assert min(ax.get_ylim()) == 0.0
        assert not any('rough' in t.get_text() for t in ax.texts)
    finally:
        plt.close(fig)


def test_the_single_axes_carrier_plots_title_in_the_house_style():
    """One title style: the environment section, a range profile, a sound-
    speed profile and a bathymetry map caption their axes as every other
    single-axes plotter does (matplotlib's own title weight and size, not
    bold/large), and a sound-speed profile draws its default caption."""
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (1000.0, 120.0)],
                            ssp=[(0.0, 1500.0), (100.0, 1490.0)],
                            bottom=1650.0, name='bt')
    lats, lons = np.linspace(40.0, 41.0, 5), np.linspace(-5.0, -4.0, 6)
    depth = np.full((5, 6), 100.0)
    reference = plt.figure().add_subplot().set_title('x')
    drawn = {'environment': env.plot(show_data_credit=None),
             'range profile': env.bathymetry.plot(),
             'ssp': env.ssp.plot(),
             'map': plots.plot_bathymetry_map(lats, lons, depth,
                                              basemap=False)}
    try:
        for name, (fig, ax) in drawn.items():
            assert ax.title.get_fontweight() == reference.get_fontweight(), \
                name
            assert ax.title.get_fontsize() == reference.get_fontsize(), name
        assert drawn['ssp'][1].get_title() == 'Sound-speed profile'
        assert env.ssp.plot(title='')[1].get_title() == ''
    finally:
        plt.close('all')


class TestPlotRangeProfile:
    def test_title_distinguishes_bathymetry_from_altimetry(self):
        bathy = uacpy.Bathymetry(ranges=[0.0, 1000.0], depths=[100.0, 120.0])
        alti = uacpy.Altimetry(ranges=[0.0, 1000.0], heights=[0.0, 1.0])
        fig, ax = bathy.plot()
        assert ax.get_title() == 'Bathymetry profile'
        plt.close(fig)
        fig, ax = alti.plot()
        assert ax.get_title() == 'Altimetry profile'
        plt.close(fig)


class TestPlotSSP:
    def test_profile_input_depth_down_single_line(self):
        ssp = uacpy.SoundSpeedProfile.from_pairs([(0, 1520), (100, 1490),
                                                  (200, 1480)])
        fig, ax = ssp.plot()
        assert ax.get_xlabel() == 'Sound speed (m/s)'
        assert ax.get_ylabel() == 'Depth (m)'
        assert ax.yaxis_inverted()          # depth positive down
        assert len(ax.lines) == 1
        plt.close(fig)

    def test_environment_input(self, env):
        fig, ax = env.ssp.plot()             # isovelocity env
        assert len(ax.lines) == 1
        plt.close(fig)

    def test_range_dependent_one_line_per_range(self):
        ssp = uacpy.SoundSpeedProfile.from_2d(
            depths=[0, 100, 200], ranges=[0, 5000, 10000],
            matrix=np.array([[1520, 1510, 1500],
                             [1500, 1495, 1490],
                             [1480, 1478, 1475]]))
        fig, ax = ssp.plot()
        assert len(ax.lines) == 3            # one per range column
        assert len(fig.axes) > 1             # range colorbar
        plt.close(fig)

    def test_into_existing_axis_not_double_inverted(self):
        fig, ax = plt.subplots()
        ax.invert_yaxis()                    # already depth-down
        ssp = uacpy.SoundSpeedProfile.from_pairs([(0, 1500), (100, 1490)])
        _, ax_out = ssp.plot(ax=ax)
        assert ax_out is ax and ax.yaxis_inverted()
        plt.close(fig)

    def test_bad_input_raises(self):
        from uacpy.visualization.plots.environment import plot_ssp
        with pytest.raises(ConfigurationError,
                           match='pass an Environment or a SoundSpeedProfile'):
            plot_ssp(42)

    def test_the_speed_ticks_of_a_shallow_profile_do_not_overprint(self):
        """Neighbouring speed tick labels never overlap on the default 5-inch
        panel. A 20 m/s profile — the common shallow-water case — is the
        span on which matplotlib's own tick count puts eleven 6-character
        labels ("1480.0", "1482.5", …) side by side, so it is the case that
        needs the tick cap."""
        ssp = uacpy.SoundSpeedProfile.from_pairs(
            [(0, 1500), (30, 1485), (100, 1480)])
        fig, ax = ssp.plot()
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.get_xticklabels()
                 if t.get_text()]
        for a, b in zip(boxes, boxes[1:]):
            assert a.x1 < b.x0, (a, b)
        plt.close(fig)


class TestPlotBottomProperties:
    def _env(self, bottom, bathy=None):
        from uacpy.core import Environment
        return Environment(name='bp', bathymetry=bathy or [(0, 100), (5000, 120)],
                           ssp=[(0, 1500), (120, 1490)], bottom=bottom)

    def test_elastic_layered_shows_five_panels(self):
        from uacpy.core import BoundaryProperties
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        lay = SeabedColumn(
            layers=[SedimentLayer(thickness=15, sound_speed=1650, density=1.6,
                                  attenuation=0.4, shear_speed=300,
                                  shear_attenuation=0.3)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=2000, density=2.0,
                                         attenuation=0.2, shear_speed=600,
                                         shear_attenuation=0.5))
        fig, axes = plots.plot_bottom_properties(self._env(lay), show_data_credit=None)
        # cp, cs, ρ, αp, αs all present and non-zero → 5 visible panels.
        assert sum(a.get_visible() for a in axes.ravel()) == 5
        plt.close(fig)

    def test_fluid_halfspace_skips_shear(self):
        from uacpy.core import BoundaryProperties
        hs = BoundaryProperties(acoustic_type='half-space', sound_speed=1800,
                                density=1.8, attenuation=0.3)
        fig, axes = plots.plot_bottom_properties(self._env(hs), show_data_credit=None)
        # No shear → cp, ρ, αp only.
        assert sum(a.get_visible() for a in axes.ravel()) == 3
        plt.close(fig)

    def test_properties_filter(self):
        from uacpy.core import BoundaryProperties
        hs = BoundaryProperties(acoustic_type='half-space', sound_speed=1800,
                                density=1.8, attenuation=0.3)
        fig, axes = plots.plot_bottom_properties(
            self._env(hs), properties=['cp'], show_data_credit=None)
        assert sum(a.get_visible() for a in axes.ravel()) == 1
        plt.close(fig)

    @staticmethod
    def _deep_thin_layer(thickness):
        from uacpy.core import BoundaryProperties, Environment
        from uacpy.core.environment import SeabedColumn, SedimentLayer
        column = SeabedColumn(
            layers=[SedimentLayer(thickness=thickness, sound_speed=1450,
                                  density=1.4, attenuation=0.2)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=1800, density=1.9,
                                         attenuation=0.3))
        return Environment(name='deep', bathymetry=1000.0,
                           ssp=[(0, 1500), (1000, 1490)], bottom=column)

    @pytest.mark.parametrize('thickness', [0.5, 2.0])
    def test_a_thin_layer_under_deep_water_is_drawn(self, thickness):
        """At 1000 m an evenly spaced grid from the surface stepped 6 m and
        a 0.5 m layer fell between two samples: the cp panel held only the
        half-space."""
        fig, axes = plots.plot_bottom_properties(
            self._deep_thin_layer(thickness), properties=['cp'],
            show_data_credit=None)
        drawn = np.asarray(axes.ravel()[0].collections[0].get_array())
        assert 1450.0 in set(np.unique(drawn[np.isfinite(drawn)]))
        plt.close(fig)

    @pytest.mark.parametrize('prop', ['density', 'attenuation'])
    def test_the_layer_of_lowest_value_is_not_drawn_in_the_water_colour(
            self, prop):
        """The density and attenuation maps start at white / #ffffcc; the
        layer holding a panel's minimum (the thin layer's 1.4 g/cm³ and
        0.2 dB/λ here) must not take the white of the blank water column."""
        from matplotlib.colors import to_rgb
        fig, axes = plots.plot_bottom_properties(
            self._deep_thin_layer(2.0), properties=[prop],
            show_data_credit=None)
        ax = axes.ravel()[0]
        mesh = ax.collections[0]
        values = np.asarray(mesh.get_array(), dtype=float)
        lowest = mesh.cmap(mesh.norm(np.nanmin(values)))[:3]
        # #ffffcc sits 0.2 from white; the map's 0.25 point 0.46 (bone_r).
        assert np.linalg.norm(np.subtract(lowest,
                                          to_rgb(ax.get_facecolor()))) > 0.3
        plt.close(fig)

    def test_the_depth_axis_spans_the_seabed_not_the_water_above_it(self):
        fig, axes = plots.plot_bottom_properties(
            self._deep_thin_layer(2.0), properties=['cp'],
            show_data_credit=None)
        bottom, top = axes.ravel()[0].get_ylim()
        assert 970.0 <= top < 1000.0 < 1002.0 < bottom <= 1030.0
        plt.close(fig)


class TestPlotModes:
    @pytest.fixture
    def modes(self):
        depths = np.linspace(0, 100, 21)
        n = 5
        phi = np.zeros((21, n))
        k = np.empty(n, dtype=complex)
        for m in range(n):
            kz = (m + 0.5) * np.pi / 100.0
            phi[:, m] = np.sin(kz * depths)
            k[m] = np.sqrt((2 * np.pi * 100 / 1500) ** 2 - kz ** 2 + 0j)
        return Modes(k=k, phi=phi, depths=depths, model='Test', frequencies=100.0)

    def test_plot_mode_functions(self, modes):
        fig, _ = modes.plot()
        plt.close(fig)

    def test_mode_shapes_mark_the_untrapped_roots_and_the_seabed(self, modes):
        """A mode at or above the seabed speed (``modes.trapped`` False) is
        dotted, labelled and counted in the caption, and the seabed of the
        set's media table — the top of the first medium below the water, or
        the half-space top — is the seafloor line; a set with no table draws
        neither."""
        from uacpy.core.results import MediaTable
        fastest = int(np.argmax(modes.phase_speeds))
        cb = float(modes.phase_speeds[fastest]) - 1.0
        for media, seabed in (
                (MediaTable(water_density=1.0, tops=(0.0,), densities=(1.0,),
                            bottom_depth=100.0, halfspace_sound_speed=cb),
                 100.0),
                (MediaTable(water_density=1.0, tops=(0.0, 100.0),
                            densities=(1.0, 1.6), bottom_depth=110.0,
                            halfspace_sound_speed=cb), 100.0)):
            own = Modes(k=modes.k, phi=modes.phi, depths=modes.depths,
                        model='Test', frequencies=100.0, media=media)
            fig, ax = plots.plot_mode_shapes(own)
            curves = {ln.get_label(): ln for ln in ax.lines
                      if ln.get_label().startswith('m=')}
            assert curves.pop(f'm={fastest + 1} (not trapped)'
                               ).get_linestyle() == ':'
            assert {ln.get_linestyle() for ln in curves.values()} == {'-'}
            assert ax.get_title() == ('Mode functions at 100 Hz (n=5, 1 not '
                                      'trapped)')
            floor = [ln for ln in ax.lines
                     if np.allclose(ln.get_ydata(), seabed)]
            assert len(floor) == 1 and max(ax.get_ylim()) > seabed
            plt.close(fig)
        fig, ax = plots.plot_mode_shapes(own, linestyle='-')
        assert {ln.get_linestyle() for ln in ax.lines
                if ln.get_label().startswith('m=')} == {'-'}
        plt.close(fig)
        fig, ax = plots.plot_mode_shapes(modes)
        assert ax.get_title() == 'Mode functions at 100 Hz (n=5)'
        assert len(ax.lines) == modes.n_modes
        assert {ln.get_linestyle() for ln in ax.lines} == {'-'}
        plt.close(fig)

    def test_plot_mode_wavenumbers(self, modes):
        fig, _ = plots.plot_mode_wavenumbers(modes)
        plt.close(fig)

    def test_plot_modes_heatmap(self, modes):
        fig, _ = plots.plot_modes_heatmap(modes)
        plt.close(fig)

    def test_an_unset_excitation_range_draws_the_stated_40_dB_floor(
            self, modes):
        pattern = modes.excitation_pattern(
            Source(depths=25.0, frequencies=100.0), sound_speed=1500.0)
        fig, ax = plots.plot_mode_excitation(pattern)
        assert ax.get_ylim()[0] == -40.0
        plt.close(fig)


class TestPlotReflectionCoefficient:
    def test_narrowband(self):
        rc = ReflectionCoefficient(
            angles_deg=np.linspace(0, 90, 91),
            magnitude=np.linspace(1.0, 0.0, 91),
            phase=np.zeros(91),
            model='Bounce',
        )
        fig, _ = rc.plot()
        plt.close(fig)

    def test_a_bounce_tables_critical_angle_is_ruled(self):
        """A Bounce run carries its critical angle (NaN under a slower
        seabed, None over a layered one); the loss view rules a finite one,
        draws no rule for NaN, and refuses None naming the routes that
        carry one."""
        kw = dict(angles_deg=np.linspace(0, 90, 91), model='Bounce',
                  magnitude=np.linspace(1.0, 0.1, 91), phase=np.zeros(91))
        fig, ax = ReflectionCoefficient(critical_angle_deg=33.557, **kw).plot(
            value='loss', mark_critical=True)
        rules = [ln for ln in ax.lines if np.ptp(ln.get_xdata()) == 0.0]
        assert len(rules) == 1 and rules[0].get_xdata()[0] == 33.557
        plt.close(fig)
        fig, ax = ReflectionCoefficient(critical_angle_deg=float('nan'),
                                        **kw).plot(value='loss',
                                                   mark_critical=True)
        assert len(ax.lines) == 1
        plt.close(fig)
        with pytest.raises(ConfigurationError,
                           match='critical_angle_deg is None') as info:
            ReflectionCoefficient(**kw).plot(value='loss', mark_critical=True)
        assert 'Bounce' in info.value.remediation

    def test_an_unlabelled_line_is_named_by_the_tables_model(self):
        """A legend the caller adds over two runs reads the model, and a
        table no model computed keeps the quantity's name."""
        kw = dict(angles_deg=np.linspace(0, 90, 91),
                  magnitude=np.linspace(1.0, 0.0, 91), phase=np.zeros(91))
        for model, expected in (('Bounce', 'Bounce'), ('', '|R|')):
            fig, ax = ReflectionCoefficient(model=model, **kw).plot()
            assert ax.lines[0].get_label() == expected
            plt.close(fig)

    def test_an_unlabelled_overlay_takes_the_next_colour(self):
        """A second table drawn on the same axes, with no label, is another
        colour (the cycle's next), and the axis no longer wears the first
        line's colour; a lone line still does."""
        import matplotlib as mpl
        from matplotlib.colors import to_hex
        kw = dict(angles_deg=np.linspace(0, 90, 91), phase=np.zeros(91))
        fig, ax = ReflectionCoefficient(
            magnitude=np.linspace(1.0, 0.1, 91), **kw).plot(value='loss')
        assert to_hex(ax.yaxis.label.get_color()) == to_hex(
            ax.lines[0].get_color())
        ReflectionCoefficient(magnitude=np.linspace(0.9, 0.2, 91),
                              **kw).plot(value='loss', ax=ax)
        first, second = (to_hex(ln.get_color()) for ln in ax.lines)
        assert first != second
        assert to_hex(ax.yaxis.label.get_color()) == to_hex(
            mpl.rcParams['axes.labelcolor'])
        plt.close(fig)

    def test_broadband(self):
        theta = np.linspace(0, 90, 31)
        freqs = np.linspace(50, 500, 10)
        R = np.tile(np.linspace(1.0, 0.0, 31)[:, None], (1, 10))
        rc = ReflectionCoefficient(
            angles_deg=theta, magnitude=R, phase=np.zeros_like(R),
            frequencies=freqs, model='Bounce',
        )
        fig, _ = rc.plot()
        plt.close(fig)


class TestReflectionPanelDrawsDecibelLoss:
    """``quantity='loss'`` draws ``-20 log10 |R|``, the form a reflection is
    read in against grazing angle. The default stays the linear magnitude.
    """

    @staticmethod
    def _narrowband(reflection_type=None):
        # |R| = 1 at grazing, 0.1 at normal: 0 dB of loss rising to 20 dB
        return ReflectionCoefficient(
            angles_deg=np.linspace(0, 90, 91),
            magnitude=np.linspace(1.0, 0.1, 91),
            phase=np.zeros(91), model='Bounce',
            reflection_type=reflection_type,
        )

    def test_the_curve_is_the_decibel_loss_of_the_magnitude(self):
        rc = self._narrowband()
        fig, ax = rc.plot(value='loss')
        try:
            y = ax.lines[0].get_ydata()
            assert y[0] == pytest.approx(0.0, abs=1e-9)
            assert y[-1] == pytest.approx(20.0, abs=1e-9)
            assert 'dB' in ax.get_ylabel()
            assert 'Reflection loss' in ax.get_title()
        finally:
            plt.close(fig)

    def test_the_default_is_the_linear_magnitude(self):
        rc = self._narrowband()
        fig, ax = rc.plot()
        try:
            y = ax.lines[0].get_ydata()
            assert y[0] == pytest.approx(1.0)
            assert y[-1] == pytest.approx(0.1)
            assert 'dB' not in ax.get_ylabel()
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('null', [0.0, 1e-7])
    def test_a_loss_past_the_view_is_drawn_at_its_value(self, null):
        """The line is ``rc.dB``, the value the result reports: a null draws
        at the 600 dB no-energy marker and |R| = 1e-7 at 140 dB. The view
        stops at 120 dB so the real losses keep the axis."""
        rc = ReflectionCoefficient(
            angles_deg=np.linspace(0, 90, 3), magnitude=np.array([1.0, null, 1.0]),
            phase=np.zeros(3), model='Bounce',
        )
        fig, ax = rc.plot(value='loss')
        try:
            y = ax.lines[0].get_ydata()
            assert np.all(np.isfinite(y))
            np.testing.assert_array_equal(y, rc.dB)
            assert y[1] > 120.0
            assert ax.get_ylim() == pytest.approx((-6.0, 126.0))
        finally:
            plt.close(fig)

    def test_a_loss_inside_the_view_keeps_the_autoscaled_axis(self):
        """|R| = 1e-5 is 100 dB, under the 120 dB cut: the axis is
        matplotlib's own autoscale over the data, 0 to 100 dB plus 5 %."""
        rc = ReflectionCoefficient(
            angles_deg=np.linspace(0, 90, 3), magnitude=np.array([1.0, 1e-5, 1.0]),
            phase=np.zeros(3), model='Bounce',
        )
        fig, ax = rc.plot(value='loss')
        try:
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), rc.dB)
            assert ax.get_ylim() == pytest.approx((-5.0, 105.0))
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('null,clim_top,extend', [
        (1e-7, 120.0, 'max'), (1e-5, 100.0, 'neither')])
    def test_the_map_saturates_its_colours_past_the_view(
            self, null, clim_top, extend):
        R = np.ones((3, 2))
        R[1, 0] = null
        rc = ReflectionCoefficient(
            angles_deg=np.linspace(0, 90, 3), magnitude=R, phase=np.zeros_like(R),
            frequencies=np.array([100.0, 200.0]), model='Bounce',
        )
        fig, ax = rc.plot(value='loss')
        try:
            mesh = ax.collections[0]
            np.testing.assert_array_equal(
                np.asarray(mesh.get_array()).reshape(rc.dB.shape), rc.dB)
            assert mesh.get_clim() == pytest.approx((0.0, clim_top))
            assert _colorbars(fig)[0].extend == extend
        finally:
            plt.close(fig)

    def test_labelled_lines_overlay_on_a_neutral_axis(self):
        """``label=`` names a line and adds a legend; with labels the y axis
        keeps the default colour (one line's colour would claim the axis),
        while an unlabelled line colours it, ``color=`` included."""
        rc = self._narrowband()
        fig, ax = rc.plot(color='C2')
        try:
            assert ax.yaxis.label.get_color() == ax.lines[0].get_color()
        finally:
            plt.close(fig)
        fig, ax = rc.plot(label='a', color='C2', linestyle='--')
        rc.plot(label='b', ax=ax)
        try:
            assert [l.get_label() for l in ax.lines] == ['a', 'b']
            assert ax.lines[0].get_linestyle() == '--'
            assert [t.get_text() for t in ax.get_legend().get_texts()] == [
                'a', 'b']
            assert ax.yaxis.label.get_color() == plt.rcParams[
                'axes.labelcolor']
        finally:
            plt.close(fig)

    def test_the_phase_is_drawn_in_radians(self):
        rc = ReflectionCoefficient(angles_deg=np.linspace(0, 90, 10),
                                   magnitude=np.ones(10),
                                   phase=np.linspace(0.0, 3.0, 10))
        fig, ax = rc.plot(show_phase=True)
        try:
            twin = [a for a in fig.axes if a is not ax][0]
            np.testing.assert_allclose(twin.lines[0].get_ydata(), rc.phase)
            assert twin.get_ylabel() == 'Phase (rad)'
        finally:
            plt.close(fig)

    def test_a_line_knob_on_the_broadband_map_is_refused(self):
        rc = ReflectionCoefficient(angles_deg=[10.0, 20.0],
                                   magnitude=np.ones((2, 3)),
                                   phase=np.zeros((2, 3)),
                                   frequencies=[1.0, 2.0, 3.0])
        for kw in ({'label': 'a'}, {'color': 'k'}, {'mark_critical': True},
                   {'linestyle': '--'}):
            with pytest.raises(ConfigurationError, match='no effect on a '
                                                         'broadband result'):
                rc.plot(**kw)
        assert not plt.get_fignums()

    def test_a_keyword_the_view_does_not_take_names_the_users_call(self):
        """The line view forwards its other keywords to matplotlib's line,
        so ``rc.plot(colour='k')`` — a keyword neither takes — is refused
        naming ``ReflectionCoefficient.plot``, the call the user wrote, and
        matplotlib's reason, with no figure left open."""
        rc = self._narrowband()
        with pytest.raises(ConfigurationError,
                           match=r"^ReflectionCoefficient\.plot: a keyword "
                                 r"was passed(?s:.*)'colour'") as info:
            rc.plot(colour='k')
        assert '_plot_' not in str(info.value)
        assert 'who=' not in str(info.value)
        assert not plt.get_fignums()

    def test_a_transmission_run_is_named_transmission_loss(self):
        rc = self._narrowband('transmission')
        fig, ax = rc.plot(value='loss')
        try:
            assert 'Transmission loss' in ax.get_title()
            assert 'Reflection' not in ax.get_title()
        finally:
            plt.close(fig)

    def test_the_broadband_map_and_its_bar_follow(self):
        theta = np.linspace(0, 90, 31)
        R = np.tile(np.linspace(1.0, 0.1, 31)[:, None], (1, 10))
        rc = ReflectionCoefficient(
            angles_deg=theta, magnitude=R, phase=np.zeros_like(R),
            frequencies=np.linspace(50, 500, 10), model='Bounce',
        )
        fig, ax = rc.plot(value='loss')
        try:
            assert 'Reflection loss' in ax.get_title()
            bars = ''.join(cb.ax.get_ylabel() for cb in _colorbars(fig))
            assert 'dB' in bars
        finally:
            plt.close(fig)

    def test_an_unknown_value_is_refused(self):
        rc = self._narrowband()
        with pytest.raises(ConfigurationError, match='value'):
            rc.plot(value='decibels')


class TestReflectionCoefficientPanelNamesItsQuantity:
    """OASR returns a TRANSMISSION coefficient under
    ``reflection_type='transmission'`` — a different quantity from a
    reflection coefficient, and one that is not bounded by 1. The panel says
    which of the two it is drawing instead of labelling everything ``|R|``.
    """

    @staticmethod
    def _narrowband(reflection_type=None):
        return ReflectionCoefficient(
            angles_deg=np.linspace(0, 90, 91),
            magnitude=np.linspace(1.0, 0.0, 91),
            phase=np.zeros(91),
            model='OASR', reflection_type=reflection_type,
        )

    @staticmethod
    def _broadband(reflection_type=None):
        theta = np.linspace(0, 90, 31)
        R = np.tile(np.linspace(1.0, 0.0, 31)[:, None], (1, 10))
        return ReflectionCoefficient(
            angles_deg=theta, magnitude=R, phase=np.zeros_like(R),
            frequencies=np.linspace(50, 500, 10),
            model='OASR', reflection_type=reflection_type,
        )

    @pytest.mark.parametrize('build', ['_narrowband', '_broadband'])
    def test_a_transmission_run_is_titled_and_labelled_as_one(self, build):
        rc = getattr(self, build)('transmission')
        fig, ax = rc.plot()
        try:
            assert 'Transmission coefficient' in ax.get_title()
            assert 'Reflection' not in ax.get_title()
            assert '|T|' in (ax.get_ylabel() + ''.join(
                cb.ax.get_ylabel() for cb in _colorbars(fig)))
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('build', ['_narrowband', '_broadband'])
    @pytest.mark.parametrize('reflection_type', [None, 'P-P', 'P-SV'])
    def test_every_other_type_stays_a_reflection_coefficient(
            self, build, reflection_type):
        """Both sides of the branch: a missing key and the reflection-valued
        options all keep the |R| labelling, so the transmission case is the
        only one that changes."""
        rc = getattr(self, build)(reflection_type)
        fig, ax = rc.plot()
        try:
            assert 'Reflection coefficient' in ax.get_title()
            assert 'Transmission' not in ax.get_title()
        finally:
            plt.close(fig)


def _colorbars(fig):
    return [getattr(im, 'colorbar') for ax in fig.axes
            for im in ax.get_children()
            if getattr(im, 'colorbar', None) is not None]


class TestTLLimits:
    """The rule a TL map's colour limits are fitted by, wherever TL is
    drawn."""

    def test_the_fit_is_the_central_98_percent_on_a_10_dB_step(self):
        from uacpy.visualization.plots import _values
        assert _values._LOSS_LIMIT_PERCENTILES == (1.0, 99.0)
        assert _values._LOSS_LIMIT_STEP_DB == 10.0
        assert _values._loss_limits([np.linspace(33.0, 77.0, 500)]) == (
            30.0, 80.0)
        assert _values._loss_limits([np.full(4, np.nan)]) == (None, None)


class TestNoiseSonarPlotterSignatures:
    """Documented signatures of the noise / sonar free plotters, each with a
    minimal-call smoke."""

    @pytest.mark.parametrize('name, params, args, kwargs', [
        ('plot_roc', ('pfa', 'pd', 'ax', 'label'),
         (uacpy.sonar.roc_curve(2.0, n_points=16),), {}),
        ('plot_source_level', ('frequencies', 'level_dB', 'ax', 'label'),
         (np.array([63.0, 125.0, 250.0]),
          np.array([150.0, 148.0, 145.0])), {}),
        ('plot_weighting', ('frequencies', 'weighting_dB', 'ax', 'label'),
         (np.logspace(1, 5, 50),
          uacpy.noise.auditory_weighting(np.logspace(1, 5, 50), 'LF')), {}),
    ])
    def test_signature_and_smoke(self, name, params, args, kwargs):
        fn = getattr(plots, name)
        sig = inspect.signature(fn)
        assert all(p in sig.parameters for p in params)
        fig, ax = fn(*args, **kwargs)
        assert ax.has_data()
        plt.close(fig)


def test_the_weighting_plotter_draws_the_curve_it_is_handed():
    """``plot_weighting`` computes nothing: it draws the arrays
    ``auditory_weighting`` returns, and a group name is refused, naming
    that function."""
    f = np.logspace(1, 5, 50)
    w = uacpy.noise.auditory_weighting(f, 'HF')
    fig, ax = uacpy.plot.plot_weighting(f, w, label='HF')
    (line,) = ax.lines
    np.testing.assert_array_equal(line.get_ydata(), w)
    assert line.get_label() == 'HF'
    plt.close(fig)
    for group in ('HF', ['LF', 'HF']):
        with pytest.raises(ConfigurationError, match='auditory_weighting'):
            uacpy.plot.plot_weighting(group)
    assert not plt.get_fignums()


def test_the_weighting_axis_can_be_widened_to_the_whole_curve():
    """The default window stops at -40 dB, where the VHF curve over
    10 Hz-200 kHz is mostly below it; ``ymin=`` / ``ymax=`` widen it."""
    f = np.logspace(1.0, np.log10(2e5), 200)
    w = uacpy.noise.auditory_weighting(f, 'VHF')
    assert w.min() < -100.0
    fig, ax = uacpy.plot.plot_weighting(f, w)
    assert ax.get_ylim() == (-40.0, 5.0)
    plt.close(fig)
    fig, ax = uacpy.plot.plot_weighting(f, w, ymin=-120.0, ymax=10.0)
    assert ax.get_ylim() == (-120.0, 10.0)
    plt.close(fig)


class TestTheRocPlotterDrawsACurveItIsHanded:
    """``plot_roc`` computes nothing: it draws the ``RocCurve``
    ``uacpy.sonar.roc_curve`` returns, or two arrays."""

    def test_the_method_and_the_plotter_are_one_picture(self):
        curve = uacpy.sonar.roc_curve(2.0, n_points=16)
        drawn = []
        for fig, ax in (curve.plot(), plots.plot_roc(curve)):
            (line,) = ax.lines
            drawn.append((line.get_xdata().tolist(), line.get_ydata().tolist(),
                          line.get_label()))
            plt.close(fig)
        assert drawn[0] == drawn[1]
        assert list(drawn[0][:2]) == [curve.pfa.tolist(), curve.pd.tolist()]
        assert drawn[0][2] == "d'=2 (d=4.0)"

    def test_curves_overlay_through_ax(self):
        fig, ax = uacpy.sonar.roc_curve(1.0).plot()
        uacpy.sonar.roc_curve(3.0).plot(ax=ax)
        assert [line.get_label() for line in ax.lines] == [
            "d'=1 (d=1.0)", "d'=3 (d=9.0)"]
        plt.close(fig)

    def test_a_deflection_is_refused_naming_roc_curve(self):
        with pytest.raises(ConfigurationError, match=r'roc_curve\(d\)'):
            plots.plot_roc(2.0)
        assert not plt.get_fignums()


class TestTheSonarBudgetDrawsTheTermsItIsHanded:
    """``plot_sonar_budget`` draws each term of the active sonar equation it
    is given against range, and computes nothing."""

    RANGES = np.linspace(200.0, 10_000.0, 25)

    def test_each_term_is_one_named_line_on_the_km_axis(self):
        el = np.linspace(120.0, 60.0, self.RANGES.size)
        rl = np.linspace(110.0, 40.0, self.RANGES.size)
        fig, ax = plots.plot_sonar_budget(
            self.RANGES, echo_level_dB=el, reverberation_level_dB=rl,
            noise_background_dB=45.0)
        echo, reverb, noise = ax.lines
        assert [echo.get_label(), reverb.get_label(), noise.get_label()] == [
            'echo level  EL', 'reverberation  RL', 'noise background  NL − DI']
        np.testing.assert_allclose(echo.get_xdata(), self.RANGES / 1e3)
        np.testing.assert_array_equal(echo.get_ydata(), el)
        np.testing.assert_array_equal(reverb.get_ydata(), rl)
        # A number is a level flat over the ranges, drawn dashed.
        np.testing.assert_array_equal(noise.get_ydata(), 45.0)
        assert noise.get_linestyle() == '--'
        assert ax.get_xlabel() == 'Range (km)'
        assert ax.get_ylabel() == 'Level (dB)'
        plt.close(fig)

    def test_a_mapping_draws_one_line_per_component(self):
        components = {'surface': np.full(self.RANGES.size, 70.0),
                      'bottom': np.full(self.RANGES.size, 80.0)}
        fig, ax = plots.plot_sonar_budget(
            self.RANGES, reverberation_level_dB=components)
        assert [line.get_label() for line in ax.lines] == ['surface',
                                                           'bottom']
        assert len({line.get_color() for line in ax.lines}) == 2
        plt.close(fig)

    def test_a_no_energy_sample_breaks_its_line(self):
        from uacpy.core.constants import NO_ENERGY_DB
        el = np.full(self.RANGES.size, 90.0)
        el[5] = -NO_ENERGY_DB
        fig, ax = plots.plot_sonar_budget(self.RANGES, echo_level_dB=el)
        drawn = ax.lines[0].get_ydata()
        assert np.isnan(drawn[5]) and np.all(np.delete(drawn, 5) == 90.0)
        plt.close(fig)

    def test_a_callers_style_replaces_the_default(self):
        fig, ax = plots.plot_sonar_budget(
            self.RANGES, noise_background_dB=45.0, ls=':', c='k')
        (noise,) = ax.lines
        assert noise.get_linestyle() == ':' and noise.get_color() == 'k'
        plt.close(fig)

    @pytest.mark.parametrize('terms, match', [
        ({}, 'no term to draw'),
        ({'echo_level_dB': np.zeros(3)}, r'echo_level_dB has shape \(3,\)'),
        ({'reverberation_level_dB': {'bottom': np.zeros(4)}},
         r"reverberation_level_dB\['bottom'\] has shape"),
        ({'reverberation_level_dB': {}}, 'empty mapping'),
    ])
    def test_what_it_cannot_draw_is_refused(self, terms, match):
        with pytest.raises(ConfigurationError, match=match):
            plots.plot_sonar_budget(self.RANGES, **terms)
        assert not plt.get_fignums()


def test_a_scattering_law_is_drawn_against_grazing_angle():
    grazing = np.linspace(1.0, 45.0, 45)
    strength = uacpy.sonar.lambert_bottom(grazing)
    fig, ax = plots.plot_scattering_strength(grazing, strength,
                                             label='Lambert')
    (line,) = ax.lines
    np.testing.assert_array_equal(line.get_xdata(), grazing)
    np.testing.assert_array_equal(line.get_ydata(), strength)
    assert ax.get_xlabel() == 'Grazing angle (°)'
    assert ax.get_ylabel() == 'Scattering strength (dB)'
    assert ax.get_legend() is not None
    plt.close(fig)
    with pytest.raises(ConfigurationError, match='one strength per angle'):
        plots.plot_scattering_strength(grazing, strength[:-1])
    assert not plt.get_fignums()


class TestBathymetryMap:
    """plot_bathymetry_map — plain, coastline (mocked), and unreachable paths."""

    @staticmethod
    def _grid():
        lats = np.linspace(36, 44, 8)
        lons = np.linspace(0, 10, 10)
        depth = np.random.default_rng(0).uniform(500, 3000, (8, 10))
        depth[0, 0] = np.nan                 # a land cell
        return lats, lons, depth

    def test_plain_lonlat(self):
        lats, lons, depth = self._grid()
        fig, ax = plots.plot_bathymetry_map(
            lats, lons, depth, basemap=False,
            transect=((42, 4), (38.3, 6)), title='t')
        assert fig is not None and ax.has_data()
        assert ax.get_xlabel().startswith('Longitude')
        plt.close(fig)

    def test_the_plain_map_keeps_the_equirectangular_aspect_too(self):
        """``aspect=None`` applies the ``1/cos(lat)`` equirectangular
        correction on the ``basemap=False`` branch as on the basemap one
        (a 40° window is a quarter taller than 'equal'); an explicit
        ``aspect`` wins."""
        lats, lons, depth = self._grid()
        expected = 1.0 / np.cos(np.radians(np.mean([lats.min(), lats.max()])))
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth, basemap=False)
        assert ax.get_aspect() == pytest.approx(expected)
        plt.close(fig)
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth, basemap=False,
                                            aspect=1)
        assert ax.get_aspect() == pytest.approx(1.0)
        plt.close(fig)

    def test_named_isobaths_follow_the_map_rule(self):
        """Depths the caller names are drawn by the rule of every map
        plotter: one outside the map's 500-3000 m range is reported, not
        dropped in silence; the default set (True) draws with no report, and
        a number is one isobath, as on every map."""
        lats, lons, depth = self._grid()
        with pytest.warns(uacpy.NumericsWarning, match=r'contours=\[5000.0\]'):
            fig, ax = plots.plot_bathymetry_map(
                lats, lons, depth, basemap=False, contours=[1000.0, 5000.0])
        try:
            (contour,) = [c for c in ax.collections
                          if isinstance(c, mcontour.ContourSet)]
            assert list(contour.levels) == [1000.0]
        finally:
            plt.close(fig)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            fig, ax = plots.plot_bathymetry_map(
                lats, lons, depth, basemap=False, contours=True)
            assert any(isinstance(c, mcontour.ContourSet)
                       for c in ax.collections)
            plt.close(fig)
            fig, ax = plots.plot_bathymetry_map(
                lats, lons, depth, basemap=False, contours=2000)
            (contour,) = [c for c in ax.collections
                          if isinstance(c, mcontour.ContourSet)]
            assert list(contour.levels) == [2000.0]
            plt.close(fig)

    def test_relief_orientation_invariant_to_lat_order(self):
        # The shaded-relief path uses imshow(origin='lower'), which assumes
        # row 0 of the array is the southernmost. A descending lat axis must be
        # flipped to that canonical order so the relief image matches the true
        # geography (and the flat pcolormesh path) — not render upside down.
        lons = np.linspace(0, 10, 10)
        lats_up = np.linspace(36, 44, 8)            # ascending S→N
        rng = np.random.default_rng(0)
        depth_up = rng.uniform(500, 3000, (8, 10))
        depth_up[-1, 0] = np.nan                    # land at the NORTH-WEST corner

        def relief_rgba(lats, depth):
            fig, ax = plots.plot_bathymetry_map(
                lats, lons, depth, basemap=False, relief=True, graticule=None)
            im = ax.get_images()[0]                 # the relief AxesImage
            rgba = np.asarray(im.get_array())
            plt.close(fig)
            return rgba

        up = relief_rgba(lats_up, depth_up)
        # Same geography, lat axis reversed (descending N→S) and rows flipped
        # to match — the rendered image must be identical.
        down = relief_rgba(lats_up[::-1], depth_up[::-1, :])
        assert np.array_equal(up, down, equal_nan=True)
        # imshow(origin='lower') ⇒ display row -1 is the northern edge; the land
        # cell sits there (top-left), transparent (alpha == 0).
        assert up[-1, 0, 3] == 0.0

    def test_coastline_default(self, monkeypatch):
        # Default backdrop = Natural Earth coastlines (public domain); stub fetch.
        ring = np.array([[2, 40], [4, 40], [4, 42], [2, 42], [2, 40]], float)
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: [ring])
        lats, lons, depth = self._grid()
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth)   # default 'coastline'
        assert any('°E' in t.get_text() for t in ax.get_xticklabels())
        plt.close(fig)

    @pytest.mark.parametrize("kwargs, labelled", [
        ({}, True),                                      # both layers on
        ({'graticule_minor': None}, True),               # fine layer off
        ({'graticule': None}, False),                    # labelled layer off
        ({'graticule': None, 'graticule_minor': None}, False),
    ])
    def test_either_graticule_layer_can_be_switched_off(self, monkeypatch,
                                                        kwargs, labelled):
        """``graticule`` is documented as disable-able but was not Optional, so
        ``graticule=None`` reached ``np.ceil(rng[0] / step)`` and raised a bare
        ``TypeError`` — on the ``basemap=True`` default only, which is why the
        tests passing ``graticule=None`` on the plain branch never saw it."""
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: None)
        lats, lons, depth = self._grid()
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth, **kwargs)
        fig.canvas.draw()
        ticks = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert bool(ticks) is labelled, ticks
        plt.close(fig)

    @staticmethod
    def _land(ax):
        """The vertices of the land rings drawn, one array per ring."""
        return [path.vertices for c in ax.collections
                if type(c) is mcoll.PolyCollection for path in c.get_paths()]

    def test_only_the_land_reaching_the_window_is_filled(self, monkeypatch):
        """The window is 0..10 °E, 36..44 °N: a ring inside it, one enclosing
        it and one overlapping its edge are drawn; rings wholly outside, in
        longitude or in latitude, are not."""
        box = lambda x0, x1, y0, y1: np.array(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float)
        rings = [box(2, 4, 40, 42),          # inside
                 box(-20, 30, 20, 60),       # encloses the window
                 box(9, 12, 43, 46),         # overlaps a corner
                 box(20, 25, 40, 42),        # east of it
                 box(2, 4, 50, 55)]          # north of it
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: rings)
        fig, ax = plots.plot_bathymetry_map(*self._grid())
        drawn = sorted(tuple(v[0]) for v in self._land(ax))
        assert drawn == [(-20.0, 20.0), (2.0, 40.0), (9.0, 43.0)]
        plt.close(fig)

    def test_a_bathy_grid_is_drawn_and_credits_its_own_source(self):
        from uacpy.data import SOURCES, BathyGrid, DataProvenance
        lats, lons, depth = self._grid()
        gebco = SOURCES['gebco']
        grid = BathyGrid(lats=lats, lons=lons, depths=depth,
                         provenance=DataProvenance(source=gebco))
        fig, ax = plots.plot_bathymetry_map(grid, basemap=False, relief=False)
        mesh, = [c for c in ax.collections if isinstance(c, mcoll.QuadMesh)]
        np.testing.assert_array_equal(np.ma.filled(mesh.get_array(), np.nan),
                                      depth)
        assert any(gebco.attribution in t.get_text() for t in fig.texts)
        plt.close(fig)
        fig, ax = plots.plot_bathymetry_map(grid, basemap=False,
                                            show_data_credit=False)
        assert fig.texts == []
        plt.close(fig)

    def test_the_axes_is_the_positional_after_the_grid_arrays(self):
        fig, ax = plt.subplots()
        out_fig, out_ax = plots.plot_bathymetry_map(*self._grid(), ax,
                                                    basemap=False)
        assert out_ax is ax
        plt.close(fig)

    def test_coastline_unreachable_draws(self, monkeypatch):
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: None)
        lats, lons, depth = self._grid()
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth)   # sea only, no crash
        assert ax.has_data()
        plt.close(fig)

    def test_coastline_with_transect(self, monkeypatch):
        ring = np.array([[2, 40], [4, 40], [4, 42], [2, 42], [2, 40]], float)
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: [ring])
        lats, lons, depth = self._grid()
        fig, ax = plots.plot_bathymetry_map(
            lats, lons, depth, transect=((42, 4), (38.3, 6)))
        assert ax.get_legend() is not None        # transect labelled
        plt.close(fig)

    def test_relief_orientation_invariant_to_lon_order(self):
        # The lon counterpart of the lat test above: imshow's extent is
        # anchored to the minimum longitude, so a descending lon axis has to be
        # flipped to west→east or the relief renders mirrored against the flat
        # pcolormesh path and every overlay.
        lats = np.linspace(36, 44, 8)
        lons_east = np.linspace(0, 10, 10)               # ascending W→E
        depth_east = np.random.default_rng(0).uniform(500, 3000, (8, 10))
        depth_east[0, -1] = np.nan                       # land at the EAST edge

        def relief_rgba(lons, depth):
            fig, ax = plots.plot_bathymetry_map(
                lats, lons, depth, basemap=False, relief=True, graticule=None)
            rgba = np.asarray(ax.get_images()[0].get_array())
            plt.close(fig)
            return rgba

        east = relief_rgba(lons_east, depth_east)
        west = relief_rgba(lons_east[::-1], depth_east[:, ::-1])
        assert np.array_equal(east, west, equal_nan=True)
        assert east[0, -1, 3] == 0.0                     # the land cell, transparent

    @pytest.mark.parametrize('relief', [True, False])
    def test_land_is_tan_on_the_plain_map_with_or_without_relief(self, relief):
        """Without a coastline, land (NaN) is painted tan whichever way the
        depth is drawn: the relief image leaves land transparent, and the
        axes face under it was white — land read as blank paper."""
        from matplotlib.colors import to_rgb
        from uacpy.visualization.plots.maps import _PLAIN_MAP_LAND_COLOR
        lats = np.linspace(42.0, 44.0, 20)
        lons = np.linspace(5.0, 7.0, 20)
        depth = np.random.default_rng(1).uniform(500.0, 2500.0, (20, 20))
        depth[14:, :] = np.nan                           # land in the north
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth, basemap=False,
                                            relief=relief, graticule=None,
                                            show_colorbar=False)
        try:
            fig.canvas.draw()
            pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
            x, y = ax.transData.transform((6.0, 43.7))   # inside the land band
            colour = pixels[int(round(fig.bbox.height - y)), int(round(x))]
            np.testing.assert_allclose(colour, to_rgb(_PLAIN_MAP_LAND_COLOR),
                                       atol=2 / 255)
        finally:
            plt.close(fig)


@pytest.mark.parametrize("step, wraps", [
    (-180.0, False),          # exactly half a turn back: a real westward span
    (-180.0 - 1e-9, True),    # the smallest step past it, which is the wrap
    (180.0, False),           # exactly half a turn on: a real eastward span
    (180.0 + 1e-9, True),     # a range crossing the antimeridian westward
    (360.0, False),           # the two ends of a full-globe axis, one meridian
])
def test_only_a_step_past_half_a_turn_reads_as_an_antimeridian_wrap(step, wraps):
    """The unwrap has to fire on the [-180, 180) fold and on nothing else: a
    step of half a turn or less is a real span, and a step of a whole turn is
    the two ends of a full-globe axis sampling the same meridian twice."""
    lons = np.array([0.0, step])
    out, wrapped = _unwrap_lon_axis(lons)
    assert wrapped is wraps
    turn = -np.sign(step) * 360.0 if wraps else 0.0
    assert out == pytest.approx(np.array([0.0, step + turn]))


@pytest.mark.parametrize("lons", [
    np.linspace(0.0, 10.0, 6),        # plainly ascending
    np.linspace(10.0, 0.0, 6),        # plainly descending: the relief flip's case
    np.linspace(-180.0, 180.0, 9),    # the whole globe, no fold
])
def test_a_longitude_axis_without_a_fold_is_returned_untouched(lons):
    out, wrapped = _unwrap_lon_axis(lons)
    assert wrapped is False
    assert np.array_equal(out, lons)


@pytest.mark.parametrize("lon, label", [
    (182.0, -178.0),      # a turn past the antimeridian folds to the west
    (180.0, 180.0),       # the antimeridian itself keeps the sign it was given
    (-180.0, -180.0),
    (-3.5, -3.5),         # an ordinary tick is its own label
    (-182.0, 178.0),
])
def test_a_tick_past_the_antimeridian_takes_its_folded_label(lon, label):
    assert _lon_label_value(lon) == pytest.approx(label)


class TestAntimeridianMap:
    """plot_bathymetry_map on a grid crossing the antimeridian.

    :func:`uacpy.data.fetch_bathy_grid` documents, and
    :func:`uacpy.data._geo.lon_linspace` implements, an eastward range whose end
    lies west of its start. Its longitudes come back folded into [-180, 180), so
    the axis ascends with one fold in it — which read literally is a full-globe
    span running the wrong way.
    """

    _N = 12
    _CELL = 4.0 / (_N - 1)

    @classmethod
    def _crossing(cls):
        """A crossing grid whose depth ramps monotonically west → east."""
        lats = np.linspace(-20.0, -16.0, cls._N)
        lons = lon_linspace(178.0, -178.0, cls._N)
        depth = np.tile(np.linspace(100.0, 5000.0, cls._N), (cls._N, 1))
        return lats, lons, depth

    @staticmethod
    def _relief(lats, lons, depth):
        """``(rgba, extent, xlim)`` from the shaded-relief path."""
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth, basemap=False,
                                            relief=True, graticule=None)
        im = ax.get_images()[0]
        out = (np.asarray(im.get_array()), tuple(im.get_extent()),
               tuple(ax.get_xlim()))
        plt.close(fig)
        return out

    def test_a_crossing_grid_spans_only_its_own_longitudes(self):
        """The fold makes ``lons.min()``/``lons.max()`` a whole-globe pair, and
        the extent built from them stretches a 4° strip across the world."""
        rgba, extent, _ = self._relief(*self._crossing())
        assert extent[:2] == pytest.approx((178.0 - self._CELL / 2,
                                            182.0 + self._CELL / 2))
        assert extent[1] - extent[0] == pytest.approx(4.0 + self._CELL)

    def test_a_crossing_grid_keeps_its_west_to_east_order(self):
        """The fold also satisfies the descending-axis test that mirrors the
        relief, so the strip must reach that test already unwrapped to draw in
        the same column order as an equivalent monotone axis."""
        lats, lons, depth = self._crossing()
        crossing, extent, _ = self._relief(lats, lons, depth)
        control, control_extent, _ = self._relief(
            lats, np.linspace(178.0, 182.0, self._N), depth)
        assert np.array_equal(crossing, control)
        assert extent == pytest.approx(control_extent)

    def test_a_crossing_map_draws_the_land_west_of_the_dateline(self, monkeypatch):
        """Natural Earth cuts its rings at ±180, so the half of an unwrapped
        window beyond 180 is covered only by a copy of the land a turn east."""
        ring = np.array([[-179.5, -19.0], [-178.5, -19.0], [-178.5, -17.0],
                         [-179.5, -17.0], [-179.5, -19.0]])
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: [ring])
        fig, ax = plots.plot_bathymetry_map(*self._crossing())
        x0, x1 = ax.get_xlim()
        assert (x0, x1) == pytest.approx((178.0, 182.0))
        drawn = [path.vertices[:, 0] for c in ax.collections
                 if type(c) is mcoll.PolyCollection for path in c.get_paths()]
        assert any(x0 <= xs.min() and xs.max() <= x1 for xs in drawn), \
            [(xs.min(), xs.max()) for xs in drawn]
        plt.close(fig)

    def test_a_crossing_map_names_the_hemisphere_on_the_plain_branch_too(self):
        """``basemap=False`` draws no graticule, so its ticks are matplotlib's
        own numbers. Over an unwrapped window those run past 180, where a plain
        number reads 182 for a map that is at 178°W."""
        fig, ax = plots.plot_bathymetry_map(*self._crossing(), basemap=False)
        fig.canvas.draw()
        labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert labels, "no x tick labels rendered"
        assert all(label.endswith(('°E', '°W')) for label in labels), labels
        assert any(label.endswith('°W') for label in labels), labels
        assert ax.get_xlabel() == 'Longitude'
        plt.close(fig)

    def test_a_non_crossing_map_keeps_plain_degrees_east_on_the_plain_branch(self):
        """The counterpart: a window that does not cross keeps the numbering
        and the axis label it has always had."""
        lons = np.linspace(0.0, 10.0, self._N)
        lats = np.linspace(36.0, 44.0, self._N)
        depth = np.tile(np.linspace(100.0, 5000.0, self._N), (self._N, 1))
        fig, ax = plots.plot_bathymetry_map(lats, lons, depth, basemap=False)
        fig.canvas.draw()
        labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert not any(label.endswith(('°E', '°W')) for label in labels), labels
        assert ax.get_xlabel() == 'Longitude (°E)'
        plt.close(fig)

    def test_a_crossing_map_labels_its_ticks_by_hemisphere(self, monkeypatch):
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: None)
        fig, ax = plots.plot_bathymetry_map(*self._crossing(), graticule=1.0,
                                            graticule_minor=None)
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            '178°E', '179°E', '180°E', '179°W', '178°W']
        plt.close(fig)

    def test_overlays_west_of_the_dateline_land_beside_the_grid(self, monkeypatch):
        """A transect end and a source given as -179 belong at 181, next to the
        strip they annotate, not a whole globe away from it."""
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: None)
        fig, ax = plots.plot_bathymetry_map(
            *self._crossing(), transect=((-19.0, 179.0), (-17.0, -179.0)),
            source_point=(-18.0, -178.5))
        x0, x1 = ax.get_xlim()
        transect = [ln for ln in ax.lines if ln.get_label() == 'transect'][0]
        assert transect.get_xdata() == pytest.approx([179.0, 181.0])
        marker = [ln for ln in ax.lines if ln is not transect][0]
        assert float(np.ravel(marker.get_xdata())[0]) == pytest.approx(181.5)
        assert x0 <= 181.5 <= x1
        plt.close(fig)

    def test_a_non_crossing_map_keeps_every_coordinate_as_given(self, monkeypatch):
        """The unwrap must be invisible to an ordinary window: same extent, same
        overlay coordinates, same tick labels."""
        monkeypatch.setattr('uacpy.visualization.basemap.land_polygons',
                            lambda *a, **k: None)
        lats = np.linspace(44.5, 49.5, self._N)
        lons = np.linspace(-11.0, -3.5, self._N)
        depth = np.tile(np.linspace(100.0, 5000.0, self._N), (self._N, 1))
        fig, ax = plots.plot_bathymetry_map(
            lats, lons, depth, transect=((48.2, -8.0), (45.6, -6.2)),
            source_point=(48.2, -8.0), graticule=1.0, graticule_minor=None)
        assert ax.get_xlim() == pytest.approx((-11.0, -3.5))
        transect = [ln for ln in ax.lines if ln.get_label() == 'transect'][0]
        assert transect.get_xdata() == pytest.approx([-8.0, -6.2])
        assert [t.get_text() for t in ax.get_xticklabels()][0] == '11°W'
        plt.close(fig)


class TestReliefLighting:
    """The shaded relief must light real seafloor *relief* from the requested
    azimuth.

    ``LightSource.hillshade`` negates ``dy`` (matplotlib ``colors.py``: "most
    image and raster GIS data has the first row in the array as the top of the
    image ... dy is implicitly negative"), so an array whose row index grows
    northward under ``origin='lower'`` has to pass ``-dy`` to mean what it
    says. And the field is water depth, positive *down*, so the shader must be
    given ``-depth`` or a seamount lights like a pit.

    The four probes below sit at equal radius from the feature's centre, so
    they share a depth and therefore a base colour: any luminance difference
    between them is the hillshade alone.
    """

    # cos(40.5 deg) ~ 0.76, so this longitude span makes the cells square in
    # metres and the four probes symmetric under the shader's own metric.
    _LATS = np.linspace(40.0, 41.0, 61)
    _LONS = np.linspace(0.0, 1.316, 61)

    def _feature(self, sign):
        lo, la = np.meshgrid(self._LONS, self._LATS)
        r2 = (((lo - self._LONS.mean()) / np.ptp(self._LONS)) ** 2
              + ((la - self._LATS.mean()) / np.ptp(self._LATS)) ** 2)
        return 3000.0 - sign * 1000.0 * np.exp(-r2 / (2 * 0.12 ** 2))

    def _flank_luminance(self, depth):
        """Rendered luminance at the NW / NE / SW / SE flanks."""
        fig, ax = plots.plot_bathymetry_map(
            self._LATS, self._LONS, depth, basemap=False, relief=True,
            graticule=None)
        rgba = np.asarray(ax.get_images()[0].get_array())
        plt.close(fig)
        lum = rgba[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
        mid, off = 30, 12          # origin='lower': row grows northward
        return {'NW': lum[mid + off, mid - off], 'NE': lum[mid + off, mid + off],
                'SW': lum[mid - off, mid - off], 'SE': lum[mid - off, mid + off]}

    def test_a_seamount_is_lit_from_the_northwest(self):
        lum = self._flank_luminance(self._feature(+1))
        assert lum['NW'] == max(lum.values()), (
            f"azdeg=315 requested, brightest flank is "
            f"{max(lum, key=lum.get)}: {lum}")
        assert lum['SE'] == min(lum.values()), lum

    def test_a_basin_lights_the_opposite_flank(self):
        """Same geometry, inverted: the wall a depression turns toward the
        light is its far (SE) one. Depth-as-elevation would not flip."""
        lum = self._flank_luminance(self._feature(-1))
        assert lum['SE'] == max(lum.values()), (
            f"a basin lit like a seamount: {lum}")
        assert lum['NW'] == min(lum.values()), lum

    def test_cell_size_and_dy_sign_reach_the_shader(self, monkeypatch):
        """n samples span n-1 intervals of one degree of arc on the
        package's mean-radius sphere, and the row order is south→north."""
        from matplotlib.colors import LightSource
        seen = {}
        real = LightSource.shade_rgb

        def spy(self, rgb, elevation, **kw):
            seen.update(kw)
            seen['elevation_sign'] = float(np.sign(np.mean(elevation)))
            return real(self, rgb, elevation, **kw)

        monkeypatch.setattr(LightSource, 'shade_rgb', spy)
        self._flank_luminance(self._feature(+1))

        deg_m = 2.0 * np.pi * 6_371_008.8 / 360.0    # mean-radius degree
        assert seen['dy'] == pytest.approx(
            -np.ptp(self._LATS) / (self._LATS.size - 1) * deg_m)
        assert seen['dx'] == pytest.approx(
            np.ptp(self._LONS) / (self._LONS.size - 1) * deg_m
            * np.cos(np.radians(self._LATS.mean())))
        assert seen['elevation_sign'] == -1.0      # height, not depth


class TestOverview:
    """plot_overview — the one-call map · TL · environment composite."""

    @staticmethod
    def _grid(provenance=None):
        from uacpy.data import BathyGrid
        return BathyGrid(
            lats=np.linspace(36, 44, 8), lons=np.linspace(0, 10, 10),
            depths=np.random.default_rng(0).uniform(500, 3000, (8, 10)),
            provenance=provenance)

    def test_full_composite(self, env, tl_field):
        src = uacpy.Source(depths=50.0, frequencies=100.0)
        fig, axes = plots.plot_overview(
            env, self._grid(), transect=((42, 4), (38.3, 6)),
            tl=tl_field, source=src, title='ov',
            map_kwargs=dict(basemap=False, relief=False))
        assert fig is not None and len(axes) == 3
        ax_map, ax_tl, ax_env = axes
        assert ax_map.has_data() and ax_tl.has_data() and ax_env.has_data()
        # accessible as a first-class library function
        assert uacpy.plot.plot_overview is plots.plot_overview
        plt.close(fig)

    def test_without_tl_leaves_placeholder(self, env):
        fig, (ax_map, ax_tl, ax_env) = plots.plot_overview(
            env, self._grid(), map_kwargs=dict(basemap=False, relief=False))
        assert any('no TL' in t.get_text() for t in ax_tl.texts)
        plt.close(fig)

    def test_the_map_draws_the_grids_depths(self, env):
        """The default map draws the BathyGrid: the flat depth mesh holds its
        depths, over its lon/lat cell edges."""
        grid = self._grid()
        fig, (ax_map, _, _) = plots.plot_overview(
            env, grid, map_kwargs=dict(basemap=False, relief=False))
        try:
            mesh, = [c for c in ax_map.collections
                     if isinstance(c, mcoll.QuadMesh)]
            assert np.array_equal(np.asarray(mesh.get_array()).ravel(),
                                  grid.depths.ravel())
            half_lon = 0.5 * (grid.lons[1] - grid.lons[0])
            assert ax_map.get_xlim() == pytest.approx(
                (grid.lons[0] - half_lon, grid.lons[-1] + half_lon))
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('loose', ['tuple', 'list'])
    def test_loose_arrays_are_refused_naming_the_record(self, env, loose):
        g = self._grid()
        arrays = (g.lats, g.lons, g.depths)
        with pytest.raises(ConfigurationError, match='a record') as info:
            plots.plot_overview(
                env, arrays if loose == 'tuple' else list(arrays))
        assert 'BathyGrid(lats=, lons=, depths=)' in info.value.remediation

    def test_an_array_is_refused_by_the_bathymetry_map(self, env):
        with pytest.raises(ConfigurationError, match='draws a BathyGrid'):
            plots.plot_overview(env, np.zeros((3, 4)))

    def test_map_fn_takes_the_map_data_as_its_one_argument(
            self, env, monkeypatch):
        import uacpy.data.seaice_local as sil
        monkeypatch.setattr(sil, 'sea_ice_pixel', lambda pt, hemi='N': (2, 3))
        ice = sil.SeaIceGrid(
            concentration=np.random.default_rng(0).uniform(0, 1, (448, 304)),
            hemi='N', month=3)
        fig, (ax_map, _, _) = plots.plot_overview(
            env, ice, map_fn=plots.plot_sea_ice_map)
        try:
            image, = ax_map.images
            assert np.array_equal(np.asarray(image.get_array()),
                                  ice.concentration)
        finally:
            plt.close(fig)

    def test_a_hand_built_grid_draws_exports_and_credits_nothing(self, env):
        """``provenance=None`` is user-supplied data: the grid draws and
        round-trips, and no credit footnote is drawn; a catalogue grid's
        source is credited."""
        from uacpy.data import SOURCES, BathyGrid, DataProvenance
        g = self._grid()
        grid = BathyGrid(lats=g.lats, lons=g.lons, depths=g.depths)
        assert grid.provenance is None
        back = BathyGrid.from_dict(grid.to_dict())
        assert back.provenance is None
        assert np.array_equal(back.depths, grid.depths)
        bare = uacpy.Environment(bathymetry=200.0, ssp=1500.0)
        fig, (ax_map, _, _) = plots.plot_overview(
            bare, grid, map_kwargs=dict(basemap=False))
        try:
            assert ax_map.has_data()
            assert fig.texts == []
        finally:
            plt.close(fig)
        gebco = SOURCES['gebco']
        fig, _ = plots.plot_overview(
            bare, self._grid(DataProvenance(source=gebco)),
            map_kwargs=dict(basemap=False))
        try:
            assert any(gebco.attribution in t.get_text() for t in fig.texts)
        finally:
            plt.close(fig)


class TestSeaIce:
    """plot_sea_ice_map (mirrors the depth map) + env.plot(sea_ice=)."""

    def test_sea_ice_map_notation(self, monkeypatch):
        import uacpy.data.seaice_local as sil
        # mock the reprojection so no cache/pyproj is needed
        monkeypatch.setattr(sil, 'sea_ice_pixel', lambda pt, hemi='N': (2, 3))
        concentration = np.random.default_rng(0).uniform(0, 1, (448, 304))
        concentration[0, 0] = np.nan                   # land cell
        grid = sil.SeaIceGrid(concentration=concentration, hemi='N', month=3)
        fig, ax = plots.plot_sea_ice_map(
            grid, transect=((88, 0), (79, -3)), source_point=(88, 0), title='ice')
        assert ax.has_data()
        assert ax.get_legend() is not None             # 'transect' legend, as on the map
        assert uacpy.plot.plot_sea_ice_map is plots.plot_sea_ice_map
        plt.close(fig)

    def test_the_sea_ice_map_takes_contours_by_the_map_rule(self):
        """``contours=`` on every map plotter: concentration levels
        on the image's own pixel grid, one outside the grid's range reported
        and the others drawn."""
        from uacpy.data import SeaIceGrid
        rows, cols = np.mgrid[0:448, 0:304]             # NSIDC 'N'
        concentration = np.clip(cols / 303.0, 0.0, 0.95)  # 0 left, 0.95 right
        concentration[0, 0] = np.nan                    # land cell
        grid = SeaIceGrid(concentration=concentration, hemi='N', month=3)
        fig, ax = plots.plot_sea_ice_map(grid, contours=[0.5], zoom=False,
                                         graticule=0)
        try:
            (contour,) = [c for c in ax.collections
                          if isinstance(c, mcontour.ContourSet)]
            assert list(contour.levels) == [0.5]
            x = np.concatenate([p.vertices[:, 0]
                                for p in contour.get_paths() if len(p)])
            np.testing.assert_allclose(x, 151.5, atol=1e-6)  # 0.5 at column 151.5
        finally:
            plt.close(fig)
        with pytest.warns(uacpy.NumericsWarning, match=r'contours=\[1.0\]'):
            fig, ax = plots.plot_sea_ice_map(grid, contours=[0.5, 1.0],
                                             zoom=False, graticule=0)
        plt.close(fig)

    def test_environment_shows_ice(self, env):
        fig0, ax0 = env.plot()            # no ice
        n0 = len(ax0.collections)
        plt.close(fig0)
        fig, ax = env.plot(sea_ice=0.8)
        assert len(ax.collections) > n0                    # ice band added at surface
        plt.close(fig)


def test_a_difference_field_is_drawn_as_a_signed_residual_not_a_loss():
    """A dB difference is neither a level nor a loss, and must not be either.

    Subtracting one TL field from another gives a signed residual whose ZERO is
    the meaningful value. Built untagged it inherits ``kind='pressure'``, and
    then three things are wrong at once: the colourbar says "TL (dB)", the
    window fitted to a transmission loss puts zero wherever the residual's
    span happens to leave it, and the loss predicate runs a 1-D cut's value
    axis downward.
    The registered ``difference`` quantity gives it the diverging map and the
    symmetric window instead, the same treatment signal excess gets.
    """
    from uacpy.core.results import quantities as _q
    from uacpy.core.results import Field
    from uacpy.visualization.plots._values import _is_loss_view
    from uacpy.visualization.plots.fields import _is_loss_map, _value_style

    depths = np.linspace(5, 95, 12)
    ranges = np.linspace(100, 5000, 40)
    base = np.broadcast_to(
        50.0 + 10.0 * np.log10(ranges)[None, :], (12, 40)).copy()
    resid = Field(data=base - (base + 2.0),
                  coords={'depth': depths, 'range': ranges})

    # Untagged, it is claimed by the transmission-loss treatment.
    assert resid.kind == 'pressure'
    assert _is_loss_view(resid, 'dB') is True
    assert _is_loss_map(resid, 'dB') is True

    resid = resid.replace(kind='difference')
    assert resid.kind == 'difference'
    assert _is_loss_view(resid, 'dB') is False, (
        "a signed residual must not be drawn with its value axis inverted")
    assert _is_loss_map(resid, 'dB') is False, (
        "a residual's window is not fitted as a transmission loss's is")
    cmap, lo, hi = _value_style(resid, 'dB')
    assert lo == -hi, f"a residual needs a window symmetric about 0, got {lo, hi}"
    assert 'TL' not in _q.label('difference', 'dB')


def test_the_ppsd_level_axis_follows_the_results_own_scaling():
    """The "/Hz" is a claim about the quantity, not decoration.

    ``ppsd`` computes a density or a spectrum; the first is per hertz and the
    second is per band. The plotter used to caption both "/Hz", so a spectrum
    was published under a density's unit. It now reads the scaling the result
    carries.
    """
    from uacpy.acoustic_signal.spectral import probabilistic_welch
    from uacpy.visualization.plots.signal import plot_ppsd

    rng = np.random.default_rng(0)
    x = rng.standard_normal(48000)

    fig, ax = plot_ppsd(probabilistic_welch(x, 48000.0,
                                                            nperseg=1024))
    assert ax.get_ylabel().endswith('Pa²/Hz)'), ax.get_ylabel()
    plt.close(fig)

    fig, ax = plot_ppsd(probabilistic_welch(x, 48000.0, scaling='spectrum',
                                                     nperseg=1024))
    label = ax.get_ylabel()
    assert label.endswith('Pa²)'), label
    assert '/Hz' not in label, label
    plt.close(fig)


def _credit_and_lowest_label(fig):
    """``(credit top, lowest bottom of every other axes decoration)`` in
    display pixels, on the drawn figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    credit = next(t for t in fig.texts if t.get_text().startswith('Model:'))
    lowest = min(ax.get_tightbbox(r).y0 for ax in fig.axes if ax.get_visible())
    return credit.get_window_extent(r).y1, lowest


def _credited_field():
    from uacpy.models.provenance import model_provenance
    d, r = np.linspace(2.0, 98.0, 20), np.linspace(100.0, 5000.0, 40)
    return Field(data=60.0 + 10.0 * np.log10(r)[None, :] + 0.0 * d[:, None],
                 coords={'depth': d, 'range': r}, kind='pressure', unit='dB',
                 model='Bellhop', frequencies=100.0,
                 model_source=model_provenance('acoustics_toolbox'))


def test_a_users_tight_layout_keeps_the_labels_clear_of_the_credit():
    """The credit footnote is the figure's supxlabel, which tight_layout lays
    out: a ``fig.tight_layout()`` called on a plotter's own figure leaves
    every tick and axis label above it (a ``fig.text`` footnote is ignored by
    the engine, and the range label landed on it)."""
    fig, _ax = plot_field(_credited_field())
    try:
        fig.tight_layout()
        top, lowest = _credit_and_lowest_label(fig)
        assert top <= lowest
    finally:
        plt.close(fig)


@pytest.mark.parametrize('n, ncols', [(1, None), (3, None), (4, 2)])
def test_a_grid_figure_lays_out_its_bar_title_and_credit(n, ncols):
    """``compare_models`` opens a constrained figure: the shared bar runs the
    panels' full height, the panel titles sit under the figure title and the
    credit under every label, whatever the grid's shape."""
    fig, axes = compare_models([_credited_field()] * n, ncols=ncols,
                               title='Models')
    try:
        assert type(fig.get_layout_engine()).__name__ == \
            'ConstrainedLayoutEngine'
        top, lowest = _credit_and_lowest_label(fig)
        assert top <= lowest
        r = fig.canvas.get_renderer()
        panels = [ax for ax in axes.ravel() if ax.get_visible()]
        boxes = [ax.get_window_extent(r) for ax in panels]
        bar = next(ax for ax in fig.axes if ax not in list(axes.ravel()))
        bar_box = bar.get_window_extent(r)
        assert bar_box.y0 == pytest.approx(min(b.y0 for b in boxes), abs=1.0)
        assert bar_box.y1 == pytest.approx(max(b.y1 for b in boxes), abs=1.0)
        assert bar.get_tightbbox(r).x1 <= fig.bbox.width
        assert max(ax.get_tightbbox(r).y1 for ax in panels) <= \
            fig._suptitle.get_window_extent(r).y0
    finally:
        plt.close(fig)


# ── credits follow the result into any figure ───────────────────────────────

_BELLHOP_CREDIT = 'Model: Bellhop — Michael B. Porter'


def _ram_field():
    from uacpy.models.provenance import model_provenance
    field = _credited_field()
    return Field(data=field.data, coords=dict(field.coords), kind='pressure',
                 unit='dB', model='RAM', frequencies=100.0,
                 model_source=model_provenance('collins_ram'))


def test_a_result_drawn_into_a_callers_axes_credits_its_model():
    """A plotter handed ``ax=`` adds its model to that figure's footnote, as
    on a figure of its own."""
    fig, ax = plt.subplots()
    try:
        plot_field(_credited_field(), ax=ax)
        assert fig.get_supxlabel() == _BELLHOP_CREDIT
    finally:
        plt.close(fig)


def test_a_model_drawn_twice_into_one_figure_is_credited_once():
    fig, axes = plt.subplots(1, 2)
    try:
        plot_field(_credited_field(), ax=axes[0])
        plot_field(_credited_field(), ax=axes[1])
        assert fig.get_supxlabel() == _BELLHOP_CREDIT
        assert len(fig.texts) == 1
    finally:
        plt.close(fig)


def test_two_models_in_one_figure_are_credited_as_compare_models_credits_them():
    """Two models drawn into a caller's figure take compare_models' footnote:
    one ``Model:`` group, a line per model, in the order drawn."""
    bellhop, ram = _credited_field(), _ram_field()
    reference, _ = compare_models([bellhop, ram])
    fig, axes = plt.subplots(1, 2)
    try:
        plot_field(bellhop, ax=axes[0])
        plot_field(ram, ax=axes[1])
        lines = fig.get_supxlabel().splitlines()
        assert len(lines) == 2 and lines[0] == _BELLHOP_CREDIT
        assert lines[1].split()[0] == 'RAM', lines
        assert fig.get_supxlabel() == reference.get_supxlabel()
    finally:
        plt.close(fig)
        plt.close(reference)


def test_a_fetched_env_drawn_with_a_result_credits_its_sources(env):
    """The data sources of the ``env`` a plotter draws join the caller's
    footnote, under the model."""
    from uacpy.data.sources import SOURCES, DataProvenance
    env.extra_data_sources = (DataProvenance(source=SOURCES['gebco']),)
    fig, ax = plt.subplots()
    try:
        plot_field(_credited_field(), ax=ax, env=env)
        lines = fig.get_supxlabel().splitlines()
        assert lines[0] == _BELLHOP_CREDIT
        assert lines[1].startswith('Data:') and 'GEBCO' in lines[1], lines
    finally:
        plt.close(fig)


def test_a_non_model_input_adds_nothing_to_the_footnote(complex_field):
    """A Field with no model provenance and bare arrays leave the footnote
    as the model drawn before them wrote it."""
    fig, axes = plt.subplots(1, 3)
    try:
        plot_field(_credited_field(), ax=axes[0])
        plot_field(complex_field, ax=axes[1])          # no model_source
        plots.plot_beam_power(np.linspace(-90.0, 90.0, 19), np.ones(19),
                              ax=axes[2])
        assert fig.get_supxlabel() == _BELLHOP_CREDIT
    finally:
        plt.close(fig)


@pytest.mark.parametrize('tight', [False, True])
def test_a_credited_panel_in_a_users_figure_keeps_the_labels_clear(tight):
    """In a caller's ``plt.subplots`` figure the footnote sits under every
    label: as drawn (the subplot bottom raised to clear it) and after the
    caller's ``fig.tight_layout()``."""
    fig, axes = plt.subplots(2, 1)
    try:
        axes[1].set_xlabel('Range (km)')
        plot_field(_credited_field(), ax=axes[0])
        if tight:
            fig.tight_layout()
        top, lowest = _credit_and_lowest_label(fig)
        assert top <= lowest
    finally:
        plt.close(fig)


def test_a_callers_own_supxlabel_is_not_drawn_over():
    """The footnote is the figure's supxlabel; one the caller wrote stays,
    and a ProvenanceWarning hands them the credit to place."""
    from uacpy.core.exceptions import ProvenanceWarning
    fig, ax = plt.subplots()
    fig.supxlabel('Shared range axis')
    try:
        with pytest.warns(ProvenanceWarning, match='Bellhop'):
            plot_field(_credited_field(), ax=ax)
        assert fig.get_supxlabel() == 'Shared range axis'
    finally:
        plt.close(fig)


def test_a_contour_of_another_model_joins_the_footnote():
    fig, ax = plot_field(_credited_field())
    try:
        plots.draw_contours(ax, _ram_field(), [90.0])
        lines = fig.get_supxlabel().splitlines()
        assert lines[0] == _BELLHOP_CREDIT and 'RAM' in lines[1], lines
    finally:
        plt.close(fig)


def test_every_credit_in_the_footnote_starts_in_one_column(env):
    """``Model:``, ``Data:`` and the padding of the further lines render
    the same width, so every model and source starts under the first one
    (padding spaces in a proportional font left the second model 30 px
    left of the first)."""
    from uacpy.data.sources import SOURCES, DataProvenance
    env.extra_data_sources = (DataProvenance(source=SOURCES['gebco']),)
    fig, axes = plt.subplots(1, 2)
    try:
        plot_field(_credited_field(), ax=axes[0], env=env)
        plot_field(_ram_field(), ax=axes[1])
        fig.canvas.draw()
        credit = next(t for t in fig.texts
                      if t.get_text().startswith('Model:'))
        lines = credit.get_text().splitlines()
        assert [line[:5] for line in lines] == ['Model', '     ', 'Data:']
        # The width up to an 'I' set where the credits start.
        widths = [fig.canvas.get_renderer().get_text_width_height_descent(
            line[:len('Model: ')] + 'I', credit.get_fontproperties(),
            ismath=False)[0] for line in lines]
        assert max(widths) - min(widths) < 0.5, widths
    finally:
        plt.close(fig)


def _footnote_line_starts(fig):
    """The leftmost ink column of each footnote line, in pixels from the
    footnote's left edge."""
    fig.canvas.draw()
    credit = next(t for t in fig.texts if t.get_text().startswith('Model:'))
    box = credit.get_window_extent(fig.canvas.get_renderer())
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    height = rgb.shape[0]
    ink = (rgb[int(height - box.y1) - 1:int(height - box.y0) + 2,
               int(box.x0) - 1:int(box.x1) + 2] < 200).any(axis=2)
    rows = np.flatnonzero(ink.any(axis=1))
    bands = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    starts = np.array([np.flatnonzero(ink[b].any(axis=0))[0] for b in bands])
    return starts - starts.min()


def test_a_footnote_centred_under_a_panel_keeps_its_column():
    """Centring the footnote under a panel (``plot_overview``'s map) moves
    the block, not its lines: each line starts where it starts in the
    bottom-left footnote (matplotlib centres every line of a multi-line
    text on its own unless told otherwise)."""
    from uacpy.visualization.plots._credits import _draw_credit
    models = ['BELLHOP — ONE', 'RAM — TWO']
    data = ['GEBCO — THREE', 'WOA — FOUR']
    starts = []
    for centred in (False, True):
        fig, ax = plt.subplots(dpi=200)
        ax.set_axis_off()
        try:
            _draw_credit(fig, data, model=models,
                         center_ax=ax if centred else None)
            starts.append(_footnote_line_starts(fig))
        finally:
            plt.close(fig)
    assert len(starts[0]) == 4, starts
    np.testing.assert_allclose(starts[1], starts[0], atol=1)


def test_the_overview_credits_by_its_own_show_data_credit():
    """plot_overview draws its panels with the single-panel plotters, then
    credits the figure by its own ``show_data_credit=``: data it hides stays
    hidden though its TL and environment panels draw a fetched env."""
    from uacpy.data.sources import SOURCES, DataProvenance
    lats, lons = np.linspace(58.0, 61.0, 40), np.linspace(2.0, 5.0, 50)
    LON, LAT = np.meshgrid(lons, lats)
    depth = 100 + 300 * (LAT - 58) / 3 + 20 * np.sin(LON * 3)
    env = uacpy.Environment(bathymetry=200.0, ssp=1500.0)
    env.extra_data_sources = (DataProvenance(source=SOURCES['gebco']),)
    fig, _ = plot_overview(env, _bathy_grid(lats, lons, depth),
                           tl=_credited_field(),
                           map_kwargs=dict(basemap=False),
                           show_data_credit=False)
    try:
        assert fig.get_supxlabel() == _BELLHOP_CREDIT
    finally:
        plt.close(fig)


def _grid_figures():
    """The multi-panel plotters that open their own constrained figure,
    each holding a colorbar."""
    r, z = np.linspace(100.0, 5000.0, 60), np.linspace(1.0, 99.0, 30)

    def tl(offset):
        return Field(data=offset + 20.0 * np.log10(r)[None, :]
                     + 0.05 * z[:, None], coords={'depth': z, 'range': r},
                     kind='pressure', unit='dB')
    env = Environment(bathymetry=100.0, ssp=1500.0, bottom=BoundaryProperties(
        acoustic_type='half-space', sound_speed=1650.0, density=1.8,
        attenuation=0.6))
    by_source = Field(data=np.stack([tl(0.0).data, tl(3.0).data]),
                      coords={'source_depth': np.array([10.0, 50.0]),
                              'depth': z, 'range': r},
                      kind='pressure', unit='dB')
    return {
        'compare_models': lambda: compare_models(
            [tl(0.0), tl(2.0), tl(4.0)], ['a', 'b', 'c'], env=env),
        'plot_source_depth_panels': lambda: plots.plot_source_depth_panels(
            by_source, env=env),
        'plot_bottom_properties': lambda: plots.plot_bottom_properties(env),
        'plot_overview': lambda: plot_overview(
            env, _bathy_grid(np.linspace(58.0, 61.0, 20),
                             np.linspace(2.0, 5.0, 25),
                             np.full((20, 25), 300.0)),
            tl=tl(0.0), map_kwargs=dict(basemap=False)),
        'plot_lsfir_diagnostics': lambda: plots.plot_lsfir_diagnostics(
            np.eye(8) + 0.1, np.linspace(-1.0, 1.0, 8),
            np.linspace(1.0, 0.0, 8)),
    }


@pytest.mark.parametrize('name', ['compare_models', 'plot_source_depth_panels',
                                  'plot_bottom_properties', 'plot_overview',
                                  'plot_lsfir_diagnostics'])
def test_a_users_tight_layout_on_a_grid_figure_keeps_the_constrained_layout(name):
    """matplotlib refuses to switch a figure holding a colorbar from the
    constrained engine to the tight one (RuntimeError "Colorbar layout of
    new layout engine not compatible with old engine"); the grid plotters'
    figure takes ``fig.tight_layout()`` and ``plt.tight_layout()`` without
    an error or a warning, keeps its constrained engine, and leaves every
    Axes where it was (the engine settles within three draws, measured: the
    second moves a panel by up to 1.3e-4 of the figure, the third by 2e-7,
    the fourth by 4e-10 on plot_overview, whose map panel keeps its aspect;
    the grid plotters settle a draw sooner). A tight-layout setting it does
    not read is told."""
    out = _grid_figures()[name]()
    fig = out[0] if isinstance(out, tuple) else out
    try:
        for _ in range(3):
            fig.canvas.draw()
        before = [tuple(ax.get_position().bounds) for ax in fig.axes]
        with recorded_warnings() as caught:
            fig.tight_layout()
            plt.figure(fig.number)
            plt.tight_layout()
        assert caught == []
        assert type(fig.get_layout_engine()).__name__ == \
            'ConstrainedLayoutEngine'
        fig.canvas.draw()
        after = [tuple(ax.get_position().bounds) for ax in fig.axes]
        np.testing.assert_allclose(np.array(after), np.array(before),
                                   rtol=0.0, atol=1e-9)
        with recorded_warnings() as caught:
            fig.tight_layout(pad=2.0, rect=(0, 0, 1, 0.9))
        assert [str(w.message) for w in caught] == [
            "tight_layout(): pad, rect are not used, because this figure "
            "is laid out by matplotlib's constrained engine, which "
            "tight_layout() re-runs. Set its padding with "
            "fig.get_layout_engine().set(w_pad=…, h_pad=…, rect=…)."]
    finally:
        plt.close('all')


def test_compare_names_the_overlay_route_for_a_result_that_is_not_a_field():
    """``compare`` overlays Field cuts; two reflection coefficients are
    refused naming their own ``.plot(ax=ax)`` overlay, which works as
    typed."""
    rc = [ReflectionCoefficient(angles_deg=np.linspace(0, 90, 91),
                                magnitude=np.linspace(1.0, m, 91),
                                phase=np.zeros(91), model='Bounce')
          for m in (0.1, 0.3)]
    with pytest.raises(ConfigurationError,
                       match=r'^compare: expected Field, got '
                             r'ReflectionCoefficient') as info:
        uacpy.plot.compare(rc)
    assert 'b.plot(ax=ax)' in info.value.remediation
    a, b = rc
    fig, ax = a.plot()
    b.plot(ax=ax)
    assert len(ax.lines) == 2
    plt.close(fig)
    with pytest.raises(ConfigurationError, match='got ndarray') as info:
        uacpy.plot.compare([np.zeros(3)])
    assert info.value.remediation is None


def test_compare_models_label_length_validation(tl_field):
    with pytest.raises(ConfigurationError, match="match"):
        uacpy.plot.compare_models([tl_field, tl_field, tl_field],
                                  labels=['only-one'])


@pytest.mark.parametrize('sharex, labelled', [
    (True, [False, False, True]), (False, [True, True, True])])
def test_a_field_drawn_into_a_shared_x_stack_labels_the_bottom_panel(
        tl_field, sharex, labelled):
    """``plt.subplots(3, 1, sharex=True)`` hides the inner tick labels; the
    field's own x label goes with them, or it prints into the title of the
    panel below. Panels that share nothing keep theirs."""
    fig, axes = plt.subplots(3, 1, sharex=sharex)
    for ax in axes:
        tl_field.plot(ax=ax)
    assert [bool(ax.get_xlabel()) for ax in axes] == labelled
    plt.close(fig)


def test_compare_models_labels_only_the_lowest_panel_of_each_column(tl_field):
    """Every panel used to carry an x label, which the fixed ``hspace`` then
    printed over the title of the panel below -- four collisions in a
    five-model stacked comparison of a shallow-water field."""
    fig, axes = uacpy.plot.compare_models([tl_field] * 5, ncols=1)
    labelled = [bool(ax.get_xlabel()) for ax in axes.ravel()[:5]]
    assert labelled == [False, False, False, False, True], labelled
    plt.close(fig)


def test_compare_models_labels_the_lowest_panel_even_on_a_ragged_row(tl_field):
    """With 5 panels in 2 columns the second column's last live panel sits in
    row 1, not row 2: clearing by row index alone would leave it bare."""
    fig, axes = uacpy.plot.compare_models([tl_field] * 5, ncols=2)
    # column 0 is live in rows 0,1,2; column 1 only in rows 0,1
    assert not axes[0][0].get_xlabel() and not axes[1][0].get_xlabel()
    assert axes[2][0].get_xlabel()          # lowest live panel, column 0
    assert not axes[0][1].get_xlabel()
    assert axes[1][1].get_xlabel()          # lowest live panel, column 1
    plt.close(fig)

    # 4 panels in 3 columns distinguishes ROW-major fill from column-major:
    # both agree on the 5x1 and 5x2 shapes above, but here a column-major
    # reading would strip the label from (0,1), which is live and is the only
    # panel in its column. Without this case that mutant survives.
    fig, axes = uacpy.plot.compare_models([tl_field] * 4, ncols=3)
    assert not axes[0][0].get_xlabel()      # (1,0) is live below it
    assert axes[1][0].get_xlabel()
    assert axes[0][1].get_xlabel()          # alone in its column -> keeps it
    assert axes[0][2].get_xlabel()          # alone in its column -> keeps it
    plt.close(fig)


def test_plot_environment_rejects_non_environment():
    from uacpy.visualization.plots.environment import plot_environment
    with pytest.raises(ConfigurationError, match="Environment"):
        plot_environment("not an environment")


class TestPlotFieldSingletonAxes:
    """A length-1 axis has no neighbours for ``shading='nearest'`` to build cell
    edges from, so every heatmap quad collapses to zero extent and the panel
    renders empty — indistinguishable from an all-NaN field. Models pass the
    receiver axes through verbatim and ``Receiver`` keeps a scalar as a length-1
    array, so a single-receiver-depth run reaches this."""

    @staticmethod
    def _field(n_depth, n_range):
        d = np.linspace(5.0, 95.0, n_depth)
        r = np.linspace(100.0, 5000.0, n_range)
        data = 50.0 + 10.0 * np.log10(np.maximum(r, 1.0))[None, :]
        return Field(data=np.broadcast_to(data, (n_depth, n_range)).copy(),
                     coords={'depth': d, 'range': r},
                     model='Synth', frequencies=100.0)

    @staticmethod
    def _drawn_pixels(fig):
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba()).astype(int)
        return int((np.ptp(rgba[..., :3], axis=-1) > 12).sum())

    def test_single_depth_plots_a_range_cut_not_an_empty_mesh(self):
        fig, ax = plots.plot_field(self._field(1, 7))
        assert len(ax.lines) == 1
        assert not [c for c in ax.collections if hasattr(c, 'get_coordinates')]
        assert ax.get_xlabel() == 'Range (km)'
        assert ax.get_ylabel() == 'TL (dB)'
        assert self._drawn_pixels(fig) > 0
        plt.close(fig)

    def test_single_range_plots_a_depth_profile(self):
        fig, ax = plots.plot_field(self._field(5, 1))
        assert len(ax.lines) == 1
        assert ax.get_ylabel() == 'Depth (m)'
        assert ax.yaxis_inverted()
        assert self._drawn_pixels(fig) > 0
        plt.close(fig)

    def test_a_single_cell_is_visible(self):
        """One sample gives a line nothing to join, so it needs a marker."""
        fig, ax = plots.plot_field(self._field(1, 1))
        assert self._drawn_pixels(fig) > 0
        plt.close(fig)

    def test_the_squeezed_axis_is_recorded_in_pinned(self):
        """Dropping an axis must go through ``isel`` so the value is not lost."""
        fig, ax = plots.plot_field(self._field(1, 7))
        plt.close(fig)
        squeezed = self._field(1, 7).isel(depth=0)
        assert 'depth' in squeezed.pinned

    def test_a_full_grid_uses_the_heatmap(self):
        fig, ax = plots.plot_field(self._field(5, 7))
        mesh = [c for c in ax.collections if hasattr(c, 'get_coordinates')]
        assert len(mesh) == 1
        assert not ax.lines
        co = mesh[0].get_coordinates()
        assert float(co[..., 1].max() - co[..., 1].min()) > 0.0
        plt.close(fig)


class TestImshowPanelsAreEdgeAligned:
    """``imshow`` stretches the array onto the OUTER edges of ``extent``, so
    passing the first and last cell *centres* contracts the field by
    ``(N-1)/N`` about its middle — zero error at the centre, half a rendered
    pixel at the edges. That is where every overlay drawn in true coordinates
    (graticule, contours, coastline, markers, the analytic sound cone)
    disagrees with the data it annotates.

    Each case places its feature **off-centre** — a contraction has no error at
    the centre by construction — and uses **non-square** grids so a
    transposition raises instead of silently passing.
    """

    @staticmethod
    def _centres(ax, nx, ny, y_down=False):
        """Coordinates imshow actually gives each pixel centre."""
        e = ax.images[-1].get_extent()
        px = e[0] + (np.arange(nx) + 0.5) * (e[1] - e[0]) / nx
        # origin='upper' puts row 0 at the top of the extent.
        y0, y1 = (e[3], e[2]) if y_down else (e[2], e[3])
        py = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        return px, py

    def test_relief_map_registers_with_its_own_coordinates(self):
        from uacpy.visualization.plots.maps import _draw_depth
        lons = np.linspace(5.0, 9.0, 41)
        lats = np.linspace(40.0, 44.0, 33)          # non-square on purpose
        LO, LA = np.meshgrid(lons, lats)
        i, j = 2, 3                                  # off-centre, near a corner
        depth = 3000.0 - 2000.0 * np.exp(
            -(((LO - lons[i]) / 0.15) ** 2 + ((LA - lats[j]) / 0.15) ** 2))
        fig, ax = plt.subplots()
        _draw_depth(ax, lons, lats, depth, 'viridis', True, 15.0, 1)
        px, py = self._centres(ax, lons.size, lats.size)
        assert px[i] == pytest.approx(lons[i], abs=1e-9)
        assert py[j] == pytest.approx(lats[j], abs=1e-9)
        plt.close(fig)

    def test_relief_and_flat_branches_agree(self):
        """The two branches of ``_draw_depth`` must place data identically."""
        from uacpy.visualization.plots.maps import _draw_depth
        lons = np.linspace(5.0, 9.0, 41)
        lats = np.linspace(40.0, 44.0, 33)
        depth = np.full((lats.size, lons.size), 2000.0)
        depth[3, 2] = 1000.0
        fig, ax = plt.subplots()
        _draw_depth(ax, lons, lats, depth, 'viridis', False, 15.0, 1)
        co = ax.collections[-1].get_coordinates()
        flat_x = 0.5 * (co[0, :-1, 0] + co[0, 1:, 0])
        plt.close(fig)
        fig, ax = plt.subplots()
        _draw_depth(ax, lons, lats, depth, 'viridis', True, 15.0, 1)
        relief_x, _ = self._centres(ax, lons.size, lats.size)
        np.testing.assert_allclose(relief_x, flat_x, atol=1e-9)
        plt.close(fig)

    def test_fk_panel_registers_against_the_sound_cone(self):
        from uacpy.visualization.plots.signal import plot_fk
        freqs = np.linspace(0.0, 320.0, 33)
        ks = np.linspace(-1.2, 1.2, 25)              # non-square
        power = np.zeros((freqs.size, ks.size))
        power[3, 2] = 1.0
        fig, ax = plot_fk(freqs, ks, power, scaling='raw', sound_speed=1500.0)
        px, py = self._centres(ax, ks.size, freqs.size)
        assert px[2] == pytest.approx(ks[2], abs=1e-9)
        assert py[3] == pytest.approx(freqs[3], abs=1e-9)
        plt.close(fig)

    def test_ambiguity_panel_is_edge_aligned(self):
        from uacpy.visualization.plots.signal import plot_ambiguity
        delays = np.linspace(-0.004, 0.004, 17)
        doppler = np.linspace(-60.0, 60.0, 13)
        chi = np.zeros((doppler.size, delays.size))
        chi[2, 3] = 1.0
        fig, ax = plot_ambiguity(delays, doppler, chi)
        px, py = self._centres(ax, delays.size, doppler.size)
        assert px[3] == pytest.approx(delays[3] * 1e3, abs=1e-9)
        assert py[2] == pytest.approx(doppler[2], abs=1e-9)
        plt.close(fig)

    def test_radon_and_taup_panels_are_edge_aligned(self):
        """Both draw ``origin='upper'`` with intercept time increasing downward
        and an abscissa rescaled to kilometres (s/km², s/km), so both
        conversions must survive."""
        from uacpy.visualization.plots.signal import plot_radon, plot_taup
        taus = np.linspace(0.0, 0.6, 21)
        moveout = np.linspace(-2e-6, 2e-6, 15)
        R = np.zeros((moveout.size, taus.size))
        R[2, 3] = 1.0
        fig, ax = plot_radon(moveout, taus, R, kind='parabolic')
        px, py = self._centres(ax, moveout.size, taus.size, y_down=True)
        assert px[2] == pytest.approx(moveout[2] * 1e6, abs=1e-9)
        assert py[3] == pytest.approx(taus[3], abs=1e-9)
        plt.close(fig)

        slow = np.linspace(0.0, 0.0012, 19)
        T = np.zeros((slow.size, taus.size))
        T[4, 5] = 1.0
        fig, ax = plot_taup(slow, taus, T)
        px, py = self._centres(ax, slow.size, taus.size, y_down=True)
        assert px[4] == pytest.approx(slow[4] * 1000.0, abs=1e-9)
        assert py[5] == pytest.approx(taus[5], abs=1e-9)
        plt.close(fig)


class TestLayeredSeabedFollowsTheBathymetry:
    """A layered seabed's layers ride the seafloor. Anchoring them on a scalar
    (the deepest bathymetry point) detaches the stack from a sloping seabed and
    leaves the water colormap painted in the gap below the drawn seafloor line —
    while the range-dependent layered and half-space branches both track it."""

    @staticmethod
    def _env(bottom):
        import uacpy
        from uacpy.core.environment import SoundSpeedProfile
        from uacpy.core.bathymetry import Bathymetry
        return uacpy.Environment(
            bathymetry=Bathymetry(ranges=np.array([0.0, 1500.0, 3300.0]),
                                  depths=np.array([180.0, 210.0, 150.0])),
            ssp=SoundSpeedProfile.from_pairs([(0.0, 1500.0), (210.0, 1490.0)]),
            bottom=bottom)

    @staticmethod
    def _column(cs):
        from uacpy.core.environment import (SeabedColumn, SedimentLayer,
                                            BoundaryProperties)
        return SeabedColumn(
            layers=[SedimentLayer(thickness=20.0, sound_speed=cs, density=1.7,
                                  attenuation=0.5)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=2200.0, density=2.1,
                                         attenuation=0.2))

    @staticmethod
    def _drawn_at(ax, r_km, z_m):
        """Whether a seabed fill covers the point. Only the ``fill_between``
        polygons count: the water column's QuadMesh is one path covering the
        whole mesh and says nothing about where the stack is."""
        polys = [c for c in ax.collections
                 if isinstance(c, mcoll.PolyCollection) and c.get_paths()]
        return any(p.contains_point((r_km, z_m))
                   for c in polys for p in c.get_paths())

    def test_a_range_independent_stack_tracks_a_sloping_seafloor(self):
        from uacpy.core.bottom import Bottom
        env = self._env(Bottom([self._column(1600.0)]))
        out = env.plot()
        fig = out[0] if isinstance(out, tuple) else out
        ax = fig.get_axes()[0]
        # The shallow ends are the discriminating ones: only the range whose
        # seafloor equals the maximum was drawn before.
        for r_km, seafloor in ((0.0, 180.0), (1.5, 210.0), (3.3, 150.0)):
            assert self._drawn_at(ax, r_km, seafloor + 2.0)
            assert self._drawn_at(ax, r_km, seafloor + 15.0)
        plt.close(fig)

    def test_a_range_dependent_stack_covers_the_whole_panel(self):
        """``Bottom.at()`` holds the last column beyond the final profile node,
        so the section beyond it must be drawn, not left bare."""
        from uacpy.core.bottom import Bottom
        env = self._env(Bottom([self._column(1600.0), self._column(1700.0)],
                               ranges=np.array([0.0, 2000.0])))
        assert env.bottom.at(range=3300.0).layers[0].sound_speed == 1700.0
        out = env.plot()
        fig = out[0] if isinstance(out, tuple) else out
        ax = fig.get_axes()[0]
        for r_km, seafloor in ((0.5, 190.0), (2.5, 183.3), (3.2, 155.6)):
            assert self._drawn_at(ax, r_km, seafloor + 5.0), f"bare at {r_km} km"
        plt.close(fig)


class TestAnExampleTitleQuotesTheDeckThatRan:
    """``example_04`` prints the 7-character RunType string in three panel
    titles. Position 6 is the dimensionality: blank is plain 2-D, and a
    literal '2' means Nx2D, which the C++ port warns about and rewrites. The
    titles were quoting a '2' the writer no longer emits, so a reader
    comparing the figure against the deck would find them disagreeing."""

    @staticmethod
    def _titles_in_example():
        import re
        from pathlib import Path
        src = (Path(uacpy.__file__).parent / 'examples'
               / 'example_04_bellhop_advanced.py').read_text(encoding='utf-8')
        return re.findall(r"RunType: '(.{7})'", src)

    @staticmethod
    def _written_run_type(source_type='point', **kwargs):
        """The RunType line the deck writer actually emits for ``kwargs``
        and a Source of ``source_type``, which sets RunType(4:4) as the
        example's line-source run does."""
        import re
        import tempfile
        from pathlib import Path
        from uacpy.io.bellhop_writer import write_bellhop_env_file
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=1650.0)
        src = uacpy.Source(depths=[25.0], frequencies=200.0,
                           source_type=source_type)
        rcv = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 20),
                             ranges=np.linspace(100.0, 5000.0, 50))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'probe.env'
            write_bellhop_env_file(str(path), env, src, rcv, **kwargs)
            lines = [ln.strip()[1:-1]
                     for ln in path.read_text(encoding='utf-8').splitlines()
                     if re.fullmatch(r"'[A-Za-z].{6}'", ln.strip())]
        assert lines, "no RunType line in the deck"
        return lines[-1]

    def test_all_three_titles_match_the_written_deck(self):
        titles = self._titles_in_example()
        assert len(titles) == 3, titles
        written = [
            self._written_run_type(run_type='C', beam_type='B',
                                   grid_type='R'),
            self._written_run_type('line', run_type='C', beam_type='B',
                                   grid_type='R'),
            self._written_run_type(run_type='R', beam_type='g',
                                   grid_type='R', beam_shift=True),
        ]
        assert titles == written, (titles, written)

    def test_no_title_claims_the_nx2d_dimensionality(self):
        """Position 6 read on its own, so the check does not depend on the
        other six characters staying put."""
        for title in self._titles_in_example():
            assert title[5] == ' ', (title, title[5])


class TestTheDifferenceMapIsDrawnAsAResidual:
    """``plot_field_difference`` draws the ``kind='difference'`` Field
    ``uacpy.metrics.tl_difference`` returns: a signed residual on a diverging
    map, captioned with the way its sign runs, never as a level."""

    @staticmethod
    def _difference():
        d = np.linspace(5.0, 95.0, 6)
        r = np.linspace(100.0, 3000.0, 9)
        mk = lambda amp: Field(data=np.full((6, 9), amp, dtype=complex),
                               coords={'depth': d, 'range': r},
                               model='Synth', frequencies=100.0)
        return uacpy.metrics.tl_difference(mk(1e-3), mk(2e-3))

    def test_the_colourbar_names_the_residual_and_its_sign(self):
        fig, ax = uacpy.plot.plot_field_difference(self._difference())
        assert fig.axes[-1].get_ylabel() == ('Difference (dB), field − '
                                             'reference')
        plt.close(fig)

    def test_the_method_and_the_plotter_are_one_picture(self):
        """``d.plot()`` routes a difference Field to this plotter, as a
        signal-excess field goes to plot_signal_excess."""
        d = self._difference()
        drawn = []
        for fig, ax in (d.plot(), uacpy.plot.plot_field_difference(d)):
            mesh = ax.collections[0]
            drawn.append((mesh.get_clim(), mesh.get_cmap().name,
                          fig.axes[-1].get_ylabel()))
            plt.close(fig)
        assert drawn[0] == drawn[1]
        span = 20.0 * np.log10(2.0)                 # the residual is 6.02 dB
        assert drawn[0][0] == pytest.approx((-span, span))
        assert drawn[0][1] == 'RdBu_r'

    def test_every_door_gives_the_difference_one_window(self):
        """One residual, one picture: plot_field, the method, the plotter
        and a compare_models grid all take the data's symmetric span."""
        d = self._difference()
        span = 20.0 * np.log10(2.0)
        figures = [uacpy.plot.plot_field(d), d.plot(),
                   uacpy.plot.plot_field_difference(d)]
        clims = [_fields._value_mesh(ax).get_clim() for _, ax in figures]
        fig, axes = uacpy.plot.compare_models([d, d])
        clims += [_fields._value_mesh(ax).get_clim() for ax in axes.ravel()]
        figures.append((fig, axes))
        for clim in clims:
            assert clim == pytest.approx((-span, span))
        for fig, _ in figures:
            plt.close(fig)

    def test_only_the_difference_mesh_takes_the_no_energy_grey(self):
        """A mesh the caller drew earlier on the same ``ax=`` keeps its own
        colormap: only the mesh this call drew gets the grey bad colour."""
        from matplotlib.colors import to_rgba
        from uacpy.visualization.style import NO_ENERGY_COLOR
        fig, ax = plt.subplots()
        theirs = ax.pcolormesh(np.arange(3.0), np.arange(3.0),
                               np.ones((2, 2)), cmap='viridis')
        uacpy.plot.plot_field_difference(self._difference(), ax=ax)
        try:
            ours = [c for c in ax.collections
                    if isinstance(c, mcoll.QuadMesh) and c is not theirs]
            assert ours and all(
                tuple(c.get_cmap().get_bad()) == to_rgba(NO_ENERGY_COLOR)
                for c in ours)
            assert tuple(theirs.get_cmap().get_bad()) != to_rgba(
                NO_ENERGY_COLOR)
        finally:
            plt.close(fig)

    def test_the_colormap_is_the_callers_to_choose(self):
        """The default is the residual's diverging map; ``cmap=`` replaces it
        rather than colliding with a hard-coded one."""
        d = self._difference()
        fig, ax = uacpy.plot.plot_field_difference(d)
        assert ax.collections[0].get_cmap().name == 'RdBu_r'
        plt.close(fig)
        fig, ax = uacpy.plot.plot_field_difference(d, cmap='viridis')
        assert ax.collections[0].get_cmap().name == 'viridis'
        plt.close(fig)

    def test_vmax_is_the_one_window_keyword(self):
        """``vmax=`` is the half-width of the symmetric window, as on
        plot_signal_excess; ``vmin=`` is refused (the neutral colour stays on
        zero), a non-positive ``vmax`` is refused, and ``diff_vmax=`` is
        gone."""
        d = self._difference()
        fig, ax = uacpy.plot.plot_field_difference(d, vmax=20.0)
        assert ax.collections[0].get_clim() == (-20.0, 20.0)
        plt.close(fig)
        with pytest.raises(ConfigurationError, match='takes vmax= only'):
            uacpy.plot.plot_field_difference(d, vmin=-3.0)
        for bad in (0.0, -5.0, float('nan')):
            with pytest.raises(ConfigurationError, match='half-width'):
                uacpy.plot.plot_field_difference(d, vmax=bad)
        with pytest.raises((TypeError, ConfigurationError), match='diff_vmax'):
            uacpy.plot.plot_field_difference(d, diff_vmax=20.0)
        assert not plt.get_fignums()

    def test_a_cell_with_no_difference_is_grey_not_agreement(self):
        """A no-energy cell has no difference (NaN); blank, it would show
        the diverging map's near-white neutral, the colour of 0 dB."""
        from matplotlib.colors import to_rgba
        from uacpy.visualization.style import NO_ENERGY_COLOR
        d = np.linspace(5.0, 95.0, 6)
        r = np.linspace(100.0, 3000.0, 9)
        a = Field(data=np.full((6, 9), 1e-3, dtype=complex),
                  coords={'depth': d, 'range': r})
        silent = a.data.copy()
        silent[2, 3] = 0.0
        b = Field(data=silent, coords={'depth': d, 'range': r})
        fig, ax = uacpy.metrics.tl_difference(a, b).plot()
        mesh = ax.collections[0]
        assert np.isnan(np.asarray(mesh.get_array(), dtype=float)[2, 3])
        assert mesh.get_cmap().get_bad() == pytest.approx(
            to_rgba(NO_ENERGY_COLOR))
        plt.close(fig)

    def test_a_field_that_is_not_a_difference_is_refused(self):
        """The plotter computes no difference: a TL field handed to it is
        refused, naming the function that computes one."""
        level = Field(data=np.full((2, 3), 1e-3, dtype=complex),
                      coords={'depth': np.array([5.0, 15.0]),
                              'range': np.array([100.0, 200.0, 300.0])})
        with pytest.raises(ConfigurationError,
                           match=r"(?s)'pressure' Field.*tl_difference"):
            uacpy.plot.plot_field_difference(level)
        assert not plt.get_fignums()


class TestFieldStatisticsPanels:
    """``plot_field_statistics``: mean/std per field at one depth, and the
    pairwise RMS-difference matrix beside it.

    Promoted out of ``examples/plotting_utils.py``, where these panels were
    the example-report scaffolding; the boundary cases below came with it.
    """

    @staticmethod
    def _tl_field(ranges, level_dB):
        """A Field whose TL at every depth is ``level_dB + 20·log10(r)``."""
        depths = np.linspace(0.0, 200.0, 21)
        tl = np.tile(level_dB + 20.0 * np.log10(np.maximum(ranges, 1.0)),
                     (depths.size, 1))
        return Field(data=tl, coords={'depth': depths, 'range': ranges},
                     model='test')

    @classmethod
    def _rms_tiles(cls, fields):
        """The numbers the RMS panel prints, keyed by ``(row, column)``."""
        fig, axes = uacpy.metrics.field_statistics(fields,
                                                   depth=100.0).plot()
        tiles = {(round(t.get_position()[1]), round(t.get_position()[0])):
                 t.get_text() for t in axes[1].texts}
        plt.close(fig)
        return tiles

    def test_it_compares_only_ranges_both_fields_computed(self):
        """Two fields on the same *count* of ranges over different spans are a
        pairing ``uacpy.metrics.tl_rmse`` refuses outright, and differencing
        them cell-by-cell publishes a number for ranges that never met."""
        a = self._tl_field(np.linspace(50.0, 3000.0, 200), 60.0)
        b = self._tl_field(np.linspace(500.0, 8000.0, 200), 66.0)
        with pytest.raises(ConfigurationError,      # the library's own metric
                           match='range axes differ'):
            uacpy.metrics.tl_rmse(a, b)
        # 500-3000 m is the shared span, where the two differ by exactly 6 dB
        assert self._rms_tiles({'A': a, 'B': b}) == {(0, 1): '6.0',
                                                     (1, 0): '6.0'}

    def test_it_leaves_an_aligned_pair_untouched(self):
        """The common-grid step must be an identity on a pair already sharing
        one axis, and on the unequal-length pair it interpolates."""
        span = np.linspace(50.0, 3000.0, 200)
        assert self._rms_tiles({'C': self._tl_field(span, 60.0),
                                'D': self._tl_field(span, 70.5)}) == {
            (0, 1): '10.5', (1, 0): '10.5'}
        assert self._rms_tiles(
            {'E': self._tl_field(np.linspace(50.0, 3000.0, 40), 60.0),
             'F': self._tl_field(np.linspace(50.0, 3000.0, 25), 70.5)}) == {
            (0, 1): '10.5', (1, 0): '10.5'}

    def test_it_reports_no_number_for_fields_sharing_no_range(self):
        """Two spans that do not touch have nothing to compare, so the tile
        carries no figure and does not take the diagonal's zero colour."""
        fields = {'G': self._tl_field(np.linspace(50.0, 500.0, 30), 60.0),
                  'H': self._tl_field(np.linspace(5000.0, 8000.0, 30), 60.0)}
        assert self._rms_tiles(fields) == {(0, 1): 'n/a', (1, 0): 'n/a'}

        fig, axes = uacpy.metrics.field_statistics(fields,
                                                   depth=100.0).plot()
        im = axes[1].get_images()[0]
        rgba = im.cmap(im.norm(np.ma.filled(im.get_array(), np.nan)))
        plt.close(fig)
        assert tuple(rgba[0, 0]) == plt.get_cmap('RdYlGn_r')(0.0)  # diagonal
        assert tuple(rgba[0, 1]) != plt.get_cmap('RdYlGn_r')(0.0)

    @pytest.mark.parametrize('start_b, tile', [
        (3000.0, '6.0'),      # the spans meet on one shared range: comparable
        (3000.001, 'n/a'),    # a millimetre further apart and they share none
    ])
    def test_the_smallest_overlap_it_will_compare(self, start_b, tile):
        """Both sides of the boundary between a comparison and no comparison:
        two spans touching at a single range is still a range both computed."""
        a = self._tl_field(np.linspace(50.0, 3000.0, 200), 60.0)
        b = self._tl_field(np.linspace(start_b, 8000.0, 200), 66.0)
        assert self._rms_tiles({'A': a, 'B': b})[(0, 1)] == tile

    def test_the_diagonal_keeps_the_colormaps_zero_tile(self):
        """The diagonal is a true zero and must stay visually distinct from a
        not-comparable tile."""
        span = np.linspace(50.0, 3000.0, 200)
        fig, axes = uacpy.metrics.field_statistics(
            {'C': self._tl_field(span, 60.0), 'D': self._tl_field(span, 70.5)},
            depth=100.0).plot()
        im = axes[1].get_images()[0]
        diagonal = im.cmap(im.norm(np.ma.filled(im.get_array(), np.nan)))[0, 0]
        plt.close(fig)
        assert tuple(diagonal) == plt.get_cmap('RdYlGn_r')(0.0)

    def test_a_field_that_did_not_run_is_dropped_not_plotted(self):
        """``None`` is how a comparison records a model that did not run."""
        span = np.linspace(50.0, 3000.0, 40)
        fig, axes = uacpy.metrics.field_statistics(
            {'ran': self._tl_field(span, 60.0), 'skipped': None},
            depth=100.0).plot()
        assert [t.get_text() for t in axes[0].get_xticklabels()] == ['ran']
        plt.close(fig)

    def test_all_fields_missing_raises(self):
        with pytest.raises(ConfigurationError, match='no fields to compare'):
            uacpy.metrics.field_statistics({'a': None}, depth=100.0)

    def test_the_plotter_draws_a_statistics_record_only(self):
        """A list of fields is a computation's input, not something drawn:
        it is refused, naming the function that computes the record."""
        span = np.linspace(50.0, 3000.0, 40)
        with pytest.raises(ConfigurationError, match='field_statistics'):
            uacpy.plot.plot_field_statistics([self._tl_field(span, 60.0)])


class TestOnlySomeViewsCarryAFixedColourWindow:
    """The docstring and the guide both said the dB view is "never an
    autoscale". It is one for two of the four registered kinds, and
    ``value='level'`` takes the REVERSED TL map, not the TL map. This table
    is what the prose now describes, so the two cannot drift apart silently."""

    @staticmethod
    def _field(data, **quantity):
        return Field(data=data,
                     coords={'depth': np.linspace(5.0, 95.0, 4),
                             'range': np.linspace(100.0, 3000.0, 5)},
                     model='Synth', frequencies=100.0, **quantity)

    @pytest.mark.parametrize('kind, unit, value, expected', [
        ('pressure', None, 'dB', ('jet_r', None, None)),
        ('signal_excess', 'dB', 'dB', ('RdBu_r', -40.0, 40.0)),
        ('reverberation', 'dB', 'dB', ('jet_r', None, None)),
        ('probability_of_detection', '1', 'real', ('RdYlGn', 0.0, 1.0)),
        ('pressure', None, 'level', ('jet', None, None)),
    ])
    def test_the_colour_window_each_view_actually_takes(self, kind, unit,
                                                        value, expected):
        from uacpy.visualization.plots.fields import _value_style
        if kind == 'pressure':
            field = self._field(np.ones((4, 5), dtype=complex))
        elif kind == 'signal_excess':
            field = self._field(np.linspace(-40.0, 40.0, 20).reshape(4, 5),
                                kind=kind, unit=unit)
        elif kind == 'reverberation':
            field = self._field(np.linspace(40.0, 90.0, 20).reshape(4, 5),
                                kind=kind, unit=unit)
        else:
            field = self._field(np.linspace(0.0, 1.0, 20).reshape(4, 5),
                                kind=kind, unit=unit)
        assert _value_style(field, value) == expected


class TestTheSourceMarkerClearsTheAxisEdge:
    """Models exclude the singular near field, so a TL grid starts past r = 0
    while the source sits at it, and the plotters widen the x limit to bring
    the marker back on screen. Widening to EXACTLY the marker's x centres it on
    the spine, and markers keep default clipping (a later zoom must hide
    out-of-view receivers), so half the star was cut away."""

    @staticmethod
    def _panel(fig_width, source_marker_range):
        import uacpy
        d = np.linspace(1.0, 60.0, 40)
        r = np.linspace(50.0, 5000.0, 120)
        tl = Field(data=np.tile((40.0 + 20 * np.log10(r))[None, :], (40, 1)),
                   coords={'depth': d, 'range': r}, model='Synth',
                   frequencies=200.0,
                   kind='pressure', unit='dB')
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=1650.0)
        rcv = uacpy.Receiver(depths=d, ranges=r)
        fig, ax = plt.subplots(figsize=(fig_width, 2.4))
        # A window the map's 74-114 dB stay inside, so no cell of the map
        # takes the red end of the colormap, the marker's own colour.
        tl.plot(env=env, receiver=rcv, ax=ax, show_colorbar=False,
                vmin=20.0, vmax=120.0)
        from uacpy.visualization.plots._overlays import _draw_geometry
        _draw_geometry(ax, uacpy.Source(depths=[30.0], frequencies=200.0),
                       source_range=source_marker_range)
        return fig, ax

    @staticmethod
    def _red_pixel_count(fig):
        """Count the star's own pixels on the RENDERED figure. A limit that is
        merely left of the marker's centre still says nothing about whether
        the glyph was drawn whole, which is what the reader sees."""
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
        red = ((rgb[:, :, 0] > 170) & (rgb[:, :, 1] < 90)
               & (rgb[:, :, 2] < 90))
        return int(red.sum())

    @pytest.mark.parametrize('fig_width', [3.0, 4.5, 8.6])
    def test_a_source_at_range_zero_is_drawn_whole(self, fig_width):
        """Against a source placed INSIDE the data, which needs no widening at
        all and so is necessarily unclipped."""
        fig_in, _ = self._panel(fig_width, 2500.0)
        whole = self._red_pixel_count(fig_in)
        plt.close(fig_in)
        fig_edge, _ = self._panel(fig_width, 0.0)
        assert self._red_pixel_count(fig_edge) == whole
        plt.close(fig_edge)

    def test_the_pad_is_the_markers_own_size_not_a_share_of_the_span(self):
        """A fixed fraction of the data span is a different number of points
        on every figure size: 1 % cleared the star on a wide panel and still
        clipped it on a 3-inch one."""
        pads = []
        for fig_width in (3.0, 8.6):
            fig, ax = self._panel(fig_width, 0.0)
            lo, hi = sorted(ax.get_xlim())
            pads.append(-lo / (hi - lo))          # pad as a share of the span
            plt.close(fig)
        assert pads[0] > 2.0 * pads[1], pads

    @staticmethod
    def _env_panel():
        import uacpy
        env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=1650.0)
        return env.plot(source=uacpy.Source(depths=[30.0], frequencies=200.0),
                        receiver=uacpy.Receiver(depths=[50.0], ranges=[3000.0]))

    def test_a_source_on_the_left_limit_is_whole_in_the_environment_panel(
            self, marker_fraction_inside):
        """``env.plot()`` starts its axis at the source range, so the star sits
        exactly ON ``xlim[0]`` and needs the same half-width pad as a source
        outside the axis."""
        fig, ax = self._env_panel()
        assert marker_fraction_inside(ax) == pytest.approx(1.0)
        plt.close(fig)

    def test_a_receiver_at_the_maximum_range_is_whole_in_the_environment_panel(
            self, marker_fraction_inside):
        """The furthest receiver sets the panel's width, so its dot sits
        exactly ON ``xlim[1]`` and needs a half-width pad on the right, as the
        source star does on the left."""
        fig, ax = self._env_panel()
        assert marker_fraction_inside(ax, marker='o', side='right') == pytest.approx(1.0)
        plt.close(fig)

    def test_a_source_on_the_left_limit_is_whole_in_the_ray_fan(
            self, marker_fraction_inside):
        """``rays.plot()`` starts its axis at r = 0 too."""
        rays = Rays(
            rays=[{'r': np.linspace(0, 2000, 10), 'z': np.linspace(30, 60, 10),
                   'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
            source_depths=np.array([30.0]),
            receiver_depths=np.array([50.0]),
            receiver_ranges=np.array([2000.0]),
            model='Bellhop',
        )
        fig, ax = rays.plot()
        assert marker_fraction_inside(ax) == pytest.approx(1.0)
        plt.close(fig)


class TestAStackedViewLabelsOnlyAsManyTracesAsFit:
    """One tick per trace made the y axis a solid black smear the moment the
    stack was more than a couple of dozen deep — 60 ranges gave 60 overlapping
    labels, and documented receiver grids run to hundreds. The labels are
    strided; every trace is still drawn."""

    @staticmethod
    def _stack(n_other):
        r = np.linspace(100.0, 8000.0, n_other)
        t = np.linspace(0.0, 0.5, 40)
        rng = np.random.default_rng(0)
        f = Field(data=rng.standard_normal((n_other, 40)),
                  coords={'range': r, 'time': t}, model='Synth',
                  frequencies=200.0)
        fig, ax = plot_field(f, stacked=True)
        # The stacked view labels a range axis in km, as every other view of
        # a range axis does, so the expected labels are the km values.
        return fig, ax, r / 1000.0

    @pytest.mark.parametrize('n_other', [1, 5, 12, 23, 24, 60, 137, 250, 600])
    def test_the_tick_count_stays_readable_at_every_stack_depth(self, n_other):
        """23 is the worst case the ~12-label stride admits: below 24 traces
        the stride is 1, so the count is the trace count itself."""
        fig, ax, _ = self._stack(n_other)
        assert len(ax.get_yticks()) <= 23, len(ax.get_yticks())
        plt.close(fig)

    @pytest.mark.parametrize('n_other', [60, 250])
    def test_a_deep_stack_gets_about_a_dozen_labels(self, n_other):
        fig, ax, _ = self._stack(n_other)
        assert 8 <= len(ax.get_yticks()) <= 13, len(ax.get_yticks())
        plt.close(fig)

    def test_a_stack_of_nine_labels_all_nine(self):
        """The stride exists for crowded axes; it must not thin an axis that
        was legible already."""
        fig, ax, r = self._stack(9)
        assert len(ax.get_yticks()) == 9
        labels = [t.get_text() for t in ax.get_yticklabels()]
        # 0.1, 1.0875, 2.075 … km: four decimals read every one back.
        assert labels == [f"{v:.4f}" for v in r]
        plt.close(fig)

    def test_every_label_names_the_trace_it_sits_on(self):
        """Ticks and labels are taken on ONE stride. Striding the positions
        while labelling from the unstrided coordinate renumbers the axis, and
        a renumbered axis reads as perfectly correct."""
        fig, ax, r = self._stack(60)
        assert len(ax.get_lines()) == 60, "every trace is still drawn"
        # Each trace's own offset is the mean of its plotted samples, since
        # the traces are zero-mean noise riding on i * offset.
        trace_offsets = np.array([ln.get_ydata().mean()
                                  for ln in ax.get_lines()])
        for pos, tick in zip(ax.get_yticks(), ax.get_yticklabels()):
            i = int(np.argmin(np.abs(trace_offsets - pos)))
            text = tick.get_text()
            decimals = len(text.partition('.')[2])
            assert float(text) == pytest.approx(
                r[i], abs=0.5 * 10.0 ** -decimals), (pos, text)
        plt.close(fig)


class TestOnlyABottomWithACpGetsABottomColourbar:
    """A vacuum / rigid / file half-space carries no compressional speed, so
    there is nothing for a 'Bottom cp' bar to show and none is drawn. The
    mappable for it was still built, normalized to the WATER speeds as a
    stand-in — a colour scale for a quantity the panel does not contain."""

    @staticmethod
    def _inset_labels(fig):
        return {c.get_ylabel()
                for ax in fig.axes for c in ax.child_axes}

    @pytest.mark.parametrize('acoustic_type', ['vacuum', 'rigid'])
    def test_a_bottom_without_a_cp_shows_the_water_bar_alone(self,
                                                             acoustic_type):
        from uacpy.core import BoundaryProperties
        from uacpy.visualization.plots.environment import plot_environment
        env = uacpy.Environment(
            bathymetry=100.0,
            bottom=BoundaryProperties(acoustic_type=acoustic_type))
        fig, _ = plot_environment(env)
        labels = self._inset_labels(fig)
        from uacpy.visualization.plots.environment import (
            BOTTOM_CP_LABEL, WATER_C_LABEL)
        assert WATER_C_LABEL in labels
        assert BOTTOM_CP_LABEL not in labels, labels
        plt.close(fig)

    def test_a_bottom_with_a_cp_gets_both_bars(self):
        from uacpy.visualization.plots.environment import plot_environment
        fig, _ = plot_environment(
            uacpy.Environment(bathymetry=100.0, bottom=1650.0))
        from uacpy.visualization.plots.environment import (
            BOTTOM_CP_LABEL, WATER_C_LABEL)
        assert {WATER_C_LABEL, BOTTOM_CP_LABEL} <= self._inset_labels(fig)
        plt.close(fig)

    @pytest.mark.parametrize('cp, extend', [
        (1449.0, 'min'), (1450.0, 'neither'), (1700.0, 'neither'),
        (2300.0, 'neither'), (2301.0, 'max'), (4000.0, 'max')])
    def test_a_half_space_off_the_fixed_scale_ends_the_bar_in_an_arrow(
            self, cp, extend):
        """A single half-space is shaded on the fixed 1450-2300 m/s scale, so
        a rock basement takes the 2300 m/s colour; the bar's arrow on that
        side says the speed lies past it."""
        from uacpy.visualization.plots.environment import (
            BOTTOM_CP_LABEL, plot_environment)
        fig, _ = plot_environment(
            uacpy.Environment(bathymetry=100.0, bottom=cp))
        bar, = [c for ax in fig.axes for c in ax.child_axes
                if c.get_ylabel() == BOTTOM_CP_LABEL]
        assert bar._colorbar.mappable.get_clim() == (1450.0, 2300.0)
        assert bar._colorbar.extend == extend
        plt.close(fig)

    def test_a_layered_bottom_bar_spans_its_own_speeds_with_no_arrow(self):
        from uacpy.visualization.plots.environment import (
            BOTTOM_CP_LABEL, plot_environment)
        bottom = SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                  density=1.6)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=4000.0, density=2.4))
        fig, _ = plot_environment(
            uacpy.Environment(bathymetry=100.0, bottom=bottom))
        bar, = [c for ax in fig.axes for c in ax.child_axes
                if c.get_ylabel() == BOTTOM_CP_LABEL]
        assert bar._colorbar.mappable.get_clim() == (1600.0, 4000.0)
        assert bar._colorbar.extend == 'neither'
        plt.close(fig)


class TestTheEnvironmentPanelShowsTheWholeSeabed:
    """The depth limit is a margin past the deepest seafloor OR the floor of
    what the bottom branch actually painted, whichever is deeper. A 40 m
    sediment stack under 100 m of water needs 152 m of panel; the water-column
    margin alone gives 110 m and clips the second layer, the layer boundary
    and the half-space off the bottom edge."""

    @staticmethod
    def _thick_layered_env():
        import uacpy
        from uacpy.core.environment import (SeabedColumn, SedimentLayer,
                                            BoundaryProperties)
        col = SeabedColumn(
            layers=[SedimentLayer(thickness=10.0, sound_speed=1600.0,
                                  density=1.7, attenuation=0.8),
                    SedimentLayer(thickness=30.0, sound_speed=1750.0,
                                  density=2.0, attenuation=0.5)],
            halfspace=BoundaryProperties.from_preset('limestone'))
        return uacpy.Environment(bathymetry=100.0, bottom=col)

    def test_a_thick_sediment_stack_stays_on_panel(self):
        from uacpy.visualization.plots.environment import plot_environment
        fig, ax = plot_environment(self._thick_layered_env())
        deepest = max(ax.get_ylim())
        # Layers end at 140 m; the hatched half-space extends past that.
        assert deepest > 140.0, deepest
        plt.close(fig)

    def test_a_thin_bottom_keeps_the_water_column_margin(self):
        """The seafloor margin still sets the limit whenever it is the deeper
        of the two, so a thin bottom is not given a stretched panel."""
        import uacpy
        from uacpy.visualization.plots.environment import plot_environment
        fig, ax = plot_environment(uacpy.Environment(bathymetry=100.0))
        assert max(ax.get_ylim()) == pytest.approx(110.0)
        plt.close(fig)

    def test_a_shallow_seabed_keeps_a_five_metre_margin(self):
        """The margin is a fraction of the water depth, so in shallow water it
        shrinks to nothing: 10 % of 20 m is 2 m, which draws the seabed as a
        line. The 5 m floor keeps it a band."""
        import uacpy
        from uacpy.visualization.plots.environment import plot_environment
        fig, ax = plot_environment(uacpy.Environment(bathymetry=20.0))
        assert max(ax.get_ylim()) == pytest.approx(25.0)
        plt.close(fig)

    def test_a_thin_stack_under_deep_water_fills_the_panel_to_its_floor(self):
        """The basement half-space is what covers the panel between the
        sediment stack and the depth limit. Extended by a margin taken from the
        stack (2 m -> 10 m) rather than from the water column, it stops at
        1512 m on a 1650 m panel and leaves 138 m of blank axis under a seabed
        the panel's own 'Bottom cp' colorbar says is there."""
        import uacpy
        from uacpy.core.environment import (SeabedColumn, SedimentLayer,
                                            BoundaryProperties)
        from uacpy.visualization.plots.environment import plot_environment
        col = SeabedColumn(
            layers=[SedimentLayer(thickness=0.5, sound_speed=1575.0,
                                  density=1.7, attenuation=1.0),
                    SedimentLayer(thickness=1.5, sound_speed=1650.0,
                                  density=1.9, attenuation=0.8)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=1950.0, density=2.1,
                                         attenuation=0.4))
        fig, ax = plot_environment(
            uacpy.Environment(bathymetry=1500.0, bottom=col))
        # Mid-panel, halfway between the base of the stack and the depth limit.
        z_probe = 0.5 * (1502.0 + max(ax.get_ylim()))
        fills = [c for c in ax.collections
                 if not isinstance(c, mcoll.QuadMesh)]
        assert any(path.contains_point((0.5, z_probe))
                   for c in fills for path in c.get_paths()), (
            f"nothing painted at {z_probe:.0f} m on a "
            f"{max(ax.get_ylim()):.0f} m panel")
        plt.close(fig)


class TestCompareModelsSharesItsColourScale:
    """``compare_models`` draws ONE figure-level colorbar, so every panel must
    map the same limits. Left to autoscale, each panel maps its own range and
    the single bar annotates the figure with only the last panel's — two fields
    differing by 100x then render identically."""

    @staticmethod
    def _field(amp):
        d = np.linspace(10.0, 90.0, 7)
        r = np.linspace(100.0, 3000.0, 11)
        return Field(data=np.full((7, 11), amp, dtype=complex),
                     coords={'depth': d, 'range': r},
                     model='Synth', frequencies=100.0)

    @pytest.mark.parametrize('value', ['magnitude', 'real', 'level', 'dB'])
    def test_every_value_shares_one_scale(self, value):
        from uacpy.visualization.plots.fields import compare_models
        fig, axes = compare_models([self._field(1.0 + 0j),
                                    self._field(100.0 + 0j)],
                                   ['A', 'B'], value=value)
        clims = []
        for ax in np.asarray(axes).ravel()[:2]:
            meshes = [c for c in ax.collections if hasattr(c, 'get_clim')]
            assert meshes, "panel drew no mesh"
            clims.append(meshes[0].get_clim())
        assert clims[0] == pytest.approx(clims[1])
        plt.close(fig)

    def test_the_shared_scale_spans_both_fields(self):
        """The scale must actually cover both panels' data, so a 100x
        difference is visible rather than flattened."""
        from uacpy.visualization.plots.fields import compare_models
        fig, axes = compare_models([self._field(1.0 + 0j),
                                    self._field(100.0 + 0j)],
                                   ['A', 'B'], value='magnitude')
        mesh = [c for c in np.asarray(axes).ravel()[0].collections
                if hasattr(c, 'get_clim')][0]
        lo, hi = mesh.get_clim()
        assert lo <= 1.0 and hi >= 100.0
        plt.close(fig)


class TestCrossSectionKnobsKeepTheDepthAxis:
    """``plot_field`` drops singleton axes so a ``(1, n)`` field renders as the
    line cut it is — but ``env=`` / ``source=`` / ``receiver=`` draw over the
    physical (depth, range) plane, which a line cut no longer has. A
    single-receiver-depth run therefore keeps its depth axis whenever one of
    those is supplied, and the row is drawn as a band."""

    @staticmethod
    def _field(n_depth=1, n_range=24, extra=None):
        coords = {'depth': np.linspace(50.0, 50.0 + 10.0 * (n_depth - 1),
                                       n_depth),
                  'range': np.linspace(100.0, 6000.0, n_range)}
        shape = (n_depth, n_range)
        if extra:
            coords.update(extra)
            shape = shape + tuple(v.size for v in extra.values())
        rng = np.random.default_rng(3)
        data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        return Field(data=data * 1e-3, coords=coords,
                     model='Synth', frequencies=100.0)

    @staticmethod
    def _mesh(ax):
        meshes = [c for c in ax.collections if hasattr(c, 'get_coordinates')]
        assert meshes, "no heatmap mesh was drawn"
        return meshes[0]

    @pytest.mark.parametrize('knob', ['env', 'source', 'receiver'])
    def test_a_single_receiver_depth_takes_the_overlay(self, knob, env):
        """The mainstream OO path ``result.plot(env=env)`` must not hard-fail
        on a run the user cannot reshape — models pass a single receiver depth
        straight through."""
        arg = {
            'env': env,
            'source': uacpy.Source(depths=10.0, frequencies=100.0),
            'receiver': uacpy.Receiver(depths=50.0,
                                       ranges=np.linspace(100.0, 6000.0, 24)),
        }[knob]
        fig, ax = plots.plot_field(self._field(), **{knob: arg})
        assert ax.get_ylabel() == 'Depth (m)'
        plt.close(fig)

    def test_the_kept_row_is_drawn_with_a_visible_extent(self, env):
        """A length-1 axis has no spacing for ``shading='nearest'`` to work
        from, so the quads must get explicit edges or the panel is empty."""
        fig, ax = plots.plot_field(self._field(), env=env)
        co = self._mesh(ax).get_coordinates()
        assert float(co[..., 1].max() - co[..., 1].min()) > 0.0
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba()).astype(int)
        assert int((np.ptp(rgba[..., :3], axis=-1) > 12).sum()) > 0
        plt.close(fig)

    def test_without_a_cross_section_knob_it_is_a_line_cut(self):
        fig, ax = plots.plot_field(self._field())
        assert len(ax.lines) == 1
        assert not [c for c in ax.collections if hasattr(c, 'get_coordinates')]
        assert ax.get_xlabel() == 'Range (km)'
        plt.close(fig)

    def test_only_the_depth_range_plane_is_kept(self, env):
        """Other singleton axes still collapse: a frequency-pinned slab of a
        broadband run must reach the 2-axis heatmap, not a 3-axis rejection."""
        f = self._field(extra={'frequency': np.array([200.0])})
        fig, ax = plots.plot_field(f, env=env)
        assert ax.get_ylabel() == 'Depth (m)'
        plt.close(fig)

    def test_a_genuine_line_cut_rejects_the_knobs(self, env):
        """A field sliced to one axis by the *user* has no cross-section, and
        the knob must still be refused rather than silently dropped."""
        cut = self._field(n_depth=6).at(depth=50.0)
        with pytest.raises(ConfigurationError,
                           match=r"env= has no effect on a 1-D line cut"):
            plots.plot_field(cut, env=env)

    def test_contours_on_a_one_sample_axis_warn_and_draw_none(self, env):
        """A contour is interpolated between neighbours; an axis held at one
        sample has none (matplotlib's own error is an untyped TypeError), so
        no line is drawn and a warning says why; the map itself renders, as
        on every map plotter."""
        with recorded_warnings() as caught:
            fig, ax = plots.plot_field(self._field(), env=env,
                                       contours=[60.0])
        assert any('contours= needs at least 2 samples' in str(w.message)
                   for w in caught)
        assert not [c for c in ax.collections
                    if isinstance(c, mcontour.ContourSet)]
        plt.close(fig)


class TestLinearViewsGetTheLinearColormap:
    """``style.LINEAR_VIEW_COLORMAP`` covers the signed linear views of any
    quantity; a dB view takes the quantity's own dB map, and the unsigned
    modulus takes the ordered map ``level`` takes. Signed pressure on the
    transmission-loss ``jet_r`` with an asymmetric autoscale puts zero at an
    arbitrary colour.

    ``level`` takes that map MIRRORED, because it carries the negated
    quantity (``-field.dB``): larger is louder there and larger is quieter
    on the loss view, so sharing one map unmirrored paints the same water
    two different colours — see
    ``test_the_loud_end_is_the_same_colour_in_both_dB_views``."""

    @staticmethod
    def _field():
        d = np.linspace(10.0, 90.0, 6)
        r = np.linspace(100.0, 3000.0, 9)
        rng = np.random.default_rng(4)
        p = rng.standard_normal((6, 9)) + 1j * rng.standard_normal((6, 9))
        return Field(data=p, coords={'depth': d, 'range': r},
                     model='Synth', frequencies=100.0)

    @pytest.mark.parametrize('value, expected', [
        ('dB', 'jet_r'), ('level', 'jet'),
        ('magnitude', 'jet'), ('real', 'seismic'), ('imag', 'seismic'),
    ])
    def test_colormap_per_value_mode(self, value, expected):
        fig, ax = plots.plot_field(self._field(), value=value)
        assert ax.collections[0].get_cmap().name == expected
        plt.close(fig)

    @pytest.mark.parametrize('value', ['real', 'imag'])
    def test_signed_views_are_symmetric_about_zero(self, value):
        fig, ax = plots.plot_field(self._field(), value=value)
        lo, hi = ax.collections[0].get_clim()
        assert lo == pytest.approx(-hi)
        plt.close(fig)

    def test_the_modulus_starts_at_zero(self):
        """|p| is non-negative, so anchoring at 0 puts silence at the quiet
        end of an ordered map, the colour mag_dB gives its quietest water.
        On the diverging map the neutral white landed at half the peak, a
        level that marks nothing."""
        fig, ax = plots.plot_field(self._field(), value='magnitude')
        mesh = ax.collections[0]
        lo, hi = mesh.get_clim()
        assert lo == 0.0 and hi > 0.0
        assert mesh.get_cmap().name == plots.plot_field(
            self._field(), value='level')[1].collections[0].get_cmap().name
        plt.close('all')

    @staticmethod
    def _pd_field():
        """A detection-probability field: real, dimensionless, in [0, 1]."""
        d = np.linspace(10.0, 90.0, 6)
        r = np.linspace(100.0, 3000.0, 9)
        pd = np.linspace(0.0, 1.0, 54).reshape(6, 9)
        return Field(data=pd, coords={'depth': d, 'range': r},
                     model='Sonar',
                     kind='probability_of_detection', unit='1')

    def test_a_probability_gets_the_bounded_unsigned_map(self):
        """The signed linear map has half its range below zero, which a
        probability never reaches: the whole field came out in shades of red
        on an autoscaled (-1, 1), with the map's neutral white on P_D = 0."""
        fig, ax = plots.plot_field(self._pd_field())
        mesh = ax.collections[0]
        assert mesh.get_cmap().name == 'RdYlGn'
        assert mesh.get_clim() == pytest.approx((0.0, 1.0))
        plt.close(fig)

    def test_a_probability_renders_alike_through_either_door(self):
        """``Field.plot`` and ``plot_detection_probability`` draw one field, so
        they must agree on the map, the window and the colorbar label."""
        from uacpy.visualization.plots.fields import (
            plot_detection_probability)
        f = self._pd_field()
        fig_a, ax_a = plots.plot_field(f)
        fig_b, ax_b = plot_detection_probability(f)
        mesh_a, mesh_b = ax_a.collections[0], ax_b.collections[0]
        assert mesh_a.get_cmap().name == mesh_b.get_cmap().name
        assert mesh_a.get_clim() == pytest.approx(mesh_b.get_clim())
        assert (fig_a.axes[-1].get_ylabel()
                == fig_b.axes[-1].get_ylabel()
                == 'Probability of detection')
        plt.close('all')

    @pytest.mark.parametrize('value', ['dB', 'level', 'magnitude', 'real'])
    def test_compare_models_picks_the_same_colormap(self, value):
        """One field must not render two ways through the two public entry
        points."""
        from uacpy.visualization.plots.fields import compare_models
        f = self._field()
        fig_one, ax_one = plots.plot_field(f, value=value)
        single = ax_one.collections[0].get_cmap().name
        plt.close(fig_one)
        fig, axes = compare_models([f, f], ['A', 'B'], value=value)
        assert np.asarray(axes).ravel()[0].collections[0].get_cmap().name \
            == single
        plt.close(fig)


class TestSeafloorSpansTheWholePanel:
    """The bathymetry is anchored at or beyond both ends of the data range
    (a marker's width beyond, so the panel stays painted where the source
    star and the receiver dots widen the axis). Without the end anchors a
    profile NARROWER than the field stops at its last sample and the panel
    shows a water column with no seabed under it — while the model held that
    depth out to the end of the run."""

    @staticmethod
    def _field():
        d = np.linspace(10.0, 90.0, 6)
        r = np.linspace(0.0, 10000.0, 12)
        return Field(data=np.full((6, 12), 60.0),
                     coords={'depth': d, 'range': r},
                     model='Synth', frequencies=100.0)

    @pytest.mark.parametrize('bathy, label', [
        ([(2000.0, 100.0), (6000.0, 140.0)], 'narrower than the field'),
        ([(0.0, 100.0), (20000.0, 140.0)], 'wider than the field'),
        ([(0.0, 100.0), (10000.0, 140.0)], 'exactly the field'),
    ])
    def test_the_seabed_covers_the_data_range(self, bathy, label):
        e = uacpy.Environment(name='bt', bathymetry=bathy, ssp=1500.0)
        fig, ax = plots.plot_field(self._field(), env=e)
        seabed = [ln for ln in ax.lines if len(np.atleast_1d(ln.get_xdata())) > 1]
        assert seabed, f"no seafloor line drawn ({label})"
        x = np.concatenate([np.asarray(ln.get_xdata()) for ln in seabed])
        assert x.min() <= 1e-9, f"seafloor starts at {x.min():g} km ({label})"
        assert x.max() >= 10.0 - 1e-9, f"seafloor ends at {x.max():g} km ({label})"
        plt.close(fig)


class TestStackedTracesLabelRangeInKm:
    """Every other view converts a range axis to km via ``_coord_axis``; the
    stacked view labelled the same axis in metres."""

    def test_axis_label_and_ticks_are_km(self):
        r = np.linspace(100.0, 1000.0, 5)
        t = np.linspace(0.0, 0.1, 8)
        f = Field(data=np.random.default_rng(5).standard_normal((5, 8)),
                  coords={'range': r, 'time': t},
                  model='Synth', frequencies=100.0)
        fig, ax = plots.plot_field(f, stacked=True)
        assert ax.get_ylabel().startswith('Range (km) (stacked')
        labels = [tl.get_text() for tl in ax.get_yticklabels()]
        assert labels[0] == '0.100' and labels[-1] == '1.000'
        # Decimals that read every trace back: 0.325 km and 0.55 km must not
        # collapse to the same tick label.
        assert len(set(labels)) == len(labels)
        plt.close(fig)


class TestReceiverLatticeFitsThePanel:
    """A count-only cap is blind to the room the panel has: the same 20 x 10
    lattice that reads cleanly on a full-page figure buries the TL heatmap of a
    composite panel a fifth the size."""

    @staticmethod
    def _dots(ax):
        return sum(len(np.atleast_1d(ln.get_xdata()))
                   for ln in ax.lines if ln.get_marker() == 'o')

    def test_a_small_panel_draws_fewer_markers(self):
        d = np.linspace(5.0, 95.0, 50)
        r = np.linspace(100.0, 10000.0, 200)
        rng = np.random.default_rng(6)
        f = Field(data=rng.standard_normal((50, 200)) * 1e-3,
                  coords={'depth': d, 'range': r},
                  model='Synth', frequencies=100.0)
        rec = uacpy.Receiver(depths=d, ranges=r)
        fig_big, ax_big = plots.plot_field(f, receiver=rec, figsize=(10, 5))
        big = self._dots(ax_big)
        plt.close(fig_big)
        fig_small, ax_small = plots.plot_field(f, receiver=rec, figsize=(2, 1.5))
        small = self._dots(ax_small)
        plt.close(fig_small)
        assert small < big, "the lattice ignored the panel size"
        assert small >= 4, "a panel must still show the lattice, not one dot"
        # A full-page panel keeps the documented 20 x 10 ceiling; 49 depth
        # intervals take an exact stride of 7 (8 dots), 199 range intervals
        # (prime) take 20 rounded-linspace dots.
        assert big == 20 * 8 <= 200


# ── which mappable the figure-level colorbar takes ──────────────────────────
#
# `compare_models` draws every panel through `plot_field` and then hangs one
# colorbar off the figure, taking its mappable from the last panel's axes. It
# selected `ax.collections[0]`, which is the panel's `QuadMesh` only because
# the mesh happens to be drawn before the contour set and the seafloor fills —
# on matplotlib >= 3.8 a `ContourSet` is itself a `Collection`, so the axes of
# a contoured panel holds three collections and index 0 is a statement about
# draw order, not about which one carries the shared colour scale. (What that
# scale spans is `TestCompareModelsSharesItsColourScale`, above.)
#
# The first test below is the one that bites: it puts a non-mesh collection on
# the axes before the mesh and checks the colorbar still gets the mesh. Through
# the public API alone the two forms agree, so the decoy stands in for any
# later edit that draws something first — the failure mode is silent (a
# colorbar built from a `fill_between` polygon carries the default 0..1 norm
# under a dB label, and matplotlib raises nothing).


_DEPTH = np.array([5.0, 25.0, 60.0])
_RANGE = np.array([0.0, 500.0, 1000.0, 1500.0])


def _grid(kind='pressure'):
    """A complex 2-D ``(depth, range)`` pressure field spanning a full phase
    turn, so the cyclic wrap at ±π is present in the data.

    ``kind`` labels the field as a derived dB quantity; the default leaves it
    a bare pressure field with no metadata.
    """
    mag = np.linspace(1e-4, 1e-2, 12).reshape(3, 4)
    phase = np.linspace(-3.14, 3.14, 12).reshape(3, 4)
    quantity = {} if kind == 'pressure' else {'kind': kind, 'unit': 'dB'}
    return Field(data=mag * np.exp(1j * phase),
                 coords={'depth': _DEPTH, 'range': _RANGE}, **quantity)


@pytest.fixture
def colorbar_mappables(monkeypatch):
    """Every mappable ``compare_models`` hands to ``fig.colorbar``.

    The function keeps no handle on the colorbar it draws, so the mappable is
    read off the call rather than off the returned figure.
    """
    seen = []
    real = mfig.Figure.colorbar

    def record(self, mappable, *args, **kwargs):
        seen.append(mappable)
        return real(self, mappable, *args, **kwargs)

    monkeypatch.setattr(mfig.Figure, 'colorbar', record)
    return seen


def _draw_decoy_then(real_plot_field):
    """A panel drawer that puts a non-mesh collection on the axes first."""
    def wrapper(field, *args, ax=None, **kwargs):
        ax.fill_between([0.0, 1.0], [0.0, 0.0], [1.0, 1.0], color='0.8')
        return real_plot_field(field, *args, ax=ax, **kwargs)
    return wrapper


def test_colorbar_takes_the_mesh_when_another_collection_is_drawn_first(
        monkeypatch, colorbar_mappables):
    """Index 0 is the mesh by draw order alone, so a panel helper that drew
    anything before the ``pcolormesh`` would caption the whole figure with a
    polygon's default 0..1 scale under the field's own dB label."""
    monkeypatch.setattr(_fields, '_draw_field',
                        _draw_decoy_then(_fields._draw_field))
    fig, axes = compare_models([_grid()], labels=['a'], value='dB')
    panel = axes[0, 0]
    assert [type(c).__name__ for c in panel.collections][0] != 'QuadMesh'
    assert len(colorbar_mappables) == 1
    assert isinstance(colorbar_mappables[0], mcoll.QuadMesh)
    assert colorbar_mappables[0] is next(
        c for c in panel.collections if isinstance(c, mcoll.QuadMesh))


def test_no_colorbar_when_no_panel_drew_a_mesh(monkeypatch,
                                               colorbar_mappables):
    """The selection has to keep a default: a panel with no mesh must leave
    the figure bare, not raise ``StopIteration`` out of a plotting call and
    not caption the figure with whatever else the axes holds."""
    def mesh_free(field, *args, ax=None, **kwargs):
        ax.fill_between([0.0, 1.0], [0.0, 0.0], [1.0, 1.0], color='0.8')
        return ax.figure, ax

    monkeypatch.setattr(_fields, '_draw_field', mesh_free)
    fig, axes = compare_models([_grid()], labels=['a'], value='dB')
    assert axes[0, 0].collections            # the panel is not empty
    assert colorbar_mappables == []


def test_colorbar_maps_the_shared_scale_through_contours_and_seafloor(
        colorbar_mappables):
    """The real figure a contoured, seafloor-overlaid comparison produces: the
    colorbar is the last panel's mesh, at the limits every panel was drawn
    with. Draw order puts the mesh first here, so this one agrees with the
    index form it replaces — it pins the contract, not the selection."""
    env = uacpy.Environment(bathymetry=200.0, ssp=1500.0)
    fig, axes = compare_models([_grid(), _grid()], labels=['a', 'b'], env=env,
                               value='dB', contours=[60.0, 80.0], vmin=40.0,
                               vmax=90.0)
    panel = axes[0, -1]
    kinds = [type(c).__name__ for c in panel.collections]
    assert 'QuadContourSet' in kinds and any('Poly' in k for k in kinds)
    assert len(colorbar_mappables) == 1
    assert colorbar_mappables[0] is next(
        c for c in panel.collections if isinstance(c, mcoll.QuadMesh))
    assert np.allclose(colorbar_mappables[0].get_clim(), (40.0, 90.0))


def _range_dependent_env() -> Environment:
    """Three-column layered seabed over sloping bathymetry — the shape whose
    panel paid a deep copy per range node."""
    def column(cp, cs, rho, alpha, thickness):
        return SeabedColumn(
            layers=[SedimentLayer(thickness=thickness, sound_speed=cp,
                                  density=rho, attenuation=alpha,
                                  shear_speed=cs, shear_attenuation=0.5),
                    SedimentLayer(thickness=2 * thickness, sound_speed=cp + 120,
                                  density=rho + 0.2, attenuation=alpha + 0.2,
                                  shear_speed=cs + 40, shear_attenuation=0.7)],
            halfspace=BoundaryProperties("half-space", sound_speed=cp + 400,
                                         density=rho + 0.5,
                                         attenuation=alpha + 0.4))
    return Environment(
        name="rd",
        bathymetry=Bathymetry(ranges=[0.0, 2500.0, 5000.0],
                              depths=[90.0, 130.0, 110.0]),
        ssp=[(0.0, 1500.0), (130.0, 1490.0)],
        bottom=Bottom(columns=[column(1600.0, 180.0, 1.8, 0.6, 8.0),
                               column(1720.0, 240.0, 2.0, 0.9, 14.0),
                               column(1650.0, 200.0, 1.9, 0.7, 11.0)],
                      ranges=[0.0, 2500.0, 5000.0]))


def test_seabed_property_grid_reads_columns_without_copying(monkeypatch) -> None:
    """``_seabed_property_grid`` resolves each range node with
    ``Bottom.column_index_at`` and reads the carrier's live column.

    ``Bottom.at`` deep-copies a whole layer stack to answer a query this loop
    uses only to read layer scalars, and it ran once per range node per panel.
    The values are unchanged — ``column_index_at`` is documented as ``at``'s
    read-only counterpart with the same nearest rule — so this pins the call,
    which is the only thing a revert would alter.
    """
    env = _range_dependent_env()
    calls = []
    original = _Bottom.at
    monkeypatch.setattr(
        _Bottom, "at",
        lambda self, **kwargs: (calls.append(kwargs), original(self, **kwargs))[1])

    r_km = np.linspace(0.0, 5.0, 240)
    z = np.linspace(0.0, 200.0, 200)
    seafloor = np.interp(r_km * 1000.0, env.bathymetry.ranges,
                         env.bathymetry.depths)
    grid = _seabed_property_grid(env.bottom, "sound_speed", r_km, z, seafloor)

    assert not calls, (
        f"_seabed_property_grid deep-copied a column {len(calls)} time(s) via "
        f"Bottom.at; it should index with Bottom.column_index_at"
    )

    # The grid still carries the right values: every cell below the local
    # seafloor holds the property of the layer containing that depth.
    assert np.isfinite(grid).sum() > 0
    for j in (0, 120, 239):
        column = env.bottom.columns[env.bottom.column_index_at(
            range=float(r_km[j] * 1000.0))]
        top = seafloor[j]
        for layer in column.layers:
            inside = (z >= top) & (z < top + layer.thickness)
            if inside.any():
                assert np.allclose(grid[inside, j], layer.sound_speed)
            top += layer.thickness
        deepest = z >= top
        if deepest.any():
            assert np.allclose(grid[deepest, j], column.halfspace.sound_speed)


def test_seabed_property_grid_leaves_the_water_column_blank() -> None:
    """Cells above the range-local seafloor stay NaN, so they render as the
    axes background rather than as a property value."""
    env = _range_dependent_env()
    r_km = np.linspace(0.0, 5.0, 60)
    z = np.linspace(0.0, 200.0, 80)
    seafloor = np.interp(r_km * 1000.0, env.bathymetry.ranges,
                         env.bathymetry.depths)
    grid = _seabed_property_grid(env.bottom, "sound_speed", r_km, z, seafloor)

    for j in range(len(r_km)):
        assert np.all(np.isnan(grid[z < seafloor[j], j]))
        assert np.all(np.isfinite(grid[z >= seafloor[j], j]))


def _range_cut(kind=None, offset=0.0):
    """1-D dB range cut; ``kind`` tags a non-pressure quantity."""
    r = np.linspace(100.0, 5000.0, 30)
    data = offset + 50.0 + 10.0 * np.log10(r)
    quantity = {'kind': kind, 'unit': 'dB'} if kind else {}
    return Field(data=data, coords={'range': r}, model='Synth',
                 frequencies=100.0, **quantity)


class TestCompareSharesOneQuantity:
    def test_mixed_kinds_are_refused_in_either_order(self):
        tl = _range_cut()
        reverb = _range_cut(kind='reverberation')
        for pair in ([tl, reverb], [reverb, tl]):
            with pytest.raises(ConfigurationError,
                               match="different physical quantities"):
                plots.compare(pair, labels=['A', 'B'])
        assert not plt.get_fignums()

    def test_same_kind_tl_overlay_draws_both_and_reads_downward(self):
        fig, ax = plots.compare([_range_cut(), _range_cut(offset=2.0)],
                                labels=['A', 'B'])
        assert len(ax.get_lines()) == 2
        assert ax.get_xlabel() == 'Range (km)'
        # A transmission-loss value axis runs downward: loud end on top.
        assert ax.yaxis_inverted()
        plt.close(fig)


class TestTheSeabedCanBeDrawnAsALine:
    """``seabed='line'`` on ``plot_field`` and ``compare_models`` draws the
    ``env`` seafloor as its line alone, so the values a field holds below it
    stay visible; ``'fill'`` (the default) covers them with the sediment."""

    @staticmethod
    def _field():
        depths = np.linspace(5.0, 150.0, 30)      # 50 m of it below the seabed
        ranges = np.linspace(100.0, 3000.0, 20)
        return Field(data=np.tile(np.linspace(40.0, 90.0, depths.size)[:, None],
                                  (1, ranges.size)),
                     coords={'depth': depths, 'range': ranges},
                     kind='pressure', unit='dB', model='test')

    @staticmethod
    def _envs():
        flat = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
        sloping = uacpy.Environment(
            bathymetry=[(0.0, 90.0), (3000.0, 110.0)], ssp=1500.0)
        return flat, sloping

    @staticmethod
    def _sediment_fills(ax):
        from matplotlib.colors import to_rgba
        from uacpy.visualization.style import BOTTOM_FILL_COLOR
        return [c for c in ax.collections
                if isinstance(c, mcoll.PolyCollection)
                and len(c.get_facecolor())
                and np.allclose(c.get_facecolor()[0], to_rgba(BOTTOM_FILL_COLOR))]

    @pytest.mark.parametrize('which', [0, 1])
    def test_the_line_leaves_the_sediment_values_uncovered(self, which):
        env = self._envs()[which]
        fig, ax = plot_field(self._field(), env=env)
        fig_l, ax_l = plot_field(self._field(), env=env, seabed='line')
        try:
            assert len(self._sediment_fills(ax)) == 1
            assert self._sediment_fills(ax_l) == []
            # The seafloor line is drawn in both.
            assert len(ax_l.get_lines()) == len(ax.get_lines()) >= 1
            assert max(ax_l.get_ylim()) == max(ax.get_ylim())
        finally:
            plt.close(fig)
            plt.close(fig_l)

    def test_compare_models_draws_the_line_on_every_panel(self):
        fig, axes = compare_models([self._field(), self._field()],
                                   labels=['a', 'b'], env=self._envs()[0],
                                   seabed='line')
        try:
            assert all(self._sediment_fills(ax) == [] for ax in axes.ravel())
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('kwargs, match', [
        ({'seabed': 'none'}, "not one of"),
        ({'seabed': 'line', 'env': None}, "no env= was given"),
    ])
    def test_a_seabed_it_cannot_draw_is_refused(self, kwargs, match):
        with pytest.raises(ConfigurationError, match=match):
            plot_field(self._field(), **{'env': self._envs()[0], **kwargs})
        assert not plt.get_fignums()


class TestEnvironmentPanelSpansToReceivers:
    """The panel's xlim follows the furthest receiver; the water mesh, the
    sediment fill, and the seafloor line hold the last bathymetry value out
    to that edge, as every model does."""

    def _artists_xmax(self, ax):
        from matplotlib.collections import QuadMesh, PolyCollection
        meshes = [c for c in ax.collections if isinstance(c, QuadMesh)]
        fills = [c for c in ax.collections
                 if isinstance(c, PolyCollection) and not isinstance(c, QuadMesh)]
        mesh_xmax = max(float(m.get_coordinates()[..., 0].max())
                        for m in meshes) if meshes else -np.inf
        fill_xmax = max(float(p.vertices[:, 0].max())
                        for c in fills for p in c.get_paths()) if fills else -np.inf
        return mesh_xmax, fill_xmax

    def test_bathymetry_short_of_receivers_reaches_the_right_xlim(self):
        ranges = np.linspace(0.0, 10_000.0, 6)
        depths = np.linspace(100.0, 150.0, 6)
        env = uacpy.Environment(
            bathymetry=np.column_stack([ranges, depths]), ssp=1500.0)
        receiver = uacpy.Receiver(depths=[50.0], ranges=[20_000.0])
        fig, ax = env.plot(receiver=receiver)
        # The axis reaches the furthest receiver, plus the pad that keeps its
        # dot off the spine.
        x_hi = max(ax.get_xlim())
        assert 20.0 <= x_hi < 20.0 * 1.05

        mesh_xmax, fill_xmax = self._artists_xmax(ax)
        assert mesh_xmax >= x_hi
        assert fill_xmax >= x_hi

        seafloor_lines = [l for l in ax.get_lines()
                          if np.atleast_1d(l.get_xdata()).size > ranges.size]
        assert seafloor_lines, "seafloor line missing its right-edge anchor"
        line = seafloor_lines[0]
        assert float(np.max(line.get_xdata())) >= x_hi - 1e-9
        # The anchor continues the last bathymetry value, constant.
        assert float(np.asarray(line.get_ydata())[-1]) == pytest.approx(150.0)
        plt.close(fig)

    def test_range_dependent_ssp_mesh_reaches_the_right_xlim(self):
        from uacpy.core.environment import SoundSpeedProfile
        ssp = SoundSpeedProfile(
            depths=[0.0, 100.0],
            sound_speed=[[1500.0, 1510.0], [1500.0, 1510.0]],
            ranges=[0.0, 10_000.0],
        )
        env = uacpy.Environment(bathymetry=100.0, ssp=ssp)
        receiver = uacpy.Receiver(depths=[50.0], ranges=[20_000.0])
        fig, ax = env.plot(receiver=receiver)
        x_hi = max(ax.get_xlim())
        assert 20.0 <= x_hi < 20.0 * 1.05
        mesh_xmax, _ = self._artists_xmax(ax)
        assert mesh_xmax >= x_hi
        plt.close(fig)


class TestTimeSnapshotsValidateCoords:
    def test_field_without_time_axis_is_refused_naming_the_axis(self):
        f = Field(
            data=np.zeros((4, 5)),
            coords={'depth': np.linspace(0.0, 100.0, 4),
                    'range': np.linspace(100.0, 2000.0, 5)},
            model='Synth', frequencies=100.0,
        )
        with pytest.raises(ConfigurationError,
                           match=r"missing coord axes.*time"):
            plots.plot_time_snapshots({'M': f}, times=[0.01])
        assert not plt.get_fignums()


class TestReferenceLabel:
    """The plotters caption every level with the one formatter the
    results use (``acoustic_signal._results.squared_reference_text``)."""
    def test_named_references_keep_their_micro_pascal_shorthand(self):
        # The square covers the whole reference: (20 µPa)², as the SEL and
        # peak captions write it; a reference of 1 needs no parentheses.
        assert squared_reference_text(1e-6) == "1 µPa²"
        assert squared_reference_text(20e-6) == "(20 µPa)²"

    def test_custom_reference_renders_as_a_compact_number(self):
        assert squared_reference_text(1.0) == "1 Pa²"
        assert squared_reference_text(2e-7) == "(2e-07 Pa)²"
        # A record's own unit (an f-k gather's) takes the same spelling.
        assert squared_reference_text(1e-6, "x") == "1 µx²"
        assert squared_reference_text(2.0, "x") == "(2 x)²"


def test_rays_plot_with_mismatched_ray_arrays_raises_typed_error_and_closes_figures():
    """A ray whose r and z vectors disagree in length raises
    ``ConfigurationError`` (not matplotlib's raw ``ValueError``) and leaves
    pyplot's figure registry empty."""
    rays = Rays(
        rays=[{"r": np.linspace(0.0, 1000.0, 50), "z": np.zeros(49),
               "n_top_bounces": 0, "n_bot_bounces": 0}],
        model="Bellhop",
    )
    with pytest.raises(ConfigurationError, match="invalid plot input"):
        rays.plot()
    assert not plt.get_fignums()


def _field_with_a_no_energy_cell():
    """A 1/r field carrying one no-energy cell and one genuine deep null.

    The two must be treated differently: ``PRESSURE_FLOOR`` marks a cell the
    model reported no energy for, while the -70 dB null is a real
    interference minimum the field computed.
    """
    from uacpy.core.results import Field, PhaseReference
    from uacpy.core.constants import PRESSURE_FLOOR
    depths = np.linspace(0.0, 200.0, 40)
    ranges = np.linspace(10.0, 10000.0, 60)
    R, _ = np.meshgrid(ranges, depths)
    p = (1.0 / R).astype(complex)
    p[5, 5] = PRESSURE_FLOOR
    p[20, 30] = np.abs(p).max() * 10 ** (-70 / 20)
    return Field(data=p, coords={'depth': depths, 'range': ranges},
                 model='Synthetic', source_depths=np.array([50.0]),
                 frequencies=1000.0,
                 phase_reference=PhaseReference.TRAVELLING_WAVE)


def _clim(ax):
    for child in ax.get_children():
        if hasattr(child, 'get_clim') and child.get_clim()[0] is not None:
            return child.get_clim()
    raise AssertionError('no mappable on the axes')


def test_a_no_energy_cell_does_not_set_the_dB_colour_limit():
    """600 dB is the marker for "no energy here", not a level the model
    computed, so it must not decide the scale: letting it in stretches the
    bar to 580 dB and paints every real level into the top sixth of it."""
    fig, ax = _field_with_a_no_energy_cell().plot(value='level')
    lo, hi = _clim(ax)
    assert hi - lo < 120.0, f"colour bar spans {hi - lo:.0f} dB"
    plt.close(fig)


def _real_signal_excess_field():
    """A real, already-in-dB field: signal excess, where the SIGN is the
    meaning — SE > 0 is detectable, SE < 0 is not."""
    from uacpy.core.results import Field
    depths = np.linspace(0.0, 200.0, 5)
    ranges = np.linspace(10.0, 1000.0, 6)
    se = np.linspace(-20.0, 40.0, 30).reshape(5, 6)
    return Field(data=se, coords={'depth': depths, 'range': ranges},
                 model='Synth', source_depths=np.array([50.0]),
                 frequencies=1000.0, kind='signal_excess')


@pytest.mark.parametrize('value', ['magnitude', 'level', 'phase', 'imag'])
def test_the_views_of_a_complex_field_are_refused_on_a_real_one(value):
    """``.dB`` returns ``-20*log10|data|`` for complex data but the data
    ITSELF for real data, which is already a level. A view derived from the
    complex payload therefore has nothing to read on a real field, and
    ``level`` negating that level silently inverted it: -20 dB of signal
    excess, meaning undetectable, plotted as +20."""
    with pytest.raises(ConfigurationError, match='complex'):
        plot_field(_real_signal_excess_field(), value=value)


def test_the_loud_end_is_the_same_colour_in_both_dB_views():
    """``level`` is ``-field.dB``: the same water, the opposite sign. The
    colours have to run the opposite way with it, or the two dB views paint
    one cell two different colours — measured, the loudest water came out
    dark red under ``dB`` and dark blue under ``level``, while style.py
    states the convention as "LOW TL (loud, near) is red"."""
    from uacpy.core.results import Field, PhaseReference
    depths = np.linspace(0.0, 200.0, 20)
    ranges = np.linspace(10.0, 5000.0, 30)
    R, _ = np.meshgrid(ranges, depths)
    field = Field(data=(1.0 / R).astype(complex),
                  coords={'depth': depths, 'range': ranges},
                  model='Synthetic', source_depths=np.array([50.0]),
                  frequencies=1000.0,
                  phase_reference=PhaseReference.TRAVELLING_WAVE)

    def loud_colour(value):
        fig, ax = field.plot(value=value)
        im = [c for c in ax.get_children()
              if hasattr(c, 'get_clim') and c.get_clim()[0] is not None][0]
        arr = im.get_array().reshape(len(depths), len(ranges))
        rgba = im.cmap(im.norm(arr[10, 0]))       # nearest range = loudest
        plt.close(fig)
        return np.asarray(rgba[:3])

    assert np.allclose(loud_colour('dB'), loud_colour('level'), atol=0.1), (
        f"dB paints the loudest cell {loud_colour('dB')} and mag_dB paints "
        f"it {loud_colour('level')}")


def test_the_marker_is_dropped_whichever_sign_the_dB_view_carries():
    """``dB`` and ``level`` are the same numbers with opposite signs —
    ``level`` is literally ``-field.dB`` — so the no-energy marker is -600
    on one and +600 on the other. A filter written for one direction leaves
    the other setting the limit: a loss view then runs to 600 dB and packs
    the real levels into the bottom tenth of the bar."""
    from uacpy.core.results import Field, PhaseReference
    from uacpy.core.constants import PRESSURE_FLOOR
    depths = np.linspace(0.0, 200.0, 20)
    ranges = np.linspace(10.0, 5000.0, 30)
    R, _ = np.meshgrid(ranges, depths)
    p = (1.0 / R).astype(complex)
    p[3, 3] = PRESSURE_FLOOR
    # A kind whose dB view is not transmission loss, so it carries no fixed
    # limits and the auto-limit branch is the one under test.
    field = Field(data=p, coords={'depth': depths, 'range': ranges},
                  model='Synthetic', source_depths=np.array([50.0]),
                  frequencies=1000.0,
                  phase_reference=PhaseReference.TRAVELLING_WAVE,
                  kind='reverberation')
    fig, ax = field.plot(value='dB')
    lo, hi = _clim(ax)
    assert hi - lo < 120.0, f"loss colour bar spans {hi - lo:.0f} dB"
    plt.close(fig)


def test_a_genuine_deep_null_keeps_its_colour():
    """The remedy has to distinguish a marker from data. A percentile does
    not: the 1st percentile of this field lands at -80 dB and clips the real
    -70 dB interference null, which is exactly the feature the view is for."""
    field = _field_with_a_no_energy_cell()
    fig, ax = field.plot(value='level')
    lo, _ = _clim(ax)
    dB = 20 * np.log10(np.abs(np.asarray(field.data)))
    null = np.sort(dB.ravel())[1]          # deepest real level, past the marker
    assert lo <= null + 1e-6, (
        f"colour floor {lo:.1f} dB clips the genuine null at {null:.1f} dB")
    plt.close(fig)


class TestTheNoEnergyCellIsDrawnApart:
    """A no-energy cell is not a loss past the window: on a dB heatmap it is
    painted ``style.NO_ENERGY_COLOR``, while a real loss past the window
    takes the end colour and the colorbar an arrow — the two used to share
    the window's top colour, with nothing on the figure to tell them apart."""

    @staticmethod
    def _tl_field():
        depths = np.linspace(0.0, 100.0, 21)
        ranges = np.linspace(100.0, 5000.0, 50)
        R, _ = np.meshgrid(ranges, depths)
        p = (1.0 / R).astype(complex)
        p[3:8, 10:15] = 0.0             # no energy
        # A real 160 dB loss: nine cells, under one in a hundred of the map,
        # so the fitted window (40-80 dB) leaves them past its end.
        p[3:6, 30:33] = 1e-8
        return Field(data=p, coords={'depth': depths, 'range': ranges},
                     model='Synthetic', source_depths=np.array([50.0]),
                     frequencies=100.0)

    @staticmethod
    def _meshes(ax):
        values = [c for c in ax.collections
                  if isinstance(c, mcoll.QuadMesh)
                  and c.get_gid() != _fields._NO_ENERGY_GID]
        no_energy = [c for c in ax.collections
                     if c.get_gid() == _fields._NO_ENERGY_GID]
        return values, no_energy

    def test_the_marker_leaves_the_scale_and_is_painted_grey(self):
        from matplotlib.colors import to_rgba
        from uacpy.visualization.style import NO_ENERGY_COLOR
        field = self._tl_field()
        fig, ax = plot_field(field)
        try:
            (value,), (grey,) = self._meshes(ax)
            drawn = np.ma.filled(np.ma.asarray(value.get_array()), np.nan)
            drawn = drawn.reshape(21, 50)
            assert np.isnan(drawn[5, 12])               # off the value scale
            assert drawn[4, 32] == pytest.approx(160.0)  # a real level stays
            paint = grey.to_rgba(np.ma.asarray(grey.get_array()))
            paint = np.asarray(paint).reshape(21, 50, 4)
            np.testing.assert_allclose(paint[5, 12], to_rgba(NO_ENERGY_COLOR))
            assert paint[4, 32][3] == 0.0               # the 160 dB is not grey
            assert _colorbars(fig)[0].extend == 'max'
        finally:
            plt.close(fig)

    def test_a_field_inside_the_window_draws_no_arrow_and_no_grey(self):
        field = self._tl_field()
        clean = Field(data=np.where(np.abs(field.data) < 1e-7, 1e-3,
                                    field.data),
                      coords=field.coords, model='Synthetic',
                      source_depths=np.array([50.0]), frequencies=100.0)
        fig, ax = plot_field(clean)
        try:
            values, no_energy = self._meshes(ax)
            assert len(values) == 1 and not no_energy
            assert _colorbars(fig)[0].extend == 'neither'
        finally:
            plt.close(fig)

    def test_the_signal_excess_map_paints_the_marker_grey(self):
        from uacpy.core.constants import NO_ENERGY_DB
        depths = np.linspace(0.0, 100.0, 21)
        ranges = np.linspace(100.0, 5000.0, 50)
        se = np.linspace(-30.0, 30.0, 21 * 50).reshape(21, 50)
        se[3:8, 10:15] = -NO_ENERGY_DB
        field = Field(data=se, coords={'depth': depths, 'range': ranges},
                      model='Synthetic', source_depths=np.array([50.0]),
                      frequencies=100.0, kind='signal_excess', unit='dB')
        fig, ax = plot_signal_excess(field)
        try:
            (value,), (grey,) = self._meshes(ax)
            assert value.get_clim() == pytest.approx((-30.0, 30.0))
            drawn = np.ma.filled(np.ma.asarray(value.get_array()), np.nan)
            assert np.isnan(drawn.reshape(21, 50)[5, 12])
        finally:
            plt.close(fig)

    def test_compare_models_marks_the_shared_bar_and_shares_it(self):
        field = self._tl_field()
        fig, axes = compare_models([field, field], labels=['a', 'b'])
        try:
            assert _colorbars(fig)[0].extend == 'max'
            for ax in np.ravel(axes):
                values, no_energy = self._meshes(ax)
                assert len(values) == 1 and len(no_energy) == 1
        finally:
            plt.close(fig)
        # The grey mesh describes no value, so one bar over the panels still
        # finds one colour scale.
        fig, axes = plt.subplots(1, 2)
        try:
            for ax in axes:
                plot_field(field, ax=ax, show_colorbar=False)
            plots.shared_colorbar(fig, axes, label='TL (dB)')
        finally:
            plt.close(fig)

    def test_the_strip_down_to_the_seabed_takes_the_cell_colour(self):
        """The strip that carries a column's deepest water cell down to the
        seabed line is grey under a no-energy cell, and on the value scale
        under a level."""
        from matplotlib.colors import to_rgba
        from uacpy.visualization.style import NO_ENERGY_COLOR
        depths = np.linspace(0.0, 100.0, 11)
        ranges = np.linspace(100.0, 1000.0, 10)
        p = np.full((11, 10), 1e-3, dtype=complex)
        p[10, :] = np.nan              # below the 98 m seabed
        p[9, :5] = 0.0                 # deepest water cells: no energy
        field = Field(data=p, coords={'depth': depths, 'range': ranges},
                      model='Synthetic', source_depths=np.array([50.0]),
                      frequencies=100.0)
        env = uacpy.Environment(name='e', bathymetry=98.0, ssp=1500.0)
        fig, ax = plot_field(field, env=env)
        try:
            strips = [c for c in ax.collections
                      if type(c) is mcoll.PolyCollection]
            greys = [s for s in strips if s.get_array() is None]
            values = [s for s in strips if s.get_array() is not None]
            assert len(greys) == 1 and len(greys[0].get_paths()) == 5
            np.testing.assert_allclose(greys[0].get_facecolor()[0],
                                       to_rgba(NO_ENERGY_COLOR))
            assert len(values) == 1 and len(values[0].get_paths()) == 5
            np.testing.assert_allclose(values[0].get_array(), 60.0)
        finally:
            plt.close(fig)

    def test_a_mid_water_nan_cell_keeps_its_whole_footprint_blank(self):
        """Column 3 has no value from 60 m down, far above the 98 m seabed:
        its 50 m cell is not carried into the NaN cell below it, while every
        other column's 90 m cell is carried from its 95 m edge down to the
        seabed line."""
        depths = np.linspace(10.0, 100.0, 10)
        ranges = np.linspace(500.0, 4000.0, 8)
        p = np.full((10, 8), 1e-3, dtype=complex)
        p[9, :] = np.nan                   # 100 m: below the 98 m seabed
        p[5:, 3] = np.nan                  # 60-100 m in mid-water, column 3
        field = Field(data=p, coords={'depth': depths, 'range': ranges},
                      model='Synthetic', source_depths=np.array([50.0]),
                      frequencies=100.0)
        env = uacpy.Environment(name='e', bathymetry=98.0, ssp=1500.0)
        fig, ax = plot_field(field, env=env)
        try:
            strips = [c for c in ax.collections
                      if type(c) is mcoll.PolyCollection
                      and c.get_array() is not None]
            assert len(strips) == 1
            paths = strips[0].get_paths()
            assert len(paths) == 7
            column_3 = (ranges[3] - 250.0) / 1e3, (ranges[3] + 250.0) / 1e3
            assert not any(column_3[0] < path.vertices[:, 0].mean()
                           < column_3[1] for path in paths)
            assert all(path.vertices[:, 1].max() == pytest.approx(98.0)
                       for path in paths)
        finally:
            plt.close(fig)


def _absorbing_arrivals():
    """A 40 kHz link whose second cluster is heavily absorbed.

    The amplitude COLUMN says the two clusters are within a factor of 1.5;
    the received level says the second is 16 dB down, because Bellhop keeps
    volume absorption in the imaginary travel time and the second path is
    1.24 km longer.
    """
    f0, alpha_dB_per_km = 40e3, 12.90
    def dimag(arc_km):
        return -(alpha_dB_per_km * arc_km / 8.6858896) / (2 * np.pi * f0)
    cell = {
        "delays": np.array([0.669, 1.496, 8.06]),
        "amplitudes": np.array([2.23e-4, 1.49e-4, 1.0e-8]),
        "phases": np.zeros(3),
        "n_top_bounces": np.array([0, 1, 9]),
        "n_bot_bounces": np.array([0, 1, 9]),
        "source_angles_deg": np.zeros(3), "receiver_angles_deg": np.zeros(3),
        "delays_imag": np.array([dimag(1.0), dimag(2.24), dimag(12.0)]),
    }
    return Arrivals(by_receiver=[[[cell]]],
                    receiver_depths=np.array([999.0]),
                    receiver_ranges=np.array([1000.0]),
                    model='Bellhop', frequencies=f0)


def test_the_stems_are_drawn_at_the_level_that_reaches_the_receiver():
    """Drawing the amplitude column alone puts an absorbed path at its
    lossless height: on this set the second cluster is 16 dB down and would
    be drawn within a factor 1.5 of the direct one."""
    arr = _absorbing_arrivals()
    fig, ax = arr.plot()
    heads = [ln.get_ydata()[0] for ln in ax.lines if ln.get_marker() == 'o']
    heads = sorted(heads, reverse=True)
    assert heads[1] / heads[0] < 0.25, (
        f"second cluster drawn at {heads[1] / heads[0]:.2f} of the direct; "
        f"the received ratio is about 0.16")
    plt.close(fig)


def test_the_delay_axis_follows_the_energy_not_the_last_arrival():
    """The peak-to-peak span is set by whichever ray arrives last however
    faint. Here that is 8.06 s against an energy span under 0.9 s, so a
    peak-to-peak axis spends 90% of its width on arrivals carrying
    nothing."""
    arr = _absorbing_arrivals()
    fig, ax = arr.plot()
    lo, hi = ax.get_xlim()
    assert hi - lo < 2000.0, f"axis spans {hi - lo:.0f} ms"
    assert hi > 1496.0, "the second cluster must stay on the axis"
    plt.close(fig)


def _arrivals_at(delays, amplitudes=None):
    """One receiver's arrivals at ``delays`` (s), equally loud unless
    ``amplitudes`` says otherwise."""
    n = len(delays)
    cell = {
        "delays": np.asarray(delays, dtype=float),
        "amplitudes": (np.full(n, 1.0e-4) if amplitudes is None
                       else np.asarray(amplitudes, dtype=float)),
        "phases": np.zeros(n),
        "n_top_bounces": np.arange(n), "n_bot_bounces": np.arange(n),
        "source_angles_deg": np.zeros(n), "receiver_angles_deg": np.zeros(n),
    }
    return Arrivals(by_receiver=[[[cell]]],
                    receiver_depths=np.array([100.0]),
                    receiver_ranges=np.array([60000.0]),
                    model='Bellhop', frequencies=100.0)


@pytest.mark.parametrize('delays, unit', [
    ([0.669, 0.700, 0.731], 'ms'),          # a 1 km link
    ([40.0, 40.4, 41.0, 42.5], 's'),        # a 60 km one
])
def test_the_delay_axis_reads_in_the_unit_its_span_calls_for(delays, unit):
    """Arrivals 40 s after the ping are read in seconds, not as
    40000 ms; under a couple of seconds the axis stays in milliseconds. The
    stems sit at the delays in the unit the axis names."""
    fig, ax = _arrivals_at(delays).plot()
    assert ax.get_xlabel() == f'Delay ({unit})'
    per_second = 1000.0 if unit == 'ms' else 1.0
    heads = sorted(ln.get_xdata()[0] for ln in ax.lines
                   if ln.get_marker() == 'o')
    np.testing.assert_allclose(heads, np.asarray(delays) * per_second)
    lo, hi = ax.get_xlim()
    assert lo < heads[0] and heads[-1] < hi


@pytest.mark.parametrize('first, second, unit', [
    ([1.70, 1.75, 1.80], [2.30, 2.35, 2.40], 'ms'),
    ([2.30, 2.35, 2.40], [1.70, 1.75, 1.80], 's'),
])
@pytest.mark.parametrize('shared', ['one axes', 'sharex panels'])
def test_arrivals_drawn_together_keep_one_delay_unit(first, second, unit,
                                                     shared):
    """Two results either side of the 2 s mark, on one axes or on panels
    sharing their delay axis: the unit is the one the first drew, and the
    second's stems are in it, on an axis that holds both."""
    if shared == 'one axes':
        fig, ax_a = plt.subplots()
        ax_b = ax_a
    else:
        fig, (ax_a, ax_b) = plt.subplots(2, 1, sharex=True)
    _arrivals_at(first).plot(ax=ax_a)
    _arrivals_at(second).plot(ax=ax_b)
    per_second = 1000.0 if unit == 'ms' else 1.0
    assert ax_b.get_xlabel() == f'Delay ({unit})'
    heads = sorted(ln.get_xdata()[0] for ax in {ax_a, ax_b}
                   for ln in ax.lines if ln.get_marker() == 'o')
    np.testing.assert_allclose(
        heads, np.sort(np.asarray(first + second)) * per_second)
    lo, hi = ax_b.get_xlim()
    assert lo < heads[0] and heads[-1] < hi


@pytest.mark.parametrize('clear', ['Axes.clear', 'pyplot.cla'])
def test_a_cleared_axes_chooses_its_delay_unit_afresh(clear):
    """The unit kept is that of the stems on the axes: once they are
    cleared, a 40 s result reads in seconds as on new axes."""
    fig, ax = plt.subplots()
    _arrivals_at([1.70, 1.75, 1.80]).plot(ax=ax)
    assert ax.get_xlabel() == 'Delay (ms)'
    if clear == 'Axes.clear':
        ax.clear()
    else:
        plt.sca(ax)
        plt.cla()
    _arrivals_at([40.0, 40.4, 41.0]).plot(ax=ax)
    assert ax.get_xlabel() == 'Delay (s)'
    assert max(ax.get_xlim()) < 100.0


def test_an_arrival_a_wider_axis_shows_is_not_declared_beyond_it():
    """A faint straggler past the end of its own result's axis is named in
    the legend; drawn on axes an earlier result already widened past it,
    it is on screen and is not."""
    def legend_of(ax):
        return ' '.join(t.get_text() for t in ax.get_legend().get_texts())
    late = _arrivals_at([2.30, 2.35, 2.40, 3.00], [1e-4, 1e-4, 1e-4, 1e-9])
    wide = _arrivals_at([2.30, 2.80, 3.40])
    fig, ax = plt.subplots()
    late.plot(ax=ax)
    assert '1 of 4 beyond' in legend_of(ax)
    fig, ax = plt.subplots()
    wide.plot(ax=ax)
    late.plot(ax=ax)
    assert max(ax.get_xlim()) > 3.0
    assert 'beyond' not in legend_of(ax)


def test_arrivals_left_off_the_axis_are_declared():
    """An arrival outside the drawn span vanishes off-axis entirely, unlike
    an outlier on a colour scale, so the plot has to say it is there."""
    arr = _absorbing_arrivals()
    fig, ax = arr.plot()
    text = ' '.join(t.get_text() for t in ax.texts)
    text += ' '.join(t.get_text() for t in ax.get_legend().get_texts()) \
        if ax.get_legend() else ''
    assert '1' in text and ('beyond' in text or 'outside' in text
                            or 'off' in text), text
    # The declaration names the axis limit in the axis's own unit (ms), so
    # the reader can place the missing arrival against the ticks.
    assert f"beyond {max(ax.get_xlim()):.0f} ms" in text, text
    plt.close(fig)


def _arrivals_at_levels(amplitudes, delays=None):
    """Arrivals carrying no volume absorption, so the received level IS the
    amplitude column and a test can name a dB level directly."""
    amplitudes = np.asarray(amplitudes, dtype=float)
    n = amplitudes.size
    cell = {
        "delays": (np.linspace(1.0, 1.0 + 0.001 * n, n) if delays is None
                   else np.asarray(delays, dtype=float)),
        "amplitudes": amplitudes,
        "phases": np.zeros(n),
        "n_top_bounces": np.zeros(n, int),
        "n_bot_bounces": np.zeros(n, int),
        "source_angles_deg": np.zeros(n), "receiver_angles_deg": np.zeros(n),
        "delays_imag": np.zeros(n),
    }
    return Arrivals(by_receiver=[[[cell]]],
                    receiver_depths=np.array([100.0]),
                    receiver_ranges=np.array([1000.0]),
                    model='Bellhop', frequencies=10e3)


def _stem_heads(ax):
    """Y of every arrival head marker drawn on ``ax``."""
    return [float(ln.get_ydata()[0]) for ln in ax.lines
            if ln.get_marker() == 'o']


def test_the_dB_view_draws_twenty_log_of_the_received_amplitude():
    """``value='dB'`` is 20·log10 of what reaches the receiver, absorption
    included — the same quantity the linear view draws, not the amplitude
    column, which stands the absorbed cluster 19 dB too high."""
    arr = _absorbing_arrivals()
    fig, ax = arr.plot(value='dB', dynamic_range_dB=400.0)
    expected = sorted(20.0 * np.log10(np.abs(arr.received_amplitudes)),
                      reverse=True)
    assert np.allclose(sorted(_stem_heads(ax), reverse=True), expected), (
        f"{sorted(_stem_heads(ax), reverse=True)} != {expected}")
    assert 'dB' in ax.get_ylabel(), ax.get_ylabel()
    plt.close(fig)


def test_the_default_arrivals_axis_is_the_linear_received_amplitude():
    """The dB view is opt-in: the default axis is the linear received
    amplitude, and says so."""
    arr = _absorbing_arrivals()
    fig, ax = arr.plot()
    expected = sorted(np.abs(arr.received_amplitudes), reverse=True)
    assert np.allclose(sorted(_stem_heads(ax), reverse=True), expected)
    assert 'dB' not in ax.get_ylabel(), ax.get_ylabel()
    plt.close(fig)


def test_dB_stems_rise_from_the_dynamic_range_floor_not_from_zero():
    """Every level here is negative, so a stem anchored at 0 hangs DOWN
    from the axis and its length reads loudness inverted — the loudest
    arrival drawing the shortest stem."""
    arr = _absorbing_arrivals()
    fig, ax = arr.plot(value='dB', dynamic_range_dB=40.0)
    peak = float(np.max(20.0 * np.log10(np.abs(arr.received_amplitudes))))
    bases = [seg[0][1] for coll in ax.collections
             for seg in coll.get_segments()]
    assert bases, "no stems drawn"
    assert np.allclose(bases, peak - 40.0), bases
    assert ax.get_ylim()[0] == pytest.approx(peak - 40.0)
    plt.close(fig)


def test_arrivals_below_the_dynamic_range_floor_are_declared():
    """Off the bottom of a dB axis an arrival leaves no trace of itself, so
    the plot names it the way it names one off the end of the delay axis."""
    arr = _absorbing_arrivals()          # the third arrival is 229 dB down
    fig, ax = arr.plot(value='dB', dynamic_range_dB=60.0)
    assert len(_stem_heads(ax)) == 2, _stem_heads(ax)
    text = ' '.join(t.get_text() for t in ax.get_legend().get_texts())
    peak = float(np.max(20.0 * np.log10(np.abs(arr.received_amplitudes))))
    # The declaration names the floor in the axis's own unit, so the reader
    # can place the missing arrival against the ticks.
    assert f"below {peak - 60.0:.0f} dB" in text, text
    # "1 of N", not "+1": the class counts above are every arrival, so the
    # hidden one is a subset of them and adding it would double-count.
    assert re.search(r'1 of \d+ below', text), text
    assert '+1' not in text, text
    plt.close(fig)


def test_an_arrival_exactly_on_the_dynamic_range_floor_is_drawn():
    """Both sides of the threshold. The span is chosen so the floor lands
    exactly on the second arrival's level: on the floor it is kept, a hair
    under it is dropped."""
    span = -20.0 * np.log10(0.5)
    fig, ax = _arrivals_at_levels([1.0, 0.5]).plot(value='dB',
                                                   dynamic_range_dB=span)
    assert len(_stem_heads(ax)) == 2, _stem_heads(ax)
    plt.close(fig)
    fig, ax = _arrivals_at_levels([1.0, 0.5 * (1 - 1e-9)]).plot(
        value='dB', dynamic_range_dB=span)
    assert len(_stem_heads(ax)) == 1, _stem_heads(ax)
    plt.close(fig)


def test_a_dynamic_range_without_the_dB_view_is_rejected():
    """Accepting it on the linear axis would look like the axis had been
    clipped to it."""
    with pytest.raises(ConfigurationError, match="dynamic_range"):
        _absorbing_arrivals().plot(dynamic_range_dB=40.0)
    assert not plt.get_fignums()


def test_a_non_positive_dynamic_range_is_rejected():
    """A span of zero leaves the floor on the peak and nothing to draw; a
    negative one puts it above the peak. Any positive span is a view."""
    arr = _absorbing_arrivals()
    for bad in (0.0, -10.0, float('nan'), float('inf')):
        with pytest.raises(ConfigurationError, match="dynamic_range"):
            arr.plot(value='dB', dynamic_range_dB=bad)
    assert not plt.get_fignums()
    fig, _ax = arr.plot(value='dB', dynamic_range_dB=1e-6)
    plt.close(fig)


def test_the_dB_delay_axis_spans_the_arrivals_it_drew():
    """A direct path and its bottom bounce half a microsecond apart hold
    all the energy, so the energy support collapses to 0.0005 ms and an
    axis built from it hides every later arrival off the end. The dB view
    knows which arrivals it drew; the axis has to reach them."""
    arr = _arrivals_at_levels([1.0, 0.9, 0.02, 0.005],
                              delays=[0.6664580, 0.6664585, 2.0910809, 2.0923464])
    assert arr.energy_support() * 1e3 < 0.01, "fixture must collapse the support"
    fig, ax = arr.plot(value='dB', dynamic_range_dB=60.0)
    drawn = [ln.get_xdata()[0] for ln in ax.lines if ln.get_marker() == 'o']
    assert len(drawn) == 4, drawn
    lo, hi = ax.get_xlim()
    assert hi >= max(drawn), f"axis ends at {hi:.3f} ms, last stem at {max(drawn):.3f}"
    assert lo <= min(drawn)
    plt.close(fig)


def test_a_silent_arrival_gets_a_finite_dB_level():
    """``log10(0)`` is ``-inf``; one infinite stem takes the whole axis
    with it and every real arrival collapses onto a single pixel."""
    fig, ax = _arrivals_at_levels([1.0, 0.0]).plot(value='dB',
                                                   dynamic_range_dB=700.0)
    assert all(np.isfinite(h) for h in _stem_heads(ax)), _stem_heads(ax)
    assert all(np.isfinite(v) for v in ax.get_ylim()), ax.get_ylim()
    plt.close(fig)


def test_arrivals_plot_with_missing_delay_key_raises_typed_error_and_closes_figures():
    """An arrival dict lacking ``'delay'`` raises ``ConfigurationError``
    (not a raw ``KeyError``) and leaves no open figure."""
    arrivals = Arrivals(
        arrivals=[{"kind": "direct", "amplitude": 1.0}],
        receiver_depths=np.array([10.0]),
        receiver_ranges=np.array([100.0]),
        model="Bellhop",
    )
    with pytest.raises(ConfigurationError, match="invalid plot input"):
        arrivals.plot()
    assert not plt.get_fignums()


# Entry points that are not plain decorated plotters: the type dispatcher
# (each of its targets is decorated) and the two axis-annotation overlays,
# which draw onto an axes the caller owns and open no figure of their own.
_UNDECORATED_ENTRY_POINTS = {
    "plot_result", "plot_carrier", "draw_sound_cone", "draw_slowness_line",
}


# Private renderers reached through ``result.plot()`` rather than
# ``plots.__all__``.
_PRIVATE_RENDERERS = (
    ("rays_modes", "plot_rays"),
    ("rays_modes", "plot_arrivals"),
    ("rays_modes", "plot_mode_shapes"),
    ("rays_modes", "plot_reflection_coefficient"),
    ("rays_modes", "plot_covariance"),
    ("rays_modes", "plot_replicas"),
    ("fields", "_plot_source_depth_panels"),
    ("fields", "_plot_field_as"),
    ("rays_modes", "_plot_rays"),
    ("rays_modes", "_plot_arrivals"),
    ("rays_modes", "_plot_mode_shapes"),
    ("rays_modes", "_plot_reflection_coefficient"),
    ("rays_modes", "_plot_covariance"),
    ("rays_modes", "_plot_replicas"),
    ("vectors", "_plot_vector_field"),
    ("vectors", "_plot_intensity"),
    ("vector_traces", "_plot_vector_traces"),
)


def _is_wrapped(fn) -> bool:
    return inspect.unwrap(fn) is not fn


def test_every_plotter_entry_point_is_wrapped_by_typed_plot_error():
    """Every public ``plots.__all__`` plotter and every private per-type
    renderer carries the ``typed_plot_error`` wrapper, so plotting.md's
    "ConfigurationError + no figure left behind" claim holds package-wide."""
    unwrapped = []
    for name in plots.__all__:
        obj = getattr(plots, name)
        if inspect.ismodule(obj) or name in _UNDECORATED_ENTRY_POINTS:
            continue
        if not _is_wrapped(obj):
            unwrapped.append(name)
    for module_name, fn_name in _PRIVATE_RENDERERS:
        fn = getattr(getattr(plots, module_name), fn_name)
        if not _is_wrapped(fn):
            unwrapped.append(f"{module_name}.{fn_name}")
    assert not unwrapped, f"plotters without typed_plot_error: {unwrapped}"


def _range_time_field() -> Field:
    ranges = np.linspace(0.0, 2140.0, 5)
    times = np.linspace(0.0, 1.0, 4)
    rng = np.random.default_rng(0)
    return Field(
        data=rng.standard_normal((ranges.size, times.size)),
        coords={"range": ranges, "time": times},
        model="test",
    )


def test_heatmap_with_range_on_the_y_axis_draws_it_in_km():
    """A ``(range, time)`` heatmap puts range on y in km — same scale and
    label as every other view of a range axis."""
    fig, ax = plot_field(_range_time_field())
    assert ax.get_ylabel() == "Range (km)"
    lo, hi = sorted(ax.get_ylim())
    assert -1.0 < lo and hi < 3.0, (lo, hi)


def test_pinned_range_subtitle_reads_in_km():
    """Slicing at range=2140 m subtitles the cut ``Range = 2.14 km``."""
    fig, ax = plot_field(_range_time_field().at(range=2140.0))
    assert ax.get_title() == "Range = 2.14 km"


def _se_field(n_depth, n_range, *, scale=1.0, kind='signal_excess'):
    """Signal excess (or another signed dB ``kind``) in dB on an
    ``(n_depth, n_range)`` grid spanning ``scale × (-20 … +40)`` dB, so it
    crosses the 0 dB boundary."""
    depths = (np.linspace(10.0, 90.0, n_depth) if n_depth > 1
              else np.array([50.0]))
    ranges = (np.linspace(500.0, 4500.0, n_range) if n_range > 1
              else np.array([1000.0]))
    data = scale * np.linspace(-20.0, 40.0, n_depth * n_range)
    return Field(data=data.reshape(n_depth, n_range),
                 coords={'depth': depths, 'range': ranges},
                 kind=kind, unit='dB',
                 model='test')


def _pd_field(n_depth, n_range):
    """Detection probability on an ``(n_depth, n_range)`` grid spanning 0 … 1,
    so every default contour level falls inside the data."""
    depths = (np.linspace(10.0, 90.0, n_depth) if n_depth > 1
              else np.array([50.0]))
    ranges = (np.linspace(500.0, 4500.0, n_range) if n_range > 1
              else np.array([1000.0]))
    return Field(data=np.linspace(0.0, 1.0, n_depth * n_range).reshape(
                     n_depth, n_range),
                 coords={'depth': depths, 'range': ranges},
                 kind='probability_of_detection', model='test')


class TestEveryMapPlotterContoursByOneRule:
    """``contours=`` is one keyword on the five map plotters with one rule:
    any sequence or array of levels; a level outside the map is reported in
    one warning and the rest drawn; a one-sample axis draws none and warns
    while the map renders."""

    @staticmethod
    def _tl():
        return _se_field(6, 7, kind='pressure')

    @staticmethod
    def _plan():
        ranges = np.geomspace(5.0, 5000.0, 60)
        sel = Field(data=(200.0 - 20.0 * np.log10(ranges))[None, :],
                    coords={'depth': np.array([10.0]), 'range': ranges},
                    kind='sound_exposure', unit='dB')
        return sel.track_exposure(np.arange(-500.0, 501.0, 100.0),
                                  closest_approach=np.linspace(10.0, 2000, 12),
                                  along=np.linspace(-1500.0, 1500.0, 13))

    def _call(self, name, levels):
        if name == 'plot_field':
            return plots.plot_field(self._tl(), contours=levels)
        if name == 'compare_models':
            fig, axes = plots.compare_models({'a': self._tl(), 'b': self._tl()},
                                             contours=levels)
            return fig, np.ravel(axes)[0]
        if name == 'plot_signal_excess':
            return plots.plot_signal_excess(_se_field(6, 7), contours=levels)
        if name == 'plot_detection_probability':
            return plots.plot_detection_probability(_pd_field(6, 7),
                                                    contours=levels)
        return plots.plot_track_exposure(self._plan(), contours=levels)

    NAMES = ['plot_field', 'compare_models', 'plot_signal_excess',
             'plot_detection_probability', 'plot_track_exposure']

    def _inside(self, name):
        if name == 'plot_detection_probability':
            return np.array([0.3, 0.6])
        if name == 'plot_track_exposure':
            values = np.asarray(self._plan().data)
            return np.quantile(values, [0.3, 0.6])
        return np.array([0.0, 10.0])

    @staticmethod
    def _contour_sets(ax):
        return [c for c in ax.collections
                if isinstance(c, mcontour.ContourSet)]

    @pytest.mark.parametrize('name', NAMES)
    def test_an_array_of_levels_is_drawn(self, name):
        with recorded_warnings() as caught:
            fig, ax = self._call(name, self._inside(name))
        assert self._contour_sets(ax), name
        assert not [w for w in caught if 'contours' in str(w.message)]
        plt.close(fig)

    @pytest.mark.parametrize('name', NAMES)
    def test_a_level_outside_the_map_is_reported_and_the_rest_drawn(
            self, name):
        levels = np.append(self._inside(name), 1e6)
        with recorded_warnings() as caught:
            fig, ax = self._call(name, levels)
        hits = [str(w.message) for w in caught
                if 'lie outside' in str(w.message)]
        # One report per map drawn: compare_models draws two panels.
        panels = 2 if name == 'compare_models' else 1
        assert len(hits) == panels, hits
        assert all('1000000.0' in hit for hit in hits), hits
        assert self._contour_sets(ax)
        plt.close(fig)

    @pytest.mark.parametrize('name', ['plot_signal_excess',
                                      'plot_detection_probability'])
    def test_a_one_sample_axis_draws_no_contour_and_warns(self, name):
        # plot_field's case, a cross-section kept at one depth for its
        # overlay, is TestCrossSectionKnobsKeepTheDepthAxis's.
        if name == 'plot_signal_excess':
            field, call, levels = (_se_field(1, 7), plots.plot_signal_excess,
                                   np.array([0.0, 10.0]))
        else:
            field, call, levels = (_pd_field(1, 7),
                                   plots.plot_detection_probability,
                                   np.array([0.3, 0.6]))
        with recorded_warnings() as caught:
            fig, ax = call(field, contours=levels)
        assert any('needs at least 2 samples' in str(w.message)
                   for w in caught)
        assert not self._contour_sets(ax)
        plt.close(fig)

    def test_levels_that_are_not_numbers_are_refused(self):
        with pytest.raises(ConfigurationError,
                           match=r'contours= takes the levels to draw'):
            plots.plot_signal_excess(_se_field(6, 7), contours=['a'])

    @pytest.mark.parametrize('name', NAMES)
    @pytest.mark.parametrize('flag', [True, False, [True, False]])
    def test_a_bool_is_refused(self, name, flag):
        """The bathymetry maps read ``contours=True`` as default isobaths; a
        level map would have drawn the level 1 (0 for False)."""
        with pytest.raises(ConfigurationError, match=r'a bool') as info:
            self._call(name, flag)
        assert 'None to draw none' in info.value.remediation
        plt.close('all')


def _mesh_extent(ax) -> Bbox:
    """Data-space bounding box of every quad the heatmap drew."""
    mesh = ax.collections[0]
    return Bbox.union([p.get_extents() for p in mesh.get_paths()])


def _contour_sets(ax):
    return [c for c in ax.collections if 'Contour' in type(c).__name__]


def _ppsd_result(level_lo, level_hi, ref=1e-6):
    """A Welch ``ProbabilisticSpectralEstimate`` whose histogram sits between
    ``level_lo`` and ``level_hi`` dB, stated against ``ref``."""
    frequencies = np.array([100.0, 200.0, 400.0])
    level_edges_dB = np.linspace(level_lo, level_hi, 5)
    pdf = np.full((level_edges_dB.size - 1, frequencies.size), 0.25)
    mean_dB = np.full(frequencies.size, 0.5 * (level_lo + level_hi))
    return ProbabilisticSpectralEstimate(
        frequencies, level_edges_dB, pdf, mean_dB=mean_dB,
        std_dB=np.ones(frequencies.size), level_step_dB=1.0, segment_duration=1.0,
        ref=ref)


def test_the_ppsd_title_spaces_the_segment_unit():
    """SI spacing between the segment length and its unit."""
    fig, ax = plot_ppsd(_ppsd_result(60.0, 90.0))
    try:
        assert ax.get_title() == 'PPSD (1 s)'
    finally:
        plt.close(fig)


@pytest.mark.parametrize('statistics, labels, n_lines', [
    (('mean', 'std'), ['Mean level', 'Mean level ± STD'], 3),
    (('mean',), ['Mean level'], 1),
    (('std',), ['Mean level ± STD'], 2),
    ((), None, 0)])
def test_the_ppsd_draws_the_statistics_asked_for(statistics, labels, n_lines):
    """``statistics=`` picks the lines over the histogram; ``()`` leaves the
    histogram alone, with no legend."""
    with recorded_warnings() as rec:
        fig, ax = plot_ppsd(_ppsd_result(60.0, 90.0), statistics=statistics)
    try:
        assert len(ax.lines) == n_lines
        legend = ax.get_legend()
        assert ([t.get_text() for t in legend.get_texts()] if legend
                else None) == labels
        assert not [w for w in rec if 'legend' in str(w.message)]
    finally:
        plt.close(fig)
    with pytest.raises(ConfigurationError, match='statistics must be'):
        plot_ppsd(_ppsd_result(60.0, 90.0), statistics='mean')


def _cq_ppsd_result(level_lo, level_hi, ref=1e-6):
    r = _ppsd_result(level_lo, level_hi, ref)
    return ProbabilisticSpectralEstimate(
        r.frequencies, r.level_edges_dB, r.pdf, mean_dB=r.mean_dB,
        std_dB=r.std_dB, level_step_dB=r.level_step_dB, ref=ref,
        scaling='spectrum', method='constant_q')


class TestALevelAxisNamesTheReferenceItWasComputedAgainst:
    """These plotters hardcoded "µPa²" while the analyses behind them all take
    ``ref=``. A caller working in Pascals got an axis labelled 120 dB away from
    the numbers printed on it, and nothing anywhere could catch that."""

    @pytest.mark.parametrize('ref, shown', [(1e-6, '1 µPa²'), (1.0, '1 Pa²'),
                                            (20e-6, '(20 µPa)²')])
    def test_the_ppsd_level_axis_carries_the_result_reference(self, ref, shown):
        fig, ax = plot_ppsd(_ppsd_result(60.0, 90.0, ref))
        assert ax.get_ylabel() == f"Level (dB re {shown}/Hz)"
        plt.close(fig)

    @pytest.mark.parametrize('ref, shown', [(1e-6, '1 µPa²'), (1.0, '1 Pa²'),
                                            (20e-6, '(20 µPa)²')])
    def test_a_constant_q_histogram_level_axis_carries_it_too(self, ref,
                                                               shown):
        fig, ax = plot_ppsd(_cq_ppsd_result(60.0, 90.0, ref))
        assert ax.get_ylabel() == f"Level (dB re {shown})"
        plt.close(fig)

    @pytest.mark.parametrize('ref, shown', [(1e-6, '1 µPa²'),
                                            (20e-6, '(20 µPa)²'),
                                            (1.0, '1 (gather unit)²')])
    def test_the_fk_colourbar_carries_its_reference(self, ref, shown):
        """``plot_fk`` converts with ``power_to_dB(power, ref)``, so its
        colourbar is an absolute level, not a relative one. The gather
        carries no unit, so the reference names it: the water and air
        pressure references read Pa, any other the gather's own unit."""
        from uacpy.visualization.plots.signal import plot_fk
        f = np.linspace(0.0, 500.0, 8)
        k = np.linspace(-1.0, 1.0, 9)
        fig, ax = plot_fk(f, k, np.ones((8, 9)), ref=ref, scaling='raw')
        assert fig.axes[-1].get_ylabel() == \
            f"|FK|² (dB re {shown}, unnormalised)"
        plt.close(fig)


def _fk_gather(nt=128, nx=32):
    return np.random.default_rng(3).standard_normal((nt, nx))


class TestFKPanelUnits:
    """The f-k colour axis names the panel's unit per scaling and wavenumber
    unit, the abscissa follows the unit, and a density stays Parseval-exact
    after the unit change."""

    FS, DX = 1000.0, 5.0

    def _results(self):
        from uacpy.acoustic_signal.gathers import fk_transform
        d = _fk_gather()
        return (d, fk_transform(d, self.FS, self.DX, scaling='density'),
                fk_transform(d, self.FS, self.DX, scaling='raw'))

    @pytest.mark.parametrize('normalize, unit, cbar, xlabel', [
        (True, 'rad/m', "PSD (dB re 1 µPa²·m/(Hz·rad))",
         "Wavenumber k (rad/m)"),
        (True, 'cycles/m', "PSD (dB re 1 µPa²·m/Hz)",
         "Wavenumber ν (cycles/m)"),
        (False, 'rad/m', "|FK|² (dB re 1 µPa², unnormalised)",
         "Wavenumber k (rad/m)"),
        (False, 'cycles/m', "|FK|² (dB re 1 µPa², unnormalised)",
         "Wavenumber ν (cycles/m)"),
    ])
    def test_labels_follow_the_result_scaling_and_wavenumber_unit(
            self, normalize, unit, cbar, xlabel):
        from uacpy.visualization.plots.signal import plot_fk
        _, density, raw = self._results()
        fig, ax = plot_fk(density if normalize else raw, wavenumber_unit=unit)
        assert fig.axes[-1].get_ylabel() == cbar
        assert ax.get_xlabel() == xlabel
        plt.close(fig)

    def test_bare_arrays_take_the_scaling_from_the_knob(self):
        from uacpy.visualization.plots.signal import plot_fk
        _, density, _ = self._results()
        fig, ax = plot_fk(density.frequencies, density.wavenumbers,
                          density.power, scaling='density', ref=1.0)
        assert fig.axes[-1].get_ylabel() == \
            "PSD (dB re 1 (gather unit)²·m/(Hz·rad))"
        plt.close(fig)

    @staticmethod
    def _integral_over_the_image(ax):
        """``ΣP·Δf·Δν`` read back from the drawn dB image and its extent."""
        im = ax.images[0]
        linear = 10.0 ** (np.asarray(im.get_array(), dtype=float) / 10.0)
        x0, x1, y0, y1 = im.get_extent()
        n_f, n_k = linear.shape
        return linear.sum() * (y1 - y0) / n_f * (x1 - x0) / n_k, (x0, x1)

    def test_a_density_stays_parseval_exact_in_cycles_per_metre(self):
        """Both halves of the unit change must be applied: the panel ×2π and
        the axis /2π. Missing one breaks the integral; missing both keeps the
        integral and moves the axis, so the extent is pinned as well."""
        from uacpy.visualization.plots.signal import plot_fk
        d, density, _ = self._results()
        fig, ax = plot_fk(density, wavenumber_unit='cycles/m', ref=1.0)
        integral, (x0, x1) = self._integral_over_the_image(ax)
        assert integral == pytest.approx(np.mean(d ** 2), rel=1e-9)
        k = density.wavenumbers
        half_cell = 0.5 * (k[1] - k[0]) / (2.0 * np.pi)
        assert x0 == pytest.approx(k[0] / (2.0 * np.pi) - half_cell, rel=1e-9)
        assert x1 == pytest.approx(k[-1] / (2.0 * np.pi) + half_cell, rel=1e-9)
        plt.close(fig)

    def test_a_density_is_parseval_exact_in_radians_per_metre(self):
        from uacpy.visualization.plots.signal import plot_fk
        d, density, _ = self._results()
        fig, ax = plot_fk(density, ref=1.0)
        integral, _ = self._integral_over_the_image(ax)
        assert integral == pytest.approx(np.mean(d ** 2), rel=1e-9)
        plt.close(fig)

    def test_a_raw_panel_is_not_rescaled_by_the_wavenumber_unit(self):
        from uacpy.visualization.plots.signal import plot_fk
        _, _, raw = self._results()
        fig, ax = plot_fk(raw, ref=1.0, wavenumber_unit='cycles/m')
        drawn = np.asarray(ax.images[0].get_array(), dtype=float)
        np.testing.assert_allclose(drawn, 10.0 * np.log10(raw.power),
                                   rtol=1e-12)
        plt.close(fig)

    @pytest.mark.parametrize('unit, k_scale',
                             [('rad/m', 1.0), ('cycles/m', 1 / (2 * np.pi))])
    def test_the_sound_cone_ends_on_the_axis_edge_in_either_unit(
            self, unit, k_scale):
        """At 1500 m/s the cone leaves the panel through its wavenumber edge,
        so its far end sits at (±k_max, c·k_max/2π) in the chosen unit."""
        from uacpy.visualization.plots.signal import plot_fk
        _, density, _ = self._results()
        c = 1500.0
        fig, ax = plot_fk(density, sound_speed=c, wavenumber_unit=unit)
        k_max = density.wavenumbers[-1]
        ends = sorted(tuple(line.get_xydata()[-1]) for line in ax.lines)
        assert len(ends) == 2
        for sign, (x, y) in zip((-1.0, 1.0), ends):
            assert x == pytest.approx(sign * k_max * k_scale, rel=1e-9)
            assert y == pytest.approx(c * k_max / (2.0 * np.pi), rel=1e-9)
        plt.close(fig)

    def test_the_sound_cone_stops_at_the_top_of_a_narrow_band(self):
        """When the band ends before the cone reaches the wavenumber edge, the
        line ends at (2π·freq_max/c, freq_max) in rad/m and (freq_max/c, freq_max) in
        cycles/m."""
        from uacpy.visualization.plots.signal import plot_fk
        f = np.linspace(0.0, 30.0, 16)
        k = np.linspace(-1.0, 1.0, 21)
        c = 1500.0
        for unit, x_end in (('rad/m', 2 * np.pi * 30.0 / c),
                            ('cycles/m', 30.0 / c)):
            fig, ax = plot_fk(f, k, np.ones((16, 21)), scaling='raw',
                              sound_speed=c, wavenumber_unit=unit)
            xs = sorted(line.get_xydata()[-1][0] for line in ax.lines)
            assert xs == pytest.approx([-x_end, x_end], rel=1e-9)
            assert all(line.get_xydata()[-1][1] == pytest.approx(30.0)
                       for line in ax.lines)
            plt.close(fig)

    def test_a_bare_array_without_a_scaling_is_refused_naming_both(self):
        from uacpy.visualization.plots.signal import plot_fk
        _, density, _ = self._results()
        with pytest.raises(ConfigurationError,
                           match=r"scaling='density'.*scaling='raw'"):
            plot_fk(density.frequencies, density.wavenumbers, density.power)
        assert not plt.get_fignums()

    def test_a_scaling_contradicting_the_result_is_refused(self):
        from uacpy.visualization.plots.signal import plot_fk
        _, density, raw = self._results()
        with pytest.raises(ConfigurationError,
                           match=r"scaling='raw' contradicts.*'density'"):
            plot_fk(density, scaling='raw')
        with pytest.raises(ConfigurationError,
                           match=r"scaling='density' contradicts.*'raw'"):
            plot_fk(raw, scaling='density')
        assert not plt.get_fignums()

    def test_an_unknown_scaling_or_wavenumber_unit_is_refused(self):
        from uacpy.visualization.plots.signal import plot_fk
        _, density, _ = self._results()
        with pytest.raises(ConfigurationError,
                           match=r"scaling must be one of"):
            plot_fk(density, scaling='psd')
        with pytest.raises(ConfigurationError,
                           match=r"wavenumber_unit must be one of"):
            plot_fk(density, wavenumber_unit='1/m')
        assert not plt.get_fignums()

    def test_spreading_the_result_into_positionals_is_refused(self):
        from uacpy.visualization.plots.signal import plot_fk
        _, density, _ = self._results()
        with pytest.raises(ConfigurationError, match=r"plot_fk\(\*result\)"):
            plot_fk(*density)
        assert not plt.get_fignums()


def _bands():
    """``sel``-shaped ``(low, centre, high)`` band triples."""
    return [(88.0, 100.0, 112.0), (112.0, 125.0, 141.0)]


def _banded(power, bands, band_type='decidecade', scaling='exposure'):
    """A banded SpectralEstimate (what ``sound_exposure`` returns) holding
    ``power`` (Pa²·s) on ``bands``."""
    from uacpy.acoustic_signal import SpectralEstimate
    return SpectralEstimate(np.array([b[1] for b in bands]),
                            np.asarray(power, dtype=float), scaling=scaling,
                            method='welch', bands=bands, band_type=band_type)


def _decidecade_edges(centres):
    """The base-10 decidecade edges of ``centres`` (IEC 61260-1)."""
    centres = np.asarray(centres, dtype=float)
    return dict(lower=centres * 10.0 ** -0.05, upper=centres * 10.0 ** 0.05)


def _modes(n=10):
    depths = np.linspace(0.0, 100.0, 21)
    phi = np.sin(np.outer(depths, np.arange(1, n + 1)) * np.pi / 100.0)
    return Modes(k=np.linspace(0.42, 0.30, n) + 0j, phi=phi, depths=depths,
                 model='Test', frequencies=100.0)


def _rays():
    return Rays(rays=[{'r': np.linspace(0.0, 2000.0, 20),
                       'z': np.linspace(0.0, 80.0, 20),
                       'n_top_bounces': 1, 'n_bot_bounces': 0}],
                model='Bellhop')


@pytest.mark.parametrize("shape", [(1, 8), (8, 1)])
def test_signal_excess_renders_an_axis_held_at_one_sample_as_a_band(shape):
    """A single-receiver-depth run (and its transpose, a single range) is a
    mainstream shape: the panel is a band of finite extent, not the
    zero-extent mesh 'nearest' shading builds on one sample — an empty
    panel — and the SE = 0 contour does not raise on it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig, ax = plot_signal_excess(_se_field(*shape))
    extent = _mesh_extent(ax)
    assert extent.width > 0.0 and extent.height > 0.0
    plt.close(fig)


@pytest.mark.parametrize("shape", [(1, 8), (8, 1)])
def test_detection_probability_renders_an_axis_held_at_one_sample_as_a_band(
        shape):
    """Same shape, same crash: ``plot_detection_probability`` drew its ``P_D``
    contours through the same ``contour`` call."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig, ax = plot_detection_probability(_pd_field(*shape))
    extent = _mesh_extent(ax)
    assert extent.width > 0.0 and extent.height > 0.0
    plt.close(fig)


@pytest.mark.parametrize("shape", [(1, 8), (8, 1)])
def test_signal_excess_warns_that_one_sample_leaves_no_boundary_to_trace(shape):
    """A contour is interpolated between neighbouring samples, so the SE = 0
    boundary cannot be drawn — the heatmap can, and the panel says which."""
    with pytest.warns(UserWarning, match="at least 2 samples on both axes"):
        fig, ax = plot_signal_excess(_se_field(*shape))
    assert not _contour_sets(ax)
    plt.close(fig)


@pytest.mark.parametrize("shape", [(1, 8), (8, 1)])
def test_detection_probability_warns_that_one_sample_leaves_no_contour(shape):
    with pytest.warns(UserWarning, match="at least 2 samples on both axes"):
        fig, ax = plot_detection_probability(_pd_field(shape[0], shape[1]))
    assert not _contour_sets(ax)
    plt.close(fig)


def test_signal_excess_draws_the_boundary_when_both_axes_carry_samples():
    """The skip is keyed on the degenerate shape alone: an ordinary grid keeps
    its detection boundary."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig, ax = plot_signal_excess(_se_field(4, 5))
    assert _contour_sets(ax)
    plt.close(fig)


class TestTheSonarMapsTakeContourLevels:
    """``contours=`` on both sonar maps, as on ``plot_field`` and
    ``compare_models``: the levels contoured, each labelled, a level outside
    the data's range drawing nothing."""

    @staticmethod
    def _labels(ax):
        return sorted(t.get_text() for t in ax.texts)

    def test_the_signal_excess_map_draws_every_level_inside_its_range(self):
        # The field spans -20 … +40 dB: 0 and 10 lie inside it, 40 is its
        # maximum and 50 above it.
        fig, ax = plot_signal_excess(_se_field(4, 5),
                                     contours=(0.0, 10.0, 40.0, 50.0))
        try:
            assert self._labels(ax) == ['SE = 0 dB', 'SE = 10 dB']
        finally:
            plt.close(fig)

    def test_the_signal_excess_default_is_the_detection_boundary(self):
        fig, ax = plot_signal_excess(_se_field(4, 5))
        try:
            assert self._labels(ax) == ['SE = 0 dB']
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('none', [(), None])
    def test_no_levels_draw_no_contour(self, none):
        for draw, field in ((plot_signal_excess, _se_field(4, 5)),
                            (plot_detection_probability, _pd_field(4, 5))):
            fig, ax = draw(field, contours=none)
            try:
                assert not _contour_sets(ax) and not ax.texts
            finally:
                plt.close(fig)

    def test_the_detection_probability_map_draws_the_levels_given(self):
        fig, ax = plot_detection_probability(_pd_field(4, 5),
                                             contours=(0.5, 0.95))
        try:
            assert self._labels(ax) == ['0.5', '0.95']
        finally:
            plt.close(fig)

    def test_the_method_form_passes_the_levels_through(self):
        se = _se_field(4, 5)
        fig, ax = se.plot(contours=(0.0, 10.0))
        fig_d, ax_d = plot_signal_excess(se, contours=(0.0, 10.0))
        try:
            assert self._labels(ax) == self._labels(ax_d) == [
                'SE = 0 dB', 'SE = 10 dB']
        finally:
            plt.close(fig)
            plt.close(fig_d)

    @pytest.mark.parametrize('draw, field, keyword', [
        (plot_signal_excess, _se_field(4, 5), 'show_boundary'),
        (plot_detection_probability, _pd_field(4, 5), 'contour_levels'),
    ])
    def test_one_keyword_names_the_levels(self, draw, field, keyword):
        with pytest.raises(ConfigurationError, match=keyword):
            draw(field, **{keyword: (0.5,)})


class TestTheSignalExcessCurveMarksItsDetectionRanges:
    """A signal-excess Field over range draws the SE = 0 dB line and shades
    the ranges where SE >= 0 (Etter Fig. 11.10), one region per
    ``sonar.detection_annuli`` interval, so a convergence zone beyond a
    shadow is a second region."""

    RANGES = np.linspace(1000.0, 40000.0, 40)

    def _curve(self, kind='signal_excess'):
        from uacpy.core.results import Field
        r = self.RANGES
        # Detected out to 10 km, a shadow, then detected again 25-30 km.
        se = np.where((r <= 10000.0) | ((r >= 25000.0) & (r <= 30000.0)),
                      6.0, -6.0)
        return Field(data=se, coords={'range': r}, kind=kind, unit='dB')

    @staticmethod
    def _spans_km(ax):
        return sorted((p.get_x(), p.get_x() + p.get_width())
                      for p in ax.patches)

    def test_the_curve_shades_each_detection_annulus(self):
        from uacpy.sonar import detection_annuli
        field = self._curve()
        fig, ax = field.plot()
        try:
            expected = [(a / 1000.0, b / 1000.0) for a, b in detection_annuli(
                self.RANGES, signal_excess_dB=field.data)]
            assert len(expected) == 2
            np.testing.assert_allclose(self._spans_km(ax), expected)
            zero = [line for line in ax.get_lines()
                    if line.get_label() == 'SE = 0 dB']
            assert len(zero) == 1
            assert np.all(np.asarray(zero[0].get_ydata()) == 0.0)
            assert [t.get_text() for t in ax.get_legend().get_texts()] == [
                'SE = 0 dB', 'detected (SE ≥ 0)']
        finally:
            plt.close(fig)

    def test_another_quantity_over_range_is_not_marked(self):
        fig, ax = self._curve(kind='level').plot()
        try:
            assert not ax.patches
            assert ax.get_legend() is None
        finally:
            plt.close(fig)


class TestDrawContoursOverlaysASecondField:
    """``draw_contours(ax, field, levels)`` contours another Field over a map
    already drawn, read as ``plot_field`` reads it, so its lines are the ones
    ``plot_field(field, contours=levels)`` draws."""

    @staticmethod
    def _segments(ax):
        sets = [c for c in ax.collections
                if isinstance(c, mcontour.ContourSet)]
        return [seg for cs in sets for level in cs.allsegs for seg in level]

    def test_the_overlay_draws_the_level_on_the_maps_axes(self):
        # Range on x in km, depth on y: the axes plot_field draws the map on.
        se = _se_field(4, 5)
        fig, ax = plt.subplots()
        fig_o, ax_o = plot_signal_excess(se, contours=())
        try:
            ax.contour(se.coords['range'] / 1000.0, se.coords['depth'],
                       se.data, levels=[0.0])
            uacpy.plot.draw_contours(ax_o, se, [0.0], label='SE = 0')
            expected, drawn = self._segments(ax), self._segments(ax_o)
            assert len(drawn) == len(expected) >= 1
            for a, b in zip(drawn, expected):
                np.testing.assert_allclose(a, b)
        finally:
            plt.close(fig)
            plt.close(fig_o)

    def test_without_a_label_each_line_carries_its_level(self):
        fig, ax = plot_signal_excess(_se_field(4, 5), contours=())
        try:
            uacpy.plot.draw_contours(ax, _se_field(4, 5), [0.0])
            assert [t.get_text() for t in ax.texts] == ['0 dB']
            assert ax.get_legend() is None
        finally:
            plt.close(fig)

    def test_a_label_is_one_legend_entry_in_the_lines_style(self):
        fig, ax = plot_signal_excess(_se_field(4, 5), contours=())
        try:
            uacpy.plot.draw_contours(ax, _pd_field(4, 5), levels=[0.5],
                                     label='Pd = 0.5', color='C3', ls='--')
            entry, = ax.get_legend().get_lines()
            assert ax.get_legend().get_texts()[0].get_text() == 'Pd = 0.5'
            assert entry.get_linestyle() == '--'
            assert not ax.texts                     # no in-place level label
            assert self._segments(ax)
        finally:
            plt.close(fig)

    def test_a_line_cut_is_refused_naming_the_line_view(self):
        fig, ax = plot_signal_excess(_se_field(4, 5), contours=())
        try:
            with pytest.raises(ConfigurationError, match=r'field\.plot'):
                uacpy.plot.draw_contours(ax, _se_field(4, 5).isel(depth=0),
                                         [0.0])
        finally:
            plt.close(fig)


def test_compare_models_signal_excess_window_spans_every_panel():
    """The symmetric window came from ``fields[0]`` alone, so a wider second
    panel saturated (measured: 70% of its samples) under a colourbar that
    claimed to describe it."""
    narrow, wide = _se_field(4, 5), _se_field(4, 5, scale=4.0)
    fig, axes = compare_models([narrow, wide], value='dB')
    lo, hi = axes[0, 0].collections[0].get_clim()
    peak = float(np.max(np.abs(np.asarray(wide.data))))
    assert (lo, hi) == pytest.approx((-peak, peak))
    assert np.all(np.asarray(wide.data) >= lo)
    assert np.all(np.asarray(wide.data) <= hi)
    plt.close(fig)


@pytest.mark.parametrize("kind", ["signal_excess", "difference"])
def test_compare_models_signed_dB_window_ignores_the_panel_order(kind):
    """Order-dependence is the proof the window is one panel's own: with it,
    reversing the list changes the shared colour limits. Every signed dB kind
    takes the pooled symmetric window, a difference as much as signal excess."""
    narrow = _se_field(4, 5, kind=kind)
    wide = _se_field(4, 5, scale=4.0, kind=kind)
    fig_a, axes_a = compare_models([narrow, wide], value='dB')
    fig_b, axes_b = compare_models([wide, narrow], value='dB')
    peak = float(np.max(np.abs(np.asarray(wide.data))))
    assert axes_a[0, 0].collections[0].get_clim() == pytest.approx((-peak, peak))
    assert (axes_a[0, 0].collections[0].get_clim()
            == axes_b[0, 0].collections[0].get_clim())
    plt.close(fig_a)
    plt.close(fig_b)


def test_compare_models_keeps_signal_excess_zero_on_the_neutral_colour():
    """A diverging map carries its meaning in the neutral colour, and for
    signal excess that colour is the SE = 0 dB detection boundary. The generic
    pooled scale is an asymmetric min/max and would move it."""
    fig, axes = compare_models([_se_field(4, 5), _se_field(4, 5, scale=4.0)],
                               value='dB')
    lo, hi = axes[0, 0].collections[0].get_clim()
    assert lo == pytest.approx(-hi)
    plt.close(fig)


def test_compare_models_signal_excess_panels_share_one_window():
    fig, axes = compare_models([_se_field(4, 5), _se_field(4, 5, scale=4.0)],
                               value='dB')
    clims = [ax.collections[0].get_clim() for ax in axes.ravel()]
    assert clims[0] == clims[1]
    plt.close(fig)


def _plot_offscreen_ppsd():
    return plot_ppsd(_ppsd_result(300.0, 320.0), ymin=0.0, ymax=200.0)


def _plot_offscreen_sel():
    return plot_band_levels(_banded([1e-30, 1e-30], _bands()), duration=1.0,
                            ymin=0.0, ymax=200.0)


def _plot_offscreen_constant_q_ppsd():
    return plot_ppsd(_cq_ppsd_result(300.0, 320.0), ymin=0.0, ymax=200.0)


def _plot_offscreen_frf():
    return plot_frf(np.array([10.0, 100.0, 1000.0]),
                    np.array([1e-9 + 0j, 1e-9 + 0j, 1e-9 + 0j]),
                    ymin=-60.0, ymax=60.0)


@pytest.mark.parametrize("call, caller", [
    (_plot_offscreen_ppsd, "plot_ppsd"),
    (_plot_offscreen_sel, "plot_band_levels"),
    (_plot_offscreen_constant_q_ppsd, "plot_ppsd"),
    (_plot_offscreen_frf, "plot_frf"),
])
def test_a_record_outside_the_pinned_level_window_says_the_panel_is_empty(
        call, caller):
    """A window the caller pins (``ymin`` / ``ymax``) can exclude a record in
    the wrong units, which renders as a blank panel that looks like "no
    data"; the plotter says so."""
    with pytest.warns(UserWarning, match=f"{caller}: every sample"):
        fig, _ = call()
    plt.close(fig)


def _levels_to_power(levels_dB, ref=1e-6):
    """Linear power whose ``10·log10(p / ref²)`` is ``levels_dB``."""
    return ref ** 2 * 10.0 ** (np.asarray(levels_dB, dtype=float) / 10.0)


def _fitted_ppsd(occupied_rows_dB, mean_dB, std_dB, method='welch'):
    """A hand-built histogram: density only in the rows centred on
    ``occupied_rows_dB`` (1 dB bins over 0-200 dB), one frequency column
    per ``mean_dB`` entry."""
    edges = np.arange(0.0, 201.0, 1.0)
    mean_dB = np.asarray(mean_dB, dtype=float)
    pdf = np.full((edges.size - 1, mean_dB.size), np.nan)
    for level in occupied_rows_dB:
        pdf[int(level - 0.5), :] = 0.5
    kw = dict(scaling='spectrum', method='constant_q') \
        if method == 'constant_q' else dict(segment_duration=1.0)
    return ProbabilisticSpectralEstimate(
        np.array([100.0, 200.0, 400.0])[:mean_dB.size], edges, pdf,
        mean_dB=mean_dB, std_dB=np.full(mean_dB.size, float(std_dB)),
        level_step_dB=1.0, ref=1e-6, **kw)


class TestALevelPlotterFitsItsWindowToTheLevelsItDraws:
    """``plot_psd``, ``plot_ppsd`` (either estimator) and
    ``plot_band_levels`` share one default level window: the finite levels drawn, less / plus 5 dB, rounded outward to a
    multiple of 10 dB. ``ymin`` / ``ymax`` each override their own edge."""

    F = np.array([100.0, 200.0, 400.0])

    def _draw(self, name, lo_dB, hi_dB, **kw):
        levels = [lo_dB, 0.5 * (lo_dB + hi_dB), hi_dB]
        if name == 'plot_psd':
            return plot_psd(self.F, _levels_to_power(levels), **kw)
        if name == 'plot_band_levels':
            return plot_band_levels(_banded(
                _levels_to_power(levels),
                [(88.0, 100.0, 112.0), (112.0, 125.0, 141.0),
                 (141.0, 160.0, 178.0)]), **kw)
        rows = [lo_dB, hi_dB]
        mean = 0.5 * (lo_dB + hi_dB)
        if name == 'plot_ppsd':
            return plot_ppsd(_fitted_ppsd(rows, [mean] * 3, 1.0), **kw)
        return plot_ppsd(
            _fitted_ppsd(rows, [mean] * 3, 1.0, method='constant_q'), **kw)

    NAMES = ['plot_psd', 'plot_band_levels', 'plot_ppsd', 'constant-Q ppsd']

    @pytest.mark.parametrize('name', NAMES)
    def test_the_default_window_is_fitted_to_the_levels(self, name):
        fig, ax = self._draw(name, 42.5, 97.5)
        assert ax.get_ylim() == pytest.approx((30.0, 110.0))
        plt.close(fig)

    @pytest.mark.parametrize('name', NAMES)
    def test_the_margin_boundary_sits_five_dB_beyond_the_levels(self, name):
        """Half a dB either side of the boundary: 45.5 dB less 5 dB is
        40.5, so the floor is 40, while 44.5 dB less 5 is 39.5 and the floor
        steps down to 30. The top mirrors it: 94.5 dB plus 5 is 99.5, so
        100, while 95.5 dB steps up to 110."""
        fig, ax = self._draw(name, 45.5, 94.5)
        assert ax.get_ylim() == pytest.approx((40.0, 100.0))
        plt.close(fig)
        fig, ax = self._draw(name, 44.5, 95.5)
        assert ax.get_ylim() == pytest.approx((30.0, 110.0))
        plt.close(fig)

    @pytest.mark.parametrize('name', NAMES)
    def test_each_edge_given_overrides_only_itself(self, name):
        fig, ax = self._draw(name, 42.5, 97.5, ymin=0.0)
        assert ax.get_ylim() == pytest.approx((0.0, 110.0))
        plt.close(fig)
        fig, ax = self._draw(name, 42.5, 97.5, ymax=200.0)
        assert ax.get_ylim() == pytest.approx((30.0, 200.0))
        plt.close(fig)

    @pytest.mark.parametrize('name', NAMES)
    def test_a_quiet_overlay_keeps_the_loud_curve_on_screen(self, name):
        """Loud 42.5-127.5 dB (window 30-140), then quiet 42.5-67.5 dB
        (alone 30-80) into the same axes: the window is the union."""
        fig, ax = self._draw(name, 42.5, 127.5)
        assert ax.get_ylim() == pytest.approx((30.0, 140.0))
        self._draw(name, 42.5, 67.5, ax=ax)
        assert ax.get_ylim() == pytest.approx((30.0, 140.0))
        plt.close(fig)

    @pytest.mark.parametrize('name', NAMES)
    def test_an_empty_caller_axes_is_fitted_to_the_levels_alone(self, name):
        fig, ax = plt.subplots()
        self._draw(name, 42.5, 97.5, ax=ax)
        assert ax.get_ylim() == pytest.approx((30.0, 110.0))
        plt.close(fig)

    @pytest.mark.parametrize('method', ['welch', 'constant_q'])
    def test_a_histogram_fits_its_occupied_rows_and_its_std_lines(self,
                                                                   method):
        """A lone occupied row below the mean - STD line sets the floor, and
        a mean + STD line above every occupied row sets the top."""
        fig, ax = plot_ppsd(_fitted_ppsd([22.5, 60.5], [70.0] * 3, 20.0,
                                         method=method))
        assert ax.get_ylim() == pytest.approx((10.0, 100.0))
        plt.close(fig)


def test_a_record_inside_the_pinned_level_window_is_not_flagged():
    """The warning fires on an empty panel only — an ordinary record must not
    train the reader to ignore it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig, _ = plot_frf(np.array([10.0, 100.0, 1000.0]),
                          np.array([1.0 + 1.0j, 2.0 + 0j, 0.5 - 0.5j]))
        plt.close(fig)
        fig, _ = plot_ppsd(_ppsd_result(60.0, 90.0))
        plt.close(fig)


def test_stacked_traces_take_a_caller_supplied_linewidth():
    """``linewidth`` was hardcoded into the same ``plot`` call ``**mpl_kw``
    lands in, so passing it raised a raw ``TypeError``."""
    field = Field(data=np.random.default_rng(0).standard_normal((3, 6)),
                  coords={'range': np.linspace(0.0, 1000.0, 3),
                          'time': np.linspace(0.0, 1.0, 6)}, model='test')
    fig, ax = plot_field(field, stacked=True, linewidth=2.5)
    assert ax.lines[0].get_linewidth() == pytest.approx(2.5)
    plt.close(fig)
    fig, ax = plot_field(field, stacked=True)
    assert ax.lines[0].get_linewidth() == pytest.approx(0.8)
    plt.close(fig)


@pytest.mark.parametrize("show_components", [True, False])
def test_plot_wenz_total_line_takes_caller_supplied_styles(show_components):
    """``**mpl_kw`` is documented as styling the total-noise line, but colour,
    width and label were all hardcoded into that call."""
    wenz = WenzNoise(np.logspace(1, 5, 40), wind_speed_kn=10.0)
    fig, ax = plot_wenz(wenz, show_components=show_components, color='red',
                        linewidth=3.5, label='mine')
    total = ax.lines[0]
    assert total.get_color() == 'red'
    assert total.get_linewidth() == pytest.approx(3.5)
    assert total.get_label() == 'mine'
    plt.close(fig)


def test_plot_wenz_total_line_keeps_its_own_style_by_default():
    wenz = WenzNoise(np.logspace(1, 5, 40), wind_speed_kn=10.0)
    fig, ax = plot_wenz(wenz)
    total = ax.lines[0]
    assert total.get_color() == 'black'
    assert total.get_linewidth() == pytest.approx(2.0)
    assert total.get_label().startswith('Total noise')
    plt.close(fig)


def test_plot_wenz_lists_only_the_curves_it_draws_and_spells_its_unit():
    """With ``rain_rate='no'`` the rain curve is all NaN and draws nothing,
    yet the legend listed 'Rain noise (no rain)'. The level axis reads
    'dB re 1 µPa²/Hz' as every other level axis, and Wenz is a name."""
    wenz = WenzNoise(np.logspace(1, 5, 40), wind_speed_kn=10.0)
    assert not np.any(np.isfinite(wenz.rain))
    fig, ax = plot_wenz(wenz)
    try:
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert not any(label.startswith('Rain') for label in labels), labels
        assert len(labels) == len(ax.lines) == 5
        assert ax.get_ylabel() == 'Noise level (dB re 1 µPa²/Hz)'
        assert ax.get_title() == 'Wenz noise level estimate'
    finally:
        plt.close(fig)
    rainy = WenzNoise(np.logspace(1, 5, 40), wind_speed_kn=10.0,
                      rain_rate='heavy')
    fig, ax = plot_wenz(rainy)
    try:
        assert any(t.get_text().startswith('Rain noise (heavy')
                   for t in ax.get_legend().get_texts())
    finally:
        plt.close(fig)


def test_plot_source_level_takes_a_caller_supplied_marker():
    """``marker`` collided; ``label`` is a named parameter and never did."""
    fig, ax = plot_source_level(np.array([100.0, 200.0]),
                                np.array([120.0, 118.0]), marker='s',
                                label='ship')
    assert ax.lines[0].get_marker() == 's'
    assert ax.lines[0].get_label() == 'ship'
    plt.close(fig)
    fig, ax = plot_source_level(np.array([100.0, 200.0]),
                                np.array([120.0, 118.0]))
    assert ax.lines[0].get_marker() == 'o'
    plt.close(fig)


@pytest.mark.parametrize('scaling, xlabel, unit', [
    ('band', 'Frequency, band centres (Hz)', 'dB re 1 µPa² m²)'),
    ('density', 'Frequency (Hz)', 'dB re 1 µPa² m²/Hz)')])
def test_plot_source_level_labels_band_levels_or_a_density(scaling, xlabel,
                                                           unit):
    """A density (the Wales & Heitmeyer spectrum) is drawn in its own unit,
    per hertz on a frequency axis, never captioned as band levels."""
    f = np.geomspace(30.0, 1200.0, 50)
    fig, ax = plot_source_level(
        f, uacpy.noise.ship_source_level_wales_heitmeyer(f), scaling=scaling)
    try:
        assert ax.get_xlabel() == xlabel
        assert ax.get_ylabel().endswith(unit)
    finally:
        plt.close(fig)
    with pytest.raises(ConfigurationError, match="scaling must be 'band'"):
        plot_source_level(f, f, scaling='spectrum')


def test_ray_plot_rejects_an_unknown_colour_mode():
    """A typo'd ``color_by`` fell through to the monochrome branch and dropped
    the per-class legend, so the fan came back looking like a deliberate
    ``color_by=None`` call."""
    with pytest.raises(ConfigurationError, match="not a colouring mode"):
        plot_rays(_rays(), color_by='bounce')
    assert not plt.get_fignums()


@pytest.mark.parametrize("color_by", ['bounces', None])
def test_ray_plot_accepts_its_two_colour_modes(color_by):
    fig, ax = plot_rays(_rays(), color_by=color_by)
    assert ax.lines
    plt.close(fig)


@pytest.mark.parametrize('plotter', ['plot_modes_heatmap',
                                     'plot_mode_shapes'])
@pytest.mark.parametrize('numbers, fragment', [
    ([0, 1], 'from 1 to 10'), ([3, 11], 'from 1 to 10'),
    ([2, 2], 'distinct'), ([], 'sequence of mode numbers'),
    ([1.5], 'sequence of mode numbers')])
def test_a_mode_selection_names_modes_the_result_carries(plotter, numbers,
                                                         fragment):
    """Mode numbers are 1-based, distinct and within the result; a 0, a
    mode past the last, a repeat or a non-integer is refused by both mode
    plotters before anything is drawn."""
    with pytest.raises(ConfigurationError, match=fragment):
        getattr(plots, plotter)(_modes(10), mode_numbers=numbers)
    assert not plt.get_fignums()


def test_chosen_modes_draw_exactly_those_modes():
    """``mode_numbers`` picks modes by number on both plotters: the shapes
    draw those columns, the heatmap labels non-consecutive columns with
    their numbers rather than widening one across the modes left out."""
    m = _modes(10)
    fig, ax = plots.plot_mode_shapes(m, mode_numbers=[2, 5, 9])
    assert [line.get_label() for line in ax.lines] == ['m=2', 'm=5', 'm=9']
    np.testing.assert_array_equal(ax.lines[1].get_xdata(),
                                  np.asarray(m.phi[:, 4]).real)
    plt.close(fig)
    fig, ax = plot_modes_heatmap(m, mode_numbers=[2, 5, 9])
    assert [t.get_text() for t in ax.get_xticklabels()] == ['2', '5', '9']
    assert '3 modes' in ax.get_title()
    plt.close(fig)


@pytest.mark.parametrize('kwargs', [
    {'mode_numbers': range(4, 8)}, {'n_modes': 4}, {'n_modes': 2}, {},
])
def test_the_mode_axis_is_ticked_on_whole_modes_only(kwargs):
    """A mode index is an integer; mode 4.5 does not exist. Over a short span
    the default locator subdivides, and modes 4 to 7 came back with 3.5,
    4.5, 5.5, 6.5 and 7.5 — five of nine ticks naming modes the field does
    not contain."""
    fig, ax = plot_modes_heatmap(_modes(10), **kwargs)
    lo, hi = ax.get_xlim()
    on_axis = [t for t in ax.get_xticks() if lo <= t <= hi]
    assert on_axis, "the mode axis lost every tick"
    assert all(float(t).is_integer() for t in on_axis), on_axis
    plt.close(fig)


@pytest.mark.parametrize('plotter', ['plot_modes_heatmap',
                                     'plot_mode_shapes'])
def test_a_mode_plotter_takes_the_axes_as_its_second_positional(plotter):
    """``ax`` follows the data, as on every single-panel plotter;
    ``n_modes`` is keyword-only."""
    fig, ax = plt.subplots()
    out_fig, out_ax = getattr(plots, plotter)(_modes(10), ax)
    assert out_ax is ax and out_fig is fig
    params = inspect.signature(getattr(plots, plotter)).parameters
    assert params['n_modes'].kind is inspect.Parameter.KEYWORD_ONLY
    plt.close(fig)


def _dispersion(n=10):
    """The :class:`ModeDispersion` of ``n`` modes at 100 and 150 Hz."""
    depths = np.linspace(0.0, 100.0, 21)
    phi = np.sin(np.outer(depths, np.arange(1, n + 1)) * np.pi / 100.0)
    return Modes.dispersion([
        Modes(k=np.linspace(0.42, 0.30, n) * f / 100.0 + 0j, phi=phi,
              depths=depths, model='Test', frequencies=f)
        for f in (100.0, 150.0)])


@pytest.mark.parametrize('plotter', ['plot_modes_heatmap',
                                     'plot_mode_shapes', 'plot_dispersion'])
def test_a_mode_plotter_rejects_n_modes_together_with_mode_numbers(plotter):
    """``mode_numbers`` takes the selection wholesale, so ``n_modes`` would
    be dropped without a word."""
    record = _dispersion(10) if plotter == 'plot_dispersion' else _modes(10)
    with pytest.raises(ConfigurationError, match="pass one"):
        getattr(plots, plotter)(record, n_modes=3,
                                mode_numbers=range(1, 9))
    assert not plt.get_fignums()


@pytest.mark.parametrize('kw, drawn', [({}, ['mode 1', 'mode 2', 'mode 3']),
                                       ({'n_modes': 2}, ['mode 1', 'mode 2']),
                                       ({'mode_numbers': [2, 5]},
                                        ['mode 2', 'mode 5']),
                                       ({'n_modes': 10},
                                        [f'mode {n}' for n in range(1, 11)])])
def test_the_dispersion_diagram_draws_the_first_three_modes_unless_told(
        kw, drawn):
    assert inspect.signature(plots.plot_dispersion).parameters[
        'n_modes'].default is None
    fig, ax = plots.plot_dispersion(_dispersion(10), **kw)
    try:
        assert [line.get_label() for line in ax.lines
                if not line.get_label().startswith('_')] == drawn
        # The caption says how many of the record's modes are drawn, and
        # nothing when all of them are.
        assert ax.get_title() == ('Modal dispersion' if len(drawn) == 10
                                  else f'Modal dispersion ({len(drawn)} of '
                                       f'10 modes)')
    finally:
        plt.close(fig)


def _cut(kind):
    """A 1-D range cut of a dB quantity, ascending with range."""
    data = np.array([4.18, 10.0, 15.82, 20.0])
    if kind == 'pressure':
        return Field(data=data, coords={'range': _RANGE})
    return Field(data=data, coords={'range': _RANGE},
                 kind=kind, unit='dB')


def _ylim_direction(ax):
    """``'down'`` when the y axis increases downward, else ``'up'``."""
    lo, hi = ax.get_ylim()
    return 'down' if lo > hi else 'up'


@pytest.mark.parametrize("kind, expected", [
    ('pressure', 'down'),            # TL: a loss, so the loud end is the top
    ('signal_excess', 'up'),         # a level: more is more
    # OASES writes -10*log10 E[|p_scat|^2] (oassun26.f:633-637, :853-857), so
    # reverberation is a LOSS like TL and its axis runs the same way.
    ('reverberation', 'down'),
])
def test_dB_cut_points_the_same_way_through_either_entry_point(kind, expected):
    """``compare`` keyed the flip on ``value == 'dB'`` and ``plot_field`` on the
    quantity, so every dB view except TL came out vertically mirrored between
    the two — and the tick labels stayed truthful, so nothing looked wrong.

    Direction follows the quantity, not the entry point: a loss reads downward
    through both doors, a level upward through both."""
    field = _cut(kind)
    _, ax_single = plot_field(field, value='dB')
    _, ax_overlay = compare([field], labels=['a'], value='dB')
    assert _ylim_direction(ax_single) == expected
    assert _ylim_direction(ax_overlay) == expected


def test_a_real_tl_grid_and_a_complex_one_agree():
    """TL reaches the plotters two ways — a real dB grid from RAM, complex
    pressure from Kraken — and both are transmission loss."""
    real_tl = Field(data=np.array([40.0, 60.0, 80.0, 100.0]),
                    coords={'range': _RANGE},
                    kind='pressure', unit='dB')
    complex_tl = Field(data=np.array([1e-2, 1e-3, 1e-4, 1e-5]) * (1 + 0j),
                       coords={'range': _RANGE})
    for field in (real_tl, complex_tl):
        _, ax = plot_field(field, value='dB')
        assert _ylim_direction(ax) == 'down'
        _, ax = compare([field], labels=['a'], value='dB')
        assert _ylim_direction(ax) == 'down'


def test_a_depth_cut_inverts_for_every_quantity():
    """Depth on Y is the oceanographic convention and has nothing to do with
    which way the quantity reads."""
    field = Field(data=np.array([1.0, 2.0, 3.0]), coords={'depth': _DEPTH},
                  kind='signal_excess', unit='dB')
    _, ax = compare([field], labels=['a'], value='dB')
    assert _ylim_direction(ax) == 'down'
    assert ax.get_ylabel() == 'Depth (m)'


def _panel(fig_axes):
    fig, axes = fig_axes
    return axes[0, 0].collections[0]


@pytest.mark.parametrize("value", ['dB', 'level', 'magnitude', 'phase',
                                   'real', 'imag'])
def test_one_field_renders_identically_alone_and_in_a_panel(value):
    """``compare_models`` computed one figure-level colormap and colour range
    and pushed them into every panel, overriding the per-value defaults
    ``plot_field`` applies."""
    field = _grid()
    _, ax = plot_field(field, value=value)
    alone = ax.collections[0]
    tiled = _panel(compare_models([field], value=value))
    assert tiled.get_cmap().name == alone.get_cmap().name
    assert np.allclose(tiled.get_clim(), alone.get_clim())


def test_phase_keeps_its_cyclic_colormap_in_a_panel():
    """-π and +π are the same phase. On a non-cyclic map they land at opposite
    ends of the scale and the wrap reads as a real discontinuity."""
    mesh = _panel(compare_models([_grid()], value='phase'))
    assert mesh.get_cmap().name == 'twilight'
    assert np.allclose(mesh.get_clim(), (-np.pi, np.pi))


def test_a_quiet_response_is_not_stretched_to_a_symmetric_scale():
    """``level`` is a level, not a signed quantity: a -80..-20 dB response
    forced out to ±80 occupies half the colormap."""
    mag = 10 ** (np.linspace(-80, -20, 12).reshape(3, 4) / 20)
    field = Field(data=mag * np.exp(1j * 0.1),
                  coords={'depth': _DEPTH, 'range': _RANGE})
    lo, hi = _panel(compare_models([field], value='level')).get_clim()
    assert (lo, hi) == pytest.approx((-80.0, -20.0))


def test_a_signed_view_takes_a_symmetric_scale():
    """Zero has to keep the diverging map's neutral colour."""
    lo, hi = _panel(compare_models([_grid()], value='real')).get_clim()
    assert lo == pytest.approx(-hi)


def test_panels_share_one_pooled_scale():
    """The reason the figure-level limits exist at all: left to autoscale, two
    fields differing by 100x would render identically under one colorbar."""
    loud, quiet = _grid(), _grid()
    quiet = Field(data=quiet.data * 0.01,
                  coords={'depth': _DEPTH, 'range': _RANGE})
    fig, axes = compare_models([loud, quiet], value='magnitude')
    first = axes[0, 0].collections[0].get_clim()
    second = axes[0, 1].collections[0].get_clim()
    assert first == second
    assert first[1] == pytest.approx(float(np.max(np.abs(loud.data))))


@pytest.mark.parametrize("value, expected", [
    ('dB', 'TL (dB)'),
    ('level', '|H| (dB)'),
    ('magnitude', '|p| (Pa)'),
    ('phase', 'Phase (rad)'),
    ('real', 'Re(p) (Pa)'),
    ('imag', 'Im(p) (Pa)'),
])
def test_the_shared_colorbar_names_the_quantity(value, expected):
    """The colorbar carried the raw ``value`` string for every non-dB view, so
    a phase panel was labelled 'phase' where plot_field writes 'Phase (rad)'."""
    fig, axes = compare_models([_grid()], value=value)
    panels = list(axes.ravel())
    labels = [a.get_ylabel() for a in fig.axes if a not in panels]
    assert expected in labels


def test_the_magnitude_of_a_received_spectrum_is_captioned_as_one():
    """|X(f)| of a received trace's transform is the received spectrum's
    modulus (Pa·s), captioned with the registry's label, not a pressure's
    |p|; a transfer function's modulus keeps |p|."""
    f = np.linspace(100.0, 1000.0, 10)
    data = 1e-3 * np.exp(1j * f / 100.0)
    spectrum = Field(data=data, coords={'frequency': f}, kind='pressure',
                     unit='Pa·s')
    fig, ax = spectrum.plot(value='magnitude')
    assert ax.get_ylabel() == 'Received spectrum (Pa·s)'
    plt.close(fig)
    fig, ax = Field(data=data, coords={'frequency': f}).plot(
        value='magnitude')
    assert ax.get_ylabel() == '|p| (Pa)'
    plt.close(fig)


def test_the_dB_view_of_a_real_intensity_is_its_level():
    """An active intensity is real, in W/m², its sign the direction of the
    flow; its dB view is its level re 1 pW/m² (the registry's reference),
    as ``.dB`` and ``to_dB()`` give it, drawn as a level that reads up. Its
    default view stays the signed values."""
    coords = {'depth': np.array([10.0, 20.0]),
              'range': np.array([100.0, 200.0, 300.0])}
    flow = Field(data=np.array([[1e-12, -1e-10, 1e-11],
                                [1e-9, 1e-12, 1e-12]]),
                 coords=coords, kind='intensity_radial')
    np.testing.assert_allclose(flow.view('dB'), [[0.0, 20.0, 10.0],
                                                 [30.0, 0.0, 0.0]],
                               atol=1e-9)
    np.testing.assert_array_equal(flow.view('dB'), flow.dB)
    want = 'Radial intensity level (dB re 1 pW/m²)'
    fig, ax = flow.plot(value='dB')
    try:
        assert _colorbar_labels(fig) == [want]
        np.testing.assert_allclose(
            np.ravel(ax.collections[0].get_array()), np.ravel(flow.dB))
    finally:
        plt.close(fig)
    fig, ax = flow.at(depth=20.0).plot(value='dB')
    try:
        assert ax.get_ylabel() == want and not ax.yaxis_inverted()
    finally:
        plt.close(fig)
    fig, ax = flow.plot()
    try:
        assert _colorbar_labels(fig) == ['Radial intensity (W/m²)']
    finally:
        plt.close(fig)
    snapshot = Field(data=np.array([[1e-9, -1e-8, 1e-7], [1e-6, 1e-9, 1e-9]]),
                     coords=coords, kind='velocity_z')
    np.testing.assert_allclose(snapshot.view('dB'), [[0.0, 20.0, 40.0],
                                                     [60.0, 0.0, 0.0]],
                               atol=1e-9)


def _colorbar_labels(fig):
    """The labels of ``fig``'s colorbars."""
    return [im.colorbar.ax.get_ylabel() for a in fig.axes
            for im in a.get_children()
            if getattr(im, 'colorbar', None) is not None]


@pytest.mark.parametrize('kind, unit, value, want', [
    ('velocity_radial', 'm/s', 'magnitude', '|$v_r$| (m/s)'),
    ('velocity_vertical', 'm/s', 'real', 'Re($v_z$) (m/s)'),
    ('velocity_y', 'm/s', 'imag', 'Im($v_y$) (m/s)'),
    ('pressure', 'Pa', 'magnitude', '|p| (Pa)'),
    ('pressure', 'Pa', 'real', 'Re(p) (Pa)'),
])
def test_a_linear_view_names_the_component_it_draws(kind, unit, value, want):
    """The modulus and parts of a complex particle velocity name its
    component (``v_r``, ``v_z`` positive down), not the pressure ``p``."""
    field = Field(data=np.array([1.0 + 1j, 2.0, 3.0 - 1j]) * 1e-6,
                  coords={'range': np.array([100.0, 200.0, 300.0])},
                  kind=kind, unit=unit)
    fig, ax = field.plot(value=value)
    try:
        assert ax.get_ylabel() == want
    finally:
        plt.close(fig)


def test_the_shared_colorbar_names_the_quantity_not_transmission_loss():
    """A dB view is labelled from the field: signal excess is not TL."""
    fig, axes = compare_models([_grid('signal_excess')], value='dB')
    panels = list(axes.ravel())
    labels = [a.get_ylabel() for a in fig.axes if a not in panels]
    assert 'Signal excess (dB)' in labels


def _bathy_grid(lats, lons, depth):
    from uacpy.data import BathyGrid
    return BathyGrid(lats=lats, lons=lons, depths=depth)


def _corner_overview(credits):
    """A transect that starts at the map window's top-left corner: the place
    where the left-aligned title, an 'upper left' legend and the 'A' label
    all used to meet."""
    lats, lons = np.linspace(58.0, 61.0, 40), np.linspace(2.0, 5.0, 50)
    LON, LAT = np.meshgrid(lons, lats)
    depth = 100 + 300 * (LAT - 58) / 3 + 20 * np.sin(LON * 3)
    env = uacpy.Environment(bathymetry=200.0, ssp=1500.0)
    fig, axes = plot_overview(env, _bathy_grid(lats, lons, depth),
                              transect=((61.0, 2.0), (58.0, 5.0)),
                              map_kwargs=dict(basemap=False), title='overview',
                              show_data_credit=credits)
    fig.canvas.draw()
    return fig, axes, fig.canvas.get_renderer()


def _end_labels(ax_map):
    return [t for t in ax_map.texts if t.get_text() in ('A', 'B')]


def test_the_transect_labels_stay_inside_the_map():
    """A label outside the axes lands on the title; both ends stay inside."""
    fig, (ax_map, _, _), r = _corner_overview(['GEBCO 2024 Grid'])
    labels = _end_labels(ax_map)
    assert len(labels) == 2
    for label in labels:
        bb = label.get_window_extent(r)
        assert ax_map.bbox.contains(bb.x0, bb.y0), label.get_text()
        assert ax_map.bbox.contains(bb.x1, bb.y1), label.get_text()
    plt.close(fig)


def test_the_legend_leaves_the_transect_ends_clear():
    """Neither end marker (padded by its own radius) nor end label sits under
    the legend box."""
    fig, (ax_map, _, _), r = _corner_overview(['GEBCO 2024 Grid'])
    legend = ax_map.get_legend().get_window_extent(r).padded(8.0)
    line = next(ln for ln in ax_map.lines if ln.get_label() == 'transect')
    for x, y in ax_map.transData.transform(np.column_stack(line.get_data())):
        assert not legend.contains(x, y), (x, y)
    for label in _end_labels(ax_map):
        assert not legend.overlaps(label.get_window_extent(r)), label.get_text()
    plt.close(fig)


@pytest.mark.parametrize("credits", [
    ['GEBCO 2024 Grid'],
    ['GEBCO 2024 Grid', 'World Ocean Atlas 2023, NOAA NCEI'],
])
def test_the_credit_clears_every_axis_label(credits):
    """The footnote's top sits below the lowest tick or axis label, for one
    credit line and for two."""
    fig, axes, r = _corner_overview(credits)
    credit = next(t for t in fig.texts if t.get_text().startswith('Data:'))
    top = credit.get_window_extent(r).y1
    for ax in fig.axes:
        assert ax.get_tightbbox(r).y0 >= top, ax.get_title()
    plt.close(fig)


@pytest.mark.parametrize('draw, n_panels', [
    (lambda: plot_frf(np.array([10.0, 100.0, 1000.0]),
                      np.array([1.0, 0.5, 0.2], dtype=complex)), 2),
    (lambda: plots.plot_transfer_function(Field(
        data=np.array([1.0, 0.5, 0.2], dtype=complex),
        coords={'frequency': np.array([10.0, 100.0, 1000.0])})), 2),
    (lambda: plots.plot_lsfir_diagnostics(np.eye(3), np.arange(3.0),
                                          np.arange(4.0)), 3),
    (lambda: _overview(), 3),
])
def test_a_multi_panel_plotter_returns_its_axes_as_one_numpy_array(draw,
                                                                    n_panels):
    """One container for one kind of return: the pair and triple plotters
    return a numpy array of Axes, as the grid plotters do, and it unpacks
    into its panels."""
    import matplotlib.axes as maxes
    fig, axes = draw()
    assert isinstance(axes, np.ndarray) and axes.shape == (n_panels,)
    assert all(isinstance(ax, maxes.Axes) for ax in axes)
    first, *_rest = axes
    assert first is axes[0]
    plt.close(fig)


def _overview(**kwargs):
    env = uacpy.Environment(bathymetry=200.0, ssp=1500.0)
    tl = _grid()
    lats, lons = np.linspace(40.0, 41.0, 4), np.linspace(-1.0, 1.0, 5)
    depth = np.full((4, 5), 1000.0)
    return plot_overview(env=env, tl=tl,
                         map_data=_bathy_grid(lats, lons, depth),
                         map_kwargs=dict(basemap=False), **kwargs)


@pytest.mark.parametrize("tl_kwargs, expected", [
    (None, 'TL (dB)'),
    (dict(value='magnitude'), '|p| (Pa)'),
    (dict(value='phase'), 'Phase (rad)'),
])
def test_the_overview_colorbar_follows_tl_kwargs(tl_kwargs, expected):
    """The label was hardcoded 'TL (dB)', so ``tl_kwargs=dict(value='magnitude')``
    captioned linear |p| as a loss in dB."""
    fig, (ax_map, ax_tl, ax_env) = _overview(tl_kwargs=tl_kwargs)
    assert [c.get_ylabel() for c in ax_tl.child_axes] == [expected]


def test_the_overview_tl_bar_follows_show_colorbar():
    """``tl_kwargs={'show_colorbar': False}`` was popped and the inset bar
    drawn anyway; it now drops that bar, and True keeps it."""
    fig, (_ax_map, ax_tl, _ax_env) = _overview(
        tl_kwargs={'show_colorbar': False})
    assert ax_tl.child_axes == []
    assert any(isinstance(c, mcoll.QuadMesh) for c in ax_tl.collections)
    plt.close(fig)
    fig, (_ax_map, ax_tl, _ax_env) = _overview(
        tl_kwargs={'show_colorbar': True})
    assert [c.get_ylabel() for c in ax_tl.child_axes] == ['TL (dB)']
    plt.close(fig)


def test_the_overview_environment_panel_paints_the_water_over_the_tl_range():
    """A range-independent environment carries no range vector of its own, so
    without a ``receiver=`` the environment panel takes its span from the TL
    field it is drawn beside: the water mesh reaches the TL range extent, the
    same limit the panel's x axis is synced to."""
    ranges = np.linspace(100.0, 3000.0, 30)
    tl = Field(data=np.full((4, ranges.size), 60.0),
               coords={'depth': np.linspace(10.0, 190.0, 4), 'range': ranges},
               model='Synth', frequencies=200.0,
               kind='pressure', unit='dB')
    lats, lons = np.linspace(40.0, 41.0, 4), np.linspace(-1.0, 1.0, 5)
    fig, (_ax_map, ax_tl, ax_env) = plot_overview(
        env=uacpy.Environment(bathymetry=200.0, ssp=1500.0), tl=tl,
        map_data=_bathy_grid(lats, lons, np.full((4, 5), 1000.0)),
        map_kwargs=dict(basemap=False))
    water = [c for c in ax_env.collections if isinstance(c, mcoll.QuadMesh)]
    assert water, "the environment panel has no water mesh"
    mesh_xmax = max(float(m.get_coordinates()[..., 0].max()) for m in water)
    assert mesh_xmax >= max(ax_tl.get_xlim()) - 1e-9
    assert mesh_xmax >= 3.0
    plt.close(fig)


def _receiver_points(ax):
    """Every ``(range km, depth m)`` drawn with the receiver marker style."""
    from uacpy.visualization.style import RECEIVER_MARKER_STYLE
    points = []
    for line in ax.lines:
        if (line.get_marker() == RECEIVER_MARKER_STYLE['marker']
                and line.get_markerfacecolor()
                == RECEIVER_MARKER_STYLE['color']):
            points.extend(zip(line.get_xdata(), line.get_ydata()))
    return points


def test_the_overview_marks_receivers_on_the_environment_panel_only():
    """The TL heatmap's cells are the receiver grid, so the overview marks the
    receivers on the environment panel and the source on both."""
    rcv = uacpy.Receiver(depths=_DEPTH, ranges=_RANGE)
    fig, (_ax_map, ax_tl, ax_env) = _overview(
        receiver=rcv, source=uacpy.Source(depths=25.0, frequencies=200.0))
    assert _receiver_points(ax_tl) == []
    assert _receiver_points(ax_env)
    plt.close(fig)


@pytest.mark.parametrize('depth, drawn', [(100.0, True), (100.5, False)])
def test_a_receiver_below_the_seafloor_is_not_marked(depth, drawn):
    """A lattice point deeper than the seafloor at its range sits in the
    seabed; it is left out, and one on the seafloor is kept."""
    from uacpy.visualization.plots.environment import plot_environment
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
    rcv = uacpy.Receiver(depths=[50.0, depth], ranges=[500.0, 1000.0])
    fig, ax = plot_environment(env, receiver=rcv)
    depths = {float(z) for _r, z in _receiver_points(ax)}
    assert 50.0 in depths
    assert (depth in depths) is drawn
    plt.close(fig)


def test_a_range_dependent_seafloor_screens_receivers_at_their_own_range():
    """On a sloping seafloor the screen is the depth at each receiver's
    range: 150 m is water at 2 km (seafloor 200 m) and seabed at 0 km
    (seafloor 100 m)."""
    from uacpy.visualization.plots.environment import plot_environment
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (2000.0, 200.0)],
                            ssp=1500.0)
    rcv = uacpy.Receiver(depths=[150.0], ranges=[0.0, 2000.0])
    fig, ax = plot_environment(env, receiver=rcv)
    assert sorted(_receiver_points(ax)) == [(2.0, 150.0)]
    plt.close(fig)


def test_each_overview_sound_speed_label_stays_beside_its_own_bar():
    """The water and seabed bars are stacked, each under half the
    environment panel tall. A vertical label taller than its bar runs into
    the bar beside it — measured: 'Bottom cp (m/s)' on one line stood 81 px
    against a 71 px bar here, and overlapped its neighbour on a shorter
    panel — so each label must lie within its own bar's height."""
    from uacpy.visualization.plots.environment import (
        BOTTOM_CP_LABEL, WATER_C_LABEL)
    fig, (_ax_map, _ax_tl, ax_env) = _overview()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bars = {c.get_ylabel(): c for c in ax_env.child_axes}
    for label in (WATER_C_LABEL, BOTTOM_CP_LABEL):
        text = bars[label].yaxis.label.get_window_extent(r)
        bar = bars[label].get_window_extent(r)
        assert bar.y0 <= text.y0 and text.y1 <= bar.y1, label
    plt.close(fig)


def _snapshot_field():
    """A (depth, range, time) pulse spreading as 1/r, 100 m × 3 km."""
    depths = np.linspace(0.0, 100.0, 21)
    ranges = np.linspace(100.0, 3000.0, 30)
    times = np.linspace(0.0, 2.5, 120)
    D, R, T = np.meshgrid(depths, ranges, times, indexing='ij')
    data = np.exp(-((T - R / 1500.0) / 0.02) ** 2) / R
    return Field(data=data, coords={'depth': depths, 'range': ranges,
                                    'time': times},
                 model='Synth', source_depths=np.array([50.0]), unit='Pa')


@pytest.mark.parametrize('name', ['plot_band_levels', 'plot_sync_metric',
                                  'plot_subcarriers',
                                  'plot_weighting', 'plot_source_level',
                                  'plot_coherence', 'plot_time_snapshots'])
def test_a_plotter_keeps_its_labels_on_its_own_canvas(name):
    """On its default figsize, a plotter that owns its figure lays it out:
    measured before the layout pass, ``plot_band_levels`` dropped its whole x
    label 27 px below the canvas, ``plot_sync_metric`` and
    ``plot_subcarriers`` 5 px, three others 2 px, and the snapshot montage's
    colorbar label ran 5 px past the right edge."""
    rng = np.random.default_rng(0)
    centres = 10.0 ** (np.arange(10, 44) / 10.0)
    f = np.logspace(1, 4, 200)
    calls = {
        'plot_band_levels': lambda: uacpy.plot.plot_band_levels(
            centres, 60.0 + rng.uniform(0, 30, centres.size),
            **_decidecade_edges(centres)),
        'plot_sync_metric': lambda: uacpy.plot.plot_sync_metric(
            rng.uniform(0, 1, 4000), threshold=0.5),
        'plot_subcarriers': lambda: uacpy.plot.plot_subcarriers(
            uacpy.comms.subcarrier_response([1.0, 0.5, -0.3], 64)),
        'plot_weighting': lambda: uacpy.plot.plot_weighting(
            f, uacpy.noise.auditory_weighting(f, 'HF'), label='HF'),
        'plot_source_level': lambda: uacpy.plot.plot_source_level(
            centres, 150.0 + rng.uniform(0, 20, centres.size)),
        'plot_coherence': lambda: uacpy.plot.plot_coherence(
            f, 0.9 + 0.1 * rng.uniform(0, 1, f.size)),
        'plot_time_snapshots': lambda: uacpy.plot.plot_time_snapshots(
            _snapshot_field(), [0.5, 1.0, 1.5]),
    }
    fig, _ = calls[name]()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            box = ax.get_tightbbox(renderer)
            assert box.x0 >= -0.5 and box.y0 >= -0.5, (name, box)
            assert box.x1 <= fig.bbox.width + 0.5, (name, box)
            assert box.y1 <= fig.bbox.height + 0.5, (name, box)
    finally:
        plt.close(fig)


def test_the_overview_sound_speed_ticks_read_at_their_labels_size():
    """The stacked cp bars printed their ticks at 'xx-small' (about 5.8 pt
    at a 10 pt base), smaller than their own labels and hard to read at
    screen resolution; they print at the labels' 'x-small'."""
    from uacpy.visualization.plots.environment import (
        BOTTOM_CP_LABEL, WATER_C_LABEL)
    env = uacpy.Environment(bathymetry=[(0, 100), (5000, 150)], ssp=1500.0,
                            bottom=1650.0)
    fig, ax = env.plot()
    try:
        fig.canvas.draw()
        bars = {c.get_ylabel(): c for c in ax.child_axes}
        for label in (WATER_C_LABEL, BOTTOM_CP_LABEL):
            bar = bars[label]
            ticks = [t for t in bar.get_yticklabels() if t.get_text()]
            assert ticks
            assert {t.get_fontsize() for t in ticks} == {
                bar.yaxis.label.get_fontsize()}, label
    finally:
        plt.close(fig)


def test_a_panel_grid_warning_points_at_the_caller():
    """``typed_plot_error`` wraps every plotter, so a plotter's own
    ``stacklevel`` lands on the decorator: the user was told to fix a call and
    handed a line in uacpy's _common.py, and a ``-W`` filter keyed on their own
    module never matched."""
    other = Field(data=_grid().data,
                  coords={'depth': _DEPTH, 'range': _RANGE + 1.0})
    with pytest.warns(UserWarning, match='is not on') as record:
        compare_models([_grid(), other])
    assert Path(record[0].filename).name == Path(__file__).name


def test_an_offscreen_psd_warning_points_at_the_caller():
    """Same offset, one frame deeper: the warning is raised by a helper the
    plotter calls."""
    frequencies = np.array([0.0, 10.0, 100.0, 1000.0])
    with pytest.warns(UserWarning, match='outside the plotted y range') as rec:
        plot_psd(frequencies, np.full(4, 1e-30), ymin=0.0, ymax=150.0)
    assert Path(rec[0].filename).name == Path(__file__).name


def test_a_sub_hertz_band_keeps_an_ascending_frequency_axis():
    """The low end is clamped to 1 Hz because a log axis cannot render DC. A
    record whose whole band sits below 1 Hz got lo > hi from that clamp, and
    the axis silently reversed."""
    lo, hi = _log_freq_xlim(np.array([0.0, 0.1, 0.2, 0.5]))
    assert 0 < lo < hi

    _, ax = plot_psd(np.array([0.0, 0.1, 0.2, 0.5]), np.full(4, 1.0))
    left, right = ax.get_xlim()
    assert left < right


@pytest.mark.parametrize('freq_scale, draws_dc', [('log', False),
                                                  ('linear', True)])
def test_the_dc_bin_is_drawn_only_on_a_linear_axis(freq_scale, draws_dc):
    """On a log axis the 0 Hz bin was clipped to the axis edge and drew a
    flat segment to the first positive bin."""
    f = np.array([0.0, 7.8125, 15.625, 31.25])
    _, ax = plot_psd(f, np.array([1e-20, 1.0, 1.0, 1.0]),
                     freq_scale=freq_scale)
    x = ax.lines[0].get_xdata()
    assert (0.0 in x) == draws_dc
    assert x[-1] == 31.25


def test_an_ordinary_band_starts_at_one_hertz():
    assert _log_freq_xlim(np.array([0.0, 10.0, 100.0])) == (1.0, 100.0)


def _flat_spectrogram(level_dB, n_f=6, n_t=5, f_lo=1.0, f_hi=500.0):
    """``(frequencies, times, Sxx)`` whose every cell sits at ``level_dB``
    re 1 µPa²/Hz, so the whole record is on one side of a colour window."""
    power = (10.0 ** (level_dB / 10.0)) * REFERENCE_PRESSURE_WATER ** 2
    return (np.linspace(f_lo, f_hi, n_f), np.linspace(0.0, 10.0, n_t),
            np.full((n_f, n_t), power))


def test_a_sub_hertz_spectrogram_keeps_an_ascending_frequency_axis():
    """``plot_spectrogram``'s ``freq_min=1`` default lands above the whole band of
    a record below 1 Hz, which reverses the y axis and puts the record outside
    its own window. Such a band starts at its first positive bin instead."""
    frequencies = np.linspace(0.01, 0.5, 8)
    fig, ax = plot_spectrogram(frequencies, np.linspace(0.0, 600.0, 5),
                               np.full((8, 5), 1e-12))
    lo, hi = ax.get_ylim()
    assert 0 < lo < hi
    assert not ax.yaxis_inverted()
    assert (lo, hi) == pytest.approx((frequencies[0], frequencies[-1]))
    plt.close(fig)


def test_a_spectrogram_band_above_one_hertz_starts_at_the_clamp():
    """The clamp holds wherever the band can take it, so an ordinary panel
    keeps the published ``freq_min=1`` window."""
    fig, ax = plot_spectrogram(np.linspace(0.0, 2000.0, 8),
                               np.linspace(0.0, 600.0, 5),
                               np.full((8, 5), 1e-12), freq_max=800.0)
    assert ax.get_ylim() == pytest.approx((1.0, 800.0))
    plt.close(fig)


@pytest.mark.parametrize("top, expected_lo", [
    (1.0, 0.25),            # top == clamp: the window would be empty
    (1.0 + 1e-9, 1.0),      # top above the clamp by the smallest step measured
])
def test_the_frequency_clamp_applies_only_above_the_high_limit(top, expected_lo):
    """Both sides of the clamp boundary: at ``hi == clamp`` the clamped window
    has zero height, so the record's own first positive bin is the low end."""
    frequencies = np.array([0.0, 0.25, 0.5, top])
    assert _clamped_freq_limits(frequencies, 1.0, top)[0] == pytest.approx(expected_lo)


def test_a_spectrogram_outside_the_pinned_colour_window_says_it_is_flat():
    """A colour window pinned at 0-200 dB maps a record wholly above or below
    it to one end of the colormap in every cell — a flat image that reads as
    a valid featureless record."""
    for plotter, caller in ((plot_spectrogram, "plot_spectrogram"),
                            (plot_constant_q_spectrogram,
                             "plot_constant_q_spectrogram")):
        for level_dB in (240.0, -80.0):
            with pytest.warns(UserWarning,
                              match=f"{caller}: every sample.*colour window"):
                fig, _ = plotter(*_flat_spectrogram(level_dB), vmin=0.0,
                                 vmax=200.0)
            plt.close(fig)


def test_the_scalogram_defaults_to_a_perceptual_colormap():
    import uacpy.plot as up
    f = np.array([10.0, 20.0, 40.0])
    fig, ax = up.plot_cwt(f, np.ones((3, 8)), 100.0)
    assert ax.collections[0].get_cmap().name == "viridis"
    plt.close(fig)


def test_the_wigner_ville_is_drawn_signed_about_zero():
    """The distribution is signed (Mallat §4.5.2: its interference terms
    oscillate through negative values), so it takes the signed linear map
    with limits ±max|W|: zero at the map's centre. A two-tone record's
    cross-term holds both extremes, so free limits would draw its positive
    lobe as the brightest energy. A user's cmap and limits pass through."""
    import uacpy.plot as up
    from uacpy.visualization.style import LINEAR_VIEW_COLORMAP
    fs = 8000.0
    t = np.arange(512) / fs
    x = np.cos(2 * np.pi * 800.0 * t) + np.cos(2 * np.pi * 2000.0 * t)
    wvd = uacpy.acoustic_signal.wigner_ville(x, fs)
    W = np.real(wvd.distribution)
    assert W.min() < -0.5 * W.max()            # a signed fixture
    vabs = np.max(np.abs(W))
    fig, ax = wvd.plot()
    try:
        mesh = ax.collections[0]
        assert mesh.get_cmap().name == LINEAR_VIEW_COLORMAP
        np.testing.assert_allclose(mesh.get_clim(), (-vabs, vabs))
    finally:
        plt.close(fig)
    fig, ax = up.plot_wigner_ville(wvd, cmap='magma', vmin=0.0, vmax=1.0)
    try:
        assert ax.collections[0].get_cmap().name == 'magma'
        assert ax.collections[0].get_clim() == (0.0, 1.0)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("plotter", ["plot_constant_q_spectrogram",
                                     "plot_cwt"])
def test_a_log_frequency_ladder_is_drawn_on_cells_centred_on_its_rows(
        plotter):
    """The constant-Q and CWT rows sit on a log frequency axis, so their
    cell edges are the geometric midpoints of the ladder (each row centred
    on its frequency there), as plot_absorption draws its rows; the
    linear midpoints are not."""
    import uacpy.plot as up
    f = np.array([10.0, 20.0, 40.0, 80.0])
    times = np.arange(8) / 100.0
    args = ((f, times, np.ones((4, 8))) if plotter != "plot_cwt"
            else (f, np.ones((4, 8)), 100.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, ax = getattr(up, plotter)(*args)
    y_edges = np.unique(ax.collections[0].get_coordinates()[:, 0, 1])
    np.testing.assert_allclose(
        y_edges, [10.0 / np.sqrt(2.0), np.sqrt(200.0), np.sqrt(800.0),
                  np.sqrt(3200.0), 80.0 * np.sqrt(2.0)])
    plt.close(fig)


@pytest.mark.parametrize("plotter", ["plot_spectrogram",
                                     "plot_constant_q_spectrogram"])
@pytest.mark.parametrize("given, window", [
    ({}, (180.0, 240.0)),
    ({"dynamic_range_dB": 30.0}, (210.0, 240.0)),
    ({"vmin": 100.0, "vmax": 250.0}, (100.0, 250.0))])
def test_the_default_colour_window_follows_the_record(plotter, given, window):
    """A fixed 0-200 dB window put a 40-120 dB record in a quarter of the
    scale; by default the window is the panel's peak and 60 dB below it,
    on a perceptual colormap."""
    import uacpy.plot as up
    f, t, S = _flat_spectrogram(240.0)
    S = np.array(S, dtype=float)
    S[0, 0] *= 10 ** (-12.0)            # one cell 120 dB down, below the window
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, ax = getattr(up, plotter)(f, t, S, **given)
    mesh = (ax.images or ax.collections)[0]
    assert mesh.get_clim() == pytest.approx(window)
    assert mesh.get_cmap().name == "viridis"
    plt.close(fig)


@pytest.mark.parametrize("level_dB", [0.0, 200.0])
def test_a_spectrogram_on_the_colour_window_edge_is_not_flagged(level_dB):
    """Both edges of the window are inside it — the warning fires only when
    every sample is strictly outside, or an ordinary panel trains the reader
    to ignore it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig, _ = plot_spectrogram(*_flat_spectrogram(level_dB))
        plt.close(fig)


@pytest.mark.parametrize("kwargs, expected", [
    ({}, (1.0, 500.0)),                        # the published default
    ({'freq_min': None}, (0.0, 500.0)),            # low end from the record
    ({'freq_max': None}, (1.0, 500.0)),            # high end from the record
    ({'freq_min': None, 'freq_max': None}, (0.0, 500.0)),
    ({'freq_min': None, 'freq_max': 300.0}, (0.0, 300.0)),
    ({'freq_min': 50.0, 'freq_max': None}, (50.0, 500.0)),
])
def test_either_frequency_limit_takes_the_records_own_end_when_none(kwargs,
                                                                    expected):
    """``freq_min`` and ``freq_max`` are symmetric: ``None`` on either takes the
    record's own first / last bin. ``freq_max=None`` is the documented spelling and
    ``freq_min=None`` is its mirror — reaching the clamp comparison with ``None``
    raises a bare ``TypeError``, which ``typed_plot_error`` does not catch."""
    frequencies = np.linspace(0.0, 500.0, 24)
    fig, ax = plot_spectrogram(frequencies, np.linspace(0.0, 10.0, 12),
                               np.full((24, 12), 1e-12), **kwargs)
    assert ax.get_ylim() == pytest.approx(expected)
    assert not ax.yaxis_inverted()
    plt.close(fig)


def test_a_keyword_matplotlib_rejects_is_a_configuration_error():
    """A misspelt keyword forwarded to matplotlib surfaced as
    ``AttributeError: QuadMesh.set() got an unexpected keyword argument``;
    it is the caller's keyword, so it is typed and named. Any other
    AttributeError is a defect and still propagates as itself."""
    from uacpy.visualization.plots._figure import typed_plot_error
    with pytest.raises(ConfigurationError, match="totally_bogus"):
        plot_spectrogram(*_flat_spectrogram(140.0), totally_bogus=3)

    @typed_plot_error
    def broken():
        return None.missing

    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        broken()


class TestAnUnknownPlotKeywordNamesThePlottersOwn:
    """A keyword neither the plotter nor matplotlib takes is refused with
    the plotter's own keywords listed and, when one is close, named: the
    matplotlib message alone (``QuadMesh.set() got an unexpected keyword
    argument 'colorbar'``) says nothing of ``show_colorbar=``."""

    @pytest.mark.parametrize('draw, who', [
        (lambda field, **kw: field.plot(**kw), 'Field.plot'),
        (lambda field, **kw: plot_field(field, **kw), 'plot_field'),
    ])
    def test_a_near_miss_names_the_keyword_meant(self, tl_field, draw, who):
        with pytest.raises(ConfigurationError, match="'colorbar'") as info:
            draw(tl_field, colorbar=False)
        text = str(info.value)
        assert text.startswith(f'{who}:')
        assert "'show_colorbar'" in text
        # Every keyword of plot_field the heatmap takes: all but the line
        # cut's label= and the stacked view's two.
        own = [name for name in inspect.signature(plot_field).parameters
               if name not in ('field', 'mpl_kw', 'label', 'stack_offset',
                               'normalize')]
        assert [f'{name}=' in text for name in own] == [True] * len(own)
        assert plt.get_fignums() == []

    def test_a_keyword_near_none_of_them_gets_the_list_and_no_guess(
            self, tl_field):
        with pytest.raises(ConfigurationError, match="'xlim'") as info:
            tl_field.plot(xlim=(0, 2))
        assert 'show_colorbar=' in str(info.value)
        assert 'Did you mean' not in str(info.value)

    def test_the_line_cut_lists_them_too(self, tl_field):
        with pytest.raises(ConfigurationError, match="'colour'") as info:
            tl_field.at(depth=50.0).plot(colour='r')
        assert 'label=' in str(info.value)

    def test_the_keywords_named_are_the_ones_the_view_drawn_takes(
            self, tl_field):
        """A line cut refuses ``show_colorbar=``, so a near miss of it on a
        cut is not answered with it, and the list holds the cut's keywords
        alone; the heatmap's list leaves out the line's ``label=``."""
        with pytest.raises(ConfigurationError, match="'colorbar'") as info:
            tl_field.at(depth=50.0).plot(colorbar=False)
        text = str(info.value)
        assert 'show_colorbar' not in text and 'vmin=' not in text
        assert 'label=' in text and 'title=' in text
        with pytest.raises(ConfigurationError, match="'colorbar'") as info:
            tl_field.plot(colorbar=False)
        text = str(info.value)
        assert "'show_colorbar'" in text and 'label=' not in text

    def test_a_source_depth_grid_lists_the_keywords_of_its_panels(self):
        depths, ranges = np.linspace(5, 95, 6), np.linspace(100, 5000, 8)
        field = Field(
            data=np.full((2, 6, 8), 60.0),
            coords={'source_depth': np.array([10.0, 20.0]), 'depth': depths,
                    'range': ranges},
            model='Synth', frequencies=100.0)
        with pytest.raises(ConfigurationError, match="'colorbar'") as info:
            field.plot(colorbar=False)
        text = str(info.value)
        assert "'show_colorbar'" in text
        assert 'ncols=' in text and 'contours=' in text

    def test_a_keyword_matplotlib_takes_reaches_the_artist(self, tl_field):
        fig, ax = tl_field.plot(alpha=0.5, rasterized=True)
        mesh = next(c for c in ax.collections
                    if isinstance(c, mcoll.QuadMesh))
        assert mesh.get_alpha() == 0.5
        assert mesh.get_rasterized()
        fig, ax = tl_field.at(depth=50.0).plot(lw=3, show_colorbar=None)
        assert ax.lines[0].get_linewidth() == 3


def _loss_field(levels, *, depth_max=95.0, **kw):
    """A synthetic TL map (real dB, kind pressure) over ``(depth, range)``
    at 200 Hz from a source at 25 m, unless ``kw`` says otherwise."""
    levels = np.asarray(levels, dtype=float)
    kw.setdefault('frequencies', 200.0)
    kw.setdefault('source_depths', np.array([25.0]))
    return Field(data=levels,
                 coords={'depth': np.linspace(5.0, depth_max, levels.shape[0]),
                         'range': np.linspace(100.0, 5000.0, levels.shape[1])},
                 model='Synth', **kw)


def _spread(lo, hi, shape=(40, 50)):
    """Levels spread evenly from ``lo`` to ``hi`` dB over a ``shape`` grid."""
    return np.linspace(lo, hi, shape[0] * shape[1]).reshape(shape)


def _value_clim(ax):
    return _fields._value_mesh(ax).get_clim()


class TestALossMapFitsItsColourLimitsToTheLevelsDrawn:
    """A TL map's colour limits are the 1st and 99th percentiles of the
    levels it draws, rounded outward to a multiple of 10 dB: a shallow-water
    map over 33-77 dB takes 30-80, not half of a fixed 20-120 window."""

    def test_the_limits_are_the_robust_span_rounded_outward(self):
        fig, ax = _loss_field(_spread(33.0, 77.0)).plot()
        assert _value_clim(ax) == (30.0, 80.0)
        assert _fields._value_mesh(ax).get_cmap().name == 'jet_r'

    def test_a_few_nulls_and_one_hot_cell_do_not_set_the_limits(self):
        levels = _spread(33.0, 77.0)
        levels[0, 0] = 2.0              # one cell beside the source
        levels[-1, -5:] = 140.0         # five cells of one deep null
        fig, ax = _loss_field(levels).plot()
        assert _value_clim(ax) == (30.0, 80.0)
        # Past the limits a level takes the end colour, the bar an arrow.
        assert _colorbars(fig)[0].extend == 'both'

    def test_no_energy_cells_take_no_part(self):
        levels = _spread(33.0, 77.0)
        levels[:8, :] = 600.0           # a fifth of the map no beam reached
        fig, ax = _loss_field(levels).plot()
        assert _value_clim(ax) == (40.0, 80.0)

    def test_a_constant_map_gets_a_window_one_step_wide(self):
        fig, ax = _loss_field(np.full((6, 8), 60.0)).plot()
        lo, hi = _value_clim(ax)
        assert lo <= 60.0 <= hi and hi - lo == 10.0

    def test_cells_under_the_seabed_fill_take_no_part(self, env):
        """Receivers to 150 m in 100 m of water: the levels in the sediment
        are covered by the seabed fill, and counted only when it is drawn
        as a line."""
        levels = _spread(33.0, 77.0, (29, 50))
        field = _loss_field(np.vstack([levels, np.full((16, 50), 150.0)]),
                            depth_max=150.0)
        assert field.coords['depth'][28] < 100.0 < field.coords['depth'][29]
        fig, ax = field.plot(env=env)
        assert _value_clim(ax) == (30.0, 80.0)
        fig, ax = field.plot(env=env, seabed='line')
        assert _value_clim(ax) == (30.0, 150.0)

    @pytest.mark.parametrize('limits, expected', [
        (dict(vmin=40.0, vmax=90.0), (40.0, 90.0)),
        (dict(clim=(40.0, 90.0)), (40.0, 90.0)),
        (dict(vmin=45.0), (45.0, 80.0)),
        (dict(vmax=95.0), (30.0, 95.0)),
    ])
    def test_the_callers_limits_win(self, limits, expected):
        fig, ax = _loss_field(_spread(33.0, 77.0)).plot(**limits)
        assert _value_clim(ax) == expected

    def test_clim_beside_vmin_is_refused(self):
        with pytest.raises(ConfigurationError, match='clim='):
            _loss_field(_spread(33.0, 77.0)).plot(clim=(40.0, 90.0),
                                                  vmin=30.0)
        assert plt.get_fignums() == []


class TestAPinnedColourLimitStaysWhereTheCallerPutIt:
    """With one limit given and the other fitted, the given one is the
    caller's own, and the fitted end lies one 10 dB step beyond it at
    least: the scale is never reversed, and never a sliver. The map spans
    33-77 dB and fits 30-80 dB on its own."""

    _PINS = [
        (dict(vmin=45.0), (45.0, 80.0)),        # inside the levels
        (dict(vmin=75.0), (75.0, 90.0)),        # half a step under the fit
        (dict(vmin=79.5), (79.5, 90.0)),        # just under the fitted limit
        (dict(vmin=80.0), (80.0, 90.0)),        # on the fitted upper limit
        (dict(vmin=90.0), (90.0, 100.0)),       # past every level
        (dict(vmax=60.0), (30.0, 60.0)),        # inside the levels
        (dict(vmax=30.5), (20.0, 30.5)),        # just over the fitted limit
        (dict(vmax=30.0), (20.0, 30.0)),        # on the fitted lower limit
        (dict(vmax=20.0), (10.0, 20.0)),        # under every level
        (dict(vmax=25.0), (10.0, 25.0)),        # between two steps
    ]

    @pytest.mark.parametrize('pin, expected', _PINS)
    def test_on_one_map(self, pin, expected):
        fig, ax = _loss_field(_spread(33.0, 77.0)).plot(**pin)
        assert _value_clim(ax) == expected
        fig.canvas.draw()
        assert _value_clim(ax) == expected

    @pytest.mark.parametrize('pin, expected', _PINS)
    def test_on_a_comparison(self, pin, expected):
        fig, axes = compare_models(
            [_loss_field(_spread(33.0, 77.0)),
             _loss_field(_spread(40.0, 70.0))], labels=['a', 'b'], **pin)
        assert [_value_clim(ax) for ax in axes.ravel()] == [expected] * 2

    @pytest.mark.parametrize('pin, expected', [
        (dict(vmin=90.0), (90.0, 100.0)), (dict(vmax=20.0), (10.0, 20.0))])
    def test_on_source_depth_panels(self, pin, expected):
        data = np.stack([_spread(33.0, 77.0, (12, 20)),
                         _spread(40.0, 70.0, (12, 20))])
        field = Field(
            data=data,
            coords={'source_depth': np.array([10.0, 60.0]),
                    'depth': np.linspace(5.0, 95.0, 12),
                    'range': np.linspace(100.0, 5000.0, 20)},
            model='Synth', frequencies=200.0)
        fig, axes = field.plot(**pin)
        assert [_value_clim(ax) for ax in axes.ravel()[:2]] == [expected] * 2


class TestLossPanelsComparedShareOneScale:
    """Panels drawn to be compared share the limits fitted to all of them:
    the lowest lower limit and the highest upper limit of the panels."""

    _QUIET = (58.0, 108.0)      # fits 50-110 on its own
    _LOUD = (33.0, 77.0)        # fits 30-80 on its own

    def test_compare_models_pools_the_panels(self):
        fig, axes = compare_models(
            [_loss_field(_spread(*self._LOUD)),
             _loss_field(_spread(*self._QUIET))], labels=['a', 'b'])
        assert [_value_clim(ax) for ax in axes.ravel()] == [(30.0, 110.0)] * 2
        assert len(_colorbars(fig)) == 1

    def test_compare_models_takes_the_callers_limits(self):
        fields = [_loss_field(_spread(*self._LOUD)),
                  _loss_field(_spread(*self._QUIET))]
        fig, axes = compare_models(fields, labels=['a', 'b'],
                                   clim=(20.0, 120.0))
        assert [_value_clim(ax) for ax in axes.ravel()] == [(20.0, 120.0)] * 2

    def test_source_depth_panels_share_one_scale_and_one_bar(self):
        data = np.stack([_spread(*self._LOUD, (12, 20)),
                         _spread(*self._QUIET, (12, 20))])
        field = Field(
            data=data,
            coords={'source_depth': np.array([10.0, 60.0]),
                    'depth': np.linspace(5.0, 95.0, 12),
                    'range': np.linspace(100.0, 5000.0, 20)},
            model='Synth', frequencies=200.0)
        fig, axes = field.plot()
        assert [_value_clim(ax) for ax in axes.ravel()[:2]] == [(30.0, 110.0)] * 2
        assert len(_colorbars(fig)) == 1

    def test_a_shared_colorbar_puts_fitted_panels_on_one_scale(self):
        fig, axes = plt.subplots(1, 2)
        for ax, span in zip(axes, (self._LOUD, self._QUIET)):
            _loss_field(_spread(*span)).plot(ax=ax, show_colorbar=False)
        assert [_value_clim(ax) for ax in axes] == [(30.0, 80.0), (50.0, 110.0)]
        uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')
        assert [_value_clim(ax) for ax in axes] == [(30.0, 110.0)] * 2

    @pytest.mark.parametrize('nothing', [np.nan, 600.0])
    def test_a_panel_with_no_level_does_not_set_the_shared_scale(
            self, nothing):
        """A panel that is all NaN, or all no-energy, has no limits of its
        own: one bar over it and a map takes the map's."""
        fig, axes = plt.subplots(1, 2)
        _loss_field(np.full((40, 50), nothing)).plot(
            ax=axes[0], show_colorbar=False)
        _loss_field(_spread(*self._LOUD)).plot(ax=axes[1],
                                               show_colorbar=False)
        bar = uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')
        assert _value_clim(axes[1]) == (30.0, 80.0)
        assert bar.mappable.get_clim() == (30.0, 80.0)

    def test_compare_models_passes_over_a_panel_with_no_level(self):
        fig, axes = compare_models(
            [_loss_field(np.full((40, 50), np.nan)),
             _loss_field(_spread(*self._LOUD))], labels=['a', 'b'])
        assert [_value_clim(ax) for ax in axes.ravel()] == [(30.0, 80.0)] * 2

    def test_a_shared_colorbar_leaves_the_callers_limits_alone(self):
        fig, axes = plt.subplots(1, 2)
        _loss_field(_spread(*self._LOUD)).plot(
            ax=axes[0], show_colorbar=False, vmin=30.0, vmax=80.0)
        _loss_field(_spread(*self._QUIET)).plot(
            ax=axes[1], show_colorbar=False, vmin=50.0, vmax=110.0)
        with pytest.raises(ConfigurationError, match='one colour scale'):
            uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')


class TestALossMapTitlesItselfFromWhatTheFieldCarries:
    """With no ``title=``, a TL map is titled by the frequency drawn and the
    source depth, the parts the field carries."""

    @pytest.mark.parametrize('carried, title', [
        (dict(), '200 Hz · source 25 m'),
        (dict(frequencies=1500.0), '1.50 kHz · source 25 m'),
        (dict(source_depths=np.array([1000.0])), '200 Hz · source 1000 m'),
        (dict(frequencies=999.6, source_depths=np.array([999.6])),
         '1000 Hz · source 1000 m'),
        (dict(source_depths=None), '200 Hz'),
        (dict(frequencies=None), 'source 25 m'),
        (dict(frequencies=None, source_depths=None), ''),
    ])
    def test_the_title_names_the_frequency_and_the_source(self, carried,
                                                          title):
        fig, ax = _loss_field(_spread(33.0, 77.0), **carried).plot()
        assert ax.get_title() == title

    def test_the_callers_title_wins_and_an_empty_one_draws_none(self):
        field = _loss_field(_spread(33.0, 77.0))
        assert field.plot(title='mine')[1].get_title() == 'mine'
        assert field.plot(title='')[1].get_title() == ''

    def test_a_title_already_on_the_axes_is_left_alone(self):
        fig, ax = plt.subplots()
        ax.set_title('Run A')
        _loss_field(_spread(33.0, 77.0)).plot(ax=ax)
        assert ax.get_title() == 'Run A'

    def test_a_view_with_no_title_of_its_own_clears_the_automatic_one(self):
        """A loss map's automatic title does not stay over a later view of
        another field that has none (its phase); a caller's does."""
        phase = Field(
            data=np.exp(1j * _spread(0.0, 6.0, (6, 8))),
            coords={'depth': np.linspace(5.0, 95.0, 6),
                    'range': np.linspace(100.0, 5000.0, 8)},
            model='Synth', frequencies=400.0,
            source_depths=np.array([25.0]))
        fig, ax = plt.subplots()
        _loss_field(_spread(33.0, 77.0)).plot(ax=ax)
        assert ax.get_title() == '200 Hz · source 25 m'
        phase.plot(ax=ax, value='phase')
        assert ax.get_title() == ''
        ax.set_title('Run A')
        phase.plot(ax=ax, value='phase')
        assert ax.get_title() == 'Run A'

    def test_a_second_map_on_the_axes_replaces_the_automatic_title(self):
        """The title left alone is the caller's: one this plotter drew for
        an earlier map gives way to the next map's, and one the caller set
        over it afterwards does not."""
        fig, ax = plt.subplots()
        _loss_field(_spread(33.0, 77.0)).plot(ax=ax)
        _loss_field(_spread(33.0, 77.0), frequencies=400.0).plot(ax=ax)
        assert ax.get_title() == '400 Hz · source 25 m'
        ax.set_title('Run A')
        _loss_field(_spread(33.0, 77.0)).plot(ax=ax)
        assert ax.get_title() == 'Run A'

    def test_a_band_names_the_frequency_drawn(self):
        """One frequency of a band is named by its own value; a map with
        frequency on an axis names none, and keeps its other pins."""
        freqs = np.array([150.0, 200.0, 250.0])
        data = np.exp(1j * np.linspace(0.0, 9.0, 6 * 8 * 3)).reshape(6, 8, 3)
        band = Field(
            data=data * 1e-3,
            coords={'depth': np.linspace(5.0, 95.0, 6),
                    'range': np.linspace(100.0, 5000.0, 8),
                    'frequency': freqs},
            model='Synth', frequencies=freqs, source_depths=np.array([25.0]))
        assert band.at(frequency=250.0).plot()[1].get_title() == (
            '250 Hz · source 25 m')
        assert band.isel(depth=0).plot()[1].get_title() == (
            'source 25 m · Depth = 5 m')

    def test_a_superposed_total_counts_its_sources(self):
        data = np.exp(1j * np.linspace(0.0, 9.0, 3 * 6 * 8)).reshape(3, 6, 8)
        depths = np.array([10.0, 25.0, 60.0])
        field = Field(
            data=data * 1e-3,
            coords={'source_depth': depths,
                    'depth': np.linspace(5.0, 95.0, 6),
                    'range': np.linspace(100.0, 5000.0, 8)},
            model='Synth', frequencies=200.0, source_depths=depths)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            total = field.superpose()
        assert total.plot()[1].get_title() == '200 Hz · 3 sources'

    def test_a_cut_keeps_its_pinned_caption(self):
        fig, ax = _loss_field(_spread(33.0, 77.0)).isel(depth=0).plot()
        assert ax.get_title() == 'Depth = 5 m'


def test_a_spectrogram_pinned_off_its_own_band_says_the_panel_is_empty():
    """A caller pinning both ends of the y window away from the record gets an
    empty panel that the clamp rule cannot rescue, so it is named."""
    with pytest.warns(UserWarning,
                      match=r"plot_spectrogram: every sample.*plotted y range"):
        fig, _ = plot_spectrogram(*_flat_spectrogram(140.0),
                                  freq_min=800.0, freq_max=900.0)
    plt.close(fig)


def _drawn_colour_distance(fig, ax, frequency, colour):
    """Largest distance (0-255 RGB) from ``colour`` of the pixel rows within
    2 px of ``frequency``, each row read as its median across the panel so a
    vertical grid line does not count."""
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float)
    x0, _, x1, _ = ax.get_window_extent().extents
    row = int(rgb.shape[0] - ax.transData.transform([[1.0, frequency]])[0, 1])
    band = rgb[row - 2:row + 3, int(x0) + 3:int(x1) - 3]
    return float(np.linalg.norm(np.median(band, axis=1) - colour,
                                axis=-1).max())


def test_every_one_row_tonal_shows_on_the_default_spectrogram_figure():
    """A 48 kHz spectrogram has 4097 frequency rows for a few hundred pixel
    rows. Drawn as a mesh, a one-row tonal shows only where a pixel centre
    falls on it (measured: a tonal 43 dB above the noise is absent at 72-150
    dpi, and these five lines sit 0.3 RGB units off the noise colour at 80
    dpi); the antialiased image blends each into its pixel row, 21-25 units
    off."""
    frequencies = np.linspace(0.0, 24000.0, 4097)
    times = np.linspace(0.0, 10.0, 40)
    power = np.full((frequencies.size, times.size), 1e-8)    # 40 dB
    rows = [171, 1280, 2133, 2987, 3840]          # between the y grid lines
    power[rows, :] = 1e-2                                    # 100 dB
    fig, ax = plot_spectrogram(frequencies, times, power)
    fig.set_dpi(80)
    floor = 255.0 * np.asarray(ax.images[0].cmap(0.0)[:3])
    distances = [_drawn_colour_distance(fig, ax, frequencies[r], floor)
                 for r in rows]
    assert min(distances) > 10.0, distances
    plt.close(fig)


def test_a_non_uniform_spectrogram_grid_draws_each_row_on_its_own_frequency():
    """An image spaces its rows evenly, so a spectrogram on an uneven
    frequency axis is drawn as a mesh with each row at its own frequency:
    the bright 160 Hz row is drawn at 160 Hz, not at its index's place."""
    frequencies = np.array([10.0, 20.0, 40.0, 80.0, 160.0, 320.0])
    times = np.linspace(0.0, 10.0, 8)
    power = np.full((frequencies.size, times.size), 1e-8)
    power[4, :] = 1e-2
    fig, ax = plot_spectrogram(frequencies, times, power, freq_min=None)
    floor = 255.0 * np.asarray(ax.collections[0].cmap(0.0)[:3])
    assert _drawn_colour_distance(fig, ax, 160.0, floor) > 100.0
    assert _drawn_colour_distance(fig, ax, 60.0, floor) < 1.0
    plt.close(fig)


def test_plot_absorption_draws_a_carrier_and_computes_nothing():
    """It used to take `frequencies` plus either a `model=` name it branched
    on or a pre-computed array, with a ConfigurationError policing the two.
    Both knobs are gone: evaluation belongs to the `absorption_*` functions,
    so there is one argument and nothing to police."""
    import inspect
    from uacpy.visualization.plots.environment import plot_absorption
    from uacpy.core.absorption import Thorp
    params = inspect.signature(plot_absorption).parameters
    assert 'model' not in params and 'absorption' not in params
    assert 'model_kwargs' not in params
    _fig, ax = plot_absorption(Thorp().table(np.logspace(2, 4, 12)))
    assert ax.get_ylabel() == 'Absorption (dB/km)'
    assert ax.get_xscale() == 'log' and ax.get_yscale() == 'log'


class TestPlotterArrayForms:
    """A plotter draws data and computes nothing: ``plot_absorption`` takes
    an ``AbsorptionCoefficient`` or a bare dB/km array on its axes, and
    refuses a law; ``plot_ssp`` takes an environment, a profile or bare
    sound speeds on ``depths=`` (and ``ranges=``)."""

    F = np.logspace(3, 4, 6)
    Z = np.array([0.0, 50.0, 100.0])

    def test_a_bare_curve_draws_as_its_carrier(self):
        from uacpy.core.absorption import Thorp
        from uacpy.visualization.plots.environment import plot_absorption
        table = Thorp().table(self.F)
        _f, ax = plot_absorption(np.asarray(table.data), frequencies=self.F)
        _f2, ax2 = plot_absorption(table)
        np.testing.assert_array_equal(ax.lines[0].get_xydata(),
                                      ax2.lines[0].get_xydata())
        plt.close('all')

    def test_a_bare_depth_frequency_grid_draws_as_a_heatmap(self):
        from uacpy.core.absorption import FrancoisGarrison
        from uacpy.visualization.plots.environment import plot_absorption
        table = FrancoisGarrison().table(self.F, depths=self.Z)
        _f, ax = plot_absorption(np.asarray(table.data), frequencies=self.F,
                                 depths=self.Z)
        np.testing.assert_array_equal(
            np.asarray(ax.collections[0].get_array()).ravel(),
            np.asarray(table.data).ravel())
        plt.close('all')

    def test_a_heatmap_cell_is_centred_on_its_frequency_on_the_log_axis(self):
        """On the log frequency axis the cell edges are the geometric
        midpoints, the outer two mirrored in log: 1, 10, 50 kHz give
        316 Hz, √10 kHz, √500 kHz, 112 kHz, and the axis starts at the first
        cell's edge (linear midpoints put that edge at -3.5 kHz and the axis
        at 5.5 kHz)."""
        from uacpy.visualization.plots.environment import plot_absorption
        f = np.array([1e3, 1e4, 5e4])
        _f, ax = plot_absorption(np.ones((3, 3)), frequencies=f,
                                 depths=self.Z)
        x_edges = ax.collections[0].get_coordinates()[0, :, 0]
        np.testing.assert_allclose(
            x_edges, [1e3 * np.sqrt(0.1), np.sqrt(1e7), np.sqrt(5e8),
                      5e4 * np.sqrt(5.0)], rtol=1e-12)
        assert ax.get_xlim()[0] == pytest.approx(1e3 * np.sqrt(0.1))
        plt.close('all')

    @pytest.mark.parametrize('kwargs, match', [
        (dict(alpha=np.ones(5)), 'shape'),
        (dict(alpha=np.ones((3, 6))), 'needs depths='),
        (dict(alpha=np.ones((6, 3)), depths=Z), r'\(3, 6\), depth first'),
        (dict(alpha=np.ones(6), frequencies=None), 'needs frequencies=')])
    def test_a_bare_array_off_its_axes_is_refused(self, kwargs, match):
        from uacpy.visualization.plots.environment import plot_absorption
        kwargs = dict(kwargs)
        alpha = kwargs.pop('alpha')
        kwargs.setdefault('frequencies', self.F)
        with pytest.raises(ConfigurationError, match=match):
            plot_absorption(alpha, **kwargs)

    def test_a_law_is_refused(self):
        from uacpy.core.absorption import Thorp
        from uacpy.visualization.plots.environment import plot_absorption
        with pytest.raises(ConfigurationError, match='is a law'):
            plot_absorption(Thorp(), frequencies=self.F)
        with pytest.raises(ConfigurationError, match='holds its own'):
            plot_absorption(Thorp().table(self.F), frequencies=self.F)
        assert not hasattr(Thorp(), 'plot')

    def test_bare_sound_speeds_draw_as_their_profile(self):
        from uacpy.visualization.plots.environment import plot_ssp
        c = np.array([1520.0, 1500.0, 1490.0])
        _f, ax = plot_ssp(c, depths=self.Z)
        _f2, ax2 = plot_ssp(uacpy.SoundSpeedProfile(depths=self.Z,
                                                    sound_speed=c))
        np.testing.assert_array_equal(ax.lines[0].get_xydata(),
                                      ax2.lines[0].get_xydata())
        grid = np.column_stack([c, c + 5.0])
        _f3, ax3 = plot_ssp(grid, depths=self.Z, ranges=[0.0, 5000.0])
        assert len(ax3.lines) == 2
        plt.close('all')

    @pytest.mark.parametrize('kwargs, match', [
        (dict(c=np.ones(3)), 'need depths='),
        (dict(c=np.ones(4), depths=Z), r'are \(3,\)'),
        (dict(c=np.ones((3, 2)), depths=Z), 'needs ranges='),
        (dict(c=np.ones((3, 2)), depths=Z, ranges=[0.0]), r'are \(3, 1\)')])
    def test_bare_sound_speeds_off_their_axes_are_refused(self, kwargs,
                                                          match):
        from uacpy.visualization.plots.environment import plot_ssp
        kwargs = dict(kwargs)
        with pytest.raises(ConfigurationError, match=match):
            plot_ssp(kwargs.pop('c'), **kwargs)

    def test_a_profile_with_axes_is_refused(self):
        from uacpy.visualization.plots.environment import plot_ssp
        with pytest.raises(ConfigurationError, match='holds its own'):
            plot_ssp(uacpy.SoundSpeedProfile(depths=self.Z,
                                             sound_speed=[1500.0] * 3),
                     depths=self.Z)


def test_a_source_depth_heatmap_plots_positive_down_like_depth():
    from uacpy.core.results.field import Field
    from uacpy.visualization.plots.fields import plot_field
    depths = np.array([5.0, 20.0, 50.0])
    ranges = np.linspace(100.0, 5000.0, 12)
    data = np.arange(depths.size * ranges.size,
                     dtype=float).reshape(depths.size, ranges.size)
    inverted = {}
    for axis in ('source_depth', 'depth'):
        _fig, ax = plot_field(Field(data=data,
                                    coords={axis: depths, 'range': ranges}))
        inverted[axis] = ax.yaxis_inverted()
    assert inverted == {'source_depth': True, 'depth': True}


# ─────────────────────────────────────────────────────────────────────────────
# plot_beam_pattern — the .sbp source-directivity table
#
# The orientation tests are the load-bearing ones: the polar axes must place a
# positive angle where the *field* plots put it, because the .sbp angle axis is
# Bellhop's launch declination ``alpha`` and ``alpha > 0`` launches downward.
# ``test_bellhop.py`` pins that engine convention itself; these pin that the
# plot follows it.
# ─────────────────────────────────────────────────────────────────────────────


def _beam_full(half_width=15.0, floor=-30.0):
    """A ±``half_width``° main lobe at 0 dB, ``floor`` dB outside."""
    angles = np.linspace(-180.0, 180.0, 361)
    levels = np.where(np.abs(angles) <= half_width, 0.0, floor)
    return np.column_stack([angles, levels])


def _beam_half():
    """A 0-180° table — support that the forward view clips to a quarter."""
    angles = np.linspace(0.0, 180.0, 181)
    return np.column_stack([angles,
                            np.where(np.abs(angles - 30.0) <= 12.0, 0.0, -35.0)])


# ── the chart is covered to its own edges ────────────────────────────────────

def _rays_to_receiver():
    from uacpy.core.results import Rays
    # Carries a SOURCE as well: the source marker is the highest-z-order
    # artist these plots draw, so a fixture without one cannot detect a
    # legend that sits below it.
    return Rays(
        rays=[{'r': np.linspace(0, 1000, 20),
               'z': np.linspace(10, 90, 20),
               'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}],
        receiver_depths=np.array([50.0]),
        receiver_ranges=np.array([1000.0]),
        source_depths=np.array([10.0]),
        model='Bellhop',
    )


def _fill_extent(ax):
    xs = [np.vstack([pth.vertices for pth in c.get_paths()])[:, 0]
          for c in ax.collections if c.get_paths()]
    return (min(x.min() for x in xs), max(x.max() for x in xs)) if xs else None


def test_the_seafloor_fill_reaches_the_right_spine(env):
    """The fill is anchored on the receiver extent while the x-limit is set
    a margin wider, so the seabed stopped short of the spine and left a bare
    strip under the rays past the receiver — the sliver the anchoring exists
    to avoid. The seabed reaches both spines: the right one past the
    receiver margin, the left one past the half width the source star
    widens the axis by."""
    fig, ax = _rays_to_receiver().plot(env=env)
    lo, hi = _fill_extent(ax)
    x_lo, x_hi = ax.get_xlim()
    assert hi >= x_hi - 1e-9, f"fill stops at {hi:g} km, axis ends at {x_hi:g}"
    assert lo <= x_lo + 1e-9, f"fill starts at {lo:g} km, axis starts at {x_lo:g}"
    plt.close(fig)


def test_the_receiver_margin_keeps_the_marker_on_the_axis(env):
    """The margin the fill is anchored to exists to keep a receiver at the
    maximum range off the spine. Without pinning that, the margin could be
    set to anything — including a value that clips the receiver away — and
    the fill tests would still pass, since they only compare the fill against
    whatever limit the margin produced."""
    fig, ax = _rays_to_receiver().plot(env=env)
    rr_km = 1.0
    assert ax.get_xlim()[1] > rr_km, "the receiver sits on or past the spine"
    plt.close(fig)


def test_the_legend_does_not_cover_the_receiver(env):
    """Raising the legend over the geometry is only half the job: the
    receiver sits at the maximum range, which is where a lower-right legend
    lands, so a fixed corner hides the marker it is meant to explain."""
    # A bottom-mounted receiver: at the maximum range AND near the seabed,
    # which is the corner a lower-right legend occupies.
    from uacpy.core.results import Rays
    # All three bounce classes, so the legend is the size a real eigenray
    # plot gives it — a one-entry key is too small to reach the corner.
    rays = Rays(
        rays=[{'r': np.linspace(0, 1000, 20),
               'z': np.linspace(95, 99, 20), 'launch_angle_deg': float(a),
               'n_top_bounces': top, 'n_bot_bounces': bot}
              for a, top, bot in ((0.0, 0, 0), (1.0, 1, 0), (2.0, 1, 1))],
        receiver_depths=np.array([99.0]),
        receiver_ranges=np.array([1000.0]),
        model='Bellhop')
    fig, ax = rays.plot(env=env)
    fig.canvas.draw()
    legend_box = ax.get_legend().get_window_extent()
    rr, rd = 1.0, 99.0                      # the receiver, in data coords
    x, y = ax.transData.transform((rr, rd))
    assert not (legend_box.x0 <= x <= legend_box.x1
                and legend_box.y0 <= y <= legend_box.y1), \
        "the legend covers the receiver marker"
    plt.close(fig)


def test_the_legend_sits_above_the_geometry(env):
    """Legends default to zorder 5, below this package's own ladder — the
    seabed fill, the seafloor line, the receivers and the source all draw
    over it, so the key ends up underneath the picture it explains."""
    fig, ax = _rays_to_receiver().plot(env=env)
    legend = ax.get_legend()
    assert legend is not None
    over = [type(a).__name__ for a in ax.get_children()
            if hasattr(a, 'get_zorder')
            and a.get_zorder() > legend.get_zorder()]
    assert not over, f"drawn over the legend: {sorted(set(over))}"
    plt.close(fig)


# ── the drawn curve is the table the engine reads ────────────────────────────

def test_a_sparsely_sampled_table_is_drawn_along_its_angles():
    """``interp1`` (misc/interpolation.f90:37-39) reads the table linearly in
    ANGLE, so a two-row 0 dB table is omnidirectional. Handing those two
    samples to a polar axes draws a straight screen chord between them —
    through the origin — which renders an omni source as a deep broadside
    null. The curve has to be sampled along the angle axis instead."""
    omni = np.array([[-90.0, 0.0], [90.0, 0.0]])
    fig, ax = plot_beam_pattern(omni)
    r = np.asarray(ax.lines[0].get_ydata())
    assert r.size > 2, "the pattern was drawn as a chord between two samples"
    np.testing.assert_allclose(r, 0.0, atol=1e-9)
    plt.close(fig)


def test_a_coarse_table_keeps_its_corners_when_densified():
    """The previous check used a 1-degree table, which comes back byte
    identical — it never exercised the resampling at all. A coarse table with
    a real corner does: every tabulated node must keep its own level, and the
    inserted points must interpolate linearly between them rather than round
    the corner off."""
    table = np.array([[-90.0, -30.0], [-20.0, 0.0],
                      [20.0, 0.0], [90.0, -30.0]])
    fig, ax = plot_beam_pattern(table)
    theta = np.degrees(np.asarray(ax.lines[0].get_xdata()))
    level = np.asarray(ax.lines[0].get_ydata())
    assert theta.size > table.shape[0], "a coarse table was not resampled"
    for angle, expected in table:
        assert level[np.argmin(np.abs(theta - angle))] == pytest.approx(
            expected), f"node {angle}deg lost its level"
    # Between nodes the curve must follow the engine, which interpolates the
    # table AFTER converting it to amplitude (``10**(dB/20)``,
    # misc/beampattern.f90:59; Bellhop does it inline at
    # bellhop.f90:267-274). Interpolating in dB instead bows the flank the
    # wrong way — 14.7 dB out at worst on a 0/-35 dB segment.
    mid = level[np.argmin(np.abs(theta - (-55.0)))]
    amp = 0.5 * (10 ** (-30.0 / 20.0) + 10 ** (0.0 / 20.0))
    assert mid == pytest.approx(20.0 * np.log10(amp), abs=0.05)
    plt.close(fig)


def test_both_renderings_draw_the_same_curve():
    """Whichever axes it is drawn on, the reader is looking at one pattern.
    The interpolation is the engine's reading of the table, so it belongs to
    the curve rather than to either axes: applied to one branch only, the two
    views disagreed by more than 11 dB between the tabulated angles."""
    table = np.array([[-90.0, -30.0], [-20.0, 0.0], [20.0, 0.0], [90.0, -30.0]])
    fig_p, ax_p = plot_beam_pattern(table)
    fig_c, ax_c = plot_beam_pattern(table, polar=False)
    angles_p = np.degrees(np.asarray(ax_p.lines[0].get_xdata()))
    angles_c = np.asarray(ax_c.lines[0].get_xdata())
    assert np.allclose(angles_p, angles_c), "the views sample different angles"
    assert np.allclose(ax_p.lines[0].get_ydata(), ax_c.lines[0].get_ydata())
    plt.close(fig_p)
    plt.close(fig_c)


def test_a_degenerate_table_is_refused_on_rectilinear_axes_too():
    """A table that spans no angle cannot be drawn as a pattern in either
    view, so the refusal belongs to the curve, not to the polar axes."""
    with pytest.raises(ConfigurationError, match='spans no angle'):
        plot_beam_pattern(np.array([[0.0, -3.0], [0.0, -40.0]]), polar=False)


def test_a_notch_between_display_samples_keeps_its_depth():
    """Resampling must not round a corner off. A notch tabulated between two
    display samples is the case that would be lost by resampling onto a plain
    grid: the tabulated angles are carried into the grid so the notch keeps
    the depth the table gave it, rather than the shallower value a straight
    line across it would draw."""
    table = np.array([[-90.0, 0.0], [15.4, 0.0], [15.5, -40.0],
                      [15.6, 0.0], [90.0, 0.0]])
    fig, ax = plot_beam_pattern(table)
    drawn = np.degrees(np.asarray(ax.lines[0].get_xdata()))
    levels = np.asarray(ax.lines[0].get_ydata())
    notch = levels[np.isclose(drawn, 15.5, atol=1e-9)]
    assert notch.size == 1, "the tabulated notch angle was dropped"
    assert np.isclose(notch[0], -40.0), f"notch drawn at {notch[0]:.1f} dB"
    plt.close(fig)


def test_a_table_finer_than_the_display_step_keeps_every_row():
    """The rows a caller supplied must survive: a table sampled finer than
    the display step keeps all of them and gains only points between."""
    angles = np.linspace(-90.0, 90.0, 361)          # 0.5 deg
    table = np.column_stack([angles, -20.0 * np.abs(angles) / 90.0])
    fig, ax = plot_beam_pattern(table)
    drawn = np.degrees(np.asarray(ax.lines[0].get_xdata()))
    for angle in angles:
        assert np.isclose(drawn, angle, atol=1e-9).any(), f"{angle} lost"
    plt.close(fig)


# ── shape of the returned axes ───────────────────────────────────────────────

def test_returns_polar_axes_by_default():
    fig, ax = plot_beam_pattern(_beam_full())
    assert isinstance(fig, plt.Figure)
    assert ax.name == 'polar'


def test_polar_false_returns_rectilinear_axes():
    fig, ax = plot_beam_pattern(_beam_full(), polar=False)
    assert ax.name == 'rectilinear'


# ── orientation: must match the field's axes ─────────────────────────────────

def test_positive_angle_points_downward_like_the_field():
    """+90° draws straight down, because +alpha launches downward in Bellhop
    and the field plots depth positive downward."""
    fig, ax = plot_beam_pattern(_beam_full())
    r = ax.get_rmax()
    down = ax.transData.transform((np.pi / 2, r))
    up = ax.transData.transform((-np.pi / 2, r))
    # Display y grows upward, so "down" must sit lower on the canvas.
    assert down[1] < up[1]


def test_zero_degrees_points_along_increasing_range():
    fig, ax = plot_beam_pattern(_beam_full())
    r = ax.get_rmax()
    forward = ax.transData.transform((0.0, r))
    down = ax.transData.transform((np.pi / 2, r))
    up = ax.transData.transform((-np.pi / 2, r))
    assert forward[0] > down[0] and forward[0] > up[0]


def test_cartesian_puts_angle_on_x_and_level_on_y():
    fig, ax = plot_beam_pattern(_beam_full(), polar=False)
    assert 'ngle' in ax.get_xlabel()
    assert 'dB' in ax.get_ylabel()
    x, y = ax.lines[0].get_xdata(), ax.lines[0].get_ydata()
    assert np.allclose(x, _beam_full()[:, 0])
    assert np.allclose(y, _beam_full()[:, 1])


# ── the angle axis is labelled in the table's own convention ─────────────────

def test_theta_labels_are_signed_like_the_sbp_table():
    """The upper half reads -90, not 270: a .sbp angle column and a Bellhop
    alpha fan are both spelled signed, so the plot must be too."""
    fig, ax = plot_beam_pattern(_beam_full())
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert any(l.startswith('-90') for l in labels)
    assert any(l.startswith('90') for l in labels)
    assert not any('270' in l for l in labels)


def test_signed_labels_do_not_widen_the_drawn_wedge():
    """Signed tick *labels* must not become signed tick *positions*: a
    negative position drags thetamin to -180, and matplotlib then sweeps 540
    degrees as a distorted part-disc with the pattern squeezed out of it."""
    fig, ax = plot_beam_pattern(_beam_full())
    assert ax.get_thetamax() - ax.get_thetamin() == 180.0


def test_theta_labels_stay_within_plus_minus_180():
    fig, ax = plot_beam_pattern(_beam_full())
    shown = [float(t.get_text().rstrip('\u00b0')) for t in ax.get_xticklabels()
             if t.get_text()]
    assert min(shown) >= -180.0 and max(shown) <= 180.0


# ── the lobe reads as a lobe ─────────────────────────────────────────────────

def test_polar_lobe_is_filled_by_default():
    """A top-hat pattern whose sidelobes sit at the radial floor draws as bare
    radial spokes without a fill."""
    fig, ax = plot_beam_pattern(_beam_full())
    assert len(ax.collections) >= 1


def test_fill_false_leaves_the_outline_alone():
    fig, ax = plot_beam_pattern(_beam_full(), fill=False)
    assert len(ax.collections) == 0
    assert len(ax.lines) == 1


# ── the drawn sector ─────────────────────────────────────────────────────────

def test_the_axes_span_the_launch_fan():
    """Only |alpha| <= 90 propagates into r > 0 — a steeper launch traces to
    negative range and never enters the field — so that is the sector, for
    every table. Fixed rather than fitted to the table, so two patterns drawn
    side by side are drawn on the same axes and can be compared by eye."""
    fig, ax = plot_beam_pattern(_beam_full())
    assert (ax.get_thetamin(), ax.get_thetamax()) == (-90.0, 90.0)


def test_a_table_reaching_past_the_fan_draws_only_the_fan():
    """A 0-180° table is not a reason to draw a sector half of which no
    launch reaches."""
    angles = np.linspace(0.0, 180.0, 181)
    pattern = np.column_stack([angles, np.zeros_like(angles)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        fig, ax = plot_beam_pattern(pattern)
    assert (ax.get_thetamin(), ax.get_thetamax()) == (-90.0, 90.0)


def test_clipping_to_the_fan_does_not_clip_the_drawn_data():
    """The wedge is an axes limit, not a filter: mirror= and the table tests
    keep seeing the whole table."""
    pattern = _beam_full()
    fig, ax = plot_beam_pattern(pattern)
    assert np.allclose(np.rad2deg(ax.lines[0].get_xdata()), pattern[:, 0])


def test_a_peak_outside_the_fan_warns():
    """A back lobe stronger than anything drawn is the one case where the
    launch fan misleads — and it is also a table Bellhop could not use."""
    angles = np.linspace(-180.0, 180.0, 361)
    levels = np.where(np.abs(angles) >= 150.0, 0.0, -30.0)
    with pytest.warns(UserWarning, match='strongest'):
        plot_beam_pattern(np.column_stack([angles, levels]))


def test_a_peak_outside_the_fan_warns_on_the_cartesian_axes_too():
    """The fan clips the angle axis in both renderings, so a main lobe the
    xlim hides has to be reported exactly as the polar wedge reports it."""
    angles = np.linspace(-180.0, 180.0, 361)
    levels = np.where(np.abs(angles) >= 150.0, 0.0, -30.0)
    with pytest.warns(UserWarning, match='strongest'):
        plot_beam_pattern(np.column_stack([angles, levels]), polar=False)


def test_a_peak_inside_the_fan_draws_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        plot_beam_pattern(_beam_full())


def _beam_downward():
    """A 0-90° table — a downward-looking projector, defined only where a
    launch angle propagates."""
    angles = np.linspace(0.0, 90.0, 181)
    return np.column_stack([angles,
                            np.where(np.abs(angles - 30.0) <= 12.0, 0.0, -35.0)])


def test_the_radial_axis_is_not_over_ticked():
    """A polar radius is short and its labels all sit on one spoke, so the
    ~9 ticks a linear dB axis defaults to overprint each other."""
    fig, ax = plot_beam_pattern(_beam_full())
    lo, hi = ax.get_ylim()
    on_axis = [t for t in ax.get_yticks() if lo - 1e-9 <= t <= hi + 1e-9]
    assert len(on_axis) <= 6, f"{len(on_axis)} radial ticks: {on_axis}"


def test_radial_labels_do_not_collide_with_the_title():
    """Measured on the rendered figure, not on ``get_rlabel_position``: once
    the axes is a wedge, matplotlib pins the radial labels to the thetamin
    spoke and ignores that setting entirely, so only the drawn geometry can
    say whether the labels clear the title."""
    for pattern in (_beam_full(), _beam_half()):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            fig, ax = plot_beam_pattern(pattern)
        fig.canvas.draw()
        title = ax.title.get_window_extent()
        for label in ax.yaxis.get_ticklabels():
            box = label.get_window_extent()
            if np.isnan(box.x0) or not label.get_text():
                continue
            assert not title.overlaps(box), (
                f"radial label {label.get_text()!r} overlaps the title")


def test_both_ends_of_the_fan_are_labelled():
    """+/-90 are the two angles a reader checks first — whether the table
    reaches the horizontal and whether it reaches straight down — and a 45°
    step across 180° labels neither."""
    fig, ax = plot_beam_pattern(_beam_full())
    shown = {t.get_text().rstrip('\u00b0') for t in ax.get_xticklabels()
             if t.get_text()}
    assert {'-90', '90'} <= shown, shown


def test_the_cartesian_angle_axis_spans_the_same_fan():
    """Which launch angles exist is a fact about the fan, not about how the
    response is drawn, so both renderings limit the axis the same way."""
    fig, ax = plot_beam_pattern(_beam_full(), polar=False)
    assert ax.get_xlim() == (-90.0, 90.0)


# ── the data actually drawn ──────────────────────────────────────────────────

def test_polar_theta_is_the_table_angle_in_radians():
    pattern = _beam_full()
    fig, ax = plot_beam_pattern(pattern)
    theta = ax.lines[0].get_xdata()
    assert np.allclose(theta, np.deg2rad(pattern[:, 0]))


def test_peak_of_the_main_lobe_reaches_the_radial_maximum():
    fig, ax = plot_beam_pattern(_beam_full())
    levels = ax.lines[0].get_ydata()
    assert np.isclose(levels.max(), 0.0)
    assert np.isclose(levels.min(), -30.0)


# ── omnidirectional ──────────────────────────────────────────────────────────

def test_none_draws_a_flat_zero_dB_circle():
    fig, ax = plot_beam_pattern(None)
    levels = ax.lines[0].get_ydata()
    assert np.allclose(levels, 0.0)
    theta = np.rad2deg(ax.lines[0].get_xdata())
    assert np.isclose(theta.min(), -180.0)
    assert np.isclose(theta.max(), 180.0)


def test_none_says_omnidirectional_in_the_title():
    fig, ax = plot_beam_pattern(None)
    assert 'mnidirectional' in ax.get_title()


# ── a half-defined table is not silently completed ───────────────────────────

def test_half_defined_pattern_keeps_its_own_support():
    """0-180° stays 0-180°: Bellhop's ``ReadPat`` (``misc/beampattern.f90``)
    mirrors nothing, so neither does the plot."""
    angles = np.linspace(0.0, 180.0, 181)
    pattern = np.column_stack([angles, np.where(angles <= 15.0, 0.0, -30.0)])
    fig, ax = plot_beam_pattern(pattern)
    theta = np.rad2deg(ax.lines[0].get_xdata())
    assert np.isclose(theta.min(), 0.0)
    assert np.isclose(theta.max(), 180.0)


def test_half_defined_pattern_warns_that_it_leaves_the_fan_uncovered():
    angles = np.linspace(0.0, 180.0, 181)
    pattern = np.column_stack([angles, np.zeros_like(angles)])
    with pytest.warns(UserWarning, match='does not cover'):
        plot_beam_pattern(pattern)


def test_mirror_completes_a_half_defined_pattern():
    angles = np.linspace(0.0, 180.0, 181)
    levels = np.where(angles <= 15.0, 0.0, -30.0)
    fig, ax = plot_beam_pattern(np.column_stack([angles, levels]), mirror=True)
    theta = np.rad2deg(ax.lines[0].get_xdata())
    assert np.isclose(theta.min(), -180.0)
    assert np.isclose(theta.max(), 180.0)


def test_mirror_reflects_the_level_about_zero_degrees():
    angles = np.linspace(0.0, 180.0, 181)
    levels = np.where(angles <= 15.0, 0.0, -30.0)
    fig, ax = plot_beam_pattern(np.column_stack([angles, levels]), mirror=True)
    theta = np.rad2deg(ax.lines[0].get_xdata())
    drawn = ax.lines[0].get_ydata()
    for probe in (10.0, 40.0, 120.0):
        at_plus = drawn[np.argmin(np.abs(theta - probe))]
        at_minus = drawn[np.argmin(np.abs(theta + probe))]
        assert np.isclose(at_plus, at_minus)


def test_mirror_does_not_warn_about_the_gap_it_filled():
    angles = np.linspace(0.0, 180.0, 181)
    pattern = np.column_stack([angles, np.zeros_like(angles)])
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        plot_beam_pattern(pattern, mirror=True)


def test_mirror_warns_when_the_reflection_falls_short_of_the_fan():
    """0-45° mirrors to +/-45°, still short of the +/-90° a launch fan can
    reach, so mirroring does not retire the warning."""
    angles = np.linspace(0.0, 45.0, 46)
    pattern = np.column_stack([angles, np.zeros_like(angles)])
    with pytest.warns(UserWarning, match='does not cover'):
        fig, ax = plot_beam_pattern(pattern, mirror=True)
    theta = np.rad2deg(ax.lines[0].get_xdata())
    assert np.isclose(theta.min(), -45.0)
    assert np.isclose(theta.max(), 45.0)


def test_mirror_to_the_full_fan_does_not_warn():
    """+/-90° covers every launch angle that propagates, so it is complete."""
    angles = np.linspace(0.0, 90.0, 91)
    pattern = np.column_stack([angles, np.zeros_like(angles)])
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        plot_beam_pattern(pattern, mirror=True)


def test_mirror_leaves_a_full_pattern_untouched():
    pattern = _beam_full()
    fig, ax = plot_beam_pattern(pattern, mirror=True)
    theta = np.rad2deg(ax.lines[0].get_xdata())
    assert np.allclose(theta, pattern[:, 0])


# ── reading a .sbp path ──────────────────────────────────────────────────────

def test_accepts_a_sbp_path(tmp_path):
    from uacpy.io import write_source_beam_pattern
    pattern = _beam_full()
    sbp = tmp_path / 'src.sbp'
    write_source_beam_pattern(sbp, pattern[:, 0], pattern[:, 1])
    fig, ax = plot_beam_pattern(sbp)
    assert np.allclose(np.rad2deg(ax.lines[0].get_xdata()), pattern[:, 0])


# ── degenerate input ─────────────────────────────────────────────────────────

def test_empty_table_raises_configuration_error():
    with pytest.raises(ConfigurationError,
                       match=r'needs at least 2 \(angle, level\) rows'):
        plot_beam_pattern(np.empty((0, 2)))


def test_wrong_width_raises_configuration_error():
    with pytest.raises(ConfigurationError, match=r'is an \(N, 2\)'):
        plot_beam_pattern(np.zeros((10, 3)))


def test_rejected_call_leaves_no_figure_behind():
    before = set(plt.get_fignums())
    with pytest.raises(ConfigurationError,
                       match=r'needs at least 2 \(angle, level\) rows'):
        plot_beam_pattern(np.empty((0, 2)))
    assert set(plt.get_fignums()) == before


class TestThePlottersDrawTheirDefaultsAndRefuseWhatTheyCannotDraw:
    """The SSP heatmap interpolates like the models, a probability defaults
    to its linear view, empty input and mismatched grids are refused with
    typed errors, one field draws alike through either signal-excess door,
    and snapshot panels keep a readable height."""

    def _rgb_at(self, fig, ax, r_km, depth):
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        x, y = ax.transData.transform((r_km, depth))
        h = buf.shape[0]
        return tuple(int(v) for v in buf[int(round(h - y)), int(round(x)), :3])

    def test_a_two_sample_profile_is_painted_as_a_gradient_not_two_blocks(self):
        # c(0) = 1500, c(100) = 1520: linear between the two samples, as the
        # models read it. 'nearest' painted one flat block per sample, so 25 m
        # and 45 m shared a colour and 55 m jumped.
        env = uacpy.Environment(name='ssp', bathymetry=100.0,
                                ssp=[(0.0, 1500.0), (100.0, 1520.0)])
        fig, ax = env.plot()[:2] if isinstance(env.plot(), tuple) else (None, None)
        out = env.plot()
        fig = out[0] if isinstance(out, tuple) else out
        ax = next(a for a in fig.axes if a.get_ylabel().startswith('Depth'))
        r = 0.5 * float(ax.get_xlim()[1])
        a, b, c = (self._rgb_at(fig, ax, r, z) for z in (25.0, 45.0, 75.0))
        assert a != b, (a, b)                    # varies inside the old block
        assert b != c, (b, c)
        plt.close('all')

    def test_a_probability_field_defaults_to_its_linear_view(self):
        """A real, dimensionless field has no dB view to fall back on, so the
        default view is the raw samples."""
        from uacpy.visualization.plots._values import _default_value

        class Prob:
            coords = {'depth': np.array([1.0]), 'range': np.array([1.0])}
            is_complex = False
            unit = '1'
            kind = 'probability_of_detection'

        assert _default_value(Prob()) == 'real'

    @pytest.mark.parametrize('kind, unit, expected', [
        ('probability_of_detection', '1', 'Probability of detection'),
        ('signal_excess', 'dB', 'Signal excess (dB)'),
    ])
    def test_a_linear_view_is_labelled_from_the_registry(self, kind, unit,
                                                         expected):
        """The label comes from quantities.py, the same source the dB view
        reads. Spelling one out of the ``kind`` tag instead gave a lowercase
        'probability of detection' next to the registry's own capitalised
        colorbar on the dedicated plotter."""
        from uacpy.visualization.plots._values import _value_label

        class Q:
            coords = {'depth': np.array([1.0]), 'range': np.array([1.0])}
            is_complex = False

        q = Q(); q.unit = unit; q.kind = kind
        assert _value_label(q, 'real') == expected

    def test_empty_input_is_refused_by_name(self):
        from uacpy.visualization.plots.comms import plot_constellation
        from uacpy.visualization.plots.signal import plot_cepstrum
        from uacpy.visualization.plots.noise import plot_source_level
        with pytest.raises(ConfigurationError, match='constellation is empty'):
            plot_constellation(np.array([]))
        with pytest.raises(ConfigurationError, match='cepstrum is empty'):
            plot_cepstrum(np.array([]))
        with pytest.raises(ConfigurationError, match='level_dB is empty'):
            plot_source_level(np.array([100.0]), np.array([]))

    def test_a_mismatched_spectrogram_grid_is_a_typed_error(self):
        from uacpy.visualization.plots.signal import plot_spectrogram
        with pytest.raises(ConfigurationError, match='does not match'):
            plot_spectrogram(np.linspace(0, 1, 5), np.linspace(0, 1, 7),
                             np.ones((7, 5)))
        plt.close('all')

    def test_a_bare_array_is_not_a_wenz_result(self):
        from uacpy.visualization.plots.noise import plot_wenz
        with pytest.raises(ConfigurationError, match='WenzNoise'):
            plot_wenz(np.ones(10))

    def test_signal_excess_draws_alike_through_either_door(self):
        from uacpy.visualization.plots.fields import plot_signal_excess
        from uacpy.sonar.sonar_equation import passive_signal_excess_field
        d = np.linspace(5, 95, 10); r = np.linspace(100, 5000, 40)
        tl = Field(data=np.broadcast_to(50.0 + 10.0 * np.log10(r)[None, :], (10, 40)).copy(),
                   coords={'depth': d, 'range': r}, model='Synth',
                   frequencies=100.0)
        se = passive_signal_excess_field(tl, source_level_dB=180.0, noise_level_dB=60.0,
                                         detection_threshold_dB=0.0)
        fig_a, ax_a = plot_signal_excess(se)
        fig_b, ax_b = se.plot()
        mesh_a = next(c for c in ax_a.collections if hasattr(c, 'get_clim'))
        mesh_b = next(c for c in ax_b.collections if hasattr(c, 'get_clim'))
        assert mesh_a.get_clim() == mesh_b.get_clim()
        assert ax_a.get_title() == ax_b.get_title()
        plt.close('all')

    @staticmethod
    def _snapshot_aspect(depth, range_m, *, n_depth=11):
        from uacpy.visualization.plots.animation import plot_time_snapshots
        d = np.linspace(0, depth, n_depth); r = np.linspace(0, range_m, 61)
        t = np.linspace(0, 1, 5)
        f = Field(data=np.random.default_rng(0).normal(size=(n_depth, 61, 5)),
                  coords={'depth': d, 'range': r, 'time': t}, model='Synth',
                  frequencies=100.0)
        fig, axes = plot_time_snapshots({'a': f}, [0.5])
        aspect = np.asarray(axes).ravel()[0].get_aspect()
        plt.close('all')
        return aspect

    def test_shallow_long_snapshots_keep_a_readable_panel_height(self):
        # 100 m over 3 km: isotropic would be a 1:30 sliver; the floor is 4:1.
        assert self._snapshot_aspect(100.0, 3000.0) == pytest.approx(
            0.25 / (100.0 / 3000.0) / 1000.0)

    @pytest.mark.parametrize('depth, range_m, floored', [
        (100.0, 3000.0, True), (100.0, 500.0, False)])
    def test_the_animation_draws_the_snapshot_panel_aspect(self, depth,
                                                           range_m, floored):
        """``animate_field`` draws the same (depth, range) panel as
        ``plot_time_snapshots``, so it takes the same default aspect: the
        4:1 floor on a long shallow panel, ``'auto'`` elsewhere."""
        from uacpy.visualization.plots.animation import animate_field
        d = np.linspace(0, depth, 11)
        r = np.linspace(0, range_m, 61)
        f = Field(data=np.random.default_rng(0).normal(size=(11, 61, 5)),
                  coords={'depth': d, 'range': r,
                          'time': np.linspace(0, 1, 5)},
                  model='Synth', frequencies=100.0)
        anim = animate_field(f)
        aspect = anim._fig.axes[0].get_aspect()
        plt.close(anim._fig)
        assert aspect == self._snapshot_aspect(depth, range_m)
        if floored:
            assert aspect == pytest.approx(0.25 / (depth / range_m) / 1000.0)
        else:
            assert aspect == 'auto'

    @pytest.mark.parametrize('depth, range_m', [
        (100.0, 3000.0), (50.0, 20000.0), (5.0, 400.0), (1000.0, 60000.0),
    ])
    def test_every_long_panel_lands_on_the_same_4_to_1_floor(self, depth,
                                                             range_m):
        """The aspect is in km-per-metre, so the panel's rendered height over
        its width is ``aspect * 1000 * depth_span / range_span``. Whatever the
        spans, a long panel comes out a quarter as tall as it is wide."""
        aspect = self._snapshot_aspect(depth, range_m)
        rendered = aspect * 1000.0 * depth / range_m
        assert rendered == pytest.approx(0.25)

    def test_a_floored_montage_sizes_its_slots_to_the_panels(self):
        """Every panel at the 4:1 floor, the default slot is a quarter of its
        3.2 in width tall plus 1 in of title and labels; drawn into the 2.8 in
        slot, three snapshot strips filled a fifth of their own figure."""
        from uacpy.visualization.plots.animation import plot_time_snapshots
        fig, axes = plot_time_snapshots(_snapshot_field(), [0.5, 1.0, 1.5])
        try:
            assert fig.get_size_inches() == pytest.approx((3 * 3.2, 1.8))
            fig.canvas.draw()
            heights = [ax.get_window_extent().height / fig.bbox.height
                       for ax in np.ravel(axes)]
            assert min(heights) > 0.25, heights
        finally:
            plt.close(fig)
        squarer = Field(data=np.zeros((11, 11, 5)),
                        coords={'depth': np.linspace(0.0, 500.0, 11),
                                'range': np.linspace(0.0, 3000.0, 11),
                                'time': np.linspace(0.0, 1.0, 5)},
                        model='Synth', unit='Pa')
        fig, axes = plot_time_snapshots(squarer, [0.5])
        try:
            assert fig.get_size_inches() == pytest.approx((3.2, 2.8))
        finally:
            plt.close(fig)

    def test_each_cell_is_titled_with_the_time_it_draws(self):
        """Each row picks its own nearest time bin, so a column of rows on
        different time grids holds different times; only row 0's used to be
        titled."""
        from uacpy.visualization.plots.animation import plot_time_snapshots
        fine = _snapshot_field()
        coarse = Field(data=np.asarray(fine.data)[:, :, ::10],
                       coords={'depth': fine.coords['depth'],
                               'range': fine.coords['range'],
                               'time': fine.coords['time'][::10]},
                       model='Synth', unit='Pa')
        fig, axes = plot_time_snapshots({'fine': fine, 'coarse': coarse},
                                        [0.5])
        try:
            want = [f"t = {t * 1000:.0f} ms" for t in (
                fine.coords['time'][np.argmin(np.abs(fine.coords['time'] - 0.5))],
                coarse.coords['time'][np.argmin(np.abs(coarse.coords['time']
                                                       - 0.5))])]
            assert [ax.get_title() for ax in np.ravel(axes)] == want
            assert want[0] != want[1]
        finally:
            plt.close(fig)

    def test_a_single_receiver_depth_gets_an_auto_aspect(self):
        """A one-depth time series has no depth span to scale the aspect by.
        Dividing the floor through it raised ZeroDivisionError out of the
        plotter, so the whole figure was lost rather than one row's aspect."""
        assert self._snapshot_aspect(0.0, 3000.0, n_depth=1) == 'auto'

    @pytest.mark.parametrize('depth, range_m', [
        (100.0, 900.0), (500.0, 3000.0), (2000.0, 5000.0),
    ])
    def test_a_panel_that_is_not_long_is_left_to_matplotlib(self, depth,
                                                            range_m):
        """The floor exists for slivers only; anything squarer keeps 'auto',
        so the panel fills the space the figure gave it."""
        assert self._snapshot_aspect(depth, range_m) == 'auto'

    def test_a_uniform_bottom_property_gets_a_relative_window(self):
        from uacpy.visualization.plots.environment import plot_bottom_properties
        env = uacpy.Environment(name='u', bathymetry=100.0, ssp=1500.0, bottom=1650.0)
        fig, axes = plot_bottom_properties(env)
        ax = np.asarray(axes).ravel()[0]
        mesh = next(c for c in ax.collections if hasattr(c, 'get_clim'))
        lo, hi = mesh.get_clim()
        assert lo == pytest.approx(1650.0 * 0.95) and hi == pytest.approx(1650.0 * 1.05)
        plt.close('all')

    def test_the_imshow_extent_is_the_flipped_cell_edge_extent(self):
        from uacpy.visualization.plots._grids import _imshow_extent
        r = np.array([1000.0, 2000.0, 3000.0]); z = np.array([10.0, 30.0, 50.0])
        assert _imshow_extent(r, z) == pytest.approx((0.5, 3.5, 60.0, 0.0))


def _water_colorbar(fig):
    """The inset colorbar axes are children of the panel, not of the figure."""
    insets = [child for ax in fig.axes for child in ax.child_axes]
    from uacpy.visualization.plots.environment import WATER_C_LABEL
    return next(c for c in insets if c.get_ylabel() == WATER_C_LABEL)


def _bottom(kind):
    from uacpy.core import BoundaryProperties
    return None if kind == 'water only' else BoundaryProperties(
        acoustic_type='half-space', sound_speed=1600.0, density=1.5,
        attenuation=0.5)


@pytest.mark.parametrize("bottom", ['water only', 'half-space'])
@pytest.mark.parametrize("ssp", [
    1500.0,
    uacpy.SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1500.4)]),
], ids=['constant', 'nearly constant'])
def test_a_near_constant_water_colorbar_prints_absolute_speeds(ssp, bottom):
    """No "+1.5e3" offset over 0.0/0.4/0.8: every tick reads in metres per
    second, on the water-only bar and on the stacked water/bottom pair."""
    env = uacpy.Environment(bathymetry=100.0, ssp=ssp, bottom=_bottom(bottom))
    fig, _ = env.plot()
    fig.canvas.draw()
    cax = _water_colorbar(fig)
    assert cax.yaxis.get_offset_text().get_text() == ''
    labels = [t.get_text() for t in cax.get_yticklabels() if t.get_text()]
    assert labels
    assert all(float(label.replace('\u2212', '-')) > 1000.0 for label in labels)
    plt.close(fig)


@pytest.mark.parametrize("bottom", ['water only', 'half-space'])
def test_a_constant_profile_sits_at_the_centre_of_its_water_colorbar(bottom):
    """The window around a constant value is symmetric, so the one speed the
    water has is the bar's middle tick, not its bottom edge."""
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=_bottom(bottom))
    fig, _ = env.plot()
    lo, hi = _water_colorbar(fig).get_ylim()
    assert lo < 1500.0 < hi
    assert (lo + hi) / 2.0 == pytest.approx(1500.0)
    plt.close(fig)


class TestRangeDependentHalfspaceFillReadsOnItsColorbar:
    """``_draw_rd_bottom`` shades each node's column by its sound speed on the
    same relative scale the panel's 'Bottom cp' colorbar spans, so the fill
    colour reads back to that node's cp. Nodes sharing one speed sit at the
    bar's mid-scale (the bar pads a constant pool ±5 %) and are painted that
    colour."""

    @staticmethod
    def _env(speeds):
        ranges = np.array([0.0, 5000.0, 10000.0])
        bottom = uacpy.Bottom.from_halfspaces(
            ranges, sound_speed=np.array(speeds, dtype=float),
            density=np.array([1.8, 1.8, 1.8]),
            attenuation=np.array([0.5, 0.5, 0.5]),
            shear_speed=np.zeros(3), acoustic_type='half-space')
        return uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=bottom)

    @pytest.mark.parametrize('speeds', [
        (1700.0, 1700.0, 1700.0),
        (1600.0, 1700.0, 1800.0),
    ])
    def test_each_column_is_painted_where_its_speed_sits_on_the_bar(self, speeds):
        from uacpy.visualization.style import BOTTOM_CMAP
        from uacpy.visualization.plots.environment import BOTTOM_CP_LABEL
        fig, ax = self._env(speeds).plot()
        cax = next(a for a in ax.child_axes
                   if a.get_ylabel() == BOTTOM_CP_LABEL)
        lo, hi = sorted(cax.get_ylim())
        columns = [p for p in ax.patches if p.get_hatch()]
        assert len(columns) == len(speeds)
        for patch, cp in zip(columns, speeds):
            expected = BOTTOM_CMAP(0.25 + 0.6 * (cp - lo) / (hi - lo))
            assert patch.get_facecolor() == pytest.approx(expected, abs=1e-6)
        plt.close(fig)


def test_the_range_axis_label_and_its_pinned_subtitle_share_one_unit_entry():
    """``_AXIS_LABELS['range']`` is read by the pinned-cut subtitle ("Range =
    1.5 km") and must name the unit every range axis is drawn in, so the
    generic ``_coord_label`` agrees with the km axis ``_coord_axis`` builds."""
    from uacpy.visualization.plots._values import (_AXIS_LABELS, _coord_axis,
                                                   _coord_label,
                                                   _pinned_subtitle)
    values, label = _coord_axis(np.array([1500.0]), 'range')
    assert values == pytest.approx([1.5])
    assert label == 'Range (km)'
    assert _coord_label('range') == label
    assert _AXIS_LABELS['range'] == ('Range', 'km')
    field = Field(data=np.zeros(3), coords={'depth': np.arange(3.0)},
                  pinned={'range': 1500.0})
    assert _pinned_subtitle(field) == 'Range = 1.5 km'


def test_a_band_averaged_map_is_titled_with_its_band_not_its_centroid():
    """``broadband_loss`` and ``sound_exposure_level`` collapse a band and
    pin its weighted CENTROID, so a 50 Hz and a 400 Hz average about the
    same centre would otherwise caption identically — naming the one
    frequency the map is not. Both record ``band`` for this,
    and the subtitle prefers it. A field that really is at one frequency
    carries no ``band`` and must be unaffected."""
    from uacpy.visualization.plots._values import _pinned_subtitle
    narrow = Field(data=np.zeros((2, 2)),
                   coords={'depth': np.arange(2.0), 'range': np.arange(2.0)},
                   pinned={'frequency': 1000.0},
                   kind='pressure', unit='dB', band=(975.0, 1025.0))
    wide = Field(data=np.zeros((2, 2)),
                 coords={'depth': np.arange(2.0), 'range': np.arange(2.0)},
                 pinned={'frequency': 1000.0},
                 kind='pressure', unit='dB', band=(800.0, 1200.0))
    assert 'average' in _pinned_subtitle(narrow)
    assert _pinned_subtitle(narrow) != _pinned_subtitle(wide)
    assert '0.975' in _pinned_subtitle(narrow)
    assert '1.2' in _pinned_subtitle(wide)

    single = Field(data=np.zeros((2, 2)),
                   coords={'depth': np.arange(2.0), 'range': np.arange(2.0)},
                   pinned={'frequency': 1000.0},
                   kind='pressure', unit='dB')
    assert _pinned_subtitle(single) == 'Frequency = 1.00 kHz'


def test_an_exposure_map_is_captioned_by_the_band_it_spans():
    """An SEL integrates the band's energy and a peak reads its loudest
    excursion; neither is a band average. Their caption names the band and
    the weighting the exposure was taken under; a band loss keeps
    'average'. The colorbar names the weighting, a track sum names its
    events, and its range axis is the distance from the track."""
    from uacpy.visualization.plots._values import (_coord_label,
                                                   _pinned_subtitle,
                                                   _value_label)

    def band_map(kind, **kw):
        return Field(data=np.zeros((2, 2)),
                     coords={'depth': np.arange(2.0),
                             'range': np.arange(2.0)},
                     pinned={'frequency': 1338.36}, kind=kind, unit='dB',
                     band=(25.0, 20000.0), **kw)

    sel = band_map('sound_exposure', weighting='VHF')
    assert _pinned_subtitle(sel) == 'Frequency band 0.025-20 kHz, VHF-weighted'
    assert _pinned_subtitle(band_map('peak_pressure')) == (
        'Frequency band 0.025-20 kHz')
    assert _pinned_subtitle(band_map('pressure')).endswith('kHz average')
    assert _value_label(sel, 'dB') == 'VHF-weighted SEL (dB re 1 µPa²·s)'
    assert _value_label(band_map('sound_exposure'), 'dB') == (
        'SEL (dB re 1 µPa²·s)')
    track = band_map('sound_exposure', weighting='LF', track_events=401)
    assert _value_label(track, 'dB') == (
        'LF-weighted cumulative SEL, 401 events (dB re 1 µPa²·s)')
    assert _coord_label('range', track) == 'Distance from track (km)'
    assert _coord_label('range', sel) == 'Range (km)'


def test_default_labels_tell_two_fields_of_one_model_apart():
    """``compare([...])`` without ``labels=`` labelled four cuts 'Bellhop,
    Bellhop, Kraken, Kraken'. A shared model is completed by what differs —
    here the pinned depth — or by the order when nothing does; distinct
    models keep their bare names."""
    ranges = np.linspace(100.0, 5000.0, 20)
    depths = np.array([20.0, 50.0])

    def cut(model, depth):
        grid = Field(data=np.ones((2, ranges.size), dtype=complex),
                     coords={'depth': depths, 'range': ranges}, model=model,
                     frequencies=100.0)
        return grid.at(depth=depth)

    fig, ax = compare([cut('Bellhop', 20.0), cut('Bellhop', 50.0),
                       cut('Kraken', 20.0), cut('Kraken', 50.0)])
    try:
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'Bellhop — Depth = 20 m', 'Bellhop — Depth = 50 m',
            'Kraken — Depth = 20 m', 'Kraken — Depth = 50 m']
    finally:
        plt.close(fig)
    fig, ax = compare([cut('Bellhop', 20.0), cut('Bellhop', 20.0),
                       cut('RAM', 20.0)])
    try:
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'Bellhop (1)', 'Bellhop (2)', 'RAM']
    finally:
        plt.close(fig)


def test_an_axis_shared_by_several_weightings_names_them_all():
    """``compare`` / ``compare_models`` check the kind, not the weighting,
    so SEL maps of three hearing groups share one axis — which was labelled
    by the first one alone ('LF-weighted SEL'). It names all of them; one
    weighting keeps its own label."""
    ranges = np.linspace(100.0, 5000.0, 20)
    depths = np.linspace(5.0, 95.0, 5)

    def exposure_map(weighting, shape):
        coords = ({'range': ranges} if shape == 1
                  else {'depth': depths, 'range': ranges})
        data = np.full((ranges.size,) if shape == 1
                       else (depths.size, ranges.size), 150.0)
        return Field(data=data, coords=coords, kind='sound_exposure',
                     unit='dB', weighting=weighting, model='Synth')

    groups = {'LF': exposure_map('LF', 1), 'HF': exposure_map('HF', 1), 'VHF': exposure_map('VHF', 1)}
    fig, ax = compare(groups)
    try:
        assert ax.get_ylabel() == ('SEL — LF-weighted, HF-weighted, '
                                   'VHF-weighted (dB re 1 µPa²·s)')
    finally:
        plt.close(fig)
    fig, ax = compare({'a': exposure_map('HF', 1), 'b': exposure_map('HF', 1)})
    try:
        assert ax.get_ylabel() == 'HF-weighted SEL (dB re 1 µPa²·s)'
    finally:
        plt.close(fig)
    fig, axes = compare_models({'LF': exposure_map('LF', 2), 'raw': exposure_map(None, 2)})
    try:
        labels = [c.ax.get_ylabel() for c in _colorbars(fig)]
        assert labels == ['SEL — LF-weighted, unweighted (dB re 1 µPa²·s)']
    finally:
        plt.close(fig)


class TestSharedColorbar:
    """One bar over several panels, and the guard that makes it honest.

    Plotters return ``(fig, ax)``, so composing panels under a single bar meant
    reaching into ``ax.collections`` and knowing to skip the contour overlays
    that live there too. Four examples did exactly that by hand.
    """

    @staticmethod
    def _panel(ax, *, vmin=40, vmax=100, contours=None):
        field = Field(data=np.full((6, 9), 1e-3, dtype=complex),
                      coords={'depth': np.linspace(5.0, 95.0, 6),
                              'range': np.linspace(100.0, 3000.0, 9)},
                      model='Synth', frequencies=100.0)
        plots.plot_field(field, ax, vmin=vmin, vmax=vmax, show_colorbar=False,
                         contours=contours)

    def test_one_bar_describes_a_row_of_matched_panels(self):
        fig, axes = plt.subplots(1, 3)
        for ax in axes:
            self._panel(ax)
        bar = uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')

        assert bar.ax.get_ylabel() == 'TL (dB)'
        assert tuple(bar.mappable.get_clim()) == (40.0, 100.0)
        plt.close(fig)

    def test_contour_overlays_do_not_confuse_the_mappable_search(self):
        """Contour sets are Collections too, so the heatmap is found by type
        rather than by position in ``ax.collections``."""
        fig, axes = plt.subplots(1, 2)
        for ax in axes:
            self._panel(ax, contours=[60, 80])
        bar = uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')

        assert tuple(bar.mappable.get_clim()) == (40.0, 100.0)
        plt.close(fig)

    def test_panels_on_different_scales_are_refused(self):
        """One bar over two scales describes one panel and mislabels the
        other, which is precisely what the hand-rolled version could not
        notice."""
        fig, axes = plt.subplots(1, 2)
        self._panel(axes[0], vmin=40, vmax=100)
        self._panel(axes[1], vmin=20, vmax=120)

        with pytest.raises(ConfigurationError, match='not on one colour scale'):
            uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')
        plt.close(fig)

    def test_a_panel_with_no_heatmap_is_refused(self):
        """A 1-D line cut has no colour scale to describe."""
        fig, ax = plt.subplots()
        Field(data=np.full((6, 9), 1e-3, dtype=complex),
              coords={'depth': np.linspace(5.0, 95.0, 6),
                      'range': np.linspace(100.0, 3000.0, 9)},
              model='Synth', frequencies=100.0).at(depth=50.0).plot(ax=ax)

        with pytest.raises(ConfigurationError, match='no.*heatmap'):
            uacpy.plot.shared_colorbar(fig, ax)
        plt.close(fig)

    def test_no_axes_at_all_is_refused(self):
        fig = plt.figure()
        with pytest.raises(ConfigurationError, match='no axes given'):
            uacpy.plot.shared_colorbar(fig, [])
        plt.close(fig)


class TestAmbiguityIsARegisteredQuantity:
    """A matched-field / range-Doppler ambiguity surface is normalised power in
    dB re its own max. Before it was registered, such a surface could not ride
    on a Field at all — the kind registry is closed on purpose — so example 38
    drew it with raw matplotlib and placed the cells itself."""

    @staticmethod
    def _surface():
        return Field(data=np.linspace(-15.0, 0.0, 20 * 30).reshape(20, 30),
                     coords={'depth': np.linspace(5.0, 95.0, 20),
                             'range': np.linspace(500.0, 5000.0, 30)},
                     model='MFP', kind='ambiguity')

    def test_the_surface_credits_the_model_its_covariance_came_from(self):
        """``plot_matched_field`` credits the model a surface carries, as
        ``plot_field`` does (``Covariance.bartlett`` keeps the covariance's
        engine on the surface)."""
        from uacpy.models.provenance import model_provenance
        surface = self._surface().replace(
            model='OASN', backend='oasn',
            model_source=model_provenance('oases'))
        fig, _ = plots.plot_matched_field(surface)
        try:
            assert fig.get_supxlabel() == (
                'Model: OASN — Henrik Schmidt')
        finally:
            plt.close(fig)

    def test_it_renders_with_its_own_label_and_colormap(self):
        fig, ax = plots.plot_field(self._surface(), vmin=-15, vmax=0)

        assert fig.axes[-1].get_ylabel() == 'Normalised power (dB re max)'
        assert ax.collections[0].get_cmap().name == 'turbo'
        plt.close(fig)

    def test_it_is_a_level_and_not_a_loss(self):
        """More of it is a better match, so a 1-D cut through it must read
        upward — unlike TL, where the least of it is the loudest."""
        from uacpy.visualization.plots._values import _is_loss_view

        assert _is_loss_view(self._surface(), 'dB') is False

    def test_a_kind_outside_the_registry_is_refused(self):
        """The registry stays closed: a silent default is how a mislabelled
        quantity reaches a plot looking correct."""
        surface = self._surface()
        # Past the constructor, which refuses an unknown kind itself: this
        # pins the plotter's own refusal.
        surface._kind = 'not_a_quantity'

        with pytest.raises(ConfigurationError, match='unknown Field kind'):
            plots.plot_field(surface)


# ═══════════════════════════════════════════════════════════════════════════
# Composite plotters pick the view plot_field would pick
# ═══════════════════════════════════════════════════════════════════════════

def _wavefield_pair():
    """Two small (depth, range, time) pressure wavefields."""
    rng = np.random.default_rng(3)
    coords = {'depth': np.linspace(10.0, 50.0, 3),
              'range': np.linspace(100.0, 500.0, 5),
              'time': np.linspace(0.0, 0.1, 8)}
    return [Field(data=rng.normal(size=(3, 5, 8)), coords=coords,
                  model=name, frequencies=100.0, kind='pressure')
            for name in ('A', 'B')]


def test_compare_models_defaults_to_plot_fields_view_of_a_wavefield():
    """A time-domain field has no dB view; ``compare_models`` at its default
    draws the raw samples, as ``plot_field`` does for the same field."""
    a, b = [f.isel(depth=0) for f in _wavefield_pair()]
    fig, axes = compare_models([a, b])
    mesh = next(c for c in axes[0, 0].collections
                if isinstance(c, mcoll.QuadMesh))
    np.testing.assert_allclose(np.asarray(mesh.get_array()).ravel(),
                               np.asarray(a.data, dtype=float).ravel())
    plt.close(fig)


def test_compare_defaults_to_plot_fields_view_of_a_time_trace():
    """``compare`` at its default overlays the raw samples of time traces,
    the view ``plot_field`` picks for a field with a time axis."""
    a, b = [f.at(depth=10.0, range=200.0) for f in _wavefield_pair()]
    fig, ax = compare([a, b])
    np.testing.assert_allclose(ax.lines[0].get_ydata(),
                               np.asarray(a.data, dtype=float).ravel())
    plt.close(fig)


@pytest.mark.parametrize('figsize', [(13.0, 4.6), (12.0, 9.0)])
def test_compare_models_panel_titles_clear_the_figure_title(figsize):
    """On a short wide figure as on a tall one, the panel titles sit under
    the suptitle (a fixed ``top`` fraction let them reach 9 px into it), and
    the shared colorbar spans the panels' height."""
    coords = {'depth': np.linspace(5.0, 95.0, 20),
              'range': np.linspace(100.0, 20000.0, 60)}
    fields = [Field(data=np.full((20, 60), 1e-3 * (k + 1), complex),
                    coords=coords, model=f"M{k}", frequencies=100.0)
              for k in range(2)]
    fig, axes = compare_models(fields, labels=['Kraken — coupled modes',
                                               'Bellhop — Gaussian beams'],
                               figsize=figsize,
                               title='The same chain under two models')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_bottom = fig._suptitle.get_window_extent(renderer).y0
    assert max(ax.get_tightbbox(renderer).y1 for ax in axes.ravel()) \
        <= title_bottom
    bar = fig.axes[-1].get_position()
    panels = [ax.get_position() for ax in axes.ravel()]
    assert bar.y1 == pytest.approx(max(p.y1 for p in panels), abs=1e-3)
    assert bar.y0 == pytest.approx(min(p.y0 for p in panels), abs=1e-3)
    plt.close(fig)


def test_every_multi_field_plotter_takes_a_labelled_dict_and_drops_none():
    """``compare`` refused the ``{label: field}`` dict its two siblings take
    (``expected Field, got str``). All three read the labels from the keys
    and drop a ``None`` entry, a model that did not run."""
    coords = {'depth': np.linspace(10.0, 50.0, 3),
              'range': np.linspace(100.0, 500.0, 5)}
    full = {name: Field(data=(1e-3 * (k + 1)) * np.ones((3, 5), complex),
                        coords=coords, model=name, frequencies=100.0)
            for k, name in enumerate(('Bellhop', 'RAM'))}
    full['Kraken'] = None
    cuts = {k: (v.at(depth=30.0) if v is not None else None)
            for k, v in full.items()}

    fig, ax = compare(cuts)
    assert [line.get_label() for line in ax.lines] == ['Bellhop', 'RAM']
    plt.close(fig)
    fig, axes = compare_models(full)
    assert [a.get_title() for a in axes.ravel()] == ['Bellhop', 'RAM']
    plt.close(fig)
    fig, axes = uacpy.metrics.field_statistics(full, depth=30.0).plot()
    assert [t.get_text() for t in axes[0].get_xticklabels()] == ['Bellhop',
                                                                 'RAM']
    plt.close(fig)
    with pytest.raises(ConfigurationError, match='no fields to plot'):
        compare({'Kraken': None})


@pytest.mark.parametrize('value', ['dB', 'level'])
def test_a_dB_view_of_a_time_trace_is_a_configuration_error(value):
    """Field.dB raises AttributeError on a trace; through a plotter the same
    bad view is a ConfigurationError, as 'magnitude' on a real field is, and the
    samples view still draws."""
    a = _wavefield_pair()[0].at(depth=10.0)
    with pytest.raises(ConfigurationError, match='time-domain'):
        uacpy.plot.plot_field(a, value=value)
    fig, _ = uacpy.plot.plot_field(a, value='real')
    plt.close(fig)


def test_compare_models_default_is_the_dB_view_of_a_pressure_field():
    """For a field that has a dB view the default is that view: the panels and
    the shared colorbar read exactly as with ``value='dB'`` spelled out."""
    coords = {'depth': np.linspace(10.0, 50.0, 3),
              'range': np.linspace(100.0, 500.0, 5)}
    fields = [Field(data=(1e-3 * (k + 1)) * np.ones((3, 5), complex),
                    coords=coords, model=f"M{k}", frequencies=100.0,
                    kind='pressure') for k in range(2)]
    fig_default, axes_default = compare_models(fields)
    fig_dB, axes_dB = compare_models(fields, value='dB')
    for ax_default, ax_dB in zip(axes_default.ravel(), axes_dB.ravel()):
        m_default, m_dB = [next(c for c in ax.collections
                                if isinstance(c, mcoll.QuadMesh))
                           for ax in (ax_default, ax_dB)]
        np.testing.assert_allclose(m_default.get_array(), m_dB.get_array())
    label = lambda fig: fig.axes[-1].get_ylabel()       # the shared colorbar
    assert label(fig_default) == label(fig_dB) and 'dB' in label(fig_dB)
    plt.close(fig_default)
    plt.close(fig_dB)


# ═══════════════════════════════════════════════════════════════════════════
# The seafloor overlay clips to the painted cells
# ═══════════════════════════════════════════════════════════════════════════

def _uniform_pressure_field():
    return Field(data=1e-3 * np.ones((10, 50), complex),
                 coords={'depth': np.arange(5.0, 100.0, 10.0),
                         'range': np.linspace(100.0, 5000.0, 50)},
                 model='Synth', frequencies=100.0,
                 kind='pressure')


def _mesh_x_span(ax):
    mesh = next(c for c in ax.collections if isinstance(c, mcoll.QuadMesh))
    xs = np.asarray(mesh.get_coordinates())[..., 0]
    return float(np.nanmin(xs)), float(np.nanmax(xs))


def test_the_seafloor_overlay_keeps_every_painted_cell_on_the_axis():
    """With ``env=`` the x limits are the mesh's outer cell edges, exactly as
    without it: the overlay clips to what is painted, not to the sample
    centres half a cell inside it."""
    env = Environment(bathymetry=[[0.0, 80.0], [5000.0, 120.0]])
    fig, ax = plot_field(_uniform_pressure_field(), env=env)
    assert ax.get_xlim() == pytest.approx(_mesh_x_span(ax)), (
        f"xlim {ax.get_xlim()} clips the mesh spanning {_mesh_x_span(ax)}")
    fig_bare, ax_bare = plot_field(_uniform_pressure_field())
    assert ax.get_xlim() == pytest.approx(ax_bare.get_xlim())
    plt.close(fig)
    plt.close(fig_bare)


def test_the_animated_wavefield_keeps_every_painted_cell_on_the_axis():
    """``animate_field`` and ``plot_time_snapshots`` paint an image out to the
    cell edges; with ``env=`` the axis still reaches them."""
    from uacpy.visualization.plots.animation import (animate_field,
                                                     plot_time_snapshots)
    rng = np.random.default_rng(0)
    f = Field(data=rng.normal(size=(11, 6, 5)),
              coords={'depth': np.arange(0.0, 101.0, 10.0),
                      'range': np.arange(500.0, 3001.0, 500.0),
                      'time': np.linspace(0.0, 1.0, 5)},
              model='Synth', frequencies=100.0)
    env = Environment(bathymetry=100.0)
    anim = animate_field(f, env=env)
    ax = anim._fig.axes[0]
    left, right = ax.images[0].get_extent()[:2]
    assert ax.get_xlim() == pytest.approx((left, right))
    plt.close(anim._fig)
    fig, axes = plot_time_snapshots({'a': f}, [0.5], env=env)
    ax = np.asarray(axes).ravel()[0]
    assert max(ax.get_xlim()) == pytest.approx(max(ax.images[0].get_extent()[:2]))
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# The dB arrival legend names a hidden arrival once
# ═══════════════════════════════════════════════════════════════════════════

def test_the_dB_legend_names_a_hidden_far_arrival_once():
    """In the dB view the axis reaches the last stem drawn, so an arrival past
    its end is one the floor already hid: the legend says so in ONE entry —
    below the floor, and beyond the axis — rather than counting it under each
    heading as if two arrivals were missing. The legend also sits clear of
    every stem head."""
    # One class per arrival: three class entries make the legend tall enough
    # to reach the surface stem's head when it is pinned to a corner.
    cell = {
        "delays": np.array([1.000, 1.010, 1.050]),
        "amplitudes": np.array([1.0, 0.3, 1e-5]), "phases": np.zeros(3),
        "n_top_bounces": np.array([0, 1, 0]), "n_bot_bounces": np.array([0, 0, 1]),
        "source_angles_deg": np.zeros(3), "receiver_angles_deg": np.zeros(3),
        "delays_imag": np.zeros(3),
    }
    arr = Arrivals(by_receiver=[[[cell]]], receiver_depths=np.array([100.0]),
                   receiver_ranges=np.array([1000.0]), model='Bellhop',
                   frequencies=10e3)
    fig, ax = arr.plot(value='dB', dynamic_range_dB=60.0)
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    qualifiers = [t for t in texts
                  if 'beyond' in t or 'below' in t]
    assert len(qualifiers) == 1, texts
    assert 'below' in qualifiers[0] and 'beyond' in qualifiers[0], texts
    fig.canvas.draw()
    box = ax.get_legend().get_window_extent()
    heads = [ln for ln in ax.lines if ln.get_marker() == 'o']
    covered = [ln for ln in heads if box.contains(*ax.transData.transform(
        (float(ln.get_xdata()[0]), float(ln.get_ydata()[0]))))]
    assert not covered, [(ln.get_xdata()[0], ln.get_ydata()[0])
                         for ln in covered]
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# The environment panel draws the source at r = 0
# ═══════════════════════════════════════════════════════════════════════════

def test_the_environment_panel_draws_the_source_at_the_source_range():
    """Range is measured from the source, so ``env.plot(source=)`` puts the
    star at r = 0 as ``plot_field`` does — also when the bathymetry's first
    node sits further out — and the seafloor runs back to it, the first depth
    held constant as the models hold it."""
    import uacpy
    env = Environment(bathymetry=[[500.0, 100.0], [5000.0, 150.0]])
    fig, ax = env.plot(source=uacpy.Source(depths=50.0, frequencies=1000.0))
    star = next(ln for ln in ax.get_lines() if ln.get_marker() == '*')
    assert float(np.ravel(star.get_xdata())[0]) == 0.0, star.get_xdata()
    seafloor = [ln for ln in ax.get_lines()
                if ln.get_marker() in ('', 'None') and np.size(ln.get_xdata()) >= 2]
    assert any(float(np.min(ln.get_xdata())) <= 0.0 for ln in seafloor), (
        [float(np.min(ln.get_xdata())) for ln in seafloor])
    assert min(ax.get_xlim()) <= 0.0
    plt.close(fig)


class TestModalSpeedPlots:
    """Phase speed, group speed and dispersion — what the eigenvalue MEANS,
    as opposed to ``plot_mode_wavenumbers``, which draws Re(k) itself."""

    def _modes_at(self, f, n=6, group=False):
        depths = np.linspace(0.0, 100.0, 21)
        phi = np.sin(np.outer(depths, np.arange(1, n + 1)) * np.pi / 100.0)
        kz = (np.arange(n) + 0.5) * np.pi / 100.0
        k = np.sqrt((2 * np.pi * f / 1500.0) ** 2 - kz ** 2 + 0j)
        gv = None
        if group:
            # Below the phase speed, as waveguide dispersion requires.
            gv = 2 * np.pi * f / np.real(k) - 10.0 * np.arange(1, n + 1)
        return Modes(k=k, phi=phi, depths=depths, group_speeds=gv,
                     model='Test', frequencies=float(f))

    def test_mode_speeds_draws_phase_speed_alone_without_group(self):
        m = self._modes_at(200.0, group=False)
        fig, ax = plots.plot_mode_speeds(m)
        # One line: the phase speed. No group speed exists to draw.
        assert len(ax.lines) == 1
        assert np.allclose(ax.lines[0].get_ydata(), m.phase_speeds)
        plt.close(fig)

    @pytest.mark.parametrize('name', ['plot_mode_speeds',
                                      'plot_mode_wavenumbers'])
    def test_the_mode_index_axis_names_only_whole_modes(self, name):
        """Mode 1.5 does not exist; three modes drew ticks every quarter
        mode on both per-mode plots, where plot_modes_heatmap already
        forced integers."""
        fig, ax = getattr(plots, name)(self._modes_at(200.0, n=3))
        try:
            ticks = [t for t in ax.get_xticks()
                     if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
            assert ticks and all(float(t).is_integer() for t in ticks), ticks
        finally:
            plt.close(fig)

    def test_mode_speeds_overlays_group_speed_when_present(self):
        m = self._modes_at(200.0, group=True)
        fig, ax = plots.plot_mode_speeds(m)
        assert len(ax.lines) == 2
        assert np.allclose(ax.lines[1].get_ydata(), m.group_speeds)
        plt.close(fig)

    def test_mode_attenuation_rules_the_seabed_sound_speed_once(self):
        """``seabed_sound_speed=`` draws the dashed seabed rule at that
        speed, the spelling every seabed speed takes; two mode sets
        overlaid on one ``ax=`` draw it once."""
        k = 2 * np.pi * 200.0 / np.array([1500.0, 1600.0, 1700.0]) \
            + 1j * np.array([1e-5, 1e-4, 1e-3])
        m = Modes(k=k, phi=np.ones((5, 3)), depths=np.linspace(0, 100, 5),
                  model='Test', frequencies=200.0)
        fig, ax = plots.plot_mode_attenuation(m, seabed_sound_speed=1650.0)
        try:
            plots.plot_mode_attenuation(m, ax=ax, seabed_sound_speed=1650.0)
            rules = [ln for ln in ax.lines if ln.get_gid() == 'seabed-speed-1650']
            assert len(rules) == 1
            assert np.allclose(rules[0].get_xdata(), 1650.0)
        finally:
            plt.close(fig)

    def test_mode_speeds_marks_the_trapped_leaky_boundary(self):
        m = self._modes_at(200.0)
        cp = np.sort(m.phase_speeds)
        # Split ASYMMETRICALLY, between the 2nd and 3rd of six modes. A median
        # split leaves sum(cp <= cb) == sum(cp >= cb), so the assertion passes
        # whichever way the comparison runs -- it cannot see the direction it
        # exists to check, and inverting '<=' in the source left it green.
        cb = float(0.5 * (cp[1] + cp[2]))
        n_below, n_above = int(np.sum(cp <= cb)), int(np.sum(cp >= cb))
        assert n_below == 2 and n_above == 4 and n_below != n_above
        fig, ax = plots.plot_mode_speeds(m, seabed_sound_speed=cb)
        assert any(np.allclose(ln.get_ydata(), cb) for ln in ax.lines)
        assert any(f'{n_below} trapped' in t.get_text() for t in ax.texts)
        assert not any(f'{n_above} trapped' in t.get_text() for t in ax.texts)
        plt.close(fig)

    def test_dispersion_places_a_differenced_group_speed_at_the_midpoint(self):
        # group_speeds_between estimates d(omega)/dk for the PAIR, so it
        # belongs at (f0 + f1)/2. Plotting it at the left endpoint shifted the
        # curve half a step on the plot used to read off the Airy frequency.
        sets = [self._modes_at(f, group=False) for f in (100.0, 200.0)]
        fig, ax = Modes.dispersion(sets).plot(n_modes=1)
        phase, group = ax.lines[0], ax.lines[1]
        assert list(phase.get_xdata()) == [100.0, 200.0]
        assert list(group.get_xdata()) == [150.0]
        plt.close(fig)

    def test_dispersion_uses_the_solver_value_at_its_own_frequency(self):
        # A reported group speed is AT that frequency, not between two.
        sets = [self._modes_at(f, group=True) for f in (100.0, 200.0)]
        fig, ax = Modes.dispersion(sets).plot(n_modes=1)
        assert list(ax.lines[1].get_xdata()) == [100.0, 200.0]
        plt.close(fig)

    def test_mode_speeds_draws_the_seabed_speed_the_result_records(self):
        """``seabed_sound_speed=None`` is the result's own fluid half-space speed
        (``media.halfspace_sound_speed``), counted by ``Modes.trapped``; a
        result recording none draws no boundary."""
        from uacpy.core.results import MediaTable
        m = self._modes_at(200.0)
        cp = np.sort(m.phase_speeds)
        cb = float(0.5 * (cp[1] + cp[2]))
        own = Modes(k=m.k, phi=m.phi, depths=m.depths, model='Test',
                    frequencies=200.0,
                    media=MediaTable(water_density=1.0,
                                     halfspace_sound_speed=cb))
        fig, ax = plots.plot_mode_speeds(own)
        assert any(np.allclose(ln.get_ydata(), cb) for ln in ax.lines)
        assert any(f'{int(np.sum(own.trapped))} trapped' in t.get_text()
                   for t in ax.texts)
        plt.close(fig)
        fig, ax = plots.plot_mode_speeds(m)
        assert len(ax.lines) == 1 and not ax.texts
        plt.close(fig)

    def test_mode_speeds_rejects_a_non_modes_result(self):
        with pytest.raises(ConfigurationError,
                           match='expected Modes, got Rays'):
            plots.plot_mode_speeds(_rays())

    # ── the seabed label keeps clear of the curve ────────────────────────
    #
    # The label sits in the band just above the ``seabed_sound_speed`` rule, which is
    # the one band the phase-speed curve is certain to enter: cp rises with
    # mode index and leaves the rule at the trapped/leaky crossing. So the
    # label has to go to whichever end of the axis is farther from that
    # crossing. Neither fixed end works, and both failures are measured in
    # ``test_neither_fixed_end_clears_the_curve_on_its_own`` below.

    def _modes_rising(self, n=12, f=200.0):
        """A mode set whose phase speed rises monotonically across the panel,
        so the crossing can be placed anywhere by choosing ``seabed_sound_speed``."""
        return self._modes_at(f, n=n)

    @staticmethod
    def _seabed_sound_speed_at(cp, fraction):
        """``seabed_sound_speed`` placing the trapped/leaky crossing ``fraction`` of the
        way along the mode axis."""
        i = int(round(fraction * (cp.size - 1)))
        return float(0.5 * (cp[i] + cp[min(i + 1, cp.size - 1)]))

    @staticmethod
    def _curve_points_inside_label(fig, ax):
        """How many points of the phase-speed curve fall inside the seabed
        label's rendered box.

        The polyline is resampled densely rather than tested at its vertices:
        a segment can cross the label with no vertex inside it, which is what
        the collision looked like on the figure that exposed this.
        """
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label = next(t for t in ax.texts if 'trapped' in t.get_text())
        box = label.get_window_extent(renderer)
        line = ax.lines[0]
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        s = np.linspace(0.0, x.size - 1, 4000)
        pts = ax.transData.transform(np.column_stack((
            np.interp(s, np.arange(x.size), x),
            np.interp(s, np.arange(y.size), y))))
        inside = ((pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1)
                  & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1))
        return int(inside.sum())

    @pytest.mark.parametrize('fraction, expected_side', [
        (0.85, 'left'), (0.70, 'left'),          # crossing right -> label left
        (0.25, 'right'), (0.10, 'right'),        # crossing left  -> label right
    ])
    def test_the_seabed_label_sits_at_the_end_away_from_the_crossing(
            self, fraction, expected_side):
        m = self._modes_rising()
        cp = np.sort(m.phase_speeds)
        fig, ax = plots.plot_mode_speeds(
            m, seabed_sound_speed=self._seabed_sound_speed_at(cp, fraction))
        try:
            label = next(t for t in ax.texts if 'trapped' in t.get_text())
            assert label.get_ha() == expected_side
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('fraction', [0.85, 0.70, 0.50, 0.25, 0.10])
    def test_the_seabed_label_never_overlaps_the_phase_speed_curve(
            self, fraction):
        """The property the placement rule exists for, measured on the
        rendered figure rather than inferred from the coordinates."""
        m = self._modes_rising()
        cp = np.sort(m.phase_speeds)
        fig, ax = plots.plot_mode_speeds(
            m, seabed_sound_speed=self._seabed_sound_speed_at(cp, fraction))
        try:
            hits = self._curve_points_inside_label(fig, ax)
            assert hits == 0, (
                f"crossing at {fraction:.0%} of the panel: {hits} points of "
                f"the phase-speed curve fall inside the seabed label")
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('seabed_speed_of, expected_side', [
        ('above_all', 'left'),     # every mode trapped, curve below the rule
        ('below_all', 'right'),    # every mode leaky, curve above it
    ])
    def test_a_channel_with_no_crossing_places_the_label_at_the_far_end(
            self, seabed_speed_of, expected_side):
        """Both degenerate ends of the rule: with no crossing the trapped
        fraction is 1 or 0, and the label goes to the far end either way."""
        m = self._modes_rising()
        cp = np.sort(m.phase_speeds)
        cb = cp.max() * 1.05 if seabed_speed_of == 'above_all' else cp.min() * 0.95
        fig, ax = plots.plot_mode_speeds(m, seabed_sound_speed=cb)
        try:
            label = next(t for t in ax.texts if 'trapped' in t.get_text())
            assert label.get_ha() == expected_side
            assert self._curve_points_inside_label(fig, ax) == 0
        finally:
            plt.close(fig)

    def test_neither_fixed_end_clears_the_curve_on_its_own(self):
        """Why the rule is a comparison and not a constant.

        Drawn by hand at each fixed end, on the crossing position that end
        fails at, and measured the same way. If either of these ever comes
        back clear, the placement rule can be simplified to that constant —
        so the numbers are asserted non-zero rather than merely recorded.
        """
        m = self._modes_rising()
        cp = np.sort(m.phase_speeds)
        for fraction, ha, x in ((0.85, 'right', 0.99), (0.10, 'left', 0.01)):
            cb = self._seabed_sound_speed_at(cp, fraction)
            fig, ax = plots.plot_mode_speeds(m)
            try:
                ax.axhline(cb, color='C3', ls='--', lw=1.0)
                ax.text(x, cb, f' seabed $c_p$ = {cb:g} m/s — n trapped',
                        color='C3', fontsize='small', va='bottom', ha=ha,
                        transform=ax.get_yaxis_transform())
                hits = self._curve_points_inside_label(fig, ax)
                assert hits > 0, (
                    f"a label pinned {ha} no longer collides at a crossing "
                    f"{fraction:.0%} along — the rule could be a constant")
            finally:
                plt.close(fig)

    def test_dispersion_draws_two_curves_per_mode(self):
        sets = [self._modes_at(f, group=True) for f in (100.0, 150.0, 200.0)]
        fig, ax = Modes.dispersion(sets).plot(n_modes=3)
        assert len(ax.lines) == 6            # phase + group for each of 3
        plt.close(fig)

    def test_dispersion_sorts_by_frequency_so_input_order_is_free(self):
        freqs = (200.0, 100.0, 150.0)
        sets = [self._modes_at(f, group=True) for f in freqs]
        fig, ax = Modes.dispersion(sets).plot(n_modes=1)
        x = ax.lines[0].get_xdata()
        assert list(x) == sorted(freqs)
        plt.close(fig)

    def test_dispersion_needs_more_than_one_frequency(self):
        with pytest.raises(ConfigurationError, match='two or more'):
            Modes.dispersion([self._modes_at(100.0)])

    def test_dispersion_rejects_duplicate_frequencies(self):
        with pytest.raises(ConfigurationError, match='distinct'):
            Modes.dispersion([self._modes_at(100.0),
                              self._modes_at(100.0)])

    def test_dispersion_takes_a_sequence_not_a_mapping_of_frequency(self):
        """The parameter is named ``modes_by_frequency`` and the guide read
        that as a mapping. Iterating a dict yields its KEYS, so the mistake
        arrives as a float where a result was expected -- say so by name."""
        sets = [self._modes_at(100.0), self._modes_at(200.0)]
        fig, ax = Modes.dispersion(sets).plot()
        plt.close(fig)
        with pytest.raises(ConfigurationError, match='sequence of Modes'):
            Modes.dispersion({m.f0: m for m in sets})
        with pytest.raises(ConfigurationError, match=r'Modes\.dispersion'):
            plots.plot_dispersion(sets)

    def test_dispersion_rejects_modes_without_a_frequency(self):
        m = self._modes_at(100.0)
        bare = Modes(k=m.k, phi=m.phi, depths=m.depths, model='Test')
        with pytest.raises(ConfigurationError, match='frequency'):
            Modes.dispersion([m, bare])

    def test_dispersion_skips_frequencies_below_a_mode_cutoff(self):
        # A mode that does not exist at the low frequencies must not be
        # plotted there -- and must not shift the other modes' samples.
        few = self._modes_at(100.0, n=2, group=True)
        many = self._modes_at(200.0, n=5, group=True)
        more = self._modes_at(300.0, n=5, group=True)
        fig, ax = Modes.dispersion([few, many, more]).plot(n_modes=4)
        mode1_x = ax.lines[0].get_xdata()
        assert list(mode1_x) == [100.0, 200.0, 300.0]
        mode4_x = ax.lines[-2].get_xdata()    # last mode's phase curve
        assert list(mode4_x) == [200.0, 300.0]
        plt.close(fig)


class TestGreensFunctionPlot:
    """|G(k_r, z)|: what a wavenumber-integration solver computes before the
    Hankel transform to range. The ridges in k_r are the normal modes."""

    def _grn(self, nk=64, nrd=11, nfreq=1, nsd=1):
        rng = np.random.default_rng(0)
        G = rng.normal(size=(nfreq, nsd, nrd, nk)) + 0j
        # A pole at a known wavenumber index, so alignment is testable.
        G[0, 0, :, 20] *= 50.0
        c = np.linspace(1800.0, 1400.0, nk)        # decreasing, as stored
        return GreensFunction(
            data=G.astype(np.complex64), phase_speeds=c,
            receiver_depths=np.linspace(0.0, 100.0, nrd),
            source_depths=np.linspace(10.0, 20.0, nsd),
            frequencies=200.0 if nfreq == 1 else np.linspace(
                200.0, 300.0, nfreq),
            title='SCOOTER - test', model='Scooter')

    def test_an_unset_dynamic_range_draws_the_stated_60_dB_window(self):
        fig, ax = plots.plot_greens_function(self._grn())
        mesh = next(c for c in ax.collections
                    if isinstance(c, mcoll.QuadMesh))
        assert mesh.get_clim() == (-60.0, 0.0)
        plt.close(fig)

    def test_image_axes_are_wavenumber_and_depth(self):
        fig, ax = plots.plot_greens_function(self._grn())
        assert 'k_r' in ax.get_xlabel()
        assert ax.get_ylabel() == 'Depth (m)'
        # Depth increases downward, like every other uacpy depth axis.
        assert ax.get_ylim()[0] > ax.get_ylim()[1]
        plt.close(fig)

    def test_wavenumber_axis_is_omega_over_the_stored_phase_speed(self):
        grn = self._grn()
        fig, ax = plots.plot_greens_function(grn)
        expected = 2 * np.pi * 200.0 / grn.phase_speeds
        lo, hi = ax.get_xlim()
        assert lo <= expected.min() and hi >= expected.max()
        plt.close(fig)

    def test_depth_cut_draws_a_line_at_the_nearest_stored_depth(self):
        grn = self._grn()
        fig, ax = plots.plot_greens_function(grn, depth=52.0)
        assert len(ax.lines) == 1
        assert len(ax.lines[0].get_xdata()) == len(grn.phase_speeds)
        # 50 m is the nearest stored depth to 52 m on this grid.
        assert '50' in ax.get_title()
        plt.close(fig)

    @pytest.mark.parametrize('knob', [{'cmap': 'magma'},
                                      {'show_colorbar': False}])
    def test_a_colour_knob_on_the_cut_is_refused_not_dropped(self, knob):
        """The cut is a line with no colour axis: a colour knob given with
        ``depth=`` used to be dropped without a word, where ``plot_field``
        and the reflection view refuse a knob their branch cannot use."""
        name = next(iter(knob))
        with pytest.raises(ConfigurationError,
                           match=f"{name}= has no effect on the depth= cut"):
            plots.plot_greens_function(self._grn(), depth=52.0, **knob)
        assert not plt.get_fignums()
        fig, ax = plots.plot_greens_function(self._grn(), **knob)
        plt.close(fig)

    def test_modes_overlay_draws_one_line_per_eigenvalue(self):
        grn = self._grn()
        n = 4
        depths = np.linspace(0.0, 100.0, 11)
        modes = Modes(k=np.linspace(0.80, 0.74, n) + 0j,
                      phi=np.zeros((11, n)), depths=depths,
                      model='Test', frequencies=200.0)
        fig, ax = plots.plot_greens_function(grn, modes=modes)
        overlaid = [ln for ln in ax.lines
                    if len(set(np.round(ln.get_xdata(), 9))) == 1]
        assert len(overlaid) == n
        plt.close(fig)

    def test_the_kraken_overlay_joins_the_footnote(self):
        """The overlaid Modes are a model result: the figure credits their
        model (the Green's function read from a file carries none)."""
        from uacpy.models.provenance import model_provenance
        depths = np.linspace(0.0, 100.0, 11)
        modes = Modes(k=np.linspace(0.80, 0.74, 4) + 0j,
                      phi=np.zeros((11, 4)), depths=depths, model='Kraken',
                      frequencies=200.0,
                      model_source=model_provenance('acoustics_toolbox'))
        fig, _ = plots.plot_greens_function(self._grn(), modes=modes)
        try:
            assert fig.get_supxlabel() == (
                'Model: Kraken — Michael B. Porter')
        finally:
            plt.close(fig)

    def test_rejects_something_that_is_not_a_greens_function(self):
        with pytest.raises(ConfigurationError, match='expected a GreensFunction'):
            plots.plot_greens_function({'G': np.zeros((1, 1, 2, 2))})

    def test_rejects_a_sparc_snapshot(self):
        snap = GreensFunction(
            data=np.ones((3, 1, 2, 8), np.complex64),
            phase_speeds=np.linspace(1800.0, 1400.0, 8),
            receiver_depths=[10.0, 20.0], source_depths=[5.0],
            frequencies=50.0, times=[0.0, 0.1, 0.2])
        with pytest.raises(ConfigurationError, match='output TIMES'):
            plots.plot_greens_function(snap)

    def test_plot_method_draws_the_same_image(self):
        grn = self._grn()
        fig_a, ax_a = plots.plot_greens_function(grn)
        fig_b, ax_b = grn.plot()
        np.testing.assert_array_equal(ax_a.collections[0].get_array(),
                                      ax_b.collections[0].get_array())
        assert ax_a.get_title() == ax_b.get_title()
        plt.close(fig_a)
        plt.close(fig_b)

    def test_a_later_frequency_slab_is_drawn_on_its_own_axis(self):
        grn = self._grn(nfreq=2)
        fig, ax = plots.plot_greens_function(grn, frequency_index=1)
        expected = 2 * np.pi * 300.0 / grn.phase_speeds
        lo, hi = ax.get_xlim()
        assert lo <= expected.min() and hi >= expected.max()
        assert '300 Hz' in ax.get_title()
        plt.close(fig)

    def test_rejects_an_out_of_range_slab_index(self):
        with pytest.raises(ConfigurationError, match='frequency_index'):
            plots.plot_greens_function(self._grn(), frequency_index=7)
        with pytest.raises(ConfigurationError, match='source_index'):
            plots.plot_greens_function(self._grn(), source_index=7)

    def test_rejects_a_non_modes_overlay(self):
        with pytest.raises(ConfigurationError, match='modes='):
            plots.plot_greens_function(self._grn(), modes=_rays())


def _sampling(frequency, c_low, c_high, delta_k, **kw):
    """``acoustics.wavenumber_sampling`` with the window and step given in
    order, for these tests."""
    return uacpy.acoustics.wavenumber_sampling(
        frequency, c_low=c_low, c_high=c_high, delta_k=delta_k, **kw)


def _sampled_axis(*args, **kw):
    """The picture of :func:`_sampling`'s record, ``ws.plot()``."""
    return _sampling(*args, **kw).plot()


class TestWavenumberSamplingPlot:
    """The Hankel transform's sampling: the window that decides which physics
    is carried, and the step that sets the alias period, computed by
    ``acoustics.wavenumber_sampling`` and drawn by its record's ``.plot()``."""

    def test_the_record_holds_what_the_picture_shows(self):
        """The window, the period and the verdict are numbers on the record,
        and the plotter draws that record only."""
        ws = _sampling(200.0, 1400.0, 1e9, 2 * np.pi / 2900.0, rmax=5000.0,
                       water_sound_speed=1500.0, seabed_sound_speed=1700.0)
        omega = 2 * np.pi * 200.0
        assert ws.k_min == pytest.approx(omega / 1e9)
        assert ws.k_max == pytest.approx(omega / 1400.0)
        assert ws.alias_period == pytest.approx(2900.0)
        assert ws.fits is False
        assert ws.water_wavenumber == pytest.approx(omega / 1500.0)
        assert ws.seabed_wavenumber == pytest.approx(omega / 1700.0)
        with pytest.raises(ConfigurationError, match='wavenumber_sampling'):
            plots.plot_wavenumber_sampling(200.0)
        with pytest.raises(TypeError, match='positional'):
            plots.plot_wavenumber_sampling(200.0, 1400.0, 1e9, 1e-3)
        assert not plt.get_fignums()

    def test_the_title_states_its_ranges_in_km(self):
        """The alias period and the farthest receiver are ranges: km, the
        unit of every range axis in the package."""
        fig, ax = _sampled_axis(200.0, 1400.0, 1e9, 2 * np.pi / 62832.0,
                                rmax=60000.0)
        try:
            title = ax.get_title()
            assert '= 62.8 km' in title and 'farthest receiver 60 km' in title
            assert ' m ' not in title and not title.endswith(' m')
        finally:
            plt.close(fig)

    def test_window_spans_omega_over_c_high_to_omega_over_c_low(self):
        f, c_lo, c_hi = 200.0, 1400.0, 1e9
        fig, ax = _sampled_axis(f, c_lo, c_hi, 1e-3)
        omega = 2 * np.pi * f
        lo, hi = ax.get_xlim()
        # c_low sets the LARGEST wavenumber -- the easy one to get backwards.
        assert hi >= omega / c_lo - 1e-9
        assert lo <= omega / c_hi + 1e-9
        plt.close(fig)

    def test_says_the_field_folds_when_the_farthest_range_exceeds_the_alias_period(self):
        dk = 2 * np.pi / 2900.0                      # alias period 2900 m
        fig, ax = _sampled_axis(200.0, 1400.0, 1e9, dk,
                                                 rmax=5000.0)
        assert 'BEYOND' in ax.get_title()
        plt.close(fig)

    def test_says_it_fits_when_the_farthest_range_is_inside_the_alias_period(self):
        dk = 2 * np.pi / 22000.0
        fig, ax = _sampled_axis(200.0, 1400.0, 1e9, dk,
                                                 rmax=5000.0)
        # "inside" must NOT be reported as sufficient: this book's own ch05
        # has a run that is inside the period and still 4.86 dB out.
        assert 'is inside it' in ax.get_title()
        assert 'necessary, not sufficient' in ax.get_title()
        assert 'BEYOND' not in ax.get_title()
        plt.close(fig)

    def test_alias_period_is_two_pi_over_delta_k(self):
        fig, ax = _sampled_axis(200.0, 1400.0, 1e9, 2 * np.pi / 7000.0)
        assert ax.get_title().endswith('= 7 km')
        plt.close(fig)

    def test_a_seabed_slower_than_the_water_has_no_trapped_band(self):
        """There is no critical angle, so there is nothing to trap. Drawn
        blind the span came out reversed and kept the label -- a picture of a
        trapped band over a channel that has none."""
        fig, ax = _sampled_axis(200.0, 1400.0, 1e9, 1e-3,
                                                 water_sound_speed=1500.0,
                                                 seabed_sound_speed=1450.0)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any('no trapped band' in t for t in labels), labels
        plt.close(fig)

    def test_a_faster_seabed_gets_its_trapped_band(self):
        fig, ax = _sampled_axis(200.0, 1400.0, 1e9, 1e-3,
                                                 water_sound_speed=1500.0,
                                                 seabed_sound_speed=1700.0)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'trapped band' in labels, labels
        plt.close(fig)

    def test_rejects_a_window_whose_bounds_are_the_wrong_way_round(self):
        with pytest.raises(ConfigurationError, match='c_high'):
            _sampling(200.0, 1700.0, 1500.0, 1e-3)

    def test_rejects_a_non_positive_step(self):
        with pytest.raises(ConfigurationError, match='delta_k'):
            _sampling(200.0, 1400.0, 1e9, 0.0)

    def test_rejects_a_non_positive_marked_speed(self):
        """The optional marks were unchecked: a truthiness test dropped an
        explicit 0.0 without a word, and a negative speed drew its line at a
        negative wavenumber and stretched the axis to reach it."""
        with pytest.raises(ConfigurationError, match='water_sound_speed'):
            _sampling(200.0, 1400.0, 1e9, 1e-3,
                                           water_sound_speed=0.0)
        with pytest.raises(ConfigurationError, match='seabed_sound_speed'):
            _sampling(200.0, 1400.0, 1e9, 1e-3,
                                           seabed_sound_speed=-1700.0)

    def test_the_water_speed_and_range_carry_their_unit_names(self):
        with pytest.raises(TypeError,
                           match="unexpected keyword argument 'c_water'"):
            _sampling(200.0, 1400.0, 1e9, 1e-3,
                                           c_water=1500.0)
        with pytest.raises(TypeError,
                           match="unexpected keyword argument 'r_max'"):
            _sampling(200.0, 1400.0, 1e9, 1e-3,
                                           r_max=5000.0)

    def test_rejects_a_non_positive_range(self):
        with pytest.raises(ConfigurationError, match='rmax'):
            _sampling(200.0, 1400.0, 1e9, 1e-3,
                                           rmax=-5000.0)


class TestMatchedFieldSurface:
    """``plot_matched_field`` — the ambiguity Field a replica bank scores."""

    @staticmethod
    def _surface(peak_x=3000.0, peak_z=40.0):
        x = np.linspace(500.0, 6000.0, 45)
        z = np.linspace(5.0, 95.0, 25)
        X, Z = np.meshgrid(x, z)
        S = np.exp(-(((X - peak_x) / 400.0) ** 2 + ((Z - peak_z) / 8.0) ** 2)) + 0.01
        return x, z, S

    @classmethod
    def _grid(cls, peak_x=3000.0, peak_z=40.0):
        from uacpy.core.results import ambiguity_field
        x, z, S = cls._surface(peak_x, peak_z)
        return x, z, S, ambiguity_field(S, {'depth': z, 'range': x},
                                        reference_unit='1')

    def test_depth_runs_downward(self):
        x, z, S, field = self._grid()
        fig, ax = plots.plot_matched_field(field)
        bottom, top = ax.get_ylim()
        assert bottom > top
        plt.close(fig)

    def test_a_second_call_on_a_shared_axis_keeps_depth_downward(self):
        """The limit is SET, not toggled: ``invert_yaxis`` twice on a shared-y
        pair would undo itself and draw depth upward with every check passing."""
        x, z, S, field = self._grid()
        fig, ax = plots.plot_matched_field(field)
        plots.plot_matched_field(field, ax=ax)
        bottom, top = ax.get_ylim()
        assert bottom > top
        plt.close(fig)

    def test_the_peak_marker_lands_on_the_maximum(self):
        x, z, S, field = self._grid(peak_x=2000.0, peak_z=70.0)
        fig, ax = plots.plot_matched_field(field)
        iz, ix = np.unravel_index(int(np.argmax(S)), S.shape)
        marked = [line.get_xydata()[0] for line in ax.lines
                  if line.get_marker() == '+']
        assert marked, 'no peak marker drawn'
        assert marked[0][0] == pytest.approx(x[ix] / 1000.0, abs=1e-9)
        assert marked[0][1] == pytest.approx(z[iz], abs=1e-9)
        plt.close(fig)

    def test_a_known_source_uses_the_package_source_marker(self):
        """A true source position is drawn with the same marker every other
        uacpy plot marks a source with, not a locally invented one."""
        from uacpy.visualization.style import SOURCE_MARKER_STYLE
        x, z, S, field = self._grid()
        fig, ax = plots.plot_matched_field(field, true_position=(3000.0, 40.0))
        stars = [line for line in ax.lines
                 if line.get_marker() == SOURCE_MARKER_STYLE['marker']]
        assert len(stars) == 1
        assert stars[0].get_xydata()[0][0] == pytest.approx(3.0, abs=1e-9)
        plt.close(fig)

    def test_the_covariance_surface_of_one_frequency_and_y_plane_plots(self):
        """``Covariance.bartlett`` / ``.mvdr`` return a Field on
        ``(frequency, depth, x, y)``. A single-frequency run over a
        range/depth grid holds one value on both ends, and it plots without
        the caller selecting anything."""
        from uacpy.core.results import ambiguity_field
        x, z, S = self._surface()
        field = ambiguity_field(S[None, :, :, None],
                                {'frequency': [200.0], 'depth': z, 'x': x,
                                 'y': [0.0]}, reference_unit='Pa²/Hz')
        fig, ax = plots.plot_matched_field(field)
        assert ax.get_xlabel() == 'Candidate x (km)'
        plt.close(fig)

    def test_refuses_to_pick_a_frequency_out_of_a_multi_frequency_surface(self):
        """Choosing a frequency is the caller's decision."""
        from uacpy.core.results import ambiguity_field
        x, z, S = self._surface()
        multi = ambiguity_field(np.stack([S, 0.5 * S])[..., None],
                                {'frequency': [100.0, 200.0], 'depth': z,
                                 'x': x, 'y': [0.0]}, reference_unit='1')
        with pytest.raises(ConfigurationError, match=r'frequency=\.\.\.'):
            plots.plot_matched_field(multi)

    def test_refuses_to_pick_a_y_plane_out_of_a_three_dimensional_grid(self):
        """A grid with several ``y`` planes was silently drawn as its first
        one -- a slice of a search under a title claiming the whole of it."""
        from uacpy.core.results import ambiguity_field
        x, z, S = self._surface()
        volume = ambiguity_field(np.repeat(S[:, :, None], 3, axis=2),
                                 {'depth': z, 'x': x,
                                  'y': [0.0, 100.0, 200.0]},
                                 reference_unit='1')
        with pytest.raises(ConfigurationError, match="'y'"):
            plots.plot_matched_field(volume)

    def test_refuses_a_field_that_is_not_an_ambiguity_surface(self):
        from uacpy.core.results import Field
        x, z, S = self._surface()
        tl = Field(data=S, coords={'depth': z, 'range': x})
        with pytest.raises(ConfigurationError, match='ambiguity Field'):
            plots.plot_matched_field(tl)

    def test_a_degenerate_candidate_does_not_refuse_the_surface(self):
        """``mvdr`` leaves NaN at a candidate position the forward model put
        no energy at -- documented behaviour, not a broken run. Taking the
        peak with ``max`` let one such cell out of thousands refuse the whole
        picture, and blame the array geometry for it."""
        from uacpy.core.results import ambiguity_field
        x, z, S = self._surface(peak_x=2000.0, peak_z=70.0)
        S[0, 0] = np.nan
        field = ambiguity_field(S, {'depth': z, 'range': x},
                                reference_unit='1')
        fig, ax = plots.plot_matched_field(field)
        iz, ix = np.unravel_index(int(np.nanargmax(S)), S.shape)
        marked = [line.get_xydata()[0] for line in ax.lines
                  if line.get_marker() == '+']
        assert marked[0][0] == pytest.approx(x[ix] / 1000.0, abs=1e-9)
        plt.close(fig)

    def test_a_zero_scored_candidate_lands_on_the_floor_not_at_minus_inf(self):
        """``bartlett`` scores the same degenerate cell as an exact zero,
        ``-inf`` dB on the Field; it is drawn on the floor, and neither the
        Field nor the plot raises a RuntimeWarning."""
        from uacpy.core.results import ambiguity_field
        x, z, S = self._surface()
        S[0, 0] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            field = ambiguity_field(S, {'depth': z, 'range': x},
                                    reference_unit='1')
            fig, ax = plots.plot_matched_field(field, dynamic_range_dB=20.0)
        drawn = np.asarray(ax.collections[0].get_array())
        assert np.isfinite(drawn).all()
        assert float(np.min(drawn)) == pytest.approx(-20.0)
        plt.close(fig)

    def test_the_marker_key_can_be_dropped_for_a_grid_of_panels(self):
        x, z, S, field = self._grid()
        fig, ax = plots.plot_matched_field(field, true_position=(3000.0, 40.0),
                                           show_legend=False)
        assert ax.get_legend() is None
        plt.close(fig)


class TestAmbiguityDecibelScale:
    """``plot_ambiguity(reference='peak')`` — sidelobes live tens of dB
    down."""

    @staticmethod
    def _chi():
        delays = np.linspace(-0.004, 0.004, 17)
        doppler = np.linspace(-60.0, 60.0, 13)
        chi = np.full((doppler.size, delays.size), 0.001)
        chi[6, 8] = 1.0
        return delays, doppler, chi

    def test_the_default_stays_linear(self):
        delays, doppler, chi = self._chi()
        fig, ax = plots.plot_ambiguity(delays, doppler, chi)
        assert ax.images[0].get_array().max() == pytest.approx(1.0)
        plt.close(fig)

    def test_decibels_are_relative_to_the_peak_and_floored(self):
        delays, doppler, chi = self._chi()
        fig, ax = plots.plot_ambiguity(delays, doppler, chi,
                                       reference='peak', dynamic_range_dB=40.0)
        data = ax.images[0].get_array()
        assert data.max() == pytest.approx(0.0, abs=1e-9)
        assert data.min() == pytest.approx(-40.0, abs=1e-9)
        assert ax.images[0].get_clim() == (-40.0, 0.0)
        plt.close(fig)

    def test_rejects_a_surface_with_no_positive_peak(self):
        delays, doppler, chi = self._chi()
        with pytest.raises(ConfigurationError, match='dB scale'):
            plots.plot_ambiguity(delays, doppler, np.zeros_like(chi),
                                 reference='peak')


class TestBroadbandReflectionOrientation:
    """``ReflectionCoefficient.plot()`` on a broadband result."""

    @staticmethod
    def _rc():
        theta = np.linspace(0.0, 90.0, 31)
        freqs = np.linspace(50.0, 2000.0, 10)
        R = np.tile(np.linspace(1.0, 0.0, 31)[:, None], (1, 10))
        return ReflectionCoefficient(angles_deg=theta, magnitude=R, phase=np.zeros_like(R),
                                     frequencies=freqs, model='Bounce')

    def test_frequency_is_on_the_abscissa_by_default(self):
        fig, ax = self._rc().plot()
        assert 'Frequency' in ax.get_xlabel()
        assert 'angle' in ax.get_ylabel().lower()
        plt.close(fig)

    def test_angle_on_x_transposes_both_axes_and_the_data(self):
        """``R`` is stored ``(angle, frequency)``; the swap reads that layout
        rather than inferring it from whichever axis length happens to match."""
        fig, ax = self._rc().plot(angle_on_x=True)
        assert 'angle' in ax.get_xlabel().lower()
        assert 'Frequency' in ax.get_ylabel()
        plt.close(fig)

    def test_hertz_labelling_is_available_for_a_low_band(self):
        fig, ax = self._rc().plot(angle_on_x=True, frequency_unit='Hz')
        assert '(Hz)' in ax.get_ylabel()
        plt.close(fig)

    def test_rejects_an_unknown_frequency_unit(self):
        with pytest.raises(ConfigurationError, match='frequency_unit'):
            self._rc().plot(frequency_unit='MHz')

    def test_the_phase_line_is_refused_on_the_map(self):
        """``show_phase`` draws on the single-frequency line only; on the map
        it is refused, naming the way to one frequency."""
        with pytest.raises(ConfigurationError, match='show_phase=') as info:
            self._rc().plot(show_phase=True)
        assert 'rc.at(frequency=f)' in str(info.value.remediation)

    @pytest.mark.parametrize('knob', [
        {'angle_on_x': True}, {'frequency_unit': 'Hz'}, {'cmap': 'magma'},
        {'vmin': 0.0}, {'vmax': 1.0}, {'show_colorbar': False}])
    def test_the_map_knobs_are_refused_on_one_frequency(self, knob):
        rc = self._rc().at(frequency=50.0)
        assert not rc.is_broadband
        with pytest.raises(ConfigurationError, match=f'{next(iter(knob))}='):
            rc.plot(**knob)

    def test_each_branch_takes_its_own_knobs(self):
        fig, _ = self._rc().at(frequency=50.0).plot(show_phase=True)
        assert len(fig.axes) == 2          # the phase twin
        plt.close(fig)
        fig, ax = self._rc().plot(cmap='magma', vmin=0.0, vmax=1.0,
                                  show_colorbar=False)
        assert ax.collections[0].get_cmap().name == 'magma'
        assert ax.collections[0].get_clim() == (0.0, 1.0)
        assert len(fig.axes) == 1
        plt.close(fig)


# ── an empty title is a request, not a missing argument ─────────────────────
def _rendered_titles(fig):
    """Every title string the figure actually draws, in any location."""
    out = []
    for ax in fig.axes:
        out += [t for t in (ax.get_title(loc=loc)
                            for loc in ('left', 'center', 'right')) if t.strip()]
    sup = getattr(fig, '_suptitle', None)
    if sup is not None and sup.get_text().strip():
        out.append(sup.get_text())
    return out


def _one_call_per_title_spelling(title):
    """One plotter per module and per spelling of the ``title`` default.

    Every entry must HAVE a default title, or it cannot distinguish the two
    spellings. ``plot_field`` appears twice because its 1-D pin branch and its
    2-D ``signal_excess`` branch resolve the default differently. Branches
    with no default at all (a stacked field, an unpinned 2-D grid) draw
    nothing either way and are not a case.
    """
    rng = np.random.default_rng(11)
    freqs = np.logspace(1.0, 4.0, 32)
    grid = Field(data=rng.normal(size=(6, 16)) + 1j * rng.normal(size=(6, 16)),
                 coords={'depth': np.linspace(5.0, 95.0, 6),
                         'range': np.linspace(100.0, 5000.0, 16)},
                 model='A', frequencies=100.0, kind='pressure')
    # ``at`` leaves a pin, which is what gives the 1-D branch a default title;
    # an unpinned cut has none, so it could not tell the two spellings apart.
    cut = grid.at(depth=50.0)
    excess = Field(data=rng.normal(size=(6, 16)),
                   coords={'depth': np.linspace(5.0, 95.0, 6),
                           'range': np.linspace(100.0, 5000.0, 16)},
                   model='A', frequencies=100.0,
                   kind='signal_excess')
    return {
        'noise.plot_wenz':
            lambda: plots.plot_wenz(
                WenzNoise(freqs, wind_speed_kn=10.0, shipping_level='medium'),
                title=title),
        'sonar.plot_roc':
            lambda: plots.plot_roc(uacpy.sonar.roc_curve(2.0), title=title),
        'signal.plot_psd':
            lambda: plots.plot_psd(freqs, np.abs(rng.normal(size=freqs.size)) + 1e-9,
                                   title=title),
        'comms.plot_constellation':
            lambda: plots.plot_constellation(
                np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2),
                title=title),
        'environment.plot_absorption':
            lambda: plots.plot_absorption(
                uacpy.Thorp().table(freqs), title=title),
        'rays_modes.plot_wavenumber_sampling':
            lambda: plots.plot_wavenumber_sampling(
                _sampling(200.0, 1400.0, 1800.0, 1e-3), title=title),
        'fields.plot_field (pinned 1-D cut)':
            lambda: plot_field(cut, title=title),
        'fields.plot_field (signal excess)':
            lambda: plot_field(excess, title=title),
    }


@pytest.mark.parametrize("name", sorted(_one_call_per_title_spelling(None)))
def test_every_default_title_is_centred(name):
    """Every plotter family centres its default title and leaves the left and
    right slots empty, so a caller's ``ax.set_title('…')`` replaces the
    default rather than sitting beside it."""
    out = _one_call_per_title_spelling(None)[name]()
    fig = out[0] if isinstance(out, tuple) else out
    assert any(ax.get_title() for ax in fig.axes), name
    assert not any(ax.get_title(loc=loc) for ax in fig.axes
                   for loc in ('left', 'right')), name
    plt.close(fig)


def test_no_plotter_places_its_title_off_centre():
    """The same rule over every ``set_title`` call of the plotting package,
    which the per-plotter sample above cannot reach."""
    import ast
    import uacpy.visualization as vis
    offenders = []
    for path in Path(vis.__file__).parent.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'set_title'
                    and any(kw.arg == 'loc' for kw in node.keywords)):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, offenders


class TestAnEmptyTitleIsHonouredRatherThanReplaced:
    """``title=None`` means "not given"; ``title=''`` means "draw no title".

    Every plotter used to spell the default as ``title or default``, which
    conflates the two: the empty string is falsy, so a caller asking for no
    title silently got the plotter's own. Both sides of that boundary are
    pinned here, because a fix that suppressed the default unconditionally
    would pass a one-sided test.
    """

    @pytest.mark.parametrize(
        "name", sorted(_one_call_per_title_spelling(None)))
    def test_no_title_is_given_and_the_plotter_supplies_its_own(self, name):
        out = _one_call_per_title_spelling(None)[name]()
        fig = out[0] if isinstance(out, tuple) else out
        assert _rendered_titles(fig), f'{name} drew no default title'
        plt.close(fig)

    @pytest.mark.parametrize(
        "name", sorted(_one_call_per_title_spelling('')))
    def test_an_empty_title_leaves_the_axes_untitled(self, name):
        out = _one_call_per_title_spelling('')[name]()
        fig = out[0] if isinstance(out, tuple) else out
        assert _rendered_titles(fig) == [], (
            f"{name} replaced title='' with {_rendered_titles(fig)!r}")
        plt.close(fig)

    @pytest.mark.parametrize(
        "name", sorted(_one_call_per_title_spelling('mine')))
    def test_a_given_title_is_drawn_verbatim(self, name):
        out = _one_call_per_title_spelling('mine')[name]()
        fig = out[0] if isinstance(out, tuple) else out
        assert 'mine' in _rendered_titles(fig), f'{name} dropped the title'
        plt.close(fig)

    def test_no_plotter_spells_the_default_with_a_falsy_test(self):
        """The runtime cases above cover one plotter per module; this covers
        the other forty-odd, and stops the construct coming back.

        Parsed, not grepped, for two reasons: a text search reads the words
        inside a docstring that merely *describes* the construct, and it
        misses the two sites that wrap the line right after ``or``.
        """
        import ast
        root = Path(uacpy.__file__).resolve().parent / 'visualization' / 'plots'
        offenders = []
        for path in sorted(root.glob('*.py')):
            for node in ast.walk(ast.parse(path.read_text())):
                # `title or default` and `title if title else default` --
                # the two ways of letting a falsy title pick the default.
                # NOT `0.9 if title else 0.95`, which asks whether a title
                # exists in order to reserve space for it, and is right to
                # treat '' as nothing to reserve.
                named = lambda x: isinstance(x, ast.Name) and x.id == 'title'
                bad = ((isinstance(node, ast.BoolOp)
                        and isinstance(node.op, ast.Or)
                        and node.values and named(node.values[0]))
                       or (isinstance(node, ast.IfExp)
                           and named(node.test) and named(node.body)))
                if bad:
                    offenders.append(f'{path.name}:{node.lineno}')
        assert offenders == [], (
            'a falsy test decides the title default at: ' + ', '.join(offenders))


class TestCompareModelsKeepsItsLabelsOnTheCanvas:
    """``compare_models`` laid its panels out with fixed fractional margins
    (``subplots_adjust(left=0.05, right=0.88)``) and a colorbar hard-placed at
    ``x=0.905``. A fraction cannot hold a label whose width is set in points,
    so the outer labels were clipped as soon as the caller moved off the
    default font size — measured at font 20, the left column's depth label
    started 23.6 px outside the canvas.

    Both font sizes are exercised: the small one passed before the fix and
    must keep passing, so a fix that simply widened the fixed margin cannot
    satisfy this on its own.
    """

    @staticmethod
    def _pair():
        rng = np.random.default_rng(5)
        coords = {'depth': np.linspace(5.0, 95.0, 6),
                  'range': np.linspace(100.0, 5000.0, 16)}
        return [Field(data=rng.normal(size=(6, 16)) + 1j * rng.normal(size=(6, 16)),
                      coords=coords, model=name, frequencies=200.0,
                      kind='pressure')
                for name in ('A', 'B')]

    @pytest.mark.parametrize("font_size", [9, 20])
    @pytest.mark.parametrize("ncols", [1, 2])
    def test_every_label_stays_inside_the_figure(self, font_size, ncols):
        with plt.rc_context({'font.size': font_size,
                             'axes.labelsize': font_size + 2,
                             'axes.titlesize': font_size + 4,
                             'xtick.labelsize': font_size - 2,
                             'ytick.labelsize': font_size - 2}):
            fig, axes = compare_models(self._pair(), ['A', 'B'], ncols=ncols)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            width, height = fig.bbox.width, fig.bbox.height
            outside = []
            for ax in fig.axes:
                for what, artist in (('x', ax.xaxis.label), ('y', ax.yaxis.label)):
                    if not artist.get_text():
                        continue
                    box = artist.get_window_extent(renderer)
                    if box.x0 < 0 or box.x1 > width or box.y0 < 0 or box.y1 > height:
                        outside.append(f'{what}-label {artist.get_text()!r} '
                                       f'at x=[{box.x0:.0f}, {box.x1:.0f}] '
                                       f'of [0, {width:.0f}]')
            plt.close(fig)
        assert outside == [], (
            f'at font.size={font_size}, ncols={ncols}, clipped: ' + '; '.join(outside))


class TestWavenumberSamplingKeepsItsLabelsOnTheCanvas:
    """The ``omega/c`` markers are rotated 90 degrees and anchored INSIDE the
    axes, so their height is set in points while the figure's is set in
    inches. Raise the font and the two move opposite ways: the label grows
    (108 -> 240 px from font 9 to 20) while the axes shrinks (236 -> 162 px),
    because the title and x-label take more of a fixed 3.2 in figure. They
    cross between 14 and 20, and the label then runs off the top — even
    though the plotter owns its figure and calls ``tight_layout`` itself,
    which cannot help when the height is fixed and the text is anchored
    inside the axes.

    Font 9 is the size the plotter was authored at and must keep working, so
    a fix that simply shrank everything would not satisfy this.
    """

    @pytest.mark.parametrize("font_size", [9, 14, 20])
    def test_every_label_stays_inside_the_figure(self, font_size):
        with plt.rc_context({'font.size': font_size}):
            fig, ax = _sampled_axis(
                200.0, 1400.0, 1.0e4, 2 * np.pi / 40_000.0,
                rmax=5000.0, water_sound_speed=1500.0,
                seabed_sound_speed=1650.0)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            width, height = fig.bbox.width, fig.bbox.height
            outside = []
            for text in ax.texts:
                if not text.get_text().strip():
                    continue
                box = text.get_window_extent(renderer)
                if (box.x0 < 0 or box.x1 > width
                        or box.y0 < 0 or box.y1 > height):
                    outside.append(
                        f'{text.get_text().strip()!r} at '
                        f'y=[{box.y0:.0f}, {box.y1:.0f}] of [0, {height:.0f}]')
            plt.close(fig)
        assert outside == [], (
            f'at font.size={font_size} these ran off the canvas: '
            + '; '.join(outside))

    @pytest.mark.parametrize("font_size", [9, 14, 20])
    def test_the_markers_stay_below_the_title(self, font_size):
        """Inside the canvas is not the same as inside the axes: the text is
        anchored near the axes floor and grows upward, so measuring it against
        the whole axes height rather than the room above its anchor lets it
        print through the title."""
        with plt.rc_context({'font.size': font_size}):
            fig, ax = _sampled_axis(
                200.0, 1400.0, 1.0e4, 2 * np.pi / 40_000.0,
                water_sound_speed=1500.0, seabed_sound_speed=1650.0)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            axes_top = ax.get_window_extent(renderer).y1
            over = [t.get_text().strip() for t in ax.texts
                    if t.get_text().strip()
                    and t.get_window_extent(renderer).y1 > axes_top]
            plt.close(fig)
        assert over == [], (
            f'at font.size={font_size} these reach above the axes: {over}')

    def test_the_marker_names_its_speed_when_there_is_room(self):
        """Fitting must not win by deleting the information: at the size the
        plotter is authored for, the numeric value belongs on the chart."""
        with plt.rc_context({'font.size': 9}):
            fig, ax = _sampled_axis(
                200.0, 1400.0, 1.0e4, 2 * np.pi / 40_000.0,
                rmax=5000.0, water_sound_speed=1500.0,
                seabed_sound_speed=1650.0)
            labels = [t.get_text() for t in ax.texts]
            plt.close(fig)
        assert any('0.8' in t for t in labels), (
            f'the wavenumber value is no longer printed: {labels}')

    def test_a_tight_axes_shortens_the_label_rather_than_shrinking_the_type(self):
        """Staying on the canvas is not enough on its own.

        The helper has two ways to make a label fit: pick a shorter spelling,
        or shrink the type. Only the first is any use on a projected slide, so
        removing the shorter spellings must be a visible failure and not
        something the font-shrink quietly absorbs.
        """
        with plt.rc_context({'font.size': 20}):
            fig, ax = _sampled_axis(
                200.0, 1400.0, 1.0e4, 2 * np.pi / 40_000.0,
                rmax=5000.0, water_sound_speed=1500.0,
                seabed_sound_speed=1650.0)
            marks = [t for t in ax.texts if 'omega' in t.get_text()
                     or t.get_text().strip() in ('water', 'seabed')]
            sizes = [t.get_fontsize() for t in marks]
            texts = [t.get_text() for t in marks]
            plt.close(fig)
        assert marks, 'the speed markers are gone entirely'
        # 'small' of a 20 pt base is 16.7 pt; anything far below that means the
        # fit was bought by shrinking rather than by shortening.
        assert min(sizes) > 12.0, (
            f'labels were shrunk to {min(sizes):.1f} pt instead of shortened: '
            f'{texts}')
        assert all('0.7' not in t and '0.8' not in t for t in texts), (
            f'at this size the numeric value should have been dropped: {texts}')


def test_the_psd_axis_follows_the_estimate_it_is_handed():
    """Handed the estimate, the panel states what the numbers are.

    A spectrum drawn under a "/Hz" label is wrong by the window's
    noise-equivalent bandwidth — 18.5 dB for a 1024-point hann at 48 kHz — and
    nothing on the panel would say so. The method is named too, because
    constant-Q bins are geometric and equal-width bins are not.
    """
    from uacpy.acoustic_signal import constant_q, welch
    from uacpy.plot import plot_psd
    x = np.random.default_rng(0).standard_normal(120000)
    fs = 48000.0
    cases = {
        ("welch", "density"): welch(x, fs, nperseg=1024),
        ("welch", "spectrum"): welch(x, fs, scaling='spectrum', nperseg=1024),
        ("constant_q", "density"): constant_q(
            x, fs, freq_min=200.0, freq_max=8000.0),
        ("constant_q", "spectrum"): constant_q(
            x, fs, scaling='spectrum', freq_min=200.0, freq_max=8000.0),
    }
    for (method, scaling), result in cases.items():
        _, ax = plot_psd(result)
        unit = ax.get_ylabel()
        title = ax.get_title()
        assert unit.endswith("/Hz)") is (scaling == "density"), (method, unit)
        assert ("Constant-Q" in title) is (method == "constant_q"), title
        plt.close("all")


def test_bare_arrays_keep_the_density_label_they_always_had():
    """Only the estimate carries the scaling; arrays cannot, so the older
    two-argument call is unchanged rather than guessing."""
    from uacpy.plot import plot_psd
    _, ax = plot_psd(np.arange(1, 6, dtype=float), np.ones(5))
    assert ax.get_ylabel().endswith("Pa²/Hz)")
    assert ax.get_title() == "Power spectral density"
    plt.close("all")


def test_psd_refuses_a_lone_array_and_a_contradicted_scaling():
    """A forgotten second argument is a typed error naming both forms, and a
    ``scaling=`` that contradicts the estimate's own is refused as ``plot_fk``
    refuses it; the agreeing one is accepted."""
    from uacpy.acoustic_signal import welch
    from uacpy.core.exceptions import ConfigurationError
    from uacpy.plot import plot_psd
    with pytest.raises(ConfigurationError, match="pass both arrays"):
        plot_psd(np.arange(10.0))
    r = welch(np.random.default_rng(0).standard_normal(60000), 48000.0,
              scaling='spectrum', nperseg=1024)
    with pytest.raises(ConfigurationError, match="contradicts"):
        plot_psd(r, scaling='density')
    _, ax = plot_psd(r, scaling='spectrum')
    assert ax.get_ylabel().endswith("Pa²)")
    plt.close("all")


def test_an_estimate_draws_itself_the_way_a_model_result_does():
    """``.plot()`` is the call that cannot mislabel: the estimate carries its
    own scaling and method, so nothing has to be remembered at the call."""
    from uacpy.acoustic_signal import welch
    x = np.random.default_rng(0).standard_normal(60000)
    _, ax = welch(x, 48000.0, scaling='spectrum', nperseg=1024).plot()
    assert ax.get_title() == "Power spectrum"
    assert ax.get_ylabel().endswith("Pa²)")
    plt.close("all")
    _, ax = welch(x, 48000.0, nperseg=1024).plot()
    assert ax.get_ylabel().endswith("Pa²/Hz)")
    plt.close("all")


def test_the_frequency_axis_can_be_read_linearly():
    """A decade-spanning soundscape wants the log axis; a narrow band read
    like a spectrum analyser wants the linear one, and constant-Q's geometric
    bins only space evenly on the log one."""
    from uacpy.acoustic_signal import welch
    from uacpy.core.exceptions import ConfigurationError
    from uacpy.plot import plot_psd
    r = welch(np.random.default_rng(0).standard_normal(60000),
                               48000.0, nperseg=1024)
    _, ax = r.plot()
    assert ax.get_xscale() == "log"
    plt.close("all")
    _, ax = r.plot(freq_scale="linear")
    assert ax.get_xscale() == "linear"
    assert ax.get_xlim()[0] == pytest.approx(float(r.frequencies[0]))
    plt.close("all")
    with pytest.raises(ConfigurationError, match="unknown freq_scale"):
        plot_psd(r, freq_scale="semilog")


def test_the_axis_direction_follows_the_data_layers_loss_vocabulary(monkeypatch):
    """One declaration of which kinds are losses, and the plotter reads it.

    The plotting module that decides a view's axis direction (`_values`)
    keeps no private `_LOSS_KINDS` tuple of its own: a second declaration
    beside the data layer's would let a kind added to one of them make
    `Field.max` report the loud end while a 1-D cut drew its value axis the
    other way, with nothing to notice. Monkeypatching the one source must
    therefore move the plotter.
    """
    import types
    from uacpy.core.results import quantities
    from uacpy.visualization.plots import _values

    reverb = types.SimpleNamespace(kind='reverberation', is_complex=False,
                                   unit='dB')
    assert _values._is_loss_view(reverb, 'dB')
    assert not hasattr(_values, '_LOSS_KINDS'), (
        '_values holds its own copy of the loss vocabulary')

    monkeypatch.setattr(quantities, 'LOSS_KINDS', ('pressure',))
    assert not _values._is_loss_view(reverb, 'dB'), (
        'the plotter did not follow the data layer')


def test_one_ambiguity_surface_gets_one_colormap_from_the_registry():
    """`plot_ambiguity` drew jet, `plot_matched_field` viridis, and
    `cmap_for_field('ambiguity')` returned turbo — three colours for one
    quantity, and jet is the perceptually unordered map `style.py` reasons
    against for exactly this case ("read for where its peak is").

    Both are ambiguity surfaces: unsigned, normalised dB re max, read for the
    location of the peak. They now ask the registry, so a change there moves
    both and neither can drift.
    """
    import numpy as _np
    from uacpy.core.results import ambiguity_field
    from uacpy.visualization.plots.signal import plot_ambiguity, plot_matched_field
    from uacpy.visualization.style import cmap_for_field

    rng = _np.random.default_rng(0)
    taus, doppler = _np.linspace(0, 1e-3, 20), _np.linspace(-50, 50, 15)
    chi = _np.abs(rng.normal(size=(doppler.size, taus.size))) + 1e-6
    fig_a, ax_a = plot_ambiguity(taus, doppler, chi)
    fig_m, ax_m = plot_matched_field(ambiguity_field(
        _np.abs(rng.normal(size=(15, 20))) + 1e-6,
        {'depth': _np.linspace(0, 100, 15),
         'range': _np.linspace(0, 5000, 20)}, reference_unit='1'))
    try:
        want = cmap_for_field('ambiguity', dB=True)
        assert ax_a.images[0].get_cmap().name == want
        assert ax_m.collections[0].get_cmap().name == want
    finally:
        plt.close(fig_a)
        plt.close(fig_m)



def test_plotting_the_seabed_from_the_seabed_says_why_it_needs_the_environment():
    """The seabed is the one environment component with no `.plot()`, and the
    reason is real: its depth axis runs down from the seafloor, so placing it
    needs the water depth, which lives on the Environment. A caller holding a
    `Bottom` used to get `AttributeError: 'Bottom' object has no attribute
    'bottom'`, which explains none of that.
    """
    from uacpy.core.exceptions import ConfigurationError
    from uacpy.plot import plot_bottom_properties
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
    with pytest.raises(ConfigurationError, match='expected an Environment'):
        plot_bottom_properties(env.bottom)
    fig = plot_bottom_properties(env)          # the right call is unchanged
    plt.close(fig[0] if isinstance(fig, tuple) else fig)


def test_arrivals_without_bounce_counts_are_drawn_unclassified():
    """A table with no bounce counts carries no class (Arrivals.kinds
    refuses it): its stems are grey and keyed 'unclassified (n)', never
    'direct'."""
    import matplotlib.colors as mcolors
    cell = {"delays": np.array([1.0, 1.2, 1.5]),
            "amplitudes": np.array([1.0, 0.5, 0.2]), "phases": np.zeros(3)}
    arr = Arrivals(by_receiver=[[[cell]]], receiver_depths=np.array([100.0]),
                   receiver_ranges=np.array([1000.0]), frequencies=1e3)
    fig, ax = plots.plot_arrivals(arr)
    try:
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'unclassified (3)']
        heads = [ln for ln in ax.lines if ln.get_marker() == 'o']
        assert len(heads) == 3
        assert {mcolors.to_rgb(ln.get_color()) for ln in heads} == {
            mcolors.to_rgb('0.5')}
    finally:
        plt.close(fig)


@pytest.mark.parametrize('kwargs, colour, legend', [
    ({}, '0.5', ['unclassified (2)']),
    ({'color_by': None}, plots.rays_modes.RAY_CLASS_COLOURS['bottom'], None),
    ({'color': 'k'}, 'k', None),
], ids=['by-class', 'one-colour', 'color'])
def test_a_ray_fan_without_bounce_counts_is_drawn(kwargs, colour, legend):
    """A fan from another tracer carries no bounce counts: it is drawn in
    one colour without reading a class, and by class it is grey and
    'unclassified' rather than refused."""
    import matplotlib.colors as mcolors
    rays = Rays(rays=[{'r': np.array([0.0, 1000.0]),
                       'z': np.array([10.0, 50.0])},
                      {'r': np.array([0.0, 1500.0]),
                       'z': np.array([10.0, 80.0])}])
    fig, ax = plot_rays(rays, **kwargs)
    try:
        drawn = [ln for ln in ax.lines if len(ln.get_xdata()) == 2]
        assert len(drawn) == 2
        assert {mcolors.to_rgb(ln.get_color()) for ln in drawn} == {
            mcolors.to_rgb(colour)}
        leg = ax.get_legend()
        assert (None if leg is None
                else [t.get_text() for t in leg.get_texts()]) == legend
    finally:
        plt.close(fig)


def test_the_arrivals_legend_counts_add_up_to_what_is_drawn():
    """The class counts are totals; a qualifier is a subset of them.

    ``bottom (27)`` / ``both (255)`` count every arrival the model returned,
    drawn or not — the tally happens before the dB floor test. A qualifier
    written ``+41 beyond ...`` therefore read as an addition, inviting
    282 + 41 = 323 where the truth is 282 - 41 = 241 on screen. It reads
    ``41 of 282`` so the two halves of the legend can be reconciled.
    """
    # 6 arrivals: 4 loud and close, 2 faint and far, so both qualifiers can
    # fire and the class counts stay larger than the drawn count.
    cell = {
        "delays": np.array([1.000, 1.001, 1.002, 1.003, 1.400, 1.600]),
        "amplitudes": np.array([1.0, 0.9, 0.8, 0.7, 1e-6, 1e-7]),
        "phases": np.zeros(6),
        "n_top_bounces": np.zeros(6, int),
        "n_bot_bounces": np.array([0, 1, 1, 1, 1, 1]),
        "source_angles_deg": np.zeros(6), "receiver_angles_deg": np.zeros(6),
        "delays_imag": np.zeros(6),
    }
    arr = Arrivals(by_receiver=[[[cell]]], receiver_depths=np.array([100.0]),
                   receiver_ranges=np.array([1000.0]), model='Bellhop',
                   frequencies=10e3)
    total = len(arr.arrivals)

    for kwargs in ({}, {'value': 'dB', 'dynamic_range_dB': 40.0}):
        fig, ax = arr.plot(**kwargs)
        try:
            texts = [t.get_text() for t in ax.get_legend().get_texts()]
            classes = [t for t in texts if re.fullmatch(r'\w+ \(\d+\)', t)]
            counted = sum(int(re.search(r'\((\d+)\)', t).group(1))
                          for t in classes)
            # The class counts account for every arrival, not the drawn ones.
            assert counted == total, (counted, total, texts)

            qualifiers = [t for t in texts
                          if 'beyond' in t or 'below' in t]
            assert qualifiers, (kwargs, texts)
            for line in qualifiers:
                # Each names the population it is a subset of, and it is the
                # same population the class counts sum to.
                match = re.match(r'(\d+) of (\d+) ', line)
                assert match, line
                subset, population = int(match.group(1)), int(match.group(2))
                assert population == counted, (line, counted)
                assert 0 < subset <= population, line
                # and never a leading '+', which is what made it read as
                # an addition to the class counts rather than part of them.
                assert not line.startswith('+'), line

            # The headline claim, measured off the axes: total minus the
            # arrivals the qualifiers name is what a reader can count.
            lo, hi = ax.get_xlim()
            xs = np.concatenate([np.atleast_1d(ln.get_xdata())
                                 for ln in ax.lines]) if ax.lines else \
                np.array([])
            visible = int(((xs >= lo) & (xs <= hi)).sum())
            named = sum(int(re.match(r'(\d+) of ', q).group(1))
                        for q in qualifiers)
            assert visible == total - named, (
                f'{visible} visible, {total} total, {named} named as '
                f'missing: {texts}')
        finally:
            plt.close(fig)


class TestTheWaveformPlotterDrawsWhatItIsAsked:
    """``plot_waveform`` is the door for a bare array and its sample rate.

    The elementary time-domain view had none: a gridded result plots itself,
    but a generator's output, a synthesised burst or a recording had to be
    wrapped in a ``Field`` or drawn by hand — and a hand-drawn panel carries
    none of the family's conventions.
    """

    FS = 48_000.0
    F0 = 4_000.0

    @classmethod
    def _burst(cls):
        from uacpy.acoustic_signal import tone_burst
        return tone_burst(cls.F0, 80, sample_rate=cls.FS)[1]

    @staticmethod
    def _drawn(ax):
        line = ax.lines[0]
        return (np.asarray(line.get_xdata(), dtype=float),
                np.asarray(line.get_ydata(), dtype=float))

    def test_the_pressure_view_is_the_waveform_itself(self):
        """Not the envelope, not a level: a plotter that quietly rectified
        its input would draw a plausible figure of the wrong thing."""
        x = self._burst()
        try:
            _fig, ax = uacpy.plot.plot_waveform(x, self.FS)
            t, y = self._drawn(ax)
        finally:
            plt.close('all')
        assert np.allclose(y, x)
        assert y.min() < 0.0, 'a waveform swings both ways; this one does not'
        assert t[-1] == pytest.approx((x.size - 1) / self.FS)
        assert ax.get_xlabel() == 'Time (s)'

    def test_the_envelope_view_is_the_public_transform(self):
        """The plotter draws; the transform computes. Reproducing
        ``acoustic_signal.envelope`` exactly is what says a caller can have
        these numbers without the figure."""
        from uacpy.acoustic_signal import envelope
        x = self._burst()
        try:
            _fig, ax = uacpy.plot.plot_waveform(
                x, self.FS, value='envelope')
            _t, y = self._drawn(ax)
        finally:
            plt.close('all')
        assert np.array_equal(y, np.asarray(envelope(x), dtype=float))

    def test_the_decibel_view_is_floored_and_says_its_reference(self):
        """``20*log10`` of a silence is minus infinity and takes the axis
        with it, so the floor is the plotter's. Which reference is in force
        changes whether two traces can be read against each other, so the
        axis label carries it."""
        x = self._burst()
        try:
            _fig, ax = uacpy.plot.plot_waveform(
                x, self.FS, value='envelope_dB', dynamic_range_dB=40.0)
            _t, own = self._drawn(ax)
            own_label = ax.get_ylabel()
            _fig2, ax2 = uacpy.plot.plot_waveform(
                x, self.FS, value='envelope_dB', reference=2.0)
            _t2, fixed = self._drawn(ax2)
            fixed_label = ax2.get_ylabel()
            _fig3, ax3 = uacpy.plot.plot_waveform(
                x, self.FS, value='envelope_dB', reference=2e-5)
            air_label = ax3.get_ylabel()
        finally:
            plt.close('all')
        assert own.min() >= -40.0 - 1e-9 and own.max() == pytest.approx(0.0)
        assert own_label == 'Envelope (dB re peak)'
        # The squared reference with its unit, as every level label.
        assert fixed_label == 'Envelope (dB re (2 Pa)²)'
        assert air_label == 'Envelope (dB re (20 µPa)²)'
        # Referenced to 2.0 the same burst sits below 0 dB, so the two views
        # are not the same picture with a different caption.
        assert fixed.max() < -5.0

    def test_the_reference_is_spelled_as_on_every_level_plotter(self):
        """``reference='peak'`` (the default) is dB re the trace's peak and
        ``None`` the absolute level re 1 µPa², as on the image plotters; the
        window reaches ``dynamic_range_dB`` below the peak level either
        way."""
        x = self._burst()
        peak_dB = 20.0 * np.log10(
            np.max(np.abs(uacpy.acoustic_signal.envelope(x))) / 1e-6)
        try:
            _fig, ax = uacpy.plot.plot_waveform(
                x, self.FS, value='envelope_dB', reference='peak')
            _t, re_peak = self._drawn(ax)
            _fig2, ax2 = uacpy.plot.plot_waveform(
                x, self.FS, value='envelope_dB', reference=None)
            _t2, absolute = self._drawn(ax2)
            labels = ax.get_ylabel(), ax2.get_ylabel()
            bottoms = ax.get_ylim()[0], ax2.get_ylim()[0]
        finally:
            plt.close('all')
        assert labels == ('Envelope (dB re peak)', 'Envelope (dB re 1 µPa²)')
        assert re_peak.max() == pytest.approx(0.0)
        assert absolute.max() == pytest.approx(peak_dB)
        np.testing.assert_allclose(absolute - peak_dB, re_peak, atol=1e-9)
        assert bottoms == pytest.approx((-60.0, peak_dB - 60.0))

    def test_milliseconds_rescale_the_axis_and_say_so(self):
        x = self._burst()
        try:
            _fig, ax = uacpy.plot.plot_waveform(
                x, self.FS, time_unit='ms')
            t_ms, _y = self._drawn(ax)
            _fig2, ax2 = uacpy.plot.plot_waveform(x, self.FS)
            t_s, _y2 = self._drawn(ax2)
        finally:
            plt.close('all')
        assert ax.get_xlabel() == 'Time (ms)'
        assert np.allclose(t_ms, t_s * 1e3)

    def test_a_second_call_overlays_on_the_axis_it_is_handed(self):
        """The family's overlay idiom — hand the axis back — so comparing
        two signals needs no multi-signal API."""
        x = self._burst()
        try:
            _fig, ax = uacpy.plot.plot_waveform(
                x, self.FS, label='sent')
            uacpy.plot.plot_waveform(
                0.5 * x, self.FS, ax, label='received')
            labels = [ln.get_label() for ln in ax.lines]
        finally:
            plt.close('all')
        assert labels == ['sent', 'received'], labels

    def test_t_start_places_the_first_sample(self):
        """A bare array carries no time origin, so a trace that starts after
        a travel time, or one being lined up on another's peak, needs one
        stated. Without it every signal is drawn as if it began at zero."""
        x = self._burst()
        try:
            _fig, ax = uacpy.plot.plot_waveform(
                x, self.FS, t_start=-0.004, time_unit='ms')
            t, _y = self._drawn(ax)
        finally:
            plt.close('all')
        assert t[0] == pytest.approx(-4.0)
        assert t[-1] == pytest.approx(-4.0 + (x.size - 1) / self.FS * 1e3)

    @pytest.mark.parametrize('kwargs,message', [
        ({'value': 'rms'}, 'value must be'),
        ({'value': 'pressure'}, "value must be 'real'"),
        ({'time_unit': 'us'}, 'time_unit must be'),
        ({'value': 'envelope_dB', 'reference': -1.0}, 'positive, finite'),
        ({'value': 'envelope_dB', 'reference': 'max'},
         "reference must be 'peak'"),
        ({'value': 'envelope', 'reference': None},
         "reference= is the dB reference of value='envelope_dB'"),
        ({'value': 'envelope_dB', 'dynamic_range_dB': np.inf},
         'dynamic_range_dB=inf must be'),
        ({'value': 'envelope_dB', 'dynamic_range_dB': -40.0},
         'dynamic_range_dB=-40.0 must be'),
        ({'dynamic_range_dB': 40.0}, "floors the dB axis of value='envelope_dB'"),
        ({'t_start': np.nan}, 't_start must be'),
    ])
    def test_it_refuses_what_it_cannot_draw(self, kwargs, message):
        with pytest.raises(ConfigurationError, match=message):
            uacpy.plot.plot_waveform(self._burst(), self.FS,
                                              **kwargs)

    def test_it_refuses_the_pair_the_generators_return(self):
        """``tone_burst`` and friends return ``(time, signal)``. Read as a
        signal the pair draws the TIME VECTOR as the waveform — a rising
        ramp, which looks like data."""
        from uacpy.acoustic_signal import tone_burst
        with pytest.raises(ConfigurationError, match='not a .time, signal.'):
            uacpy.plot.plot_waveform(
                tone_burst(self.F0, 80, sample_rate=self.FS), self.FS)

    @pytest.mark.parametrize('reference', ['peak', None, 2.0])
    def test_it_refuses_a_silence_in_decibels(self, reference):
        """An all-zero trace has no peak level to floor under, and a
        floor-flat line would read as silence measured rather than silence
        handed in."""
        with pytest.raises(ConfigurationError, match='everywhere zero'):
            uacpy.plot.plot_waveform(
                np.zeros(64), self.FS, value='envelope_dB',
                reference=reference)

    @pytest.mark.parametrize('rate', [0.0, -1.0, np.nan])
    def test_it_refuses_a_sample_rate_that_is_not_one(self, rate):
        with pytest.raises(ConfigurationError, match='positive and finite'):
            uacpy.plot.plot_waveform(self._burst(), rate)

    def _trace(self, t0=1.5):
        x = self._burst()
        return Field(data=x, coords={'time': t0 + np.arange(x.size) / self.FS},
                     kind='pressure', unit='Pa')

    @pytest.mark.parametrize('value', ['envelope', 'envelope_dB'])
    def test_a_time_trace_plots_the_envelope_views_of_its_samples(self,
                                                                  value):
        """``trace.plot(value='envelope')`` is the picture
        ``plot_waveform(trace.data, fs, t_start=…, value='envelope')`` draws, so a
        time Field need not be unpacked into arrays for it."""
        trace = self._trace()
        try:
            _fig, ax = trace.plot(value=value)
            _fig, ax_w = uacpy.plot.plot_waveform(
                trace.data, self.FS, t_start=1.5, value=value)
            (t, y), (t_w, y_w) = self._drawn(ax), self._drawn(ax_w)
        finally:
            plt.close('all')
        np.testing.assert_allclose(t, t_w)
        np.testing.assert_allclose(y, y_w)
        assert ax.get_ylim()[0] == ax_w.get_ylim()[0]
        assert ax.get_ylabel() == ('|envelope| (Pa)' if value == 'envelope'
                                   else 'Envelope (dB re peak)')

    def test_the_samples_view_is_named_real_on_both_doors(self):
        """``plot_waveform(value='real')`` draws the samples a time Field's
        ``plot(value='real')`` draws: one name for one view."""
        trace = self._trace()
        try:
            _fig, ax = trace.plot(value='real')
            _fig, ax_w = uacpy.plot.plot_waveform(
                trace.data, self.FS, t_start=1.5, value='real')
            (t, y), (t_w, y_w) = self._drawn(ax), self._drawn(ax_w)
        finally:
            plt.close('all')
        np.testing.assert_allclose(t, t_w)
        np.testing.assert_allclose(y, y_w)

    @pytest.mark.parametrize('cut, message', [
        (lambda f: Field(data=np.vstack([f.data, f.data]),
                         coords={'range': np.array([1.0e3, 2.0e3]),
                                 'time': f.coords['time']},
                         kind='pressure', unit='Pa'), 'Cut one trace'),
        (lambda f: Field(data=np.abs(f.data), coords={'range': f.coords['time']},
                         kind='pressure', unit='Pa'), 'no time axis|own views'),
    ])
    def test_the_envelope_view_is_refused_off_one_time_trace(self, cut,
                                                             message):
        with pytest.raises(ConfigurationError, match=message):
            cut(self._trace()).plot(value='envelope')
        assert not plt.get_fignums()


# ── The no-energy marker takes no part in a colour limit or a statistic ─────

def _marker_pair():
    depths = np.linspace(5.0, 100.0, 20)
    ranges = np.linspace(100.0, 5000.0, 50)
    base = (1.0 / ranges)[None, :] * np.ones((depths.size, 1)) + 0j
    marked = base.copy()
    marked[0, 0] = 0.0
    mk = lambda d: Field(data=d, coords={'depth': depths, 'range': ranges},
                         model='Synthetic')
    return mk(base), mk(marked)


class TestTheNoEnergyMarkerIsNotALevel:
    def test_compare_models_colour_limits_skip_the_marker(self):
        f1, f2 = _marker_pair()
        fig, axes = compare_models([f1, f2], value='level')
        try:
            clims = [im.get_clim() for ax in np.ravel(axes)
                     for im in ax.images + ax.collections
                     if hasattr(im, 'get_clim')]
            assert clims
            assert min(c[0] for c in clims) > -100.0
        finally:
            plt.close(fig)

    def test_field_statistics_bars_are_unchanged_by_one_marked_cell(self):
        f1, f2 = _marker_pair()
        fig, axes = uacpy.metrics.field_statistics([f1, f2],
                                                   depth=5.0).plot()
        try:
            heights = [p.get_height() for p in axes[0].patches]
            # Bars are (mean f1, mean f2, std f1, std f2). f2 is f1 with its
            # first cell marked, so its bars are f1's statistics over the
            # other 49 cells — not a 600 dB outlier (+11 dB on the mean).
            rest = np.asarray(f1.at(depth=5.0).dB, dtype=float)[1:]
            assert heights[1] == pytest.approx(np.mean(rest), abs=1e-9)
            assert heights[3] == pytest.approx(np.std(rest), abs=1e-9)
        finally:
            plt.close(fig)


class TestALinePlotLeavesTheNoEnergyMarkerOut:
    """A dB line or bar plotter draws a no-energy sample (the ±600 dB
    marker, :func:`~uacpy.core.acoustics.levels.no_energy_mask`) as a gap:
    no point at ±600 dB and no part in the axis, while a real deep level
    beside it is drawn — the line plots' counterpart of the heatmaps' grey
    cells. Display only."""

    @staticmethod
    def _cut():
        """A TL range cut holding a no-energy sample (exact zero: 600 dB)
        and a real deep loss (1e-8 Pa: 160 dB) beside it."""
        ranges = np.linspace(100.0, 5000.0, 50)
        p = (1.0 / ranges) + 0j
        p[0], p[1] = 0.0, 1e-8
        return Field(data=p[None, :],
                     coords={'depth': np.array([5.0]), 'range': ranges},
                     model='Synthetic').at(depth=5.0)

    @pytest.mark.parametrize('draw', ['plot_field', 'compare'])
    def test_a_tl_line_cut(self, draw):
        cut = self._cut()
        assert np.asarray(cut.dB, dtype=float)[0] == pytest.approx(600.0)
        fig, ax = (plot_field(cut) if draw == 'plot_field'
                   else compare([cut, cut], labels=['a', 'b']))
        try:
            y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
            assert np.isnan(y[0])
            assert y[1] == pytest.approx(160.0)
            assert max(ax.get_ylim()) < 300.0
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('plotter', ['plot_psd'])
    def test_a_psd_line(self, plotter):
        f = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
        # An exact-zero bin (-600 dB) and a real 1e-20 Pa²/Hz bin (-80 dB
        # re 1 µPa²/Hz).
        psd = np.array([1e-6, 0.0, 1e-20, 1e-6, 1e-6])
        fig, ax = getattr(plots, plotter)(f, psd)
        try:
            y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
            assert np.isnan(y[1])
            assert y[2] == pytest.approx(-80.0)
            assert min(ax.get_ylim()) == pytest.approx(-90.0)
        finally:
            plt.close(fig)

    def test_a_band_level_bar(self):
        lower = np.array([90.0, 180.0, 355.0])
        upper = np.array([180.0, 355.0, 710.0])
        fig, ax = plots.plot_band_levels(
            np.sqrt(lower * upper), np.array([60.0, -600.0, -80.0]),
            lower=lower, upper=upper)
        try:
            heights = [patch.get_height() for patch in ax.patches]
            assert np.isnan(heights[1])
            assert heights[2] == pytest.approx(-80.0)
            assert min(ax.get_ylim()) == pytest.approx(-90.0)
        finally:
            plt.close(fig)

    def test_a_cumulative_exposure_curve(self):
        from uacpy.core.acoustics.levels import (
            cumulative_sound_exposure_level, no_energy_mask)
        fs = 100.0
        p = np.r_[np.zeros(300), np.full(300, 1e-3)]
        exposure = cumulative_sound_exposure_level(p, fs)
        assert no_energy_mask(exposure.levels_dB)[:3].all()
        fig, ax = exposure.plot()
        try:
            y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
            assert np.isnan(y[:3]).all() and np.isfinite(y[3:]).all()
            assert min(ax.get_ylim()) > 0.0
        finally:
            plt.close(fig)

    @pytest.mark.parametrize('ref, spelled', [(1e-6, '1 µPa²·s'),
                                              (20e-6, '(20 µPa)²·s')])
    def test_a_cumulative_exposure_axis_squares_its_whole_reference(
            self, ref, spelled):
        """The 20 µPa exposure reads re (20 µPa)²·s, the SEL caption's own
        spelling, not 20 µPa²·s."""
        from uacpy.core.acoustics.levels import cumulative_sound_exposure_level
        exposure = cumulative_sound_exposure_level(np.full(400, 1e-3), 100.0,
                                                   ref=ref)
        fig, ax = exposure.plot()
        try:
            assert ax.get_ylabel() == f'Cumulative SEL (dB re {spelled})'
        finally:
            plt.close(fig)


def test_the_plotting_guide_signature_rows_state_the_live_defaults():
    """Every ``| `plotter(arg=literal, …)` |`` row of the plotting guide's
    tables names a real argument with its real default.

    A row is the reader's copy of the signature: one taught
    ``plot_mode_excitation(sound_speed=1500.0)`` against a ``None`` default the
    code refuses to fill in, one named a ``plot_result_stack`` that does not
    exist, and one gave a band plotter a ``'decidecade'`` default it does not
    have.
    """
    import ast
    import uacpy.plot as vis

    guide = (Path(__file__).resolve().parents[2] / 'docs' / 'guide'
             / 'plotting.md')
    problems, rows, compared = [], 0, 0
    for line in guide.read_text(encoding='utf-8').splitlines():
        match = re.match(r'\| `(\w+)\((.*?)\)` \|', line)
        if not match:
            continue
        name, args = match.groups()
        # A plotter's home is uacpy.plot; the coastline calls the guide
        # also lists are uacpy.visualization's.
        fn = getattr(vis, name, None) or getattr(uacpy.visualization, name, None)
        if fn is None:
            problems.append(f"{name}: not in uacpy.plot or uacpy.visualization")
            continue
        # The rows elide with '…' and mark keyword-only with a bare '*'.
        args = re.sub(r',?\s*…', '', args)
        args = re.sub(r'(^|,)\s*\*\s*(?=,|$)', '', args).strip(', ')
        try:
            call = ast.parse(f"f({args})", mode='eval').body
        except SyntaxError:
            continue          # a row joining two signatures with ' / '
        rows += 1
        params = inspect.signature(fn).parameters
        for kw in call.keywords:
            try:
                claimed = ast.literal_eval(kw.value)
            except ValueError:
                continue      # a symbolic default such as REFERENCE_PRESSURE
            compared += 1
            param = params.get(kw.arg)
            if param is None:
                # A plotter taking **kwargs forwards the names it lacks.
                if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
                    problems.append(f"{name}: no argument {kw.arg!r}")
            elif param.default != claimed:
                problems.append(f"{name}: {kw.arg}={claimed!r} in the guide, "
                                f"{param.default!r} in the code")
    assert rows > 50 and compared > 100, (rows, compared)
    assert not problems, "\n".join(problems)


def test_the_plotting_guide_field_method_rows_name_their_own_keywords():
    """Every ``| `H.method(kw=…, …)` |`` (or ``ir.``) row of the plotting
    guide names a keyword the ``Field`` method itself declares. Its
    ``**kwargs`` reach
    matplotlib, so a misnamed keyword there is no forward but a crash: the
    guide's ``axes=(ax_mag, ax_phase)`` met ``Axes.plot``'s own ``axes``
    argument as a raw ``TypeError``."""
    import ast
    guide = (Path(__file__).resolve().parents[2] / 'docs' / 'guide'
             / 'plotting.md')
    rows, problems = 0, []
    for line in guide.read_text(encoding='utf-8').splitlines():
        match = re.match(r'\| `(?:H|ir)\.(\w+)\((.*?)\)` \|', line)
        if not match:
            continue
        name, args = match.groups()
        args = re.sub(r',?\s*…', '', args).strip(', ')
        call = ast.parse(f"f({args})", mode='eval').body
        params = inspect.signature(getattr(Field, name)).parameters
        rows += 1
        problems += [f"H.{name}: {kw.arg}= is not a keyword of it"
                     for kw in call.keywords if kw.arg not in params]
    assert rows >= 2, rows
    assert not problems, "\n".join(problems)


def test_the_deepest_water_cell_reaches_the_seabed_line():
    """A model masks a receiver whose centre is under the seafloor, and a cell
    reaches only half a depth step past its centre, so the strip between the
    last water cell and the drawn seabed line was blank (white wedges on RAM
    panels). Each column's deepest water cell is carried down to the seabed
    line in its own value — never past the masked cell's centre, and never
    for a column whose grid simply stops above the seabed."""
    import matplotlib.collections as mc
    depths = np.arange(0.5, 140.0, 6.55)
    ranges = np.linspace(100.0, 5000.0, 30)
    bathy = [(0.0, 100.0), (1600.0, 110.0), (2500.0, 110.0), (3000.0, 130.0),
             (5000.0, 125.0)]
    env = uacpy.Environment(bathymetry=bathy, ssp=1500.0, bottom=1650.0)
    seafloor = np.interp(ranges, *zip(*bathy))
    D, R = np.meshgrid(depths, ranges, indexing='ij')
    data = (1.0 / np.sqrt(R)) * np.exp(1j * 0.3 * R) + 0j
    data[D > seafloor[None, :]] = np.nan
    data[:, -1] = 1e-3               # last column: no masked cell under it
    field = Field(data=data, coords={'depth': depths, 'range': ranges},
                  model='Synth', frequencies=100.0)
    fig, ax = plot_field(field, env=env)
    patches = [c for c in ax.collections
               if isinstance(c, mc.PolyCollection)
               and not isinstance(c, mc.QuadMesh)
               and c.get_array() is not None]
    assert len(patches) == 1
    extension = patches[0]
    mesh = next(c for c in ax.collections if isinstance(c, mc.QuadMesh))
    assert extension.norm is mesh.norm
    values = np.asarray(extension.get_array())
    assert np.all(np.isfinite(values))
    tl = np.asarray(field.dB)
    edges = 0.5 * (depths[:-1] + depths[1:])
    r_km = ranges / 1000.0
    r_edges = np.concatenate(([1.5 * ranges[0] - 0.5 * ranges[1]],
                              0.5 * (ranges[:-1] + ranges[1:]),
                              [1.5 * ranges[-1] - 0.5 * ranges[-2]]))
    # Deepest seabed under each column's span (the polyline's corners count).
    corners = np.array([b[0] for b in bathy])
    deepest = [max(np.interp(np.concatenate(([lo, hi], corners[(corners > lo)
                                                                & (corners < hi)])),
                             *zip(*bathy)))
               for lo, hi in zip(r_edges[:-1], r_edges[1:])]
    drawn = {}
    for path, value in zip(extension.get_paths(), values):
        j = int(np.argmin(np.abs(r_km - path.vertices[:, 0].mean())))
        drawn[j] = (path.vertices[:, 1], value)
    assert ranges.size - 1 not in drawn          # grid ends, no mask: nothing
    for j in range(ranges.size - 1):
        i = np.flatnonzero(np.isfinite(tl[:, j]))[-1]
        gap = deepest[j] > edges[i] + 1e-6
        assert (j in drawn) == gap, j            # a polygon exactly where blank
        if not gap:
            continue
        ys, value = drawn[j]
        assert value == pytest.approx(tl[i, j])
        assert ys.min() == pytest.approx(edges[i])          # the cell's edge
        assert ys.max() <= depths[i + 1] + 1e-9             # not past the NaN centre
        assert ys.max() == pytest.approx(min(deepest[j], depths[i + 1]))
    plt.close(fig)


class TestSonarMapsPlotThemselvesAsTheirDedicatedPlotters:
    """``.plot()`` on a ``(depth, range)`` signal-excess or
    detection-probability Field draws what ``plot_signal_excess`` /
    ``plot_detection_probability`` draw: the SE = 0 dB boundary, the
    ``P_D`` contours labelled by value, and the title."""

    @staticmethod
    def _labels(ax):
        return sorted(t.get_text() for t in ax.texts)

    def test_signal_excess_plot_draws_the_detection_boundary(self):
        se = _se_field(4, 5)
        fig, ax = se.plot()
        fig_d, ax_d = plot_signal_excess(se)
        try:
            assert 'SE = 0 dB' in self._labels(ax)
            assert self._labels(ax) == self._labels(ax_d)
            assert ax.get_title() == ax_d.get_title()
        finally:
            plt.close(fig)
            plt.close(fig_d)

    def test_detection_probability_plot_draws_labelled_contours(self):
        pd_field = _pd_field(4, 5)
        fig, ax = pd_field.plot()
        fig_d, ax_d = plots.plot_detection_probability(pd_field)
        try:
            assert self._labels(ax) == self._labels(ax_d)
            assert self._labels(ax)
            assert ax.get_title().startswith('Detection probability')
        finally:
            plt.close(fig)
            plt.close(fig_d)

    def test_a_one_dimensional_cut_keeps_the_line_plot(self):
        se = _se_field(4, 5).at(depth=10.0)
        fig, ax = se.plot()
        try:
            assert ax.lines, 'a range cut is drawn as a line'
        finally:
            plt.close(fig)


def test_contour_labels_are_not_printed_over_each_other():
    """Two segments of the SE = 0 dB boundary running side by side each got
    a label, printed over one another. A label overlapping one already
    placed is left out; the boundary keeps at least one."""
    depths = np.linspace(0.0, 100.0, 41)
    ranges = np.linspace(100.0, 20000.0, 200)
    R, _ = np.meshgrid(ranges, depths)
    se = np.clip(np.abs(R - 10000.0) / 100.0 - 0.6, -20.0, 20.0)
    field = Field(data=se, coords={'depth': depths, 'range': ranges},
                  kind='signal_excess', unit='dB', model='Synth',
                  frequencies=100.0)
    fig, ax = plot_signal_excess(field)
    try:
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.texts]
        assert boxes
        assert not any(a.overlaps(b) for i, a in enumerate(boxes)
                       for b in boxes[i + 1:])
    finally:
        plt.close(fig)


def test_a_contour_label_at_the_frame_is_moved_inside_it():
    """A label matplotlib places across the frame is cut by it ('SE = 0 dB'
    reads 'SE = 0', 18 px past the frame on this map); it is moved inward
    onto the line, whole."""
    depths = np.linspace(0.0, 50.0, 51)
    ranges = np.linspace(100.0, 30000.0, 300)
    Z, R = np.meshgrid(depths, ranges / 1000.0, indexing='ij')
    se = (np.where(R > 21.0, (Z - (3.0 + 0.6 * (R - 21.0))) * 3.0, 5.0)
          - np.where((R > 22.0) & (R < 24.0) & (Z < 2.0), 10.0, 0.0))
    field = Field(data=se, coords={'depth': depths, 'range': ranges},
                  kind='signal_excess', unit='dB')
    fig, ax = plot_signal_excess(field)
    try:
        fig.canvas.draw()
        frame = ax.get_window_extent()
        boxes = [t.get_window_extent() for t in ax.texts]
        assert [t.get_text() for t in ax.texts] == ['SE = 0 dB']
        assert all(frame.x0 <= b.x0 and b.x1 <= frame.x1 and frame.y0 <= b.y0
                   and b.y1 <= frame.y1 for b in boxes), (frame, boxes)
    finally:
        plt.close(fig)


def test_a_plot_field_keyword_on_a_sonar_map_is_refused():
    """``se.plot()`` draws the signal-excess map, whose plotter does not take
    ``plot_field``'s view keywords: naming one raises rather than being
    dropped. ``plot_field`` is the door for those views."""
    se = _se_field(4, 5)
    with pytest.raises(ConfigurationError, match='neither this plotter'):
        se.plot(value='level')


def test_a_colour_floor_on_the_signal_excess_map_is_refused_by_name():
    """The SE map is symmetric about 0 dB: ``vmin=`` is refused with a typed
    error naming it and ``plot_field``; ``vmax=`` is its own keyword."""
    se = _se_field(4, 5)
    with pytest.raises(ConfigurationError, match='vmin=') as info:
        se.plot(vmin=-10.0)
    assert 'plot_field' in str(info.value.remediation)
    fig, ax = se.plot(vmax=15.0)
    plt.close(fig)


@pytest.mark.parametrize('kw', [{'vmin': 0.2}, {'vmax': 0.8}])
def test_a_colour_limit_on_the_probability_map_is_refused_by_name(kw):
    """``P_D`` is drawn on the fixed [0, 1] scale: either limit is refused
    with a typed error naming the keyword."""
    with pytest.raises(ConfigurationError, match=f"{next(iter(kw))}="):
        _pd_field(4, 5).plot(**kw)


# ── Plotter contracts: units, grids, spellings, composition ─────────────────

def _real_pa_snapshot():
    """A real pressure field in Pa over (depth, range), with no time axis —
    one frame of a synthesised pulse, stored unit and all."""
    rng = np.random.default_rng(3)
    return Field(data=rng.normal(size=(6, 8)) * 4e-6,
                 coords={'depth': np.linspace(0.0, 50.0, 6),
                         'range': np.linspace(100.0, 800.0, 8)},
                 unit='Pa')


def test_a_real_pressure_field_in_pa_plots_as_pressure():
    """The view follows the stored unit: real data in Pa is drawn as the
    samples on a symmetric linear scale, captioned 'Pressure (Pa)', never as
    a transmission loss on a window of tens of dB."""
    snap = _real_pa_snapshot()
    fig, ax = snap.plot()
    try:
        mesh = next(c for c in ax.collections
                    if isinstance(c, mcoll.QuadMesh))
        lo, hi = mesh.get_clim()
        assert lo == pytest.approx(-hi) and hi < 1e-3, (lo, hi)
        labels = [a.get_ylabel() for a in fig.axes if a is not ax]
        assert 'Pressure (Pa)' in labels, labels
    finally:
        plt.close(fig)


def test_a_dB_view_of_a_real_pa_field_is_refused_by_name():
    """Real data has a dB view only when it already is a level; asking for
    one is a typed refusal pointing at value='real', not a raw
    AttributeError from Field.dB."""
    with pytest.raises(ConfigurationError, match="value='real'"):
        _real_pa_snapshot().plot(value='dB')
    assert not plt.get_fignums()


def _ice_track(quantity='sea_ice_concentration', provenance=None):
    """A 50 km concentration track, as fetch_sea_ice_concentration_transect
    returns one."""
    from uacpy.data import AlongTrack
    return AlongTrack(ranges=np.linspace(0.0, 50_000.0, 6),
                      lats=np.linspace(79.0, 80.0, 6), lons=np.zeros(6),
                      data=np.array([1.0, 1.0, 0.8, 0.5, 0.2, 0.0]),
                      unit='1', quantity=quantity, provenance=provenance)


def test_sea_ice_ranges_are_metres_drawn_on_the_km_axis(env):
    """``sea_ice=`` takes the AlongTrack ``fetch_sea_ice_concentration_transect``
    returns and draws its metres on the panel's km axis: the segments run
    through the track's ranges / 1000, coloured by the mean of the two ends'
    concentrations."""
    track = _ice_track()
    fig, ax = env.plot(sea_ice=track, x_max=50_000.0)
    try:
        lines = [c for c in ax.collections
                 if isinstance(c, mcoll.LineCollection)]
        segments = [np.asarray(s) for c in lines for s in c.get_segments()]
        starts = np.array([s[0, 0] for s in segments])
        assert np.allclose(starts, track.ranges[:-1] / 1000.0)
        colours = np.concatenate([np.asarray(c.get_array()) for c in lines])
        assert np.allclose(colours, 0.5 * (track.data[:-1] + track.data[1:]))
    finally:
        plt.close(fig)


def test_a_hand_built_ice_track_draws_and_exports(env):
    """No provenance (``()``) is user-supplied data: the track draws and
    round-trips with no records."""
    from uacpy.data import AlongTrack
    t = _ice_track()
    track = AlongTrack(ranges=t.ranges, lats=t.lats, lons=t.lons, data=t.data,
                       unit='1', quantity='sea_ice_concentration')
    assert track.provenance == ()
    back = AlongTrack.from_dict(track.to_dict())
    assert back.provenance == () and np.array_equal(back.data, track.data)
    fig, ax = env.plot(sea_ice=track, x_max=50_000.0)
    try:
        assert any(isinstance(c, mcoll.LineCollection) for c in ax.collections)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('bad, match', [
    ('tuple', 'neither a uniform concentration nor an AlongTrack'),
    ('wind', "'wind_speed'"),
])
def test_sea_ice_refuses_what_it_cannot_draw(env, bad, match):
    track = _ice_track()
    value = ((track.ranges, track.data) if bad == 'tuple'
             else _ice_track('wind_speed'))
    with pytest.raises(ConfigurationError, match=match):
        env.plot(sea_ice=value, x_max=50_000.0)


@pytest.mark.parametrize('value, refused', [
    (85, True), (-0.01, True), (1.0001, True), (float('nan'), True),
    (0.0, False), (1.0, False), (0.85, False)])
def test_a_uniform_sea_ice_is_a_concentration_0_to_1(env, value, refused):
    """85 meaning 85 % would saturate to full pack on the 0-1 colour
    scale: a scalar outside [0, 1] is refused naming it, the two ends
    are drawn."""
    if refused:
        with pytest.raises(ConfigurationError,
                           match=rf'sea_ice={value!r} is not a concentration'):
            env.plot(sea_ice=value)
    else:
        fig, _ = env.plot(sea_ice=value)
        plt.close(fig)


def test_the_sea_ice_caption_is_boxed_over_the_markers(env):
    """The caption sits at a fixed height, where a receiver marker can be:
    it is boxed and drawn over the markers, as the source legend is."""
    from uacpy.visualization.plots._overlays import ZORDER_LEGEND
    fig, ax = env.plot(sea_ice=0.8)
    try:
        (caption,) = [t for t in ax.texts
                      if t.get_text() == 'sea-ice concentration']
        assert caption.get_bbox_patch() is not None
        assert caption.get_zorder() == ZORDER_LEGEND
    finally:
        plt.close(fig)


@pytest.mark.parametrize('plotter, name', [
    ('plot_signal_excess', 'cmap'), ('plot_detection_probability', 'cmap'),
    ('plot_modes_heatmap', 'cmap'), ('plot_radon', 'cmap'),
    ('plot_taup', 'cmap'), ('plot_ppsd', 'cmap'),
    ('plot_spectrogram', 'cmap'), ('plot_constant_q_spectrogram', 'cmap'),
    ('plot_cwt', 'cmap'), ('plot_wigner_ville', 'cmap'),
    ('plot_bathymetry_map', 'cmap'), ('plot_sea_ice_map', 'cmap'),
    ('plot_greens_function', 'dynamic_range_dB'),
    ('plot_matched_field', 'dynamic_range_dB'),
    ('plot_mode_excitation', 'dynamic_range_dB'),
    ('plot_spectrogram', 'dynamic_range_dB'),
    ('plot_constant_q_spectrogram', 'dynamic_range_dB'),
])
def test_an_unset_colour_default_is_spelled_none(plotter, name):
    """One spelling for a default the house style resolves: the signature
    default is ``None``, meaning "derive it", and the docstring states the
    value it resolves to, so no plotter spells such a default as a literal
    colormap or dB number."""
    sig = inspect.signature(getattr(uacpy.plot, plotter))
    assert sig.parameters[name].default is None


def test_the_unset_colormaps_draw_the_house_maps():
    """``None`` resolves to the map the literal default named, so the
    pictures do not move."""
    from uacpy.visualization.style import (LEVEL_IMAGE_COLORMAP, PPSD_COLORMAP,
                                           PROBABILITY_COLORMAP)
    depths, ranges = np.linspace(0.0, 100.0, 6), np.linspace(100.0, 900.0, 5)
    se = Field(data=np.linspace(-10.0, 10.0, 30).reshape(6, 5),
               coords={'depth': depths, 'range': ranges},
               kind='signal_excess', unit='dB')
    pd = Field(data=np.linspace(0.0, 1.0, 30).reshape(6, 5),
               coords={'depth': depths, 'range': ranges},
               kind='probability_of_detection', unit='1')
    f = np.linspace(10.0, 100.0, 8)
    sxx = np.ones((8, 5))
    drawn = {
        'signal excess': plot_signal_excess(se),
        'P_D': plot_detection_probability(pd),
        'spectrogram': plot_spectrogram(f, np.arange(5.0), sxx),
        'ppsd': plot_ppsd(_ppsd_result(60.0, 90.0)),
    }
    expected = {'signal excess': 'RdBu_r', 'P_D': PROBABILITY_COLORMAP,
                'spectrogram': LEVEL_IMAGE_COLORMAP, 'ppsd': PPSD_COLORMAP}
    try:
        for key, (fig, ax) in drawn.items():
            artist = (ax.collections + ax.images)[0]
            assert artist.get_cmap().name == expected[key], key
    finally:
        plt.close('all')


def test_a_received_level_map_takes_the_level_views_colours():
    """``at_source_level`` gives a kind 'level' Field; it is drawn in the
    colours the same field's ``value='level'`` view takes (the reversed TL
    map), not a fallback."""
    depths, ranges = np.linspace(0.0, 100.0, 6), np.linspace(100.0, 900.0, 5)
    p = (1e-3 / np.sqrt(ranges))[None, :] * np.ones((6, 1)) + 0j
    field = Field(data=p, coords={'depth': depths, 'range': ranges},
                  frequencies=100.0)
    fig_a, ax_a = plot_field(field, value='level')
    fig_b, ax_b = plot_field(field.at_source_level(180.0))
    try:
        assert (_fields._value_mesh(ax_a).get_cmap().name
                == _fields._value_mesh(ax_b).get_cmap().name == 'jet')
    finally:
        plt.close(fig_a)
        plt.close(fig_b)


def _fake_radon_result(kind):
    """A carrier named RadonResult that carries its moveout family."""
    from collections import namedtuple

    class RadonResult(namedtuple('RadonResult', 'moveout taus panel')):
        __slots__ = ()

        @property
        def kind(self):
            return kind

    moveout = np.linspace(0.0, 1e-5, 5)
    taus = np.linspace(0.0, 0.1, 4)
    return RadonResult(moveout, taus, np.ones((5, 4)))


def test_plot_radon_scales_the_axis_by_the_kind_the_result_carries():
    """A parabolic panel is curvature in s/km² (×1e6), not linear slowness
    in s/km (×1e3); the carrier's own kind decides it."""
    fig, ax = plots.plot_radon(_fake_radon_result('parabolic'))
    try:
        assert ax.get_xlabel() == 'Curvature q (s/km²)'
        assert max(ax.get_xlim()) > 9.0, ax.get_xlim()
    finally:
        plt.close(fig)


@pytest.mark.parametrize('kind', ['parabolix', 'Linear', 'linear'])
def test_plot_radon_refuses_an_unknown_kind(kind):
    r = _fake_radon_result('parabolic')
    with pytest.raises(ConfigurationError, match='not a Radon moveout family'):
        plots.plot_radon(r.moveout, r.taus, r.panel, kind=kind)
    assert not plt.get_fignums()


def test_plot_radon_refuses_a_kind_that_contradicts_the_result():
    with pytest.raises(ConfigurationError, match='contradicts the RadonResult'):
        plots.plot_radon(_fake_radon_result('parabolic'), kind='hyperbolic')


def _one_depth_pair():
    d = np.array([50.0])
    r = np.linspace(100.0, 3000.0, 30)
    a = Field(data=np.full((1, 30), 1e-3 + 0j), coords={'depth': d, 'range': r})
    b = Field(data=np.full((1, 30), 5e-4 + 0j), coords={'depth': d, 'range': r})
    return a, b


def test_compare_models_refuses_fields_that_reduce_to_one_axis():
    """A single-receiver-depth run is a range cut: the refusal says so and
    points at compare, rather than blaming colour keywords the caller never
    wrote."""
    a, b = _one_depth_pair()
    with pytest.raises(ConfigurationError, match=r"reduces to \['range'\]") as info:
        compare_models([a, b])
    assert 'compare(' in str(info.value.remediation)
    assert 'vmin' not in str(info.value)
    assert not plt.get_fignums()


def test_compare_overlays_single_depth_runs_as_range_cuts():
    """compare drops length-1 axes as plot_field does, so the same run draws
    through either door."""
    a, b = _one_depth_pair()
    fig, ax = compare([a, b], labels=['a', 'b'])
    try:
        assert len(ax.lines) == 2
        assert ax.get_xlabel() == 'Range (km)'
    finally:
        plt.close(fig)


def _se_cut(offset):
    """A signal-excess range cut crossing zero once, near 2.5 km + offset."""
    r = np.linspace(500.0, 5000.0, 40)
    se = 10.0 - 4.0 * (r - offset) / 1000.0
    return Field(data=se[None, :], coords={'depth': np.array([50.0]),
                                           'range': r},
                 kind='signal_excess', unit='dB')


def test_compare_draws_signal_excess_cuts_as_plot_field_does():
    """Each cut is plot_field's line view: the SE = 0 dB line is drawn once
    for the overlay, the detected ranges are shaded when one cut is drawn
    (as plot_field shades them) and not under several curves."""
    fig, ax = compare([_se_cut(0.0), _se_cut(800.0)], labels=['a', 'b'])
    try:
        zero = [ln for ln in ax.lines if ln.get_label() == 'SE = 0 dB']
        assert len(zero) == 1
        assert not ax.patches
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'a', 'SE = 0 dB', 'b']
    finally:
        plt.close(fig)
    fig_one, ax_one = plot_field(_se_cut(0.0))
    fig, ax = compare([_se_cut(0.0)], labels=['a'])
    try:
        assert len(ax.patches) == len(ax_one.patches) == 1
    finally:
        plt.close(fig)
        plt.close(fig_one)


def test_a_detection_probability_cut_marks_its_half_line():
    """A P_D range cut draws the P_D = 0.5 line, the SE = 0 boundary on the
    transition curve, as a signal-excess cut draws SE = 0 dB; once on a
    compare overlay."""
    r = np.linspace(500.0, 5000.0, 30)
    pd = Field(data=np.linspace(0.95, 0.05, 30)[None, :],
               coords={'depth': np.array([50.0]), 'range': r},
               kind='probability_of_detection', unit='1')
    fig, ax = plot_field(pd)
    try:
        half = [ln for ln in ax.lines if ln.get_label().startswith('P_D = 0.5')]
        assert len(half) == 1 and tuple(half[0].get_ydata()) == (0.5, 0.5)
    finally:
        plt.close(fig)
    fig, ax = compare([pd, pd], labels=['a', 'b'])
    try:
        assert len([ln for ln in ax.lines
                    if ln.get_label().startswith('P_D = 0.5')]) == 1
    finally:
        plt.close(fig)


def test_compare_marks_a_one_sample_cut_and_takes_the_envelope_views():
    """A one-sample cut gets plot_field's marker, so it is not an empty
    panel, and a time trace takes the envelope views plot_field takes."""
    one = Field(data=np.array([[1e-3]], dtype=complex),
                coords={'depth': np.array([50.0]),
                        'range': np.array([1000.0])})
    fig, ax = compare([one.at(depth=50.0), one.at(depth=50.0)],
                      labels=['a', 'b'])
    try:
        assert [ln.get_marker() for ln in ax.lines] == ['o', 'o']
    finally:
        plt.close(fig)
    a, b = [f.at(depth=10.0, range=200.0) for f in _wavefield_pair()]
    for value in ('envelope', 'envelope_dB'):
        fig_c, ax_c = compare([a, b], value=value)
        fig_p, ax_p = plot_field(a, value=value)
        try:
            np.testing.assert_allclose(ax_c.lines[0].get_ydata(),
                                       ax_p.lines[0].get_ydata())
            assert ax_c.get_ylabel() == ax_p.get_ylabel()
        finally:
            plt.close(fig_c)
            plt.close(fig_p)


def test_compare_captions_the_sample_its_cuts_are_pinned_at():
    # Field.at takes the nearest sample: a cut asked at 50 m on a grid
    # holding 49 m sits at 49 m, and compare says so as plot_field does for
    # one cut; cuts pinned at different depths share no such caption. The
    # one frequency and source depth every cut holds follow (a 100 Hz
    # comparison says so), a value the cuts differ in does not, and a
    # caller's title (or '') wins.
    def cut(value, frequency=100.0, source_depth=None):
        return Field(data=np.full((2, 3), value, dtype=complex),
                     coords={'depth': [10.0, 49.0],
                             'range': [100.0, 200.0, 300.0]},
                     model='Test', frequencies=frequency,
                     source_depths=source_depth,
                     phase_reference='travelling_wave')

    a, b = cut(1.0).at(depth=50.0), cut(2.0).at(depth=50.0)
    fig, ax = compare([a, b], labels=['a', 'b'])
    try:
        assert ax.get_title() == 'Depth = 49 m, Frequency = 100 Hz'
        _, single = plots.plot_field(a)
        assert ax.get_title().startswith(single.get_title() + ', ')
    finally:
        plt.close('all')
    fig, ax = compare([a, cut(2.0).at(depth=10.0)], labels=['a', 'b'])
    try:
        assert ax.get_title() == 'Frequency = 100 Hz'
    finally:
        plt.close(fig)
    fig, ax = compare([cut(1.0, 100.0, 10.0).at(depth=50.0),
                       cut(2.0, 200.0, 10.0).at(depth=50.0)],
                      labels=['a', 'b'])
    try:
        assert ax.get_title() == 'Depth = 49 m, Source depth = 10 m'
    finally:
        plt.close(fig)
    for title, shown in (('Mine', 'Mine'), ('', '')):
        fig, ax = compare([a, b], labels=['a', 'b'], title=title)
        try:
            assert ax.get_title() == shown
        finally:
            plt.close(fig)


def test_the_difference_of_two_cuts_is_drawn_as_a_residual_line():
    a, b = _one_depth_pair()
    fig, ax = plots.plot_field_difference(uacpy.metrics.tl_difference(a, b))
    try:
        (line,) = ax.lines
        # |a| is twice |b|, so a is 6.02 dB louder: TL(a) - TL(b) = -6.02.
        assert np.allclose(line.get_ydata(), -20.0 * np.log10(2.0))
        assert ax.get_ylabel().startswith('Difference (dB)')
        assert ax.get_title() == 'Depth = 50 m'
    finally:
        plt.close(fig)


def test_a_colour_window_on_a_one_axis_difference_is_refused():
    a, b = _one_depth_pair()
    with pytest.raises(ConfigurationError, match='vmax= sets a colour window'):
        plots.plot_field_difference(uacpy.metrics.tl_difference(a, b),
                                    vmax=5.0)


def test_the_difference_keeps_the_pins_and_credits_both_models(
        complex_field):
    """A sliced pair keeps its 'Frequency = …' subtitle. The difference is a
    metric of two models, so its figure credits both engines, each by its
    record (credits follow the result)."""
    from uacpy.models.provenance import model_provenance
    a = Field(data=complex_field.data, coords=dict(complex_field.coords),
              pinned={'frequency': 250.0}, model='Bellhop',
              model_source=model_provenance('acoustics_toolbox'))
    b = Field(data=complex_field.data * 0.5, coords=dict(complex_field.coords),
              pinned={'frequency': 250.0}, model='RAM',
              model_source=model_provenance('collins_ram'))
    fig, ax = uacpy.metrics.tl_difference(a, b).plot()
    try:
        assert ax.get_title() == 'Frequency = 250 Hz'
        credit = fig.get_supxlabel()
        for source_id in ('acoustics_toolbox', 'collins_ram'):
            record = model_provenance(source_id)
            assert f"{record.name} — {record.attribution}" in credit, credit
    finally:
        plt.close(fig)


@pytest.mark.parametrize('difference_first', [False, True])
def test_a_figure_of_two_runs_and_their_difference_credits_each_engine_once(
        complex_field, difference_first):
    """A composed figure lists each source once: the difference's operands
    are the engines the panels already credit, so they add nothing, and
    each engine is spelled the way its own panel spells it, whichever panel
    is drawn first."""
    from uacpy.models.provenance import model_provenance
    a = Field(data=complex_field.data, coords=dict(complex_field.coords),
              model='Kraken',
              model_source=model_provenance('acoustics_toolbox'))
    b = Field(data=complex_field.data * 0.5, coords=dict(complex_field.coords),
              model='RAM', model_source=model_provenance('collins_ram'))
    fig, axes = plt.subplots(1, 3)
    try:
        draws = [lambda: a.plot(ax=axes[0]), lambda: b.plot(ax=axes[1]),
                 lambda: uacpy.metrics.tl_difference(a, b).plot(ax=axes[2])]
        for draw in (draws[2:] + draws[:2] if difference_first else draws):
            draw()
        lines = fig.get_supxlabel().splitlines()
        models = [line.split(':', 1)[-1].strip() for line in lines
                  if not line.lstrip().startswith('Data:')]
        at = model_provenance('acoustics_toolbox')
        ram = model_provenance('collins_ram')
        assert models == [f"Kraken — {at.attribution}",
                          f"RAM — {ram.attribution}"], lines
    finally:
        plt.close(fig)


def test_a_difference_of_one_engine_family_adds_no_credit_beside_its_runs(
        complex_field):
    """Two runs of one engine family (Kraken and Scooter share the Acoustics
    Toolbox record) and their difference: the difference names the record
    only, so beside the runs' own credits it adds nothing."""
    from uacpy.models.provenance import model_provenance
    at = model_provenance('acoustics_toolbox')
    a = Field(data=complex_field.data, coords=dict(complex_field.coords),
              model='Kraken', model_source=at)
    b = Field(data=complex_field.data * 0.5, coords=dict(complex_field.coords),
              model='Scooter', model_source=at)
    fig, axes = plt.subplots(1, 3)
    try:
        uacpy.metrics.tl_difference(a, b).plot(ax=axes[2])
        a.plot(ax=axes[0])
        b.plot(ax=axes[1])
        lines = fig.get_supxlabel().splitlines()
        assert [line.split(':', 1)[-1].strip() for line in lines] == [
            f"Kraken — {at.attribution}", f"Scooter — {at.attribution}"], lines
    finally:
        plt.close(fig)


def test_the_field_statistics_figure_credits_every_fields_engine():
    """FieldStatistics carries its fields' engine records
    (``model_source``), so its figure credits each."""
    from uacpy.models.provenance import model_provenance
    r = np.linspace(100.0, 1000.0, 10)

    def run(model, source_id, level):
        return Field(data=np.full((1, r.size), level),
                     coords={'depth': np.array([50.0]), 'range': r},
                     model=model, frequencies=100.0, unit='dB',
                     model_source=model_provenance(source_id))

    stats = uacpy.metrics.field_statistics(
        {'Kraken': run('Kraken', 'acoustics_toolbox', 60.0),
         'RAM': run('RAM', 'collins_ram', 63.0)}, depth=50.0)
    fig, _ = stats.plot()
    try:
        credit = fig.get_supxlabel()
        for source_id in ('acoustics_toolbox', 'collins_ram'):
            record = model_provenance(source_id)
            assert f"{record.name} — {record.attribution}" in credit, credit
    finally:
        plt.close(fig)


def test_compare_models_does_not_warn_on_a_sub_millimetre_range_offset(
        complex_field):
    """Two engines on one receiver grid differ by half a millimetre at
    short range; compare_models and tl_difference both call that one
    grid."""
    shifted = Field(data=complex_field.data,
                    coords={'depth': complex_field.coords['depth'],
                            'range': complex_field.coords['range'] + 5e-4})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig, _axes = compare_models([complex_field, shifted])
    plt.close(fig)
    fig, _ax = uacpy.metrics.tl_difference(complex_field, shifted).plot()
    plt.close(fig)


def test_plot_frf_refuses_a_single_axes_by_name():
    fig, ax = plt.subplots()
    f = np.linspace(10.0, 1000.0, 20)
    with pytest.raises(ConfigurationError, match=r'\(ax_mag, ax_phase\)'):
        plot_frf(f, np.ones(20, dtype=complex), ax=ax)
    plt.close(fig)


def test_a_modelled_and_a_measured_transfer_function_draw_one_picture():
    """plot_transfer_function (a model's H(f) Field) and plot_frf (a
    measured FRF's arrays) draw one transfer function identically: the same
    floored |H| (dB) and wrapped phase lines, labels, log axes, grid and
    legend, so the two overlay on one pair."""
    f = np.linspace(100.0, 2000.0, 64)
    H = (np.exp(-2j * np.pi * f * 0.01)
         * (1.0 + 0.5 * np.exp(-2j * np.pi * f * 0.003)))
    field = Field(data=H[:, None, None],
                  coords={'frequency': f, 'depth': np.array([50.0]),
                          'range': np.array([1000.0])})
    fig_m, (mag_m, ph_m) = plots.plot_transfer_function(field, label='model')
    fig_f, (mag_f, ph_f) = plot_frf(f, H, label='model')
    try:
        for a, b in ((mag_m, mag_f), (ph_m, ph_f)):
            np.testing.assert_allclose(a.lines[0].get_ydata(),
                                       b.lines[0].get_ydata())
            assert (a.get_ylabel(), a.get_xlabel(), a.get_xscale(),
                    a.get_ylim() if a is ph_m else None) == (
                b.get_ylabel(), b.get_xlabel(), b.get_xscale(),
                b.get_ylim() if b is ph_f else None)
            gm = a.xaxis.get_gridlines()[0]
            gf = b.xaxis.get_gridlines()[0]
            assert (gm.get_visible(), gm.get_alpha()) == (
                gf.get_visible(), gf.get_alpha())
        assert mag_m.get_title().startswith(mag_f.get_title())
        assert ([t.get_fontsize() for t in mag_m.get_legend().get_texts()]
                == [t.get_fontsize()
                    for t in mag_f.get_legend().get_texts()])
        assert ph_m.get_legend() is None and ph_f.get_legend() is None
    finally:
        plt.close(fig_m)
        plt.close(fig_f)


def test_arrivals_draw_a_default_title_naming_the_receiver():
    arrivals = Arrivals(
        arrivals=[{"kind": "direct", "amplitude": 1.0, "delay": 0.1}],
        receiver_depths=np.array([10.0]),
        receiver_ranges=np.array([2500.0]))
    fig, ax = arrivals.plot()
    try:
        assert ax.get_title() == 'Arrivals at 10 m depth, 2.5 km'
    finally:
        plt.close(fig)


def test_plot_bottom_properties_refuses_an_unknown_property_listing_the_valid():
    env = Environment(bathymetry=100.0, ssp=1500.0, bottom=1650.0)
    with pytest.raises(ConfigurationError, match="'rho'") as info:
        plots.plot_bottom_properties(env, properties=['cp', 'rho'])
    assert "'density'/'ρ'" in str(info.value)
    assert not plt.get_fignums()


def test_a_result_plot_refusal_names_the_call_the_user_made():
    rays = Rays(rays=[], source_depths=np.array([10.0]))
    with pytest.raises(ConfigurationError, match=r'^Rays\.plot: color_by='):
        rays.plot(color_by='angle')


def test_a_private_plotters_generic_refusal_names_its_public_call():
    """The decorator's own message — a raw IndexError turned typed — names
    ``Arrivals.plot``, not the private function behind it."""
    arrivals = Arrivals(arrivals=[{"kind": "direct", "amplitude": 1.0}],
                        receiver_depths=np.array([10.0]),
                        receiver_ranges=np.array([100.0]))
    with pytest.raises(ConfigurationError, match=r'^Arrivals\.plot: invalid'):
        arrivals.plot()


@pytest.mark.parametrize('call, name', [
    (lambda: uacpy.plot.plot_environment(5), 'plot_environment'),
    (lambda: uacpy.plot.plot_range_profile(5), 'plot_range_profile'),
    (lambda: uacpy.plot.plot_transfer_function(
        Field(data=np.full(4, 60.0), coords={'frequency': np.arange(1.0, 5.0)},
              unit='dB', model='Synth')),
     'plot_transfer_function'),
    (lambda: uacpy.plot.plot_transfer_function(np.zeros(4)),
     'plot_transfer_function'),
    (lambda: uacpy.plot.plot_impulse_response(np.zeros(10)),
     'plot_impulse_response'),
    (lambda: uacpy.plot.plot_impulse_response(None), 'plot_impulse_response'),
    (lambda: uacpy.plot.plot_source_depth_panels(np.zeros(3)),
     'plot_source_depth_panels'),
    (lambda: uacpy.plot.plot_source_depth_panels(
        Field(data=np.zeros((2, 3, 4)),
              coords={'source_depth': [10.0, 20.0], 'depth': [5.0, 10.0, 15.0],
                      'range': [100.0, 200.0, 300.0, 400.0]}),
        env=mfig.Figure().add_subplot()),
     'plot_source_depth_panels'),
    (lambda: uacpy.plot.plot_rays(np.zeros(3)), 'plot_rays'),
    (lambda: uacpy.plot.plot_rays(_rays(), color_by='angle'), 'plot_rays'),
    (lambda: uacpy.plot.plot_arrivals(np.zeros(3)), 'plot_arrivals'),
    (lambda: uacpy.plot.plot_mode_shapes(np.zeros(3)), 'plot_mode_shapes'),
    (lambda: uacpy.plot.plot_mode_shapes(_modes(), bogus=1),
     'plot_mode_shapes'),
    (lambda: uacpy.plot.plot_reflection_coefficient(np.zeros(3)),
     'plot_reflection_coefficient'),
    (lambda: uacpy.plot.plot_covariance(np.zeros(3)), 'plot_covariance'),
    (lambda: uacpy.plot.plot_replicas(np.zeros(3)), 'plot_replicas'),
])
def test_a_public_plotters_refusal_names_the_public_plotter(call, name):
    """A public plotter is the call the user made, so its refusal names it,
    never a method form (``Environment.plot``, ``Rays.plot``,
    ``Field.plot_impulse_response``); input of the wrong type is a typed
    refusal, not a raw AttributeError."""
    with pytest.raises(ConfigurationError, match=rf'^{name}: '):
        call()
    assert not plt.get_fignums()


def test_a_labelled_twin_takes_its_public_plotters_keywords():
    """A result's ``.plot()`` draws through the labelled twin ``_plot_x`` of
    the public ``plot_x``; the two take the same keywords with the same
    defaults (the twin adds ``who``), so the two calls draw alike."""
    pairs = [name for name in plots.__all__
             if callable(getattr(plots, f'_{name}', None))]
    assert {'plot_rays', 'plot_arrivals', 'plot_mode_shapes',
            'plot_reflection_coefficient', 'plot_covariance', 'plot_replicas',
            'plot_source_depth_panels'} <= set(pairs)

    def keywords(fn):
        return [(p.name, p.kind, p.default) for p in
                inspect.signature(fn).parameters.values() if p.name != 'who']

    differ = [name for name in pairs
              if keywords(getattr(plots, name))
              != keywords(getattr(plots, f'_{name}'))]
    assert not differ, differ


@pytest.mark.parametrize('result, name', [
    (lambda: _rays(), 'Rays.plot'),
    (lambda: Arrivals(arrivals=[{"kind": "direct", "amplitude": 1.0,
                                 "delay": 0.1}],
                      receiver_depths=np.array([10.0]),
                      receiver_ranges=np.array([100.0])), 'Arrivals.plot'),
    (lambda: _modes(), 'Modes.plot'),
    (lambda: ReflectionCoefficient(angles_deg=np.linspace(0, 90, 91),
                                   magnitude=np.linspace(1.0, 0.0, 91),
                                   phase=np.zeros(91)),
     'ReflectionCoefficient.plot'),
    (lambda: Covariance(covariance=np.eye(3)[None].astype(complex),
                        frequencies=200.0), 'Covariance.plot'),
    (lambda: Replicas(replicas=np.ones((1, 3, 4, 2), dtype=complex),
                      candidates={'depth': np.linspace(10.0, 50.0, 3),
                                  'range': np.linspace(1e3, 4e3, 4)},
                      frequencies=200.0), 'Replicas.plot'),
])
def test_a_results_plot_and_plot_result_name_their_own_call(result, name):
    """A result's ``.plot()`` reaches the same drawing as its public
    plotter, its refusals naming the method; through ``plot_result`` they
    name ``plot_result``. A keyword the view does not take is a TypeError,
    or, on a view forwarding keywords to matplotlib, matplotlib's refusal
    typed."""
    for call, who in ((lambda: result().plot(bogus=1), name),
                      (lambda: uacpy.plot.plot_result(result(), bogus=1),
                       'plot_result')):
        with pytest.raises((TypeError, ConfigurationError),
                           match=rf"^{re.escape(who)}(\(\) got an unexpected "
                                 rf"keyword argument 'bogus'|: a keyword was "
                                 rf"passed)"):
            call()
    assert not plt.get_fignums()


def test_band_ticks_read_the_nominal_centres():
    """The ticks printed the exact centres rounded to whole hertz — '6' for
    the 6.3 Hz band, 398, 794, 1585 — where the standard labels a band by its
    nominal frequency (Jacobsen & Juhl §4.2 Table 4.1: 6.3, 400, 800, 1600).
    Every band keeps its bar, an empty one included."""
    centres = 10.0 ** (np.arange(9, 45) / 10.0)        # 8 Hz … 25 kHz
    levels = np.full(centres.size, 60.0)
    levels[-1] = np.nan                                 # past Nyquist
    fig, ax = plots.plot_band_levels(centres, levels,
                                     **_decidecade_edges(centres))
    try:
        assert len(ax.patches) == centres.size
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['8', '16', '31.5', '63', '125', '250', '500',
                          '1000', '2000', '4000', '8000', '16000'], labels
    finally:
        plt.close(fig)
    from uacpy.visualization.plots.signal import _band_centre_label
    assert [_band_centre_label(c) for c in (6.31, 398.1, 1584.9, 3162.3,
                                            31.62, 15849.0)] == [
        '6.3', '400', '1600', '3150', '31.5', '16000']
    assert _band_centre_label(700.0) == '700'          # off the ladder


def test_plot_band_levels_names_the_reference_it_is_given():
    """``ref`` is the reference pressure the levels were computed against,
    as on every sibling: 1 Pa reads 'dB re 1 Pa²', not the µPa default."""
    centres = np.array([100.0, 125.0, 160.0])
    fig, ax = plots.plot_band_levels(centres, np.array([60.0, 62.0, 58.0]),
                                     ref=1.0, **_decidecade_edges(centres))
    try:
        assert ax.get_ylabel() == 'Band level (dB re 1 Pa²)'
    finally:
        plt.close(fig)


#: The one spelling per idea across the plotters: a dB floor is
#: ``dynamic_range_dB`` (positive), an index is ``*_index``, a switch is
#: ``show_*``, normalisation is ``normalize``, a reference pressure ``ref``.
_NON_CANONICAL_PLOTTER_KEYWORDS = {
    'dynamic_range', 'vmin_dB', 'floor_dB', 'freq_idx', 'sensor_idx',
    'y_idx', 'bottom_colorbar', 'legend', 'normalise', 'ref_label'}


def test_no_plotter_takes_a_second_spelling_of_a_keyword():
    from uacpy.visualization.plots import (environment as _env_plots,
                                           rays_modes as _rm)
    plotters = [getattr(plots, n) for n in plots.__all__
                if callable(getattr(plots, n, None))]
    plotters += [_env_plots.plot_environment, _env_plots.plot_ssp,
                 _rm.plot_arrivals, _rm.plot_covariance, _rm.plot_replicas]
    offenders = {f"{p.__name__}({name}=)" for p in plotters
                 for name in inspect.signature(p).parameters
                 if name in _NON_CANONICAL_PLOTTER_KEYWORDS}
    assert not offenders, sorted(offenders)


@pytest.mark.parametrize('bad', [0.0, -40.0, float('nan')])
def test_every_dynamic_range_dB_is_a_positive_number_of_dB(bad):
    from uacpy.core.results import ambiguity_field
    surface = np.ones((3, 4))
    with pytest.raises(ConfigurationError, match='dynamic_range_dB'):
        plots.plot_matched_field(
            ambiguity_field(surface, {'depth': np.arange(3.0),
                                      'range': np.arange(4.0)},
                            reference_unit='1'),
            dynamic_range_dB=bad)
    with pytest.raises(ConfigurationError, match='dynamic_range_dB'):
        plots.plot_ambiguity(np.arange(4.0), np.arange(3.0), surface,
                             reference='peak', dynamic_range_dB=bad)
    assert not plt.get_fignums()


def test_the_ambiguity_floor_is_refused_on_the_linear_view():
    with pytest.raises(ConfigurationError, match='nothing to bound'):
        plots.plot_ambiguity(np.arange(4.0), np.arange(3.0), np.ones((3, 4)),
                             dynamic_range_dB=30.0)


@pytest.mark.parametrize('draw, views', [
    (lambda **kw: plots.plot_arrivals(_arrivals_at_levels([1.0, 0.5]), **kw),
     ('magnitude', 'dB')),
    (lambda **kw: plots.plot_beam_power(np.linspace(-90.0, 90.0, 7),
                                        np.linspace(1.0, 2.0, 7), **kw),
     ('dB', 'power')),
])
def test_the_decibel_view_is_a_value_on_every_plotter(draw, views):
    """"Draw it in dB" is one ``value=`` view on the arrivals and
    beam-power plotters, as on ``plot_field``: each named view draws, an
    unknown one is refused naming them, the floor is refused off the dB view,
    and a ``dB=`` keyword is refused."""
    for value in views:
        fig, _ = draw(value=value)
        plt.close(fig)
    with pytest.raises(ConfigurationError,
                       match=re.escape(f"pass one of {views}")):
        draw(value='loss')
    linear = next(v for v in views if v != 'dB')
    with pytest.raises(ConfigurationError, match="Pass value='dB'"):
        draw(value=linear, dynamic_range_dB=30.0)
    with pytest.raises((TypeError, ConfigurationError), match="'dB'"):
        draw(dB=True)
    assert not plt.get_fignums()


@pytest.mark.parametrize('dynamic_range_dB, window', [(15.0, 15.0),
                                                     (None, 20.0)])
def test_the_matched_field_floor_sits_dynamic_range_dB_below_the_peak(
        dynamic_range_dB, window):
    """Unset, the window is the 20 dB the docstring states."""
    from uacpy.core.results import ambiguity_field
    surface = np.array([[1.0, 1e-9], [0.5, 0.1]])
    fig, ax = plots.plot_matched_field(
        ambiguity_field(surface, {'depth': np.array([10.0, 20.0]),
                                  'range': np.array([0.0, 1000.0])},
                        reference_unit='1'),
        dynamic_range_dB=dynamic_range_dB)
    try:
        mesh = next(c for c in ax.collections
                    if isinstance(c, mcoll.QuadMesh))
        assert mesh.get_clim() == (-window, 0.0)
        assert np.nanmin(mesh.get_array()) == pytest.approx(-window)
    finally:
        plt.close(fig)


def test_the_sea_ice_map_refuses_a_bare_array_naming_the_record():
    """The map's graticule, transect and zoom are placed on the cells of the
    grid's hemisphere, which a bare array does not carry."""
    with pytest.raises(ConfigurationError, match='draws a SeaIceGrid') as info:
        plots.plot_sea_ice_map(np.zeros((448, 304)))
    assert 'SeaIceGrid(concentration=' in info.value.remediation
    assert not plt.get_fignums()


@pytest.mark.parametrize('shape, hemi', [((448, 304), 'N'), ((332, 316), 'S')])
def test_the_grids_hemisphere_places_the_map(monkeypatch, shape, hemi):
    """The plotter reads the record's hemisphere: the overlays are
    reprojected onto that hemisphere's grid, and ``.plot()`` is the same
    call."""
    import uacpy.data.seaice_local as sil
    asked = []
    monkeypatch.setattr(sil, 'sea_ice_pixel',
                        lambda pt, hemi='N': asked.append(hemi) or (2, 3))
    grid = sil.SeaIceGrid(concentration=np.full(shape, 0.5), hemi=hemi,
                          month=3)
    fig, ax = plots.plot_sea_ice_map(grid, source_point=(80.0, 0.0), graticule=0,
                                     zoom=False)
    assert ax.images[0].get_array().shape == shape
    assert asked == [hemi]
    plt.close(fig)
    fig, ax = grid.plot(graticule=0, zoom=False)
    assert ax.images[0].get_array().shape == shape
    plt.close(fig)


def test_a_misspelt_scaling_is_refused_with_the_choices():
    with pytest.raises(ConfigurationError,
                       match=r"scaling='foo' is not a spectral scaling"):
        plot_psd(np.logspace(1, 3, 10), np.ones(10), scaling='foo')
    assert not plt.get_fignums()


def test_band_axes_name_the_band_ladder_in_words():
    bands = [(89.1, 100.0, 112.2), (112.2, 125.0, 141.3)]
    fig, ax = plot_band_levels(_banded([1.0, 2.0], bands, band_type='octave'))
    try:
        assert ax.get_xlabel() == 'Frequency, octave bands (Hz)'
    finally:
        plt.close(fig)


def test_the_beam_pattern_level_axis_is_the_tables_own_dB():
    """Nothing normalises the table, so a +6 dB on-axis gain is drawn at +6
    under 'Level (dB)', not under a 'dB re peak' it is not."""
    table = np.array([[-90.0, -20.0], [0.0, 6.0], [90.0, -20.0]])
    fig, ax = plot_beam_pattern(table, polar=False)
    try:
        assert ax.get_ylabel() == 'Level (dB)'
        assert np.nanmax(ax.lines[0].get_ydata()) == pytest.approx(6.0)
    finally:
        plt.close(fig)


def test_the_beam_pattern_plotter_takes_the_record_the_reader_returns():
    """plot_beam_pattern draws a BeamPatternTable as the (N, 2) array it
    holds: the same curve on both renderings."""
    from uacpy.io import BeamPatternTable
    angles = np.array([-90.0, 0.0, 90.0])
    levels = np.array([-20.0, 6.0, -20.0])
    record = BeamPatternTable(angles_deg=angles, levels_dB=levels)
    for polar in (False, True):
        fig_a, ax_a = plot_beam_pattern(np.column_stack([angles, levels]),
                                        polar=polar)
        fig_r, ax_r = plot_beam_pattern(record, polar=polar)
        try:
            np.testing.assert_array_equal(ax_r.lines[0].get_xydata(),
                                          ax_a.lines[0].get_xydata())
        finally:
            plt.close(fig_a)
            plt.close(fig_r)


def test_a_vertical_array_covariance_is_drawn_against_depth():
    """A covariance whose receivers run down one column is drawn on their
    depths, depth increasing downward, not on bare indices."""
    depths = np.array([10.0, 20.0, 40.0, 80.0])
    positions = np.column_stack([np.zeros(4), np.zeros(4), depths])
    cov = Covariance(covariance=np.eye(4)[None].astype(complex),
                     frequencies=np.array([100.0]),
                     receiver_positions=positions)
    fig, ax = cov.plot()
    try:
        assert ax.get_ylabel() == 'Receiver depth (m), i'
        mesh = next(c for c in ax.collections
                    if isinstance(c, mcoll.QuadMesh))
        centres = np.asarray(mesh.get_coordinates())[:, 0, 1]
        assert centres[0] < 10.0 < centres[1] and centres[-2] < 80.0 < centres[-1]
        assert ax.yaxis_inverted()
    finally:
        plt.close(fig)


def test_compare_models_draws_into_a_subfigure_and_forwards_style(
        complex_field):
    """The caller's figure is laid out by the caller; the model is credited
    once, in the footnote of the figure the SubFigure belongs to."""
    from uacpy.models.provenance import model_provenance
    credited = Field(data=complex_field.data,
                     coords=dict(complex_field.coords), model='Bellhop',
                     model_source=model_provenance('acoustics_toolbox'))
    parent = plt.figure(figsize=(10, 7), layout='constrained')
    top, _bottom = parent.subfigures(2, 1)
    try:
        fig, axes = compare_models([credited, credited],
                                   fig=top, rasterized=True)
        assert fig is top
        meshes = [c for ax in axes.ravel() for c in ax.collections
                  if isinstance(c, mcoll.QuadMesh)]
        assert len(meshes) == 2 and all(m.get_rasterized() for m in meshes)
        assert parent.get_supxlabel() == (
            'Model: Bellhop — Michael B. Porter')
        assert not top.texts
    finally:
        plt.close(parent)


def test_a_figsize_beside_a_given_figure_is_refused(complex_field):
    parent = plt.figure()
    try:
        with pytest.raises(ConfigurationError, match='give one of them'):
            compare_models([complex_field], fig=parent, figsize=(4, 4))
    finally:
        plt.close(parent)


@pytest.mark.parametrize('plotter', ['plot_field_statistics',
                                     'plot_bottom_properties',
                                     'plot_overview'])
def test_every_multi_panel_plotter_takes_a_figure(plotter, complex_field):
    env = Environment(bathymetry=100.0, ssp=1500.0, bottom=1650.0)
    parent = plt.figure(figsize=(12, 5), layout='constrained')
    try:
        if plotter == 'plot_field_statistics':
            fig, _ = uacpy.metrics.field_statistics(
                [complex_field, complex_field], depth=50.0).plot(fig=parent)
        elif plotter == 'plot_bottom_properties':
            fig, _ = plots.plot_bottom_properties(env, fig=parent)
        else:
            lats, lons = np.linspace(58.0, 59.0, 8), np.linspace(2.0, 3.0, 9)
            depth = np.full((8, 9), 100.0)
            fig, _ = plot_overview(env, _bathy_grid(lats, lons, depth),
                                   fig=parent,
                                   map_kwargs=dict(basemap=False))
        assert fig is parent
        assert parent.axes
    finally:
        plt.close(parent)


def test_the_sea_ice_map_bar_is_the_height_of_the_map_and_credits_nsidc():
    """The zoom window around a transect is 1.6 times wider than tall, so
    at square pixels the map is much shorter than its square slot; the bar
    matches the map, not the slot. The transect's pixels come from the
    NSIDC polar-stereographic grid of the install-time cache."""
    from uacpy.tests.conftest import skip_missing_cache
    skip_missing_cache('seaice')
    from uacpy.data import SOURCES, DataProvenance, SeaIceGrid
    grid = SeaIceGrid(
        concentration=np.random.default_rng(0).uniform(0.0, 1.0, (448, 304)),
        hemi='N', month=3, provenance=DataProvenance(source=SOURCES['seaice']))
    fig, ax = plots.plot_sea_ice_map(grid, transect=((75.0, -10.0),
                                                     (80.0, 5.0)))
    try:
        fig.canvas.draw()
        cax = [a for a in fig.axes if a is not ax][0]
        map_h = ax.get_window_extent().height
        bar_h = cax.get_window_extent().height
        assert bar_h == pytest.approx(map_h, rel=0.05), (bar_h, map_h)
        assert any('NSIDC' in t.get_text() for t in fig.texts)
    finally:
        plt.close(fig)


def test_a_hand_built_sea_ice_grid_credits_nothing(monkeypatch):
    """``provenance=None`` is user-supplied data, as on a BathyGrid: the map
    draws with no credit footnote."""
    import uacpy.data.seaice_local as sil
    monkeypatch.setattr(sil, 'sea_ice_pixel', lambda pt, hemi='N': (2, 3))
    grid = sil.SeaIceGrid(concentration=np.full((332, 316), 0.5), hemi='S',
                          month=9)
    fig, ax = grid.plot(graticule=0)
    try:
        assert ax.has_data()
        assert fig.texts == []
    finally:
        plt.close(fig)


@pytest.mark.parametrize('lat_span, lon_span', [((56.0, 57.0), (0.0, 4.0)),
                                                ((56.0, 58.0), (2.0, 5.0))])
def test_the_depth_map_bar_is_the_height_of_the_map(lat_span, lon_span):
    """The depth map keeps its 1/cos(latitude) aspect, so a region four
    times wider than tall draws 295 px high in a 655 px slot, beside which a
    bar sized from the slot runs 720 px. The bar is shrunk to the drawn map,
    as the sea-ice map's is (within the 7 % the final layout pass moves
    it)."""
    lats, lons = np.linspace(*lat_span, 30), np.linspace(*lon_span, 40)
    depth = np.full((lats.size, lons.size), 100.0)
    depth[:, :20] = 300.0
    fig, ax = plots.plot_bathymetry_map(lats, lons, depth, basemap=False,
                                        show_data_credit=False)
    try:
        fig.canvas.draw()
        cax, = [a for a in fig.axes if a is not ax]
        map_h = ax.get_window_extent().height
        bar_h = cax.get_window_extent().height
        assert bar_h == pytest.approx(map_h, rel=0.1), (bar_h, map_h)
    finally:
        plt.close(fig)


class TestBandLevelsPlotNamesItsLadderAndReference:
    """A BandLevels on any ladder draws with that ladder's name, and the
    level axis spells its reference as the result's units do."""

    @pytest.mark.parametrize('band_type, word', [
        ('decidecade', 'Decidecade'), ('octave', 'Octave')])
    def test_the_axis_and_title_name_the_ladder(self, band_type, word):
        from uacpy.acoustic_signal import band_levels
        f = np.linspace(10.0, 5000.0, 4000)
        levels = band_levels(np.full_like(f, 1e-6), f, band_type=band_type)
        fig, ax = levels.plot()
        assert ax.get_xlabel() == f'Frequency, {word.lower()} bands (Hz)'
        assert ax.get_title() == f'{word} band levels'
        unit = levels.units['levels_dB']
        assert ax.get_ylabel() == f'Band level ({unit})'
        plt.close(fig)

    @pytest.mark.parametrize('ref, spelled', [
        (1e-6, '1 µPa²'), (20e-6, '(20 µPa)²'), (1.0, '1 Pa²'),
        (2e-7, '(2e-07 Pa)²')])
    def test_the_reference_is_spaced(self, ref, spelled):
        """The square covers the whole reference whenever its number is
        not 1: (20 µPa)², the spelling of the SEL and peak captions."""
        fig, ax = plots.plot_band_levels([100.0, 125.0], [60.0, 61.0],
                                         ref=ref,
                                         **_decidecade_edges([100.0, 125.0]))
        assert ax.get_ylabel() == f'Band level (dB re {spelled})'
        plt.close(fig)


def test_the_credit_footnote_lists_the_model_above_the_data():
    """A figure crediting both a model and data sources draws the ``Model:``
    group on the top lines of its footnote and the ``Data:`` group below."""
    from uacpy.visualization.plots._credits import _draw_credit
    fig = plt.figure()
    fig.add_subplot()
    _draw_credit(fig, ['GEBCO 2024 Grid', 'World Ocean Atlas 2023'],
                 model='Bellhop — Michael B. Porter')
    (note,) = [t for t in fig.texts if 'Model:' in t.get_text()]
    lines = note.get_text().splitlines()
    assert lines[0].startswith('Model:'), lines
    assert lines[1].startswith('Data:'), lines
    assert lines[2].strip() == 'World Ocean Atlas 2023', lines
    plt.close(fig)



class TestArrivalsPlotIsOneReceiversChannel:
    """``Arrivals.plot`` draws one receiver's channel: ``receiver=`` picks
    the cell, and a multi-cell set without it is refused with the channel
    methods' words."""

    @staticmethod
    def _two_cells():
        return uacpy.Arrivals(
            arrivals=[{'delay': 0.2, 'amplitude': 1.0, 'phase': 0.0,
                       'depth_idx': 0, 'range_idx': 0},
                      {'delay': 0.3, 'amplitude': 0.5, 'phase': 0.0,
                       'depth_idx': 1, 'range_idx': 0}],
            receiver_depths=[30.0, 60.0], receiver_ranges=[1000.0])

    def test_a_multi_cell_set_without_receiver_is_refused(self):
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError,
                           match='span 2 receiver cells'):
            self._two_cells().plot()

    def test_receiver_draws_that_cell_alone_and_names_it(self):
        fig, ax = self._two_cells().plot(receiver=(60.0, 1000.0))
        assert ax.get_title() == 'Arrivals at 60 m depth, 1 km'
        assert len(ax.collections) == 1

    def test_the_title_names_the_matched_cell_not_the_request(self):
        """A request matches a cell to 1e-6 of the axis span
        (``rays._axis_index``), so the title prints the cell's own labels;
        the request is added only when it reads differently, which no
        matching request can."""
        _, ax = self._two_cells().plot(receiver=(60.00004, 1000.0009))
        assert ax.get_title() == 'Arrivals at 60 m depth, 1 km'

    def test_a_request_off_every_cell_is_refused(self):
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError,
                           match="58 m is not on this result's depth axis"):
            self._two_cells().plot(receiver=(58.0, 1000.0))

    def test_a_one_cell_set_needs_no_receiver(self):
        one = self._two_cells().at_receiver((30.0, 1000.0))
        assert len(one.arrivals) == 1
        fig, ax = one.plot()
        assert len(ax.collections) == 1


class TestATrackPlanViewDrawsTheMapAroundItsLine:
    """``plot_track_exposure`` draws ``Field.track_exposure(..., along=)``
    from above: along-track by distance from the line, mirrored, with the
    line, its events and an optional threshold contour."""

    @staticmethod
    def plan(n_depths=1, positions=np.arange(-500.0, 501.0, 100.0),
             silent_beyond=None):
        ranges = np.geomspace(5.0, 5000.0, 200)
        one = 200.0 - 20.0 * np.log10(ranges)
        if silent_beyond is not None:
            one[ranges >= silent_beyond] = -600.0      # the no-energy marker
        sel = Field(data=np.repeat(one[None, :], n_depths, axis=0),
                    coords={'depth': np.arange(n_depths) * 10.0 + 10.0,
                            'range': ranges},
                    kind='sound_exposure', unit='dB',
                    weighting='VHF')
        return sel.track_exposure(positions,
                                  closest_approach=np.linspace(10.0, 2000.0, 20),
                                  along=np.linspace(-1500.0, 1500.0, 31))

    def test_a_cell_no_event_reached_is_grey_and_outside_the_scale(self):
        """The -600 dB marker of the cells every event misses is not a level:
        it is painted grey, the colour window spans the computed levels, a
        contour level between the marker and them has no line, and a
        window pinned inside the levels ends the bar in an arrow."""
        plan = self.plan(silent_beyond=1500.0)
        marker = no_energy_mask(plan.data)
        levels = np.asarray(plan.data)[~marker]
        assert marker.sum() > 0 and levels.size > 0
        with recorded_warnings() as caught:
            fig, ax = plots.plot_track_exposure(
                plan, contours=[0.5 * (-600.0 + levels.min())])
        assert ax.collections[0].get_clim() == pytest.approx(
            (levels.min(), levels.max()))
        grey, = [c for c in ax.collections
                 if c.get_gid() == _fields._NO_ENERGY_GID]
        n_near = int(marker[..., plan.coords['range'] > 0].sum())
        assert np.ma.count(grey.get_array()) == marker.sum() + n_near
        assert any('outside' in str(w.message) for w in caught)
        fig, ax = plots.plot_track_exposure(plan, vmin=float(np.median(levels)))
        assert fig.axes[-1]._colorbar.extend == 'min'

    @pytest.mark.parametrize('closest_approach, blank_half_width', [
        (np.arange(400.0, 2001.0, 100.0), 0.35),   # nothing inside 350 m
        (np.arange(0.0, 2001.0, 100.0), 0.0),      # the track is a sample
        (np.linspace(10.0, 2000.0, 20), 0.0),      # within half a spacing
    ])
    def test_only_the_computed_distances_are_painted(self, closest_approach,
                                                     blank_half_width):
        """Each cell spans half a spacing either side of its own distance,
        so a map computed from 400 m leaves the strip inside 350 m blank;
        a map sampled on the track, or within half a spacing of it, is
        painted across it. Plan views built by hand, as track_exposure
        refuses a distance shorter than the exposure's first range."""
        along = np.linspace(-1500.0, 1500.0, 31)
        level = 150.0 - 10.0 * np.log10(
            1.0 + along[:, None] ** 2 + closest_approach[None, :] ** 2)
        plan = Field(data=level,
                     coords={'along': along, 'range': closest_approach},
                     kind='sound_exposure', unit='dB')
        fig, ax = plots.plot_track_exposure(plan)
        mesh = ax.collections[0]
        y = mesh.get_coordinates()[:, 0, 1]
        blank = np.ma.getmaskarray(mesh.get_array()).all(axis=1)
        rows = [(lo, hi) for lo, hi, no in zip(y[:-1], y[1:], blank) if no]
        if blank_half_width:
            assert rows == [pytest.approx((-blank_half_width,
                                           blank_half_width))]
        else:
            assert rows == []
        assert y[0] == pytest.approx(-y[-1])

    def test_it_is_what_field_plot_draws(self):
        fig, ax = self.plan().plot()
        assert ax.get_xlabel() == 'Along track (km)'
        assert ax.get_ylabel() == 'Distance from track (km)'
        y = ax.collections[0].get_coordinates()[:, 0, 1]
        assert y.min() == pytest.approx(-2.0, abs=0.06)    # mirrored
        assert y.max() == pytest.approx(2.0, abs=0.06)

    def test_the_colorbar_names_the_weighting(self):
        fig, ax = plots.plot_track_exposure(self.plan())
        labels = [a.get_ylabel() for a in fig.axes]
        assert any(label.startswith('VHF-weighted cumulative SEL')
                   for label in labels)

    @pytest.mark.parametrize('n_events, ticks', [(11, True), (401, False)])
    def test_events_are_ticked_only_while_they_stay_apart(self, n_events,
                                                          ticks):
        positions = np.linspace(-500.0, 500.0, n_events)
        fig, ax = plots.plot_track_exposure(self.plan(positions=positions),
                                            positions=positions)
        tick_lines = [line for line in ax.get_lines()
                      if line.get_marker() == '|']
        assert bool(tick_lines) is ticks

    def test_a_level_inside_the_map_is_contoured(self):
        plan = self.plan()
        level = float(np.median(plan.data))
        fig, ax = plots.plot_track_exposure(plan, contours=[level])
        assert any(isinstance(c, mcoll.Collection) and c is not ax.collections[0]
                   for c in ax.collections)

    def test_the_criteria_contours_are_black_as_on_every_map(self):
        """Near the track the map is at viridis' yellow end, where a white
        line vanishes: the contours and their labels are black."""
        import matplotlib.colors as mcolors
        plan = self.plan()
        level = float(np.median(plan.data))
        fig, ax = plots.plot_track_exposure(plan, contours=[level])
        try:
            lines = [c for c in ax.collections
                     if type(c).__name__.endswith('ContourSet')]
            assert lines
            for c in lines:
                assert {mcolors.to_hex(rgba) for rgba in c.get_edgecolor()} \
                    == {'#000000'}
            assert {mcolors.to_hex(t.get_color()) for t in ax.texts
                    if t.get_text().endswith(' dB')} <= {'#000000'}
        finally:
            plt.close(fig)

    def test_a_level_outside_the_map_is_reported_and_the_others_drawn(self):
        plan = self.plan()
        level = float(np.median(plan.data))
        with recorded_warnings() as caught:
            fig, ax = plots.plot_track_exposure(plan,
                                                contours=[level, 999.0])
        hits = [str(w.message) for w in caught if 'outside' in str(w.message)]
        assert len(hits) == 1 and '999.0' in hits[0]
        assert any(isinstance(c, mcoll.Collection) and c is not ax.collections[0]
                   for c in ax.collections)

    def test_several_depths_need_one_chosen(self):
        plan = self.plan(n_depths=3)
        with pytest.raises(ConfigurationError, match='pick one with depth='):
            plots.plot_track_exposure(plan)
        plots.plot_track_exposure(plan, depth=20.0)

    def test_a_map_that_is_not_a_plan_view_is_refused(self):
        ranges = np.geomspace(5.0, 5000.0, 50)
        sel = Field(data=(200.0 - 20.0 * np.log10(ranges))[None, :],
                    coords={'depth': [10.0], 'range': ranges},
                    kind='sound_exposure', unit='dB')
        with pytest.raises(ConfigurationError, match='along='):
            plots.plot_track_exposure(sel)


class TestASuperposedTotalIsCaptionedAsALoss:
    """The dB view of a superposed multi-source field is ``-20·log10|p|``: it
    falls as in-phase sources make the field louder, so its caption names a
    propagation loss re one unit source, never a level."""

    @staticmethod
    def _field(depths):
        d = np.linspace(5.0, 95.0, 6)
        r = np.linspace(100.0, 3000.0, 9)
        return Field(data=np.full((6, 9), 4e-3, dtype=complex),
                     coords={'depth': d, 'range': r},
                     model='Synth', frequencies=100.0,
                     superposed_sources={'depths': depths,
                                         'weights': [1.0] * len(depths)})

    def test_a_multi_source_total_is_captioned_as_a_total_propagation_loss(self):
        fig, ax = plot_field(self._field([20.0, 40.0]))
        label = fig.axes[-1].get_ylabel()
        assert label == 'Total propagation loss (dB re 1 source @ 1 m)', label
        plt.close(fig)

    def test_a_one_source_stamp_keeps_the_transmission_loss_caption(self):
        fig, ax = plot_field(self._field([20.0]))
        assert fig.axes[-1].get_ylabel() == 'TL (dB)'
        plt.close(fig)


class TestAnAmbiguitySurfacePlotsItselfWithTheMatchedFieldPlotter:
    """``Field.plot()`` of a ``(depth, range)`` / ``(depth, x)`` ambiguity
    surface is :func:`plot_matched_field` — one picture through both doors,
    as the sonar maps are dispatched to theirs."""

    @staticmethod
    def _surface(horizontal='range'):
        from uacpy.core.results import ambiguity_field
        z = np.linspace(5.0, 95.0, 20)
        x = np.linspace(500.0, 5000.0, 30)
        S = (np.exp(-((z[:, None] - 40.0) / 10.0) ** 2
                    - ((x[None, :] - 2000.0) / 500.0) ** 2) + 1e-4)
        return ambiguity_field(S, {'depth': z, horizontal: x},
                               reference_unit='1')

    @staticmethod
    def _picture(fig, ax):
        return (ax.collections[0].get_clim(), fig.axes[-1].get_ylabel(),
                ax.get_xlabel(), [line.get_marker() for line in ax.lines])

    @pytest.mark.parametrize('horizontal', ['range', 'x'])
    def test_both_doors_draw_the_same_picture(self, horizontal):
        amb = self._surface(horizontal)
        own = self._picture(*amb.plot())
        free = self._picture(*plots.plot_matched_field(amb))
        assert own == free
        assert own[0] == (-20.0, 0.0) and '+' in own[3]
        assert own[2] == f'Candidate {horizontal} (km)'
        plt.close('all')

    def test_an_environment_is_drawn_under_the_surface(self, env):
        fig, ax = self._surface().plot(env=env)
        assert ax.get_ylim()[0] >= 100.0          # down to the 100 m seabed
        plt.close(fig)

    def test_a_colour_window_keyword_is_refused_by_name(self):
        with pytest.raises(ConfigurationError, match='dynamic_range_dB='):
            self._surface().plot(vmin=-10.0)
        plt.close('all')

    def test_a_surface_over_another_axis_stays_with_plot_field(self):
        """A frequency-by-range surface at one depth is not a candidate
        (depth, horizontal) plane, so it keeps the generic heatmap."""
        from uacpy.core.results import ambiguity_field
        f = np.array([100.0, 200.0, 300.0])
        r = np.linspace(500.0, 5000.0, 30)
        S = np.linspace(1e-3, 1.0, 90).reshape(3, 30)
        amb = ambiguity_field(S, {'frequency': f, 'range': r},
                              reference_unit='1')
        fig, ax = amb.plot()
        assert '+' not in [line.get_marker() for line in ax.lines]
        assert not ax.get_xlabel().startswith('Candidate')
        plt.close(fig)


class TestTheRayFanColours:
    """``color=`` paints the whole fan one colour (no class legend); by
    default each ray takes its multipath class's colour."""

    @staticmethod
    def _fan():
        return Rays(rays=[{'r': np.linspace(0.0, 2000.0, 20),
                           'z': np.linspace(10.0, 80.0, 20),
                           'n_top_bounces': top, 'n_bot_bounces': bot}
                          for top, bot in ((0, 0), (1, 0), (0, 1), (2, 3))],
                    model='Bellhop')

    def test_a_colour_paints_every_ray_and_drops_the_class_legend(self):
        import matplotlib.colors as mcolors
        fig, ax = self._fan().plot(color='k')
        assert [mcolors.to_hex(line.get_color()) for line in ax.lines] == \
            ['#000000'] * 4
        assert ax.get_legend() is None
        plt.close(fig)

    def test_the_default_fan_is_coloured_by_class(self):
        fig, ax = self._fan().plot()
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['direct (1)', 'surface (1)', 'bottom (1)',
                          'both (1)']
        plt.close(fig)


@pytest.mark.parametrize('name', [
    'plot_environment', 'plot_ssp', 'plot_range_profile',
    'plot_transfer_function', 'plot_impulse_response', 'plot_bathymetry_map',
    'plot_sea_ice_map', 'animate_field'])
def test_the_axes_follows_the_data_positionally(name):
    """``ax`` is the positional right after the data, as on ``plot_field``
    and the noise and comms plotters; every later option is keyword-only."""
    params = list(inspect.signature(getattr(plots, name)).parameters.values())
    data = {'plot_bathymetry_map': 3}.get(name, 1)
    assert params[data].name == 'ax'
    assert params[data].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert all(p.kind in (p.KEYWORD_ONLY, p.VAR_KEYWORD)
               for p in params[data + 1:])


def test_an_environment_draws_on_a_positional_axes(env):
    fig, ax = plt.subplots()
    for draw in (plots.plot_environment, plots.plot_ssp):
        out_fig, out_ax = draw(env, ax)
        assert out_ax is ax
    plt.close(fig)


@pytest.mark.parametrize('error, remedied', [(IndexError, True),
                                             (ValueError, False),
                                             (KeyError, False)])
def test_only_an_index_error_gets_the_array_remedy(error, remedied):
    """An index past the end is what an empty or mismatched array raises; a
    bad value explains itself and is not told to check its arrays."""
    from uacpy.visualization.plots._figure import typed_plot_error

    @typed_plot_error
    def draw():
        raise error('boom')

    with pytest.raises(ConfigurationError, match='invalid plot input') as info:
        draw()
    assert ('non-empty' in str(info.value)) is remedied
    assert str(info.value).endswith('.')


def test_a_misspelled_colormap_is_not_blamed_on_the_arrays(tl_field):
    with pytest.raises(ConfigurationError, match='nope') as info:
        plot_field(tl_field, cmap='nope')
    assert 'non-empty' not in str(info.value)
    plt.close('all')


def test_field_statistics_refuses_a_cut_that_spans_frequency(
        broadband_field):
    """A broadband field cut at one depth is still (range, frequency); the
    refusal names the axis to select instead of numpy's 'too deep'."""
    with pytest.raises(ConfigurationError, match=r"field\.at\(frequency=") \
            as info:
        uacpy.metrics.field_statistics(
            [broadband_field, broadband_field],
            depth=float(broadband_field.coords['depth'][0]))
    assert 'non-empty' not in str(info.value)
    one = broadband_field.at(frequency=float(broadband_field.coords['frequency'][0]))
    fig, axes = uacpy.metrics.field_statistics(
        [one, one], depth=float(one.coords['depth'][0])).plot()
    plt.close('all')


#: Every heatmap plotter composes with ``shared_colorbar``: it can leave its
#: own bar out, and the colour window can be fixed (``dynamic_range_dB`` or
#: ``p_max`` where the plotter states its window that way).
_HEATMAP_PLOTTERS = {
    'plot_greens_function': ('show_colorbar',),
    'plot_modes_heatmap': ('show_colorbar', 'vmin', 'vmax'),
    'plot_covariance': ('show_colorbar', 'vmin', 'vmax'),
    'plot_replicas': ('show_colorbar', 'vmin', 'vmax'),
    'plot_absorption': ('show_colorbar',),
    'plot_bathymetry_map': ('show_colorbar',),
    'plot_sea_ice_map': ('show_colorbar',),
    'plot_time_snapshots': ('show_colorbar',),
    'animate_field': ('show_colorbar', 'figsize'),
    'plot_field_difference': ('figsize',),
}


@pytest.mark.parametrize('name', sorted(_HEATMAP_PLOTTERS))
def test_a_heatmap_plotter_takes_the_composition_keywords(name):
    params = inspect.signature(getattr(plots, name)).parameters
    missing = [k for k in _HEATMAP_PLOTTERS[name] if k not in params]
    assert not missing, f'{name} lacks {missing}'


def test_a_mode_heatmap_and_a_covariance_draw_a_fixed_window_without_a_bar():
    fig, ax = plot_modes_heatmap(_modes(6), vmin=-0.5, vmax=0.5,
                                 show_colorbar=False)
    assert ax.collections[0].get_clim() == (-0.5, 0.5)
    assert len(fig.axes) == 1
    plt.close(fig)
    cov = Covariance(covariance=np.eye(4)[None].astype(complex),
                     frequencies=np.array([100.0]), model='Synth')
    fig, ax = cov.plot(vmin=0.0, vmax=2.0, show_colorbar=False)
    assert ax.images[0].get_clim() == (0.0, 2.0)
    assert len(fig.axes) == 1
    plt.close(fig)


def test_the_sonar_map_and_the_tl_map_draw_one_receiver_lattice():
    """The sonar maps' docstrings promise "the markers plot_field uses": the
    same receivers come out the same size on both."""
    from uacpy.visualization.plots._overlays import ZORDER_RECEIVERS
    receiver = uacpy.Receiver(depths=np.array([20.0, 50.0]),
                              ranges=np.array([1000.0, 3000.0]))
    se = _se_field(6, 8)
    tl = se.replace(kind='pressure')
    sizes = []
    for draw, field in ((plot_field, tl), (plot_signal_excess, se)):
        fig, ax = draw(field, receiver=receiver)
        sizes.append([line.get_markersize() for line in ax.lines
                      if line.get_zorder() == ZORDER_RECEIVERS])
        plt.close(fig)
    assert sizes[0] and sizes[0] == sizes[1]


def test_the_source_level_axis_names_the_unit_the_producers_state():
    """``uacpy.noise`` states source levels in the ISO 18405 form."""
    fig, ax = plot_source_level(np.array([63.0, 125.0]),
                                np.array([150.0, 148.0]))
    assert ax.get_ylabel() == 'Source level (dB re 1 µPa² m²)'
    plt.close(fig)


def test_each_band_bar_spans_its_own_band_across_a_gap():
    """Every other decidecade band: a bar is [low, high] of its band, not
    stretched to the next band's low edge — for a banded estimate and for a
    BandLevels alike, the one band plotter drawing both."""
    from uacpy.acoustic_signal import BandLevels
    bands = [(89.1, 100.0, 112.2), (141.3, 158.5, 177.8),
             (223.9, 251.2, 281.8)]
    lows, centres, highs = (np.array(b) for b in zip(*bands))
    for record in (_banded([1e-6, 2e-6, 3e-6], bands),
                   BandLevels(centres, np.array([60.0, 62.0, 61.0]),
                              lower=lows, upper=highs,
                              band_type='decidecade', ref=1e-6)):
        fig, ax = record.plot()
        spans = [(p.get_x(), p.get_x() + p.get_width()) for p in ax.patches]
        assert spans == pytest.approx([(low, high) for low, _, high in bands])
        assert ax.get_xscale() == 'log'
        plt.close(fig)


def test_band_arrays_need_their_edges():
    with pytest.raises(ConfigurationError, match='lower= and upper='):
        plot_band_levels([100.0, 125.0], [60.0, 61.0])
    assert not plt.get_fignums()


class TestALevelMapIsCaptionedAgainstItsOwnReference:
    """An SEL or peak map computed at a reference other than 1 µPa carries
    it as ``Field.reference`` (the squared pressure), and every caption of
    it names that reference; at 1 µPa the caption is unchanged."""

    @staticmethod
    def _map(kind, ref_pa, unit):
        d = np.linspace(5.0, 95.0, 6)
        r = np.geomspace(5.0, 5000.0, 40)
        return Field(data=np.tile(150.0 - 20.0 * np.log10(r), (6, 1)),
                     coords={'depth': d, 'range': r}, kind=kind, unit='dB',
                     reference=ref_pa ** 2, reference_unit=unit)

    @pytest.mark.parametrize('kind, unit, ref_pa, label', [
        ('sound_exposure', 'Pa²·s', 20e-6, 'SEL (dB re (20 µPa)²·s)'),
        ('sound_exposure', 'Pa²·s', 1e-6, 'SEL (dB re 1 µPa²·s)'),
        ('peak_pressure', 'Pa²', 20e-6, 'Peak SPL (dB re (20 µPa)²)')])
    def test_the_map_colourbar_names_the_reference(self, kind, unit, ref_pa,
                                                   label):
        fig, ax = plot_field(self._map(kind, ref_pa, unit))
        assert fig.axes[-1].get_ylabel() == label
        plt.close(fig)

    @pytest.mark.parametrize('ref_pa, unit', [(20e-6, '(dB re (20 µPa)²·s)'),
                                              (1e-6, '(dB re 1 µPa²·s)')])
    def test_the_track_plan_view_names_the_reference(self, ref_pa, unit):
        sel = self._map('sound_exposure', ref_pa, 'Pa²·s')
        plan = sel.track_exposure(np.arange(-500.0, 501.0, 100.0),
                                  closest_approach=np.linspace(10.0, 2000.0,
                                                               20),
                                  along=np.linspace(-1500.0, 1500.0, 31))
        fig, ax = plots.plot_track_exposure(plan, depth=5.0)
        assert unit in [a.get_ylabel() for a in fig.axes][-1]
        plt.close(fig)


def test_a_bathy_grid_plots_itself_as_its_map():
    """``grid.plot()`` is ``plot_bathymetry_map(grid)`` — compute, then
    plot — into a new figure or a caller's Axes."""
    from uacpy.data import BathyGrid
    lats, lons = np.linspace(56.0, 57.0, 20), np.linspace(2.0, 3.0, 25)
    grid = BathyGrid(lats=lats, lons=lons,
                     depths=100.0 + 50.0 * (lons[None, :] - 2.0)
                     + np.zeros((lats.size, 1)))
    pictures = []
    for draw in (lambda: grid.plot(basemap=False),
                 lambda: plots.plot_bathymetry_map(grid, basemap=False)):
        fig, ax = draw()
        fig.canvas.draw()
        pictures.append(np.asarray(fig.canvas.buffer_rgba()).copy())
        plt.close(fig)
    assert np.array_equal(*pictures)
    fig, ax = plt.subplots()
    assert grid.plot(ax=ax, basemap=False)[1] is ax
    plt.close(fig)


class TestAnAxesPassedAfterACarrierIsRefusedNamingAx:
    """A result fills every array argument of its plotter, so an Axes
    passed positionally after it, ``plot_X(result, ax)``, lands in an array
    slot: refused with a ConfigurationError naming that slot and ``ax=``,
    where it read as an array and failed on its shape."""

    @staticmethod
    def _carriers():
        from uacpy import acoustic_signal as sig, comms, sonar
        from uacpy.data.bathymetry import BathyGrid
        rng = np.random.default_rng(0)
        x = rng.standard_normal(4096)
        y = np.convolve(x, [1.0, 0.5, 0.2], 'same')
        return {
            'plot_spectrogram': (sig.spectrogram(x, 1000.0), 'times'),
            'plot_ber_curve': (comms.ber_theory_curve('qpsk',
                                                      np.arange(0.0, 10.0)),
                               'ber_measured'),
            'plot_roc': (sonar.roc_curve(2.0), 'pd'),
            'plot_channel': (comms.pulse_shaped_taps([1.0, 0.5],
                                                     [0.0, 0.002], 1000.0),
                             'sample_rate'),
            'plot_frf': (sig.frf_welch(x, y, 1000.0), 'tf'),
            'plot_coherence': (sig.frf_welch(x, y, 1000.0), 'coherence'),
            'plot_beam_power': (sig.beamform_field(
                np.ones((4, 3), complex), np.arange(4) * 0.5,
                np.linspace(-90.0, 90.0, 19), 1500.0), 'power'),
            'plot_bathymetry_map': (BathyGrid(
                lats=np.linspace(56.0, 57.0, 4),
                lons=np.linspace(2.0, 3.0, 5),
                depths=np.full((4, 5), 100.0)), 'lons'),
        }

    @pytest.mark.parametrize('plotter', [
        'plot_spectrogram', 'plot_ber_curve', 'plot_roc', 'plot_channel',
        'plot_frf', 'plot_coherence', 'plot_beam_power',
        'plot_bathymetry_map'])
    def test_the_refusal_names_the_slot_and_ax(self, plotter):
        carrier, slot = self._carriers()[plotter]
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ConfigurationError,
                               match=f"landed in the '{slot}' argument"
                               ) as err:
                getattr(uacpy.plot, plotter)(carrier, ax)
            assert f"{plotter}(result, ax=ax)" in str(err.value.remediation)
        finally:
            plt.close(fig)

    def test_the_axes_by_keyword_draws(self):
        carrier, _ = self._carriers()['plot_roc']
        fig, ax = plt.subplots()
        try:
            assert uacpy.plot.plot_roc(carrier, ax=ax)[1] is ax
        finally:
            plt.close(fig)


class TestEverySingleArtistPlotterTakesStyleKeywords:
    """The thirteen single-artist plotters forward the matplotlib keywords
    they do not name to the artist they draw, as the rest of the family
    does (plotting.md lists the multi-panel ones that do not)."""

    @staticmethod
    def _calls():
        from uacpy import comms
        from uacpy.core.results import (Covariance, GreensFunction, Replicas)
        from uacpy.core.results.modes import ExcitationPattern
        from uacpy.data.bathymetry import BathyGrid
        omega = 2.0 * np.pi * 100.0
        return {
            'plot_arrivals': lambda kw: plots.plot_arrivals(
                _arrivals_at_levels([1.0, 0.5]), **kw),
            'plot_channel': lambda kw: plots.plot_channel(
                comms.pulse_shaped_taps([1.0, 0.5], [0.0, 0.002], 1000.0),
                **kw),
            'plot_covariance': lambda kw: plots.plot_covariance(
                Covariance(covariance=np.eye(3)[None].astype(complex)), **kw),
            'plot_dispersion': lambda kw: plots.plot_dispersion(
                _dispersion(3), **kw),
            'plot_greens_function': lambda kw: plots.plot_greens_function(
                GreensFunction(data=np.ones((1, 1, 2, 8), np.complex64),
                               phase_speeds=omega / np.linspace(
                                   omega / 1700.0, omega / 1400.0, 8),
                               receiver_depths=[10.0, 20.0],
                               source_depths=[5.0], frequencies=100.0,
                               title='SCOOTER - test'), **kw),
            'plot_mode_excitation': lambda kw: plots.plot_mode_excitation(
                ExcitationPattern(
                    grazing_angles_deg=np.linspace(2.0, 30.0, 4),
                    excitation=np.linspace(0.1, 0.8, 4),
                    pattern_angles_deg=np.linspace(0.0, 90.0, 91),
                    pattern=np.linspace(0.0, 7.0, 91), directional=False,
                    sound_speed=1500.0, n_sources=7, aperture=60.0), **kw),
            'plot_mode_speeds': lambda kw: plots.plot_mode_speeds(
                _modes(3), **kw),
            'plot_mode_wavenumbers': lambda kw: plots.plot_mode_wavenumbers(
                _modes(3), **kw),
            'plot_modes_heatmap': lambda kw: plots.plot_modes_heatmap(
                _modes(3), **kw),
            'plot_replicas': lambda kw: plots.plot_replicas(
                Replicas(replicas=np.ones((1, 3, 4, 2), dtype=complex),
                         candidates={'depth': np.linspace(10.0, 50.0, 3),
                                     'range': np.linspace(1e3, 4e3, 4)},
                         frequencies=200.0), **kw),
            'plot_wavenumber_sampling':
                lambda kw: plots.plot_wavenumber_sampling(
                    uacpy.acoustics.wavenumber_sampling(
                        100.0, c_low=1400.0, c_high=1e9, delta_k=1e-3,
                        rmax=5000.0), **kw),
            'plot_bathymetry_map': lambda kw: plots.plot_bathymetry_map(
                BathyGrid(lats=np.linspace(56.0, 57.0, 4),
                          lons=np.linspace(2.0, 3.0, 5),
                          depths=np.full((4, 5), 100.0)),
                basemap=False, **kw),
        }

    @pytest.mark.parametrize('plotter', [
        'plot_arrivals', 'plot_channel', 'plot_covariance', 'plot_dispersion',
        'plot_greens_function', 'plot_mode_excitation', 'plot_mode_speeds',
        'plot_mode_wavenumbers', 'plot_modes_heatmap', 'plot_replicas',
        'plot_wavenumber_sampling', 'plot_bathymetry_map'])
    def test_an_alpha_reaches_the_artist_drawn(self, plotter):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fig, ax = self._calls()[plotter]({'alpha': 0.37})
        try:
            artists = [*ax.lines, *ax.collections, *ax.images, *ax.patches]
            assert any(a.get_alpha() == 0.37 for a in artists), plotter
        finally:
            plt.close(fig)

    def test_the_sea_ice_image_takes_them_too(self, monkeypatch):
        import uacpy.data.seaice_local as sil
        monkeypatch.setattr(sil, 'sea_ice_pixel', lambda pt, hemi='N': (2, 3))
        grid = sil.SeaIceGrid(concentration=np.full((448, 304), 0.5),
                              hemi='N', month=3)
        fig, ax = plots.plot_sea_ice_map(grid, alpha=0.37)
        try:
            assert ax.images[0].get_alpha() == 0.37
        finally:
            plt.close(fig)

    def test_a_keyword_no_stem_artist_has_is_refused(self):
        from uacpy import comms
        with pytest.raises(ConfigurationError,
                           match=r"^plot_channel: markersizzle is not a "
                                 r"keyword of the stems"):
            plots.plot_channel(comms.pulse_shaped_taps([1.0], [0.0], 1000.0),
                               markersizzle=3)
        assert not plt.get_fignums()

    def test_the_delay_profile_stems_take_them_as_the_channel_stems_do(self):
        from matplotlib.colors import to_rgba
        fig, ax = plots.plot_delay_profile([0.0, 1e-3], [1.0, 0.5],
                                           color='r', markerfmt='s')
        try:
            stems = ax.containers[0]
            assert stems.markerline.get_color() == 'r'
            assert stems.markerline.get_marker() == 's'
            assert tuple(stems.stemlines.get_colors()[0]) == to_rgba('r')
        finally:
            plt.close(fig)
        with pytest.raises(ConfigurationError,
                           match=r"^plot_delay_profile: markersizzle is not"):
            plots.plot_delay_profile([0.0], [1.0], markersizzle=3)
