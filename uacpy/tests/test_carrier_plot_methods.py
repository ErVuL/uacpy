"""Tests for the carrier ``.plot()`` convenience methods.

Harmonises the plotting API: every uacpy object that renders on its own has a
``.plot()`` that dispatches to its free ``plot_*`` function (mirroring
``Result.plot()``). ``Environment`` / ``SoundSpeedProfile`` plot with no extra
context; ``Absorption`` needs a frequency axis (it *is* a function of
frequency). ``Bottom`` is intentionally excluded — its geoacoustic section is an
environment-level view.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import uacpy
from uacpy.core.absorption import FrancoisGarrison, Thorp


def _env():
    return uacpy.Environment(bathymetry=100.0, ssp=1500.0)


# ── Environment.plot ─────────────────────────────────────────────────────────

def test_environment_plot_returns_fig_ax():
    fig, ax = _env().plot()
    assert isinstance(fig, plt.Figure)


def test_environment_plot_forwards_kwargs():
    fig, ax = _env().plot(title='My env')
    assert ax.get_title() == 'My env'


# ── SoundSpeedProfile.plot ───────────────────────────────────────────────────

def test_ssp_plot_returns_fig_ax():
    ssp = _env().ssp
    fig, ax = ssp.plot()
    assert isinstance(fig, plt.Figure)
    # plot_ssp draws depth increasing downward → y-axis inverted.
    assert ax.yaxis_inverted()


def _profile(surface_c, seafloor_c, *, n_columns=1):
    """Linear profile from ``surface_c`` to ``seafloor_c`` over 1500 m.

    ``n_columns`` > 1 repeats it across a range axis, offsetting each column by
    its index so the columns are distinguishable in the drawn data.
    """
    depths = np.array([0.0, 750.0, 1500.0])
    column = np.linspace(surface_c, seafloor_c, depths.size)
    data = np.column_stack([column + j for j in range(n_columns)])
    ranges = None if n_columns == 1 else np.linspace(0.0, 1000.0, n_columns)
    return uacpy.SoundSpeedProfile(depths=depths, sound_speed=data, ranges=ranges)


def test_ssp_plot_overlays_labelled_profiles_on_one_axis():
    """Several profiles share one axis, each keeping its own label and data."""
    fig, ax = _profile(1500.0, 1500.0).plot(label='constant', color='C0')
    _profile(1490.0, 1520.0).plot(ax=ax, label='increasing', color='C1')
    _profile(1520.0, 1490.0).plot(ax=ax, label='decreasing', color='C2')

    assert ax.get_legend_handles_labels()[1] == ['constant', 'increasing',
                                                 'decreasing']
    # Each line carries its OWN profile, so dropping or duplicating a call
    # fails here rather than merely changing the legend.
    assert [line.get_xdata()[-1] for line in ax.lines] == [1500.0, 1520.0, 1490.0]


def test_ssp_plot_overlays_take_the_axes_colour_cycle():
    """Without ``color=`` each range-independent profile takes the axes'
    next colour, so overlaid profiles differ; the first is the cycle's
    first."""
    from matplotlib.colors import same_color
    fig, ax = _profile(1500.0, 1500.0).plot(label='constant')
    _profile(1490.0, 1520.0).plot(ax=ax, label='increasing')
    _profile(1520.0, 1490.0).plot(ax=ax, label='decreasing')
    colours = [line.get_color() for line in ax.lines]
    assert same_color(colours[0], 'C0')
    assert not same_color(colours[0], colours[1])
    assert not same_color(colours[1], colours[2])
    plt.close(fig)


def test_ssp_plot_labels_a_range_dependent_profile_once_not_per_column():
    """The label names the profile, so N columns still give one legend entry."""
    fig, ax = _profile(1490.0, 1520.0, n_columns=4).plot(label='fetched',
                                                         color='C0')
    assert len(ax.lines) == 4
    assert ax.get_legend_handles_labels()[1] == ['fetched']


def test_ssp_plot_range_colorbar_yields_to_an_explicit_colour():
    """Both sides of the branch: the colorbar describes one profile's range
    axis, so it is drawn without ``color`` and suppressed with it."""
    ranged = _profile(1490.0, 1520.0, n_columns=3)
    fig_auto, ax_auto = ranged.plot()
    assert len(fig_auto.axes) == 2                    # profile + colorbar
    fig_overlay, ax_overlay = ranged.plot(color='C0')
    assert len(fig_overlay.axes) == 1                 # profile only
    # The colour is the one asked for, not the range colormap's.
    assert all(line.get_color() == 'C0' for line in ax_overlay.lines)


def test_ssp_plot_draws_a_legend_only_when_something_is_labelled():
    assert _profile(1490.0, 1520.0).plot()[1].get_legend() is None
    assert _profile(1490.0, 1520.0).plot(label='named')[1].get_legend() is not None
    assert _profile(1490.0, 1520.0).plot(label='named',
                                         show_legend=False)[1].get_legend() is None


def test_ssp_plot_forwards_matplotlib_keywords():
    fig, ax = _profile(1490.0, 1520.0).plot(linestyle='--', alpha=0.5)
    assert ax.lines[0].get_linestyle() == '--'
    assert ax.lines[0].get_alpha() == 0.5


# ── AbsorptionCoefficient.plot ───────────────────────────────────────────────
# `Absorption.plot(frequencies)` used to compute a curve and draw it in one
# call. It was the third spelling of one thing — beside
# `plot_absorption(f, model=...)` and `plot_absorption(f, absorption=...)` —
# so it went. Evaluation and drawing are now separate: `.table(...)` returns
# the carrier, and the carrier draws itself.

_FREQS = np.logspace(2, 4, 20)          # 100 Hz – 10 kHz


def test_thorp_curve_is_drawn_from_the_carrier():
    fig, ax = Thorp().table(_FREQS).plot()
    assert ax.get_xlabel() == 'Frequency (Hz)'
    assert ax.get_ylabel() == 'Absorption (dB/km)'
    line = ax.lines[0]
    assert np.allclose(line.get_xdata(), _FREQS)
    assert np.all(line.get_ydata() > 0)


def test_the_legend_names_the_law_not_its_model_id():
    """A curve's legend reads the law's name, not the id its carrier
    records; a measured table's own model name is shown as it is."""
    for law, name in ((Thorp(), 'Thorp'),
                      (FrancoisGarrison(temperature=10, salinity=35, pH=8.0),
                       'Francois-Garrison')):
        fig, ax = law.table(_FREQS).plot()
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [name]
        plt.close(fig)
    fig, ax = Thorp().table(_FREQS).plot(label='mine')
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['mine']
    plt.close(fig)


def test_evaluating_requires_frequencies():
    with pytest.raises(
            TypeError,
            match="missing 1 required positional argument: 'frequencies'"):
        Thorp().table()


def test_a_scalar_depth_gives_a_curve_not_a_one_row_grid():
    """The shape rule: a scalar depth is a place to evaluate, an array is an
    axis to span. Asking for one depth must not produce a heatmap."""
    fg = FrancoisGarrison(temperature=10, salinity=35, pH=8.0)
    curve = fg.table(_FREQS, depths=1000.0)
    assert not curve.is_depth_dependent
    fig, ax = curve.plot()
    assert ax.get_xlabel() == 'Frequency (Hz)'
    assert np.all(ax.lines[0].get_ydata() > 0)
    assert fg.table(_FREQS, depths=[0.0, 1000.0]).is_depth_dependent


def test_plot_forwards_kwargs():
    fig, ax = Thorp().table(_FREQS).plot(title='α(f)')
    assert ax.get_title() == 'α(f)'


def test_a_curve_that_is_all_zero_warns_before_drawing_a_blank_log_axis():
    from uacpy.core.absorption import Biological
    bio = Biological(layers=[(40.0, 60.0, 1000.0, 5.0, 10.0)])
    # depth 0 m is outside the 40-60 m layer → α ≡ 0 → blank log-log axes.
    curve = bio.table(_FREQS, depths=0.0)
    with pytest.warns(UserWarning, match='entirely non-positive'):
        curve.plot()
    # The warning belongs to the drawing, so the direct call gets it too —
    # that is the form the plotting guide documents.
    from uacpy.visualization.plots.environment import plot_absorption
    with pytest.warns(UserWarning, match='entirely non-positive'):
        plot_absorption(curve)


def test_inside_the_layer_it_does_not_warn():
    import warnings
    from uacpy.core.absorption import Biological
    bio = Biological(layers=[(40.0, 60.0, 1000.0, 5.0, 10.0)])
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        fig, ax = bio.table(_FREQS, depths=50.0).plot()
    assert np.all(ax.lines[0].get_ydata() > 0)


# ── Bathymetry / Altimetry .plot() ───────────────────────────────────────────

def test_bathymetry_plot_points_depth_downward():
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (5000.0, 150.0)],
                            ssp=1500.0)
    fig, ax = env.bathymetry.plot()
    assert ax.get_ylabel() == 'Depth (m)'
    assert ax.get_xlabel() == 'Range (km)'
    assert ax.yaxis_inverted()


def test_altimetry_plot_keeps_height_upward():
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0,
                            altimetry=[(0.0, 0.0), (5000.0, 1.5)])
    fig, ax = env.altimetry.plot()
    # The exact wording comes from the carrier's own ``_VALUE_LABEL``; what
    # matters here is that it is a height in metres and that the axis is NOT
    # inverted (altimetry is positive up, unlike bathymetry).
    assert ax.get_ylabel().lower().endswith('height (m)')
    assert not ax.yaxis_inverted()


def test_range_profile_plot_accepts_title_and_ax():
    env = uacpy.Environment(bathymetry=[(0.0, 100.0), (5000.0, 150.0)],
                            ssp=1500.0)
    fig, ax = plt.subplots()
    _, out = env.bathymetry.plot(ax=ax, title='Seafloor')
    assert out is ax and ax.get_title() == 'Seafloor'


def test_flat_bathymetry_plots_as_a_single_level():
    env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
    fig, ax = env.bathymetry.plot()
    assert ax.get_ylabel() == 'Depth (m)'


# ── one spelling for "draw into this Axes" ───────────────────────────────────

class TestEveryPlotMethodSpellsTheAxesArgumentAx:
    """``ax=`` is the name matplotlib uses and the name every other uacpy plot
    method takes. Where it was only reachable through ``**kwargs`` it was
    undocumented and invisible to ``inspect.signature``; where a method spelled
    it ``axes=`` instead, ``ax=`` fell through to ``**kwargs`` and collided
    inside the renderer, raising a ``TypeError`` that named
    ``Result.plot`` — a method the caller never invoked."""

    def _broadband(self):
        from uacpy.core.results import Field, PhaseReference
        freqs = np.linspace(100.0, 500.0, 9)
        return Field(
            data=np.ones((1, 1, freqs.size), dtype=complex),
            coords={'depth': np.array([10.0]), 'range': np.array([1000.0]),
                    'frequency': freqs},
            model='Synthetic', source_depths=np.array([5.0]),
            frequencies=freqs,
            phase_reference=PhaseReference.TRAVELLING_WAVE)

    @pytest.mark.parametrize('owner,method', [
        ('Environment', 'plot'),
        ('SoundSpeedProfile', 'plot'),
        ('Bathymetry', 'plot'),
        ('Altimetry', 'plot'),
        ('AbsorptionCoefficient', 'plot'),
        ('Field', 'plot_impulse_response'),
        ('Field', 'plot_transfer_function'),
    ])
    def test_the_parameter_is_named_and_visible(self, owner, method):
        import inspect

        from uacpy.core.absorption import AbsorptionCoefficient
        from uacpy.core.altimetry import Altimetry
        from uacpy.core.bathymetry import Bathymetry
        from uacpy.core.environment import Environment
        from uacpy.core.results.field import Field
        from uacpy.core.ssp import SoundSpeedProfile
        owners = {'Environment': Environment, 'SoundSpeedProfile':
                  SoundSpeedProfile, 'Bathymetry': Bathymetry,
                  'Altimetry': Altimetry, 'Field': Field,
                  'AbsorptionCoefficient': AbsorptionCoefficient}
        parameters = inspect.signature(
            getattr(owners[owner], method)).parameters
        assert 'ax' in parameters, (
            f"{owner}.{method} has no ax parameter; a caller reading the "
            f"signature cannot tell whether it accepts one")

    def test_a_lent_axes_is_drawn_into_by_every_carrier(self):
        env = _env()
        for draw in (lambda ax: env.plot(ax=ax),
                     lambda ax: env.ssp.plot(ax=ax),
                     lambda ax: env.bathymetry.plot(ax=ax),
                     lambda ax: Thorp().table(np.array([1e3, 1e4])).plot(ax=ax)):
            fig, ax = plt.subplots()
            draw(ax)
            assert ax.lines or ax.collections or ax.patches, draw
            plt.close(fig)

    #: Every spelling of "a pair of Axes" a caller actually has to hand.
    #: ``plt.subplots(2, 1)`` returns an **ndarray**, not a tuple, so a test
    #: that only ever passes ``tuple(pair)`` cannot see a guard that rejects
    #: the thing the docstring tells the reader to build.
    PAIR_SPELLINGS = {
        'subplots-ndarray': lambda axs: axs,
        'ravel-ndarray': lambda axs: axs.ravel(),
        'flat-iterator': lambda axs: axs.flat,
        'tuple': tuple,
        'list': list,
    }

    @pytest.mark.parametrize('spelling', sorted(PAIR_SPELLINGS),
                             ids=sorted(PAIR_SPELLINGS))
    def test_the_two_panel_plot_takes_a_pair_as_ax(self, spelling):
        field = self._broadband()
        fig, pair = plt.subplots(2, 1, sharex=True)
        given = self.PAIR_SPELLINGS[spelling](pair)
        _, drawn = field.plot_transfer_function(ax=given)
        assert tuple(drawn) == (pair[0], pair[1])
        assert pair[0].lines and pair[1].lines, 'lent axes were not drawn into'
        plt.close(fig)

    @pytest.mark.parametrize('n_panels', [1, 3])
    def test_anything_but_a_pair_is_a_typed_error(self, n_panels):
        # Both sides of the count boundary, in the spelling matplotlib hands
        # back: two is drawn into by the test above, one and three are named.
        from uacpy.core.exceptions import ConfigurationError
        field = self._broadband()
        fig, axs = plt.subplots(n_panels, 1, squeeze=False)
        with pytest.raises(ConfigurationError,
                           match=f'needs a pair of Axes; got {n_panels}'):
            field.plot_transfer_function(ax=axs.ravel())
        plt.close(fig)

    def test_a_single_axes_for_the_two_panel_plot_is_a_typed_error(self):
        from uacpy.core.exceptions import ConfigurationError
        field = self._broadband()
        fig, ax = plt.subplots()
        with pytest.raises(ConfigurationError, match='needs a pair of Axes'):
            field.plot_transfer_function(ax=ax)
        plt.close(fig)

    def test_the_remediation_names_a_construct_the_guard_accepts(self):
        """The failure this replaced: the message told the reader to build the
        pair from ``plt.subplots(2, 1, sharex=True)``, which the guard then
        refused. Whatever the message names has to work."""
        from uacpy.core.exceptions import ConfigurationError
        field = self._broadband()
        fig, ax = plt.subplots()
        with pytest.raises(ConfigurationError,
                           match='needs a pair of Axes') as excinfo:
            field.plot_transfer_function(ax=ax)
        plt.close(fig)
        assert 'plt.subplots(2, 1, sharex=True)' in str(excinfo.value)

        fig, pair = plt.subplots(2, 1, sharex=True)
        _, drawn = field.plot_transfer_function(ax=pair)
        assert tuple(drawn) == (pair[0], pair[1])
        plt.close(fig)

    def test_the_pair_has_one_keyword(self):
        """``ax`` is the one keyword for the pair; ``axes=`` is not
        another name for it, and falls through to matplotlib's own ``axes``
        artist property, which refuses it."""
        field = self._broadband()
        fig, pair = plt.subplots(2, 1, sharex=True)
        with pytest.raises(TypeError, match="argument 'axes'"):
            field.plot_transfer_function(axes=tuple(pair))
        plt.close(fig)


# ── Source.plot_beam_pattern ─────────────────────────────────────────────────
#
# Named rather than spelled ``plot()``: a Source's other rendering is the marker
# ``env.plot(source=...)`` draws, which needs an environment to sit in, so the
# bare name would not say which view was meant.

def _beam_pattern(half_width=15.0, floor=-30.0):
    angles = np.linspace(-180.0, 180.0, 361)
    levels = np.where(np.abs(angles) <= half_width, 0.0, floor)
    return np.column_stack([angles, levels])


def _beamed_source(pattern):
    return uacpy.Source(depths=25.0, frequencies=200.0, beam_pattern=pattern)


def test_source_method_draws_its_own_beam_pattern():
    pattern = _beam_pattern()
    fig, ax = _beamed_source(pattern).plot_beam_pattern()
    assert np.allclose(np.rad2deg(ax.lines[0].get_xdata()), pattern[:, 0])


def test_source_method_forwards_kwargs():
    fig, ax = _beamed_source(_beam_pattern()).plot_beam_pattern(title='Projector')
    assert ax.get_title() == 'Projector'


def test_source_method_on_omni_source_draws_the_flat_circle():
    fig, ax = uacpy.Source(depths=25.0, frequencies=200.0).plot_beam_pattern()
    assert np.allclose(ax.lines[0].get_ydata(), 0.0)


def test_source_method_resolves_a_path_pattern(tmp_path):
    from uacpy.io import write_source_beam_pattern
    pattern = _beam_pattern()
    sbp = tmp_path / 'src.sbp'
    write_source_beam_pattern(sbp, pattern[:, 0], pattern[:, 1])
    fig, ax = _beamed_source(sbp).plot_beam_pattern()
    assert np.allclose(np.rad2deg(ax.lines[0].get_xdata()), pattern[:, 0])


def test_source_method_accepts_an_existing_axis():
    fig = plt.figure()
    ax = fig.add_subplot(projection='polar')
    out_fig, out_ax = _beamed_source(_beam_pattern()).plot_beam_pattern(ax=ax)
    assert out_ax is ax
    assert out_fig is fig


# ── one dispatcher: each .plot() draws what its public plotter draws ─────────

def _drawn(ax):
    """What a panel holds, as data: every line's points and every
    collection's offsets and arrays."""
    lines = [line.get_xydata().tolist() for line in ax.lines]
    collections = [(np.asarray(c.get_offsets()).tolist(),
                    None if c.get_array() is None
                    else np.asarray(c.get_array()).tolist())
                   for c in ax.collections]
    return lines, collections


@pytest.mark.parametrize('carrier,plotter', [
    ('environment', 'plot_environment'),
    ('ssp', 'plot_ssp'),
    ('bathymetry', 'plot_range_profile'),
    ('altimetry', 'plot_range_profile'),
    ('absorption', 'plot_absorption'),
])
def test_a_carrier_plot_draws_what_its_public_plotter_draws(carrier, plotter):
    from uacpy import plot as visualization
    env = uacpy.Environment(
        bathymetry=[(0.0, 100.0), (2000.0, 150.0)],
        ssp=[(0.0, 1500.0), (150.0, 1490.0)],
        altimetry=uacpy.Altimetry(ranges=np.array([0.0, 2000.0]),
                                  heights=np.array([0.0, 1.5])))
    obj = {'environment': env, 'ssp': env.ssp,
           'bathymetry': env.bathymetry, 'altimetry': env.altimetry,
           'absorption': Thorp().table(np.logspace(2.0, 4.0, 20))}[carrier]
    _, by_method = obj.plot()
    _, by_plotter = getattr(visualization, plotter)(obj)
    assert _drawn(by_method) == _drawn(by_plotter)
    assert by_method.get_title() == by_plotter.get_title()
    plt.close('all')


def test_plot_carrier_refuses_a_result_and_plot_result_a_carrier():
    from uacpy.core.exceptions import ConfigurationError
    from uacpy.core.results import Field
    from uacpy.plot import plot_carrier, plot_result
    field = Field(data=np.ones((2, 3)),
                  coords={'depth': np.array([10.0, 20.0]),
                          'range': np.array([100.0, 200.0, 300.0])},
                  model='Synthetic', source_depths=np.array([5.0]),
                  frequencies=np.array([100.0]))
    with pytest.raises(ConfigurationError, match='plot_carrier: Field is a Result'):
        plot_carrier(field)
    with pytest.raises(ConfigurationError,
                       match='plot_result: Environment is not a Result'):
        plot_result(_env())
