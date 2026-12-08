"""Plotting surface for uacpy results and environments.

A package split by plot kind. Every public ``plot_*`` (and the
``plot_result`` type-dispatcher) is re-exported here, so
``from uacpy.visualization.plots import plot_field`` and
``uacpy.plot.plot_field`` both resolve. The shared primitives live in one
private module per subject: :mod:`._figure` (figures, axes, the typed-error
decorator), :mod:`._inputs` (what a plotter is handed), :mod:`._values` (the
value a view draws and its labels), :mod:`._grids` (heatmap cell geometry),
:mod:`._overlays` (markers, seafloor, surface, sea ice) and :mod:`._credits`
(the figure's credit line).
"""

import inspect
from typing import Optional

from uacpy.core._export import CarrierExport
from uacpy.core.environment import Environment
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Result, ResultStack

from uacpy.visualization.plots.fields import (
    plot_field, plot_signal_excess, plot_detection_probability,
    compare, compare_models, plot_field_difference,
    plot_field_statistics, shared_colorbar,
    plot_transfer_function, plot_impulse_response, plot_track_exposure,
    plot_source_depth_panels, draw_contours,
)
from uacpy.visualization.plots.animation import (
    animate_field, save_animation, plot_time_snapshots,
)
from uacpy.visualization.plots.rays_modes import (
    plot_mode_wavenumbers,
    plot_mode_speeds, plot_mode_attenuation, plot_dispersion,
    plot_greens_function,
    plot_wavenumber_sampling,
    plot_modes_heatmap,
    plot_beam_pattern,
    plot_beam_power,
    plot_mode_excitation,
    plot_rays, plot_arrivals, plot_mode_shapes,
    plot_reflection_coefficient, plot_covariance, plot_replicas,
)
# The labelled twins a result names in ``_plotter_name()`` in place of its
# public plotter: their refusals name the call the user made (``Field.plot``,
# ``Rays.plot``, ``plot_result``), looked up here by name
# (:func:`_draw_result`).
from uacpy.visualization.plots.fields import (  # noqa: F401
    _plot_field_as, _plot_source_depth_panels,
)
from uacpy.visualization.plots.rays_modes import (  # noqa: F401
    _plot_rays, _plot_arrivals, _plot_mode_shapes,
    _plot_reflection_coefficient, _plot_covariance, _plot_replicas,
)
from uacpy.visualization.plots.vectors import (
    plot_vector_field, plot_intensity,
)
from uacpy.visualization.plots.vector_traces import plot_vector_traces
from uacpy.visualization.plots.vectors import (  # noqa: F401
    _plot_vector_field, _plot_intensity,
)
from uacpy.visualization.plots.vector_traces import (  # noqa: F401
    _plot_vector_traces,
)
from uacpy.visualization.plots.environment import (
    plot_environment, plot_ssp, plot_ssp_diagnostics, plot_range_profile,
    plot_bottom_properties, plot_absorption,
)
from uacpy.visualization.plots.maps import (
    plot_bathymetry_map, plot_overview, plot_sea_ice_map,
)
from uacpy.visualization.plots.signal import (
    draw_slowness_line, draw_sound_cone, plot_fk, plot_radon, plot_taup,
    plot_waveform,
    plot_psd, plot_ppsd,
    plot_spectrogram, plot_cwt, plot_wigner_ville, plot_cepstrum,
    plot_constant_q_transform, plot_constant_q_spectrogram,
    plot_band_levels, plot_ambiguity,
    plot_matched_field,
    plot_frf, plot_coherence, plot_lsfir_diagnostics,
)
from uacpy.visualization.plots.comms import (
    plot_channel, plot_delay_profile, plot_channel_response,
    plot_doppler_ambiguity,
    plot_convergence, plot_sync_metric,
    plot_subcarriers, plot_received_symbols, plot_constellation,
    plot_eye_diagram, plot_ber_curve,
)
from uacpy.visualization.plots.noise import (
    plot_wenz, plot_weighting, plot_source_level,
    plot_cumulative_exposure,
)
from uacpy.visualization.plots.sonar import (
    plot_roc, plot_sonar_budget, plot_scattering_strength,
)


def plot_result(result, env: Optional[Environment] = None, **kwargs):
    """Draw a result with the plotter its type selects; what ``Result.plot`` calls.

    A Field with a ``source_depth`` axis and a ``depth`` axis, or more than two
    axes of several values, is drawn as one panel per source depth.

    Parameters
    ----------
    result : Result
        The result to draw.
    env : Environment, optional
        Draws the seabed, the depth axis extended down to it; refused by a
        view that draws no environment. Default is None.
    **kwargs
        Keywords of the plotter the result's type selects.

    Returns
    -------
    tuple
        What that plotter returns, ``(fig, ax)`` or ``(fig, axes)``.

    Raises
    ------
    ConfigurationError
        Without a code: an object that is not a Result (a carrier), a
        ``ResultStack`` (pick a slab first), a type with no plotter, ``env``
        on a view that draws none; and the refusals of the plotter called.

    See Also
    --------
    uacpy.plot.plot_carrier : The same dispatch for a carrier.
    uacpy.plot.plot_field : The plotter of a Field.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> tl = uacpy.Field(data=np.array([[60.0, 70.0, 80.0]]),
    ...                  coords={'depth': [10.0], 'range': [100.0, 200.0, 300.0]})
    >>> fig, ax = uacpy.plot.plot_result(tl)
    >>> type(ax).__name__, len(ax.lines), ax.get_ylabel()
    ('Axes', 1, 'TL (dB)')
    >>> plt.close(fig)
    """
    return _draw_result('plot_result', result, env, **kwargs)


def _draw_result(who: str, result, /, env: Optional[Environment] = None,
                 **kwargs):
    """:func:`plot_result`'s drawing, each refusal naming ``who``, the call
    the user made (``plot_result``, ``Field.plot``, ``ResultStack.plot``).
    ``who`` and ``result`` are positional-only, so every keyword of the call
    reaches the plotter.

    The result names its view (``result._plotter_name()``, a plotter in this
    module), handed ``who`` when it takes one (a labelled twin, whose
    refusals name the call), and whether that view draws an environment
    (``result._draws_env``): such a view is handed ``env``; any other view
    refuses ``env=`` rather than drop it, since accepting it silently would
    look like it had an effect. A ``ResultStack`` is refused before the
    lookup: its slabs are drawn one at a time."""
    if not isinstance(result, Result):
        raise ConfigurationError(
            f"{who}: {type(result).__name__} is not a Result; draw "
            f"a carrier with plot_carrier, or call its own .plot()."
        )
    if isinstance(result, ResultStack):
        raise ConfigurationError(
            f"{who}: this ResultStack holds {result.slab_type.__name__} "
            "slabs — pick one with stack[i] or stack.at(...) before plotting."
        )
    name = result._plotter_name()
    if not name:
        raise ConfigurationError(
            f"{who}: no plotter registered for {type(result).__name__}."
        )
    draw = globals()[name]
    named = {'who': who} if 'who' in inspect.signature(draw).parameters else {}
    if not result._draws_env:
        if env is not None:
            raise ConfigurationError(result._env_refusal(who))
        return draw(result, **named, **kwargs)
    return draw(result, env=env, **named, **kwargs)


def plot_carrier(carrier, **kwargs):
    """Draw a carrier with the plotter its type selects; what a carrier's ``.plot`` calls.

    An Environment goes to :func:`~uacpy.plot.plot_environment`, a
    SoundSpeedProfile to :func:`~uacpy.plot.plot_ssp`, a Bathymetry or
    Altimetry to :func:`~uacpy.plot.plot_range_profile`, an
    AbsorptionCoefficient to :func:`~uacpy.plot.plot_absorption`.

    Parameters
    ----------
    carrier : Environment, SoundSpeedProfile, Bathymetry, Altimetry or AbsorptionCoefficient
        The carrier to draw.
    **kwargs
        Keywords of the plotter its type selects.

    Returns
    -------
    tuple
        What that plotter returns, ``(fig, ax)``.

    Raises
    ------
    ConfigurationError
        Without a code: a Result (use :func:`~uacpy.plot.plot_result`), a type
        with no plotter; and the refusals of the plotter called.

    See Also
    --------
    uacpy.plot.plot_result : The same dispatch for a result.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> ssp = uacpy.SoundSpeedProfile.from_pairs([(0.0, 1500.0), (100.0, 1490.0)])
    >>> fig, ax = uacpy.plot.plot_carrier(ssp)
    >>> type(ax).__name__, len(ax.lines)
    ('Axes', 1)
    >>> plt.close(fig)
    """
    if isinstance(carrier, Result):
        raise ConfigurationError(
            f"plot_carrier: {type(carrier).__name__} is a Result; draw it "
            f"with plot_result, or call its own .plot()."
        )
    # A carrier (a CarrierExport) names its plotter in ``_plotter``; a signal
    # result or a noise spectrum names one too but draws itself, and is
    # refused here like any other object.
    name = (getattr(carrier, '_plotter', '')
            if isinstance(carrier, CarrierExport) else '')
    if not name:
        raise ConfigurationError(
            f"plot_carrier: no plotter registered for {type(carrier).__name__}."
        )
    return globals()[name](carrier, **kwargs)


__all__ = [
    'plot_result',
    'plot_carrier',
    'plot_environment',
    'plot_ssp',
    'plot_ssp_diagnostics',
    'plot_range_profile',
    'plot_transfer_function',
    'plot_impulse_response',
    'plot_field',
    'plot_source_depth_panels',
    'plot_vector_field',
    'plot_intensity',
    'plot_vector_traces',
    'plot_rays',
    'plot_arrivals',
    'plot_mode_shapes',
    'plot_reflection_coefficient',
    'plot_covariance',
    'plot_replicas',
    'plot_signal_excess',
    'plot_detection_probability',
    'draw_contours',
    'plot_track_exposure',
    'compare',
    'compare_models',
    'plot_field_difference',
    'plot_field_statistics',
    'shared_colorbar',
    'plot_bottom_properties',
    'plot_absorption',
    'plot_bathymetry_map',
    'plot_overview',
    'plot_sea_ice_map',
    'plot_mode_wavenumbers',
    'plot_mode_speeds',
    'plot_mode_attenuation',
    'plot_greens_function',
    'plot_wavenumber_sampling',
    'plot_dispersion',
    'plot_modes_heatmap',
    'plot_beam_pattern',
    'plot_beam_power',
    'plot_mode_excitation',
    'plot_fk',
    'plot_radon',
    'plot_taup',
    'draw_sound_cone',
    'draw_slowness_line',
    'plot_waveform',
    'plot_psd',
    'plot_ppsd',
    'plot_spectrogram',
    'plot_constant_q_transform',
    'plot_constant_q_spectrogram',
    'plot_cwt',
    'plot_wigner_ville',
    'plot_cepstrum',
    'plot_band_levels',
    'plot_ambiguity',
    'plot_matched_field',
    'plot_frf',
    'plot_coherence',
    'plot_lsfir_diagnostics',
    'plot_channel',
    'plot_delay_profile',
    'plot_channel_response',
    'plot_doppler_ambiguity',
    'plot_convergence',
    'plot_sync_metric',
    'plot_subcarriers',
    'plot_received_symbols',
    'plot_constellation',
    'plot_eye_diagram',
    'plot_ber_curve',
    'plot_wenz',
    'plot_weighting',
    'plot_source_level',
    'plot_cumulative_exposure',
    'plot_roc',
    'plot_sonar_budget',
    'plot_scattering_strength',
    'animate_field',
    'save_animation',
    'plot_time_snapshots',
]
