"""What a sound-speed profile traps.

The channel axis, the sonic layer and the cutoff of the duct it makes, the
critical depth, the depth excess and the convergence-zone range of a profile
given as plain arrays: the first things read off a profile before choosing an
engine, a frequency or a source depth.

References
----------
Etter, *Underwater Acoustic Modeling and Simulation*, §3.7-3.9, p.122-133.
Jensen, Kuperman, Porter and Schmidt, *Computational Ocean Acoustics*,
§1.4.2.2-1.4.2.3, p.41-44.
Hodges, *Underwater Acoustics: Analysis, Design and Performance of Sonar*,
§5.5, p.96.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from uacpy.core._export import ExportRecord
from uacpy.core._plotting import plotter
from uacpy.core._repr import build, qty
from uacpy.core._validate import (
    require_finite, require_positive, require_positive_finite_scalar,
    require_real_array, require_strictly_increasing,
)
from uacpy.core.exceptions import ConfigurationError

__all__ = ['SSPDiagnostics', 'ssp_diagnostics']


@dataclass(frozen=True, eq=False)
class SSPDiagnostics(ExportRecord):
    """The channel axis, sonic layer, duct cutoff, critical depth and convergence zone of a profile.

    What :func:`ssp_diagnostics` returns; a field that does not apply is None.

    Parameters
    ----------
    axis_depth : float
        Depth of the channel axis, m: the shallowest node of the minimum speed.
    axis_sound_speed : float
        Sound speed on the axis, m/s.
    sonic_layer_depth : float
        Depth of the deepest node of the maximum speed above the axis, m; 0
        when the speed only falls.
    layer_sound_speed : float
        Sound speed at the sonic layer depth, m/s.
    surface_duct_cutoff : float, optional
        Frequency below which the surface duct traps no sound, Hz. Default is
        None: no positive gradient above the layer depth.
    critical_depth : float, optional
        Depth below the axis where the speed returns to the layer speed, m.
        Default is None: the layer speed is the axis speed or is not reached
        above the seafloor.
    depth_excess : float, optional
        ``seafloor_depth - critical_depth``, m. Default is None: without both.
    convergence_zone_range : float, optional
        Loop range of the ray horizontal at the sonic layer depth, m. Default
        is None: no critical depth.
    seafloor_depth : float, optional
        The seafloor depth the profile was cut at, m. Default is None.

    See Also
    --------
    ssp_diagnostics : Builds it.
    uacpy.plot.plot_ssp_diagnostics : Draws the marks over the profile.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import ssp_diagnostics
    >>> depths = np.array([0.0, 300.0, 1200.0, 2000.0, 5000.0])
    >>> speeds = np.array([1522.0, 1501.0, 1514.0, 1496.0, 1545.0])
    >>> d = ssp_diagnostics(depths, speeds, seafloor_depth=5000.0)
    >>> round(d.convergence_zone_range / 1000.0, 1)
    65.9
    """

    axis_depth: float
    axis_sound_speed: float
    sonic_layer_depth: float
    layer_sound_speed: float
    surface_duct_cutoff: Optional[float] = None
    critical_depth: Optional[float] = None
    depth_excess: Optional[float] = None
    convergence_zone_range: Optional[float] = None
    seafloor_depth: Optional[float] = None

    #: The plotter that draws this record (``.plot()``).
    _plotter = 'plot_ssp_diagnostics'

    def plot(self, ax=None, **kwargs):
        """Draw the marks over the profile.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axes the profile is drawn on (``ssp.plot()``). Default is None: a
            new figure.
        **kwargs
            Passed to :func:`uacpy.plot.plot_ssp_diagnostics`.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
        """
        return plotter('plot_ssp_diagnostics')(self, ax=ax, **kwargs)

    def __repr__(self) -> str:
        bits = [
            f"axis {qty(self.axis_depth, 'm')} "
            f"({qty(self.axis_sound_speed, 'm/s')})",
            f"layer {qty(self.sonic_layer_depth, 'm')} "
            f"({qty(self.layer_sound_speed, 'm/s')})",
        ]
        for label, value, unit in (
                ('cutoff', self.surface_duct_cutoff, 'Hz'),
                ('critical', self.critical_depth, 'm'),
                ('excess', self.depth_excess, 'm'),
                ('CZ', self.convergence_zone_range, 'm')):
            if value is not None:
                bits.append(f"{label} {qty(value, unit)}")
        return build(type(self).__name__, bits)


def _nodes(depths, speeds, seafloor_depth):
    """The profile's nodes on ``[0, z_end]`` of its linear interpolant: the
    surface, every sample strictly between, and the seafloor (or the last
    depth). A profile starting below the surface holds its first speed up to
    0 m; one starting above it is read from its interpolated value at 0 m."""
    z_end = depths[-1] if seafloor_depth is None else min(seafloor_depth,
                                                          depths[-1])
    c_top = float(np.interp(0.0, depths, speeds))
    if z_end <= 0.0:
        return np.array([0.0]), np.array([c_top])
    inside = (depths > 0.0) & (depths < z_end)
    z = np.concatenate(([0.0], depths[inside], [z_end]))
    c = np.concatenate(([c_top], speeds[inside],
                        [float(np.interp(z_end, depths, speeds))]))
    return z, c


def _duct_cutoff(z, c, c_h):
    """The cutoff frequency (Hz) of the duct above node list ``z``, ``c``
    (ending at the layer depth, speed ``c_h``); ``None`` without a gradient.

    Exact sum, segment by segment, of the integral in the longest trapped
    wavelength ``(8*sqrt(2)/3) * int sqrt(c_h/c(z) - 1) dz`` (Etter, §3.7.3,
    Eq. 3.9, p.130-131). With ``sin(phi) = sqrt(c/c_h)`` the integral over a
    segment of gradient ``g`` is ``(c_h/g)`` times the change of
    ``phi + sin(phi) cos(phi)``. The change is written through
    ``sd = sin(phi_b - phi_a)`` and ``den = sin(phi_a + phi_b)``, so that
    ``c_h/g = dz/(sd*den)`` and a nearly flat segment loses no precision to
    the cancellation of the two ends: the segment adds
    ``dz (arcsin(sd)/sd + cos(phi_a + phi_b)) / den``.
    """
    integral = 0.0
    for za, zb, ca, cb in zip(z[:-1], z[1:], c[:-1], c[1:]):
        if cb == ca:
            integral += np.sqrt(max(c_h / ca - 1.0, 0.0)) * (zb - za)
            continue
        x_a, x_b = np.sqrt(np.clip(np.array([ca, cb]) / c_h, 0.0, 1.0))
        y_a, y_b = np.sqrt(np.clip(1.0 - np.array([ca, cb]) / c_h, 0.0, 1.0))
        den = x_b * y_a + x_a * y_b
        sd = (cb - ca) / (c_h * den)
        integral += (zb - za) * (
            np.arcsin(sd) / sd + np.cos(np.arcsin(x_a) + np.arcsin(x_b))
        ) / den
    wavelength = 8.0 * np.sqrt(2.0) / 3.0 * integral
    return None if wavelength <= 0.0 else float(c_h / wavelength)


def _critical_depth(z, c, axis, c_layer):
    """First depth below node ``axis`` where the speed reaches ``c_layer``,
    with the index of the segment it lies in; ``(None, None)`` if none."""
    for i in range(axis, len(z) - 1):
        if c[i + 1] >= c_layer:
            return (z[i] + (c_layer - c[i]) * (z[i + 1] - z[i])
                    / (c[i + 1] - c[i]), i)
    return None, None


def _convergence_zone_range(z, c, layer, c_v, z_c, last):
    """Range (m) of the loop of the ray horizontal at the layer, from node
    ``layer`` down to the critical depth ``z_c`` in segment ``last``
    (Jensen et al., Eq. 1.34, p.42, summed over every constant-gradient
    segment): ``cos(theta) = c/c_v``, each segment adds
    ``(c_v/|g|) |sin(theta_a) - sin(theta_b)|`` (``dz (c/c_v)/sin(theta)``
    when flat), and the loop is twice the sum. Each segment is written as
    ``dz (c_a + c_b) / (c_v (s_a + s_b))`` with ``s = sin(theta)``, the same
    value without the cancellation of ``s_a - s_b`` on a nearly flat
    segment; it also covers the flat one."""
    zs = np.append(z[layer:last + 1], z_c)
    cs = np.append(c[layer:last + 1], c_v)
    s = np.sqrt(np.maximum(1.0 - (cs / c_v) ** 2, 0.0))
    total = 0.0
    for k in range(len(zs) - 1):
        total += ((zs[k + 1] - zs[k]) * (cs[k] + cs[k + 1])
                  / (c_v * (s[k] + s[k + 1])))
    return 2.0 * float(total)


def _ssp_diagnostics(depths, sound_speed, *, seafloor_depth,
                     who) -> SSPDiagnostics:
    """:func:`ssp_diagnostics` under the caller's name ``who`` in refusals."""
    if np.ndim(depths) != 1:
        raise ConfigurationError(
            f"{who}: depths has shape {np.shape(depths)}; it must be a 1-D "
            f"array, one depth per speed.",
            remediation="Pass two 1-D arrays of the same length; for a "
                        "range-dependent profile, one column at a range.",
            code='ssp.shape_mismatch', parameter='depths')
    if np.shape(depths) != np.shape(sound_speed):
        raise ConfigurationError(
            f"{who}: sound_speed has shape {np.shape(sound_speed)}; it must "
            f"be one speed per depth, shape {np.shape(depths)}.",
            remediation="Pass two 1-D arrays of the same length; for a "
                        "range-dependent profile, one column at a range.",
            code='ssp.shape_mismatch', parameter='sound_speed')
    z_in = require_real_array(depths, f"{who}: depths", hint="m",
                              parameter='depths')
    c_in = require_real_array(sound_speed, f"{who}: sound_speed",
                              hint="m/s", parameter='sound_speed')
    require_finite(z_in, f"{who}: depths", hint="m", parameter='depths')
    require_strictly_increasing(z_in, f"{who}: depths", parameter='depths')
    # Finiteness is checked first inside, so a NaN reports value.not_finite.
    require_positive(c_in, f"{who}: sound_speed", hint="m/s",
                     parameter='sound_speed')
    if seafloor_depth is not None:
        seafloor_depth = require_positive_finite_scalar(
            seafloor_depth, who, 'seafloor_depth', ' m')

    z, c = _nodes(z_in, c_in, seafloor_depth)
    axis = int(np.argmin(c))
    head = c[:axis + 1]
    layer = axis - int(np.argmax(head[::-1]))
    c_layer = float(c[layer])

    cutoff = _duct_cutoff(z[:layer + 1], c[:layer + 1], c_layer)
    z_c = last = None
    if c_layer != c[axis]:
        z_c, last = _critical_depth(z, c, axis, c_layer)
    excess = cz = None
    if z_c is not None:
        z_c = float(z_c)
        cz = _convergence_zone_range(z, c, layer, c_layer, z_c, last)
        if seafloor_depth is not None:
            excess = seafloor_depth - z_c
    return SSPDiagnostics(
        axis_depth=float(z[axis]), axis_sound_speed=float(c[axis]),
        sonic_layer_depth=float(z[layer]), layer_sound_speed=c_layer,
        surface_duct_cutoff=cutoff, critical_depth=z_c,
        depth_excess=excess, convergence_zone_range=cz,
        seafloor_depth=seafloor_depth)


def ssp_diagnostics(depths, sound_speed, *,
                    seafloor_depth: Optional[float] = None) -> SSPDiagnostics:
    """Return the channel axis, sonic layer, duct cutoff, critical depth, depth excess and convergence-zone range of a profile.

    The profile is read on its linear interpolant from 0 m to the seafloor or
    its last depth, whichever is shallower.

    Parameters
    ----------
    depths : array_like
        Depths, m, positive down, strictly increasing, shape ``(n,)``.
    sound_speed : array_like
        Sound speed at each depth, m/s, positive and finite, shape ``(n,)``.
    seafloor_depth : float, optional
        Seafloor depth, m, positive. Default is None: the last depth, and no
        depth excess.

    Returns
    -------
    SSPDiagnostics
        The diagnostics; a field that does not apply is None.

    Raises
    ------
    ConfigurationError
        ``ssp.shape_mismatch`` (arrays not 1-D of one length),
        ``value.not_a_number``, ``value.not_finite``, ``axis.empty``,
        ``axis.not_increasing`` (``depths``), ``value.not_positive`` (a speed
        or ``seafloor_depth``).

    See Also
    --------
    SSPDiagnostics : The result.
    uacpy.SoundSpeedProfile : A profile carrier.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import ssp_diagnostics
    >>> depths = np.array([0.0, 300.0, 1200.0, 2000.0, 5000.0])
    >>> speeds = np.array([1522.0, 1501.0, 1514.0, 1496.0, 1545.0])
    >>> d = ssp_diagnostics(depths, speeds, seafloor_depth=5000.0)
    >>> d.axis_depth, d.sonic_layer_depth
    (2000.0, 0.0)
    """
    return _ssp_diagnostics(depths, sound_speed,
                            seafloor_depth=seafloor_depth,
                            who='uacpy.acoustics.ssp_diagnostics')
