"""Shared colour scheme for uacpy plots: field colormaps, marker styles and
the sediment palette. Importing this module does not touch ``rcParams``."""

from uacpy.core.results.quantities import QUANTITIES


# Heatmap colormap for a Field's dB view, keyed by ``Field.kind``. A rendering
# choice only — what each quantity *is*, and how it is labelled, lives in
# uacpy/core/results/quantities.py, which must not depend on this module.
DB_VIEW_COLORMAPS = {
    # Transmission loss, Acoustics-Toolbox convention: jet_r is flipud(jet),
    # so LOW TL (loud, near) is red and HIGH TL (quiet, far) is blue —
    # measured, jet_r(0.0) = (0.5, 0, 0) and jet_r(1.0) = (0, 0, 0.5).
    'pressure': 'jet_r',
    'reverberation': 'jet_r',
    'signal_excess': 'RdBu_r',  # diverging: the SE = 0 dB detection boundary is the midpoint
    'difference': 'RdBu_r',     # diverging: zero difference is the midpoint
    # An ambiguity surface is unsigned and read for where its peak is,
    # so it takes a perceptually ordered map rather than a diverging
    # one: the 0 dB peak is the extreme, not the midpoint.
    'ambiguity': 'turbo',
    # A received level (SL - TL) is the TL field read the other way up:
    # the reversed TL map (reversed_cmap), so its loud end is red as TL's
    # is, the colours a pressure field's value='level' view takes too. A
    # received spectrum's level, which carries the source too, reads the
    # same way.
    'level': 'jet',
    'received_spectrum': 'jet',
}

# The signed linear views (real, imaginary part) of any quantity, a
# time-domain wavefield and the Wigner-Ville distribution (signed: its
# interference terms oscillate through negative values), each centred on zero.
# The unsigned modulus takes its dB view's ordered map instead
# (plots/fields.py).
LINEAR_VIEW_COLORMAP = 'seismic'

# A phase is cyclic: -π and +π are one phase, so its map wraps onto itself and
# the roll-over reads as no edge in the field.
PHASE_COLORMAP = 'twilight'

# A declination is signed about the horizontal, on a diverging map whose
# neutral is 0 degrees.
DECLINATION_COLORMAP = 'RdBu_r'

# The mode-shape heatmap (``plot_modes_heatmap``): ψ_m(z) is signed, drawn on a
# diverging map centred on zero.
MODE_SHAPE_COLORMAP = 'RdBu_r'

# Unsigned magnitudes drawn as a map: the broadband reflection coefficient
# |R(θ, f)|, the depth-separated Green's function |G(k_r, z)|, a covariance
# |C|, and the Field views of a vector length and of an energy density.
MAGNITUDE_COLORMAP = 'viridis'

# Heatmap colormap for the linear view of a Field whose values are not a
# signed amplitude, keyed by the scale class its kind's registry entry
# declares (``Quantity.scale``; its window is ``Quantity.limits``): a cyclic
# quantity, an azimuth or a bearing, on the phase's cyclic map, a diverging
# one, a declination, on its diverging map, and a sequential one, a vector
# length or an energy density, on the ordered magnitude map. Every other
# kind's linear views are signed and take LINEAR_VIEW_COLORMAP.
LINEAR_VIEW_COLORMAPS = {
    'cyclic': PHASE_COLORMAP,
    'diverging': DECLINATION_COLORMAP,
    'sequential': MAGNITUDE_COLORMAP,
}

# A replica bank's |R| over the candidate (depth, range) grid.
REPLICA_COLORMAP = 'magma'

# The LS-FIR information matrix of ``plot_lsfir_diagnostics``.
INFORMATION_MATRIX_COLORMAP = 'viridis'

# The water sound speed on an environment cross-section (the blue family, its
# 0.25-0.95 band), and the line colours of a range-dependent profile, one per
# range, on an ordered map.
WATER_SOUND_SPEED_COLORMAP = 'Blues'
SSP_RANGE_COLORMAP = 'viridis'

# The seabed property panels of ``plot_bottom_properties``, grouped by
# quantity so the panels read as one set: the wave speeds on a perceptually
# uniform map, density neutral (heavier = darker), the attenuations warm
# (lossier = redder).
BOTTOM_PROPERTY_COLORMAPS = {
    'sound_speed': 'viridis',
    'shear_speed': 'viridis',
    'density': 'bone_r',
    'attenuation': 'YlOrRd',
    'shear_attenuation': 'YlOrRd',
}

# The fraction at the low end of each BOTTOM_PROPERTY_COLORMAPS map left out:
# 'bone_r' starts at white and 'YlOrRd' at #ffffcc, so a layer holding a
# panel's lowest value would be drawn in the white of the blank water column
# above the seafloor line.
BOTTOM_PROPERTY_COLORMAP_START = 0.25

# A sea-ice concentration map (``plot_sea_ice_map``), and its land / no-data
# cells.
SEA_ICE_MAP_COLORMAP = 'Blues_r'
SEA_ICE_MAP_LAND_COLOR = '#b8a98f'

# An unsigned level image of a signal (a spectrogram, a constant-Q
# spectrogram, a scalogram in dB or as its linear |W|): a perceptually ordered
# map. The f-k panel takes matplotlib's own default (``rcParams['image.cmap']``).
LEVEL_IMAGE_COLORMAP = 'viridis'

# The probability density of levels (the PPSD histograms).
PPSD_COLORMAP = 'jet'

# A colorbar beside one axes: the fraction of the axes' width it takes and
# its gap, one geometry for every per-axes bar, so panels composed side by
# side through ``ax=`` keep plot areas of one size. A grid's bar and a bar
# shared by panels keep their own (plots/_figure.py, ``shared_colorbar``),
# and so does a map's, sized to the map's drawn height (plots/maps.py).
COLORBAR_FRACTION = 0.046
COLORBAR_PAD = 0.02

# The Radon and tau-p panels of a gather transform.
SLANT_STACK_COLORMAP = 'jet'

# The model-to-model RMS difference panel of ``plot_field_statistics``: green
# where two models agree, red where they differ; a pair with no answer (no
# shared range, different kinds) is the light grey.
FIELD_SPREAD_COLORMAP = 'RdYlGn_r'
FIELD_SPREAD_EMPTY_COLOR = '0.85'

# A probability is bounded [0, 1] and unsigned, so the signed diverging map
# above cannot describe it: half of that map is unreachable and its neutral
# midpoint lands on P_D = 0. Red = lost, green = detected, on the fixed
# window of its registry entry (``Quantity.limits``). Shared with
# ``plot_detection_probability`` so a P_D field renders the same through the
# dedicated plotter and through ``Field.plot``.
PROBABILITY_COLORMAP = 'RdYlGn'

# The ranges a signal-excess curve is non-negative over (detected), shaded on
# its 1-D view: the green end of the probability map above.
DETECTED_COLOR = 'tab:green'

# A cell the model reported no energy for (an infinite dB value, a loss of
# +inf or a level of -inf) on a dB heatmap. It is not a level, so it takes no
# colour of the value scale: a flat grey that none of the maps above contains,
# distinct from a level past the window (the window's end colour) and from a
# cell with no data (NaN, the axes background).
NO_ENERGY_COLOR = '0.6'


# ── Sediment colour — single source of truth ─────────────────────────────
# Change ``BOTTOM_HALFSPACE_COLOR`` and the fill + hatch colours below
# follow automatically (they're alpha-blended derivations of it). The
# rendered fill is opaque so it cleanly covers the water heatmap
# underneath without translucent bleed-through.
BOTTOM_HALFSPACE_COLOR = 'saddlebrown'
BOTTOM_FILL_HATCH = '///'


def _blend(a, b, t):
    """Alpha-blend ``a`` over ``b`` (RGB tuples or named colours), where
    ``t`` is the weight of ``a``."""
    import matplotlib.colors as mc
    ra, ga, ba = mc.to_rgb(a)
    rb, gb, bb = mc.to_rgb(b)
    return (
        ra * t + rb * (1 - t),
        ga * t + gb * (1 - t),
        ba * t + bb * (1 - t),
    )


# Sandy-tan fill ≈ saddlebrown × 0.35 + white × 0.65
BOTTOM_FILL_COLOR = _blend(BOTTOM_HALFSPACE_COLOR, 'white', 0.35)
# Weight of black blended over a fill colour for the hatch strokes on it.
_HATCH_BLEND = 0.4


def hatched_fill(facecolor, linewidth=0.4) -> dict:
    """Return the ``fill`` keywords of a half-space: a solid face under a hatch.

    The hatch is drawn in a darker blend of ``facecolor``. Pass the colour as
    ``facecolor``, not ``color``: a ``color=`` entry paints the hatch in the
    fill colour and hides it.

    Parameters
    ----------
    facecolor : color
        The fill colour, any matplotlib colour.
    linewidth : float, optional
        Width (points) of the outline. Default is 0.4.

    Returns
    -------
    dict
        Keywords for ``Axes.fill`` or ``fill_between``: ``facecolor``,
        ``hatch`` (``'///'``), ``edgecolor``, ``linewidth``.

    See Also
    --------
    uacpy.visualization.style.cmap_for_field : The colormap of a field map.

    Examples
    --------
    >>> from uacpy.visualization.style import hatched_fill
    >>> style = hatched_fill('tan')
    >>> style['facecolor'], style['hatch']
    ('tan', '///')
    """
    return {'facecolor': facecolor, 'hatch': BOTTOM_FILL_HATCH,
            'edgecolor': _blend('black', facecolor, _HATCH_BLEND),
            'linewidth': linewidth}


BOTTOM_FILL_STYLE = hatched_fill(BOTTOM_FILL_COLOR)
# Brownish-grey hatch: black blended over the fill.
BOTTOM_HATCH_COLOR = BOTTOM_FILL_STYLE['edgecolor']
# Plain (un-hatched) seabed fill for TL / ray data overlays — the '///'
# half-space hatch is reserved for the environment cross-section, where it
# reads as the semi-infinite substrate; over a TL heatmap it just clutters.
BOTTOM_FILL_STYLE_SOLID = {
    'facecolor': BOTTOM_FILL_COLOR,
    'edgecolor': 'none',
}

# "Ground" colormap used to shade the seabed by sound speed: light sandy tan
# (soft sediment) → a rich medium-brown (hard rock). Terrain-toned like
# ``copper`` but deliberately capped well short of black, so the hard/fast end
# reads as warm brown ground rather than a near-black band. Callers sample its
# 0.25–0.85 band, which spans light-tan → medium-brown.
def _bottom_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('uacpy_bottom', [
        (0.00, '#efe2c8'),   # very light tan
        (0.25, '#e0c49a'),   # light sand-tan  (soft sediment)
        (0.55, '#b9824c'),   # sienna / copper
        (0.85, '#835331'),   # medium-dark brown (hard rock) — not black
        (1.00, '#6a4226'),
    ])


BOTTOM_CMAP = _bottom_cmap()

# Seafloor edge styles — applied above ``BOTTOM_FILL_STYLE`` at the
# water-sediment interface. RD bathymetry traces the actual seafloor and
# is drawn solid; a flat bottom is an idealization and is drawn dashed.
BOTTOM_LINE_STYLE = {
    'color': 'k',
    'linewidth': 2.0,
    'linestyle': '-',
}
BOTTOM_LINE_STYLE_FLAT = {
    'color': 'k',
    'linewidth': 2.0,
    'linestyle': '--',
}

# Multipath class -> colour, for the ray fan and the arrival stems alike:
# direct red, surface-reflected green, bottom-reflected blue, both black.
RAY_CLASS_COLOURS = {
    'direct': '#e53935',
    'surface': '#43a047',
    'bottom': '#1e88e5',
    'both': '#000000',
}

# Sonar-equation terms against range (plot_sonar_budget): the echo, the noise
# background (dashed: flat with range), and the reverberation, whose components
# take the cycle colours left after those two.
SONAR_BUDGET_COLOURS = {'echo': 'C0', 'noise': 'C2'}
REVERBERATION_COLOURS = ('C3', 'C1', 'C4', 'C5', 'C6', 'C8', 'C9')

# The delay span a power delay profile's energy fits in (plot_delay_profile),
# shaded under the stems.
ENERGY_SPAN_COLOR = 'C1'
ENERGY_SPAN_ALPHA = 0.15

# The sea surface line under a ray fan, and a surface (altimetry) range
# profile; a seabed range profile takes ``BOTTOM_HALFSPACE_COLOR``.
SURFACE_LINE_COLOR = 'steelblue'

# Sea ice on a cross-section: the concentration line runs dark → violet with
# concentration, under its own caption colour; a solid (ice) top boundary is a
# hatched pale band.
SEA_ICE_COLORS = ('#05051a', '#3a0d63', '#7a2da8')
SEA_ICE_LABEL_COLOR = '#5b1a8b'
ICE_BOUNDARY_FILL_COLOR = '#cfe6f2'
ICE_BOUNDARY_EDGE_COLOR = '#3a6e8f'

# A rough sea surface (altimetry) on a cross-section.
ALTIMETRY_COLOR = '#1f6f9f'

# Source/receiver marker styles — applied via ``ax.plot(..., **STYLE)``.
SOURCE_MARKER_STYLE = {
    'marker': '*',
    'color': 'red',
    'markersize': 15,
    'markeredgecolor': 'black',
    'markeredgewidth': 0.5,
    'linestyle': 'none',
}

RECEIVER_MARKER_STYLE = {
    'marker': 'o',
    'color': 'limegreen',
    'markersize': 8,
    'markeredgecolor': 'black',
    'markeredgewidth': 0.5,
    'linestyle': 'none',
}


def reversed_cmap(name: str) -> str:
    """Return the mirror of a named colormap, ``'jet'`` to ``'jet_r'`` and back.

    A dB view of a level runs opposite to one of a loss, so it takes the
    same colours in the opposite order.

    Parameters
    ----------
    name : str
        A matplotlib colormap name.

    Returns
    -------
    str
        The name with ``'_r'`` added, or removed when it ends in one.

    See Also
    --------
    uacpy.visualization.style.cmap_for_field : The colormap of a field map.

    Examples
    --------
    >>> from uacpy.visualization.style import reversed_cmap
    >>> reversed_cmap('jet'), reversed_cmap('jet_r')
    ('jet_r', 'jet')
    """
    return name[:-2] if name.endswith('_r') else name + '_r'


def cmap_for_field(kind: str, *, dB: bool) -> str:
    """Return the colormap of a Field heatmap of quantity ``kind``.

    The dB view takes the kind's map (``DB_VIEW_COLORMAPS``): reversed jet for
    transmission loss, a diverging map for signal excess. The linear view takes
    one signed map, or that of the quantity's scale class.

    Parameters
    ----------
    kind : str
        The Field's ``kind``, the quantity it carries.
    dB : bool
        Whether the dB view is drawn.

    Returns
    -------
    str
        A colormap name; ``MAGNITUDE_COLORMAP`` (``'viridis'``) for a dB view
        of a kind with no map of its own.

    See Also
    --------
    uacpy.visualization.style.reversed_cmap : The mirror of a colormap.
    uacpy.plot.plot_field : The plotter that uses it.

    Examples
    --------
    >>> from uacpy.visualization.style import cmap_for_field
    >>> cmap_for_field('pressure', dB=True), cmap_for_field('pressure', dB=False)
    ('jet_r', 'seismic')
    """
    if not dB:
        spec = QUANTITIES.get(kind)
        if spec is None or spec.scale is None:
            return LINEAR_VIEW_COLORMAP
        return LINEAR_VIEW_COLORMAPS.get(spec.scale, LINEAR_VIEW_COLORMAP)
    return DB_VIEW_COLORMAPS.get(kind, MAGNITUDE_COLORMAP)
