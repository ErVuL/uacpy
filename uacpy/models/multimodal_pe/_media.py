"""The environment as the multimodal PE deck carries it: a sequence of media,
each constant in range over its own steps, each a stack of layers."""

from typing import List, Optional, Tuple

import numpy as np

from uacpy.models.multimodal_pe._grid import range_sections
from uacpy.models.ram._domain import (
    ssp_column, ssp_range_axis, water_attenuation_active,
    water_attenuation_block,
)


def water_layer(env, seafloor: float, ssp_range: float, frequency: float,
                alpha_band: Optional[dict]) -> dict:
    """The water column at one range as a deck layer: the sound speed at
    ``ssp_range`` and the attenuation of ``env.absorption`` at ``frequency``,
    on the breakpoints of both; one row where neither varies with depth."""
    depths = np.asarray(env.ssp.depths, dtype=float)
    nodes = {0.0, float(seafloor)}
    nodes.update(float(z) for z in depths if 0.0 <= z <= seafloor)
    alpha = [(0.0, 0.0)]
    if water_attenuation_active(env):
        table = np.unique(np.append(depths, float(env.depth)))
        alpha = water_attenuation_block(
            env, frequency,
            list(zip(table, ssp_column(env, ssp_range, table))),
            float(env.depth), band=alpha_band)
        nodes.update(z for z, _ in alpha if z <= seafloor)
    z = np.array(sorted(nodes))
    c = ssp_column(env, ssp_range, z)
    a = np.interp(z, *np.transpose(alpha))
    if np.ptp(c) == 0.0 and np.ptp(a) == 0.0:
        z, c, a = z[:1], c[:1], a[:1]
    return dict(top=0.0, bottom=float(seafloor),
                density=float(env.water_density),
                profile=[tuple(float(v) for v in row)
                         for row in zip(z, c, a)])


def seabed_layers(column, seafloor: float, absorber_top: float) -> List[dict]:
    """The sediment layers and the half-space of one seabed column below
    ``seafloor``, the half-space down to the absorbing layer."""
    parts = [(top, bottom, layer) for (top, bottom), layer in zip(
        column.layer_depths(seafloor), column.layers)]
    base = parts[-1][1] if parts else seafloor
    parts.append((base, absorber_top, column.halfspace))
    return [dict(top=float(top), bottom=float(bottom),
                 density=float(props.density),
                 profile=[(float(top), float(props.sound_speed),
                           float(props.attenuation))])
            for top, bottom, props in parts]


def media_along_range(env, grid, rmax: float, alpha_band: Optional[dict]
                      ) -> List[Tuple[float, int, List[dict]]]:
    """``(range step, number of steps, layers)`` of each medium of the march
    to ``rmax``: the environment at the middle of every step of
    :func:`~uacpy.models.multimodal_pe._grid.range_sections`, a new medium
    starting where it or the step differs from the one before. The bathymetry
    is linear in range; the seabed is the nearest column, and the sound speed
    the nearest profile of :func:`~uacpy.models.ram._domain.ssp_range_axis`."""
    ssp_axis = ssp_range_axis(env)
    media, previous, water, start = [], None, {}, 0.0
    for dr, n_steps in range_sections(env, rmax, grid.dr):
        for i in range(n_steps):
            r = start + (i + 0.5) * dr
            seafloor = float(env.bathymetry.eval(range=r))
            profile = float(ssp_axis[np.argmin(np.abs(ssp_axis - r))])
            key = (seafloor, profile, env.bottom.column_index_at(range=r))
            if key == previous and len(media) == 1:
                # The solver crosses the first medium in one exact step.
                media[0][0] += dr
                continue
            if key == previous and media[-1][0] == dr:
                media[-1][1] += 1
                continue
            previous = key
            if key[:2] not in water:
                water = {key[:2]: water_layer(env, seafloor, profile,
                                              grid.frequency, alpha_band)}
            media.append([dr, 1, [
                water[key[:2]],
                *seabed_layers(env.bottom.at(range=r), seafloor,
                               grid.absorber_top)]])
        start += n_steps * dr
    return [tuple(medium) for medium in media]
