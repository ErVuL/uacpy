"""The environment as STAR meshes it: slabs in range, whose faces follow every
interface, cut into rows of elements in depth."""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from uacpy.core.boundary import BoundaryType
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.deck_limits import DECK_RANGE_RESOLUTION
from uacpy.core.engine_defaults import scholte_waves
from uacpy.io.star_writer import ROW_FLUID, ROW_RIGID, ROW_SOLID
from uacpy.models.ram._domain import (
    ssp_column, water_attenuation_active, water_attenuation_block,
)

#: Polynomial order of the elements, one per shortest local wavelength.
ORDER = 8

#: Range (wavelengths) solved in cylindrical form. Beyond it the unknown is
#: √r p and the term 1/(4 k²r²) it leaves, under 3e-5, is dropped.
NEAR_WAVELENGTHS = 16.0

#: Range (wavelengths) up to the slab face past which an echo is a wave of its own
#: where the range is open behind the source.
OPEN_WAVELENGTHS = 1.0

#: Least depth of the absorbing layer in wavelengths of the half-space, and its
#: depth in √(range × wavelength), the depth over which the waves that graze the
#: half-space all the way to the last receiver die out. The depth coordinate of
#: the layer is z(1 + i), so its elements double in height downwards: a wave
#: too short for one has died in those above it.
_ABSORBER_WAVELENGTHS = 3.0
_ABSORBER_GRAZING = 4.0

#: Wavelengths of plain half-space above that layer.
_MARGIN_WAVELENGTHS = 0.3

#: An interface wave whose evanescent tail at the source is under this is not
#: excited, and does not shorten the slabs.
_TAIL = 1e-3


#: Length of the slabs, in wavelengths of the slowest phase speed resolved: that
#: of the mesh solved first, and that of the mesh taken where the iterations
#: stall on it. A slab of one wavelength resonates for horizontal sound. Slow
#: waves of an elastic seabed stall the iterations at lengths that depend on all
#: its layers, common rocks do just under one wavelength; on random seabeds the
#: two lengths never stalled together.
SLAB_LENGTHS = (0.9, 0.77)

#: How far straight lines between slab faces may stray from the sea surface and
#: the seafloor (wavelengths) and from the sound speed (fraction of it).
_SHAPE = 0.005
_SPEED = 1e-5

#: Slope of the seafloor past which a sediment layer thinner than ``_SHAPE``
#: across it is left out. Layers keep their thickness in depth, so on a wall
#: they are films of no effect, whose solid elements hold the field stiff.
_STEEP = 10.0


@dataclass(frozen=True)
class Mesh:
    """The arrays of one ``star.in`` (:func:`uacpy.io.write_star_input`)."""

    ranges: np.ndarray
    depths: np.ndarray
    kinds: np.ndarray
    materials: np.ndarray
    media: List[dict]
    n_absorber: int
    floor: str
    near_slabs: int
    open_slabs: int
    films: List[float]  # thickness (m) of the layers left out on a wall

    @property
    def absorber_top(self) -> float:
        """Depth (m) below which the mesh is absorbing layer."""
        return float(self.depths[0, self.depths.shape[1] - 1 - self.n_absorber])


def is_geoacoustic(props) -> bool:
    """Whether a boundary carries a sound speed and density of its own."""
    return BoundaryType.from_string(props.acoustic_type).is_geoacoustic


def slowest_phase_speed(env, source_depth: float, frequency: float,
                        ice_thickness: Optional[float]) -> float:
    """The slowest horizontal phase speed the slabs resolve (m/s): that of the
    water, of a fluid seabed medium, or of an interface wave the source
    excites, its tail decaying as exp(-ωh√(1/c² - 1/c_w²)) over the distance
    h from the interface."""
    water = float(np.nanmin(env.ssp.sound_speed))
    speeds = [water]
    for column in env.bottom.columns:
        speeds += [float(m.sound_speed) for m in (*column.layers, column.halfspace)
                   if m.sound_speed and not m.shear_speed]
    floor = float(np.min(env.bathymetry.depths))
    for wave in scholte_waves(env):
        if wave.depth <= 0.0:
            gap = source_depth - (ice_thickness or 0.0)
        else:
            gap = floor + wave.depth - float(env.depth) - source_depth
        decay = 2 * np.pi * frequency * np.sqrt(
            max(0.0, 1 / wave.speed**2 - 1 / water**2))
        if np.exp(-decay * max(gap, 0.0)) > _TAIL:
            speeds.append(float(wave.speed))
    return min(speeds)


def _nodes(profile, name):
    """The range nodes and values of a shape carrier."""
    return (np.atleast_1d(np.asarray(profile.ranges, dtype=float)),
            np.atleast_1d(np.asarray(getattr(profile, name), dtype=float)))


def _midpoints(ranges):
    ranges = np.zeros(1) if ranges is None else np.asarray(ranges, dtype=float)
    return 0.5 * (ranges[1:] + ranges[:-1])


def _faces(env, rmax: float, step: float, wavelength: float) -> np.ndarray:
    """Ranges of the slab faces: one wherever a medium changes, enough of the
    nodes of the sea surface, seafloor and sound speed for straight lines
    between faces to follow each, and none farther apart than ``step``, in
    range or in the depth of the seafloor: an element spans the whole of the
    wall in its slab."""
    cuts = {0.0, rmax, *(r for r in np.concatenate([
        _midpoints(env.bottom.ranges), _midpoints(env.surface.ranges)])
        if 0.0 < r < rmax)}
    # Each shape as (nodes, values, tolerance).
    seafloor = _nodes(env.bathymetry, 'depths')
    shapes = [(*seafloor, _SHAPE * wavelength)]
    if env.altimetry is not None:
        shapes.append((*_nodes(env.altimetry, 'heights'), _SHAPE * wavelength))
    if env.ssp.is_range_dependent:
        shapes.append((np.asarray(env.ssp.ranges, dtype=float),
                       np.asarray(env.ssp.sound_speed, dtype=float),
                       _SPEED * DEFAULT_SOUND_SPEED))
    nodes = np.unique(np.concatenate([shape[0] for shape in shapes]))
    nodes = nodes[(nodes > 0.0) & (nodes < rmax)]
    shapes = [(np.array([np.interp(nodes, x, v) for v in np.atleast_2d(y)]), tol,
               x, np.atleast_2d(y)) for x, y, tol in shapes]
    faces, pending = [0.0], sorted(cuts)[:0:-1]
    while pending:
        a, b = faces[-1], pending[-1]
        inside = np.flatnonzero((nodes > a + DECK_RANGE_RESOLUTION)
                                & (nodes < b - DECK_RANGE_RESOLUTION))
        worst, where = 1.0, None
        for values, tol, x, y in shapes if inside.size else ():
            ends = np.array([np.interp([a, b], x, v) for v in y])
            t = (nodes[inside] - a) / (b - a)
            line = ends[:, :1] * (1 - t) + ends[:, 1:] * t
            miss = np.max(np.abs(values[:, inside] - line), axis=0) / tol
            if miss.max() > worst:
                worst, where = miss.max(), nodes[inside[int(np.argmax(miss))]]
        if where is not None:
            pending.append(float(where))
            continue
        pending.pop()
        fall = np.ptp(np.interp([a, b], *seafloor))
        n = max(1, int(np.ceil(max(b - a, fall) / step - 1e-9)))
        faces += list(a + (b - a) * np.arange(1, n + 1) / n)
    return np.asarray(faces)


def _follow(faces: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Values at ``faces`` of the lines between them that lie nearest the
    shape (``x``, ``y``) in the mean square, so what they miss of a curve
    averages to nothing."""
    from scipy.linalg import solveh_banded

    t = np.unique(np.concatenate([faces, x[(x > 0.0) & (x < faces[-1])]]))
    value = np.interp(t, x, y)
    left = np.clip(np.searchsorted(faces, t[:-1], side='right') - 1, 0,
                   faces.size - 2)
    width, span = np.diff(t), np.diff(faces)
    rising = (np.stack([t[:-1], t[1:]]) - faces[left]) / span[left]
    load = np.zeros(faces.size)
    for hat, at in ((1.0 - rising, left), (rising, left + 1)):
        np.add.at(load, at, width / 6.0 * (
            hat[0] * (2 * value[:-1] + value[1:])
            + hat[1] * (value[:-1] + 2 * value[1:])))
    diagonal = np.zeros(faces.size)
    diagonal[:-1] += span / 3.0
    diagonal[1:] += span / 3.0
    return solveh_banded([np.append(0.0, span / 6.0), diagonal], load)


def _water_medium(env, frequency: float, alpha_band) -> dict:
    """The water: one speed and attenuation where neither varies, else a
    table over range and depth."""
    ranges = (np.asarray(env.ssp.ranges, dtype=float)
              if env.ssp.is_range_dependent else np.zeros(1))
    ssp_depths = np.asarray(env.ssp.depths, dtype=float)
    active = water_attenuation_active(env)
    speeds, losses, depths = [], [], np.unique(ssp_depths)
    for r in ranges:
        if active:
            table = np.unique(np.append(ssp_depths, float(env.depth)))
            alpha = np.array(water_attenuation_block(
                env, frequency, list(zip(table, ssp_column(env, r, table))),
                float(env.depth), band=alpha_band))
            depths = np.unique(np.concatenate([ssp_depths, alpha[:, 0]]))
            losses.append(np.interp(depths, alpha[:, 0], alpha[:, 1]))
        else:
            losses.append(np.zeros(depths.size))
        speeds.append(ssp_column(env, r, depths))
    speeds, losses = np.array(speeds), np.array(losses)
    medium = dict(density=float(env.water_density),
                  sound_speed=float(speeds.min()),
                  attenuation=float(losses[0, 0]))
    if np.ptp(speeds) > 0.0 or np.ptp(losses) > 0.0:
        medium['profile'] = (ranges, depths, speeds, losses)
    return medium


def _medium(props) -> dict:
    return {name: float(getattr(props, name) or 0.0) for name in (
        'density', 'sound_speed', 'attenuation', 'shear_speed',
        'shear_attenuation')}


def _nearest(ranges, r):
    """Index of the range node nearest each of ``r``."""
    return np.searchsorted(_midpoints(ranges), r, side='right')


def build_mesh(env, frequency: float, c_low: float, max_range: float,
               max_depth: float, *, ice_thickness: Optional[float],
               elements_per_wavelength: float, alpha_band=None,
               slab_length: float = SLAB_LENGTHS[0]) -> Mesh:
    """The mesh of one launch, receivers to ``max_range`` and ``max_depth``,
    its slabs ``slab_length`` wavelengths of ``c_low`` long at most."""
    size = 1.0 / (frequency * elements_per_wavelength)
    wavelength = DEFAULT_SOUND_SPEED / frequency
    faces = _faces(env, max(max_range * (1 + 1e-9), (NEAR_WAVELENGTHS + 3)
                            * wavelength),
                   slab_length * c_low * size,
                   wavelength)
    middle = 0.5 * (faces[1:] + faces[:-1])
    media = [_water_medium(env, frequency, alpha_band)]
    top = np.zeros(faces.size)
    if env.altimetry is not None:
        top = -_follow(faces, *_nodes(env.altimetry, 'heights'))
    seafloor = _follow(faces, *_nodes(env.bathymetry, 'depths'))
    # One entry per block of rows: its lower interface, its medium in every
    # slab, and the kind of it.
    edges, blocks = [top], []

    def add(lower, material, kind=None):
        material = np.broadcast_to(material, middle.shape)
        if kind is None:
            solid = np.array([m.get('shear_speed', 0.0) > 0.0 for m in media])
            kind = np.where(solid[material], ROW_SOLID, ROW_FLUID)
        edges.append(np.broadcast_to(lower, faces.shape))
        blocks.append((material, np.broadcast_to(kind, middle.shape)))

    covers = env.surface.nodes
    if any(is_geoacoustic(node) for node in covers):
        index = []
        for node in covers:
            index.append(len(media) if is_geoacoustic(node) else 0)
            if index[-1]:
                media.append(_medium(node))
        add(top + ice_thickness,
            np.array(index)[_nearest(env.surface.ranges, middle)])
    elif covers[0].acoustic_type == 'rigid':
        # The solver releases the pressure on the first line of the mesh; a
        # rigid row above the water keeps that line off it.
        edges[0] = top - wavelength
        add(top, 0, ROW_RIGID)
    add(seafloor, 0)

    columns = env.bottom.columns
    nearest = _nearest(env.bottom.ranges, middle)
    offsets = np.unique(np.round([z for column in columns
                                  for _, z in column.layer_depths(0.0)], 6))
    index = [[] for _ in columns]
    for i, column in enumerate(columns):
        spans = [round(z, 6) for _, z in column.layer_depths(0.0)]
        first = len(media)
        media += [_medium(layer) for layer in column.layers]
        if is_geoacoustic(column.halfspace):
            media.append(_medium(column.halfspace))
        index[i] = [first + int(np.searchsorted(spans, z)) for z in offsets]
        index[i].append(len(media) - 1)
    index = np.array(index)[nearest]
    slope = np.abs(np.diff(seafloor) / np.diff(faces))
    films = set()
    for j in np.flatnonzero(slope > _STEEP):
        # A film takes the medium beneath it, from the deepest up.
        column = columns[nearest[j]]
        spans = np.round([z for _, z in column.layer_depths(0.0)], 6)
        for k in range(offsets.size - 1, -1, -1):
            n = int(np.searchsorted(spans, offsets[k]))
            if (n < spans.size and column.layers[n].thickness
                    < _SHAPE * wavelength * np.hypot(1.0, slope[j])):
                beneath = index[j, np.searchsorted(offsets, spans[n]) + 1]
                if beneath != index[j, k]:
                    films.add(float(column.layers[n].thickness))
                index[j, k] = beneath
    for k, offset in enumerate(offsets):
        add(seafloor + offset, index[:, k])

    floor = columns[0].halfspace.acoustic_type
    n_absorber = 0
    if is_geoacoustic(columns[0].halfspace):
        floor = 'half-space'
        spaces = [column.halfspace for column in columns]
        fast = max(float(s.sound_speed) for s in spaces) / frequency
        slow = min(float(s.shear_speed or s.sound_speed) for s in spaces)
        base = max(float(np.max(edges[-1])) + _MARGIN_WAVELENGTHS * fast,
                   max_depth * (1 + 1e-9))
        add(base, index[:, -1])
        absorber = max(_ABSORBER_WAVELENGTHS * fast,
                       _ABSORBER_GRAZING * np.sqrt(fast * faces[-1]))
        n_absorber = int(np.ceil(np.log2(absorber / (slow * size) + 1)))
        add(base + absorber, index[:, -1])

    depths, kinds, materials = [edges[0][:, None]], [], []
    for k, (material, kind) in enumerate(blocks):
        used = [media[m] for m in np.unique(material)]
        slow = min(m.get('shear_speed') or m['sound_speed'] for m in used)
        n = max(1, int(np.ceil(np.max(edges[k + 1] - edges[k])
                               / (slow * size) - 1e-9)))
        doubling = n_absorber and k == len(blocks) - 1
        if doubling:
            n = n_absorber
        if kind[0] == ROW_RIGID:
            n = 1
        t = np.arange(1, n + 1) / n
        if doubling:
            t = (2.0 ** (n * t) - 1) / (2.0 ** n - 1)
        depths.append(edges[k][:, None] * (1 - t) + edges[k + 1][:, None] * t)
        kinds.append(np.repeat(kind[:, None], n, axis=1))
        materials.append(np.repeat(material[:, None], n, axis=1))
    near = min(int(np.searchsorted(faces, NEAR_WAVELENGTHS * wavelength)),
               faces.size - 3)
    return Mesh(ranges=faces, depths=np.concatenate(depths, axis=1),
                kinds=np.concatenate(kinds, axis=1),
                materials=np.concatenate(materials, axis=1), media=media,
                n_absorber=n_absorber, floor=floor,
                near_slabs=near, open_slabs=min(near - 1, int(
                    np.searchsorted(faces, OPEN_WAVELENGTHS * wavelength))),
                films=sorted(films))
