"""Real-world environment — map · transmission loss · section.

The whole pipeline in one figure, from GPS coordinates to a modelled field:
fetch a regional GEBCO grid and draw it on a coastline map, build a fully
range-dependent Environment along a transect (GEBCO seafloor, WOA23 sound
speed, fetched seabed — all varying with range — and the site's own
Francois-Garrison water absorption, 0.060-0.068 dB/km at 800 Hz down the
column and so about 23 dB over the 374 km; without it the far end of the TL
panel reads that much too loud), run Bellhop for coherent TL, and compose map,
TL and environment with one call to plot_overview.

Region: the North Sea, shelf into the Norwegian Trench, chosen because the
cached EMODnet seabed actually varies along range (sand ↔ mud ↔ coarse), so the
range-dependent bottom is visible.

Then three further composites: a modelled range-dependent LAYERED seabed run
through RAM, a comparison of two seabed descriptions (grain-size half-space
against CRUST1.0 layered elastic), and an under-ice Arctic transect.

This is the one example that reaches outside the process. It runs from the
offline cache when installed (./install.sh --data all), otherwise hits the live
APIs; a map or transect fetch that neither can answer raises its typed error,
naming the dataset to install or the network. The one-point EMODnet seabed and
the sea-ice composite are extras, skipped with the reason printed when their
data cannot be fetched. Each fetch logs notes on where its data come from (a
seabed sample far from the point asked for, a sound-speed profile extrapolated
down to the seafloor); they state the provenance of the numbers and are left
visible.

Uses: data.fetch_bathy_grid · data.fetch_environment (range-dependent
bathymetry + SSP + bottom + ice) · data.is_installed ·
data.fetch_bottom · data.fetch_bottom_transect · data.fetch_sea_ice_grid ·
data.fetch_sea_ice_concentration_transect · data.citations · plot.plot_overview(map_fn=) · plot.plot_sea_ice_map · plot.plot_bottom_properties
"""

import datetime
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy import data

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# ── Settings — everything tunable is here ───────────────────────────────────
REGION_LAT, REGION_LON = (56.5, 62.0), (-2.0, 9.0)
TRANSECT_START, TRANSECT_END = (61.0, 2.0), (58.0, 5.0)   # shelf → trench
TRANSECT_POINTS, SSP_POINTS, BOTTOM_POINTS = 40, 5, 5
COASTLINE_RES = '50m'                    # Natural Earth: 110m | 50m | 10m
GRATICULE_DEG, GRATICULE_MINOR_DEG = 2.0, 1.0
SOURCE_DEPTH, FREQ_HZ, RDLB_FREQ_HZ = 100.0, 800.0, 50.0
DATE = '2026-01-15'                      # picks the WOA climatology month
BATHY_SOURCE = 'gebco'                   # 'gebco' (global) or 'gmrt'

# Every fetch is cache-first within its source (uacpy.data docstring); the map
# grid goes fine from the installed GEBCO, coarse from the capped online API
GRID_SOURCE = 'gebco'
GRID_CACHED = data.is_installed('gebco')
N_LAT = N_LON = 400 if GRID_CACHED else 10

cached = [name for name in ('gebco', 'woa23', 'sediment', 'emodnet',
                            'coastline', 'globsed', 'crust1', 'diesing',
                            'seaice') if data.is_installed(name)]
print(f"  cache-first ({BATHY_SOURCE}), map grid {N_LAT}×{N_LON}")
print(f"  offline cache installed: {', '.join(cached) if cached else 'none'}")


def run_tl(env, frequency=FREQ_HZ):
    """Coherent TL over the whole section, with the geometry it used.

    The ranges start at 1 km, where Bellhop's ±80° fan reaches every
    receiver's direct path even over the deep Arctic basin. Bellhop's notices
    say what it reduces on a fetched section (a range-dependent ice canopy to
    one top boundary, a depth-varying absorption to its range-0 column), and
    Francois-Garrison's says where the 5190 m Arctic basin passes the 5000 m
    depth its equation is stated for.
    """
    source = uacpy.Source(depths=SOURCE_DEPTH, frequencies=frequency)
    receiver = uacpy.Receiver(
        depths=np.linspace(1, env.bathymetry.depth, 150),
        ranges=np.linspace(1000.0, env.bathymetry.range_max, 350))
    tl = uacpy.Bellhop(backend='fortran').run(env, source, receiver)
    print(f"  TL: ok ({tl.dB.shape} grid, {frequency:g} Hz)")
    return tl, source, receiver


# ── The regional bathymetry grid the map is drawn from ──────────────────────
grid = data.fetch_bathy_grid(REGION_LAT, REGION_LON, n_lat=N_LAT, n_lon=N_LON,
                             source=GRID_SOURCE)
via = 'the installed GEBCO grid' if GRID_CACHED else 'OpenTopoData'
print(f"  grid: ok ({N_LAT}×{N_LON} via {via}, "
      f"{np.isnan(grid.depths).sum()} land cells)")

# ── The transect environment: seafloor, water column and seabed all vary ────
env = data.fetch_environment(
    TRANSECT_START, date=DATE, transect_to=TRANSECT_END,
    name="North Sea — Norwegian Trench transect",
    n_points=TRANSECT_POINTS, bathymetry_sources=BATHY_SOURCE,
    range_dependent_ssp=True, ssp_n_points=SSP_POINTS,
    range_dependent_bottom=True, bottom_sources='local',
    bottom_n_points=BOTTOM_POINTS, with_absorption=True)
print(f"  environment: ok ({env!r})")

tl, source, receiver = run_tl(env)

# The EMODnet substrate at one waypoint (offline polygons, else the live WFS)
point = (56.0, 3.0)
try:
    seabed = data.fetch_bottom(point, source='emodnet')
    via = 'offline polygons' if data.is_installed('emodnet') else 'live WFS'
    print(f"  EMODnet seabed @ {point}: {seabed.acoustic_type}, "
          f"c_p={seabed.sound_speed:.0f} m/s, ϕ={seabed.grain_size_phi} ({via})")
except uacpy.DataFetchError as exc:
    print(f"  EMODnet seabed: [skipped] {exc.message.splitlines()[0]}")

# ── The composite: map · TL · section, from one call ────────────────────────
fig, _ = uacpy.plot.plot_overview(
    env, grid, transect=(TRANSECT_START, TRANSECT_END),
    tl=tl, source=source, receiver=receiver,
    map_title="North Sea — Norwegian Trench (GEBCO)",
    tl_title=f"Transmission loss (Bellhop, {FREQ_HZ:g} Hz)",
    env_title="Range-dependent environment A→B",
    title="uacpy — real-world environment from GPS, modelled & plotted",
    map_kwargs=dict(contours=True, aspect=1,
                    coastline_resolution=COASTLINE_RES,
                    graticule=GRATICULE_DEG,
                    graticule_minor=GRATICULE_MINOR_DEG))
fig.savefig(OUT / 'example_37_realworld.png', dpi=130, bbox_inches='tight')
plt.close(fig)

# ── A modelled range-dependent LAYERED seabed, run through RAM ──────────────
if data.is_installed('sediment'):
    grain = data.fetch_bottom_transect(
        TRANSECT_START, TRANSECT_END, source='grainsize',
        n_points=BOTTOM_POINTS)

    # A fluid layered column per range node (surficial sediment over a faster
    # half-space): fluid + layered + range-varying is ramgeo's case; the elastic
    # rams suits only weak range variation (Collins 1991), so CRUST1.0 below is
    # plotted, not propagated
    columns = []
    for node in grain.ranges:
        half = grain.halfspace_at(range=float(node))
        columns.append(uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(thickness=15.0,
                                        sound_speed=float(half.sound_speed),
                                        density=float(half.density),
                                        attenuation=float(half.attenuation))],
            halfspace=uacpy.BoundaryProperties(
                sound_speed=float(half.sound_speed) + 350.0,
                density=float(half.density) + 0.4, attenuation=0.2)))
    # Thorp: Francois-Garrison is fitted only above 200 Hz
    layered_env = uacpy.Environment(
        name="Range-dependent layered seabed", bathymetry=env.bathymetry,
        ssp=env.ssp, absorption=uacpy.Thorp(),
        bottom=uacpy.Bottom.from_columns(
            columns, ranges=np.asarray(grain.ranges, dtype=float)))

    # RAM's own grid choice
    model = uacpy.RAM()
    layered_source = uacpy.Source(depths=SOURCE_DEPTH,
                                  frequencies=RDLB_FREQ_HZ)
    # from 1 km, as in run_tl
    layered_receiver = uacpy.Receiver(
        depths=np.linspace(1, env.bathymetry.depth, 100),
        ranges=np.linspace(1000.0, env.bathymetry.range_max, 200))
    layered_tl = model.run(layered_env, layered_source, layered_receiver)
    backend = layered_tl.backend                 # the backend that ran
    print(f"  layered seabed: RAM→{backend} at {RDLB_FREQ_HZ:g} Hz, "
          f"{layered_tl.dB.shape} grid")

    fig, _ = uacpy.plot.plot_overview(
        layered_env, grid, transect=(TRANSECT_START, TRANSECT_END),
        tl=layered_tl, source=layered_source, receiver=layered_receiver,
        map_title="North Sea — Norwegian Trench (GEBCO)",
        tl_title=f"TL · range-dependent layered seabed (RAM→{backend}, "
                 f"{RDLB_FREQ_HZ:g} Hz)",
        env_title="Range-dependent LAYERED bottom A→B",
        title="uacpy — modelled range-dependent layered bottom",
        map_kwargs=dict(contours=True, aspect=1,
                        coastline_resolution=COASTLINE_RES,
                        graticule=GRATICULE_DEG,
                        graticule_minor=GRATICULE_MINOR_DEG))
    fig.savefig(OUT / 'example_37_rdlb.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
else:
    print("  layered seabed: [skipped] needs ./install.sh --data sediment")

# ── Two seabed descriptions of the same transect ────────────────────────────
if data.is_installed('sediment') and data.is_installed('crust1'):
    grain = data.fetch_bottom_transect(
        TRANSECT_START, TRANSECT_END, source='grainsize',
        n_points=BOTTOM_POINTS)
    crust = data.fetch_bottom_transect(
        TRANSECT_START, TRANSECT_END, source='crust1',
        n_points=BOTTOM_POINTS)
    grain_env = uacpy.Environment(name='grain-size',
                                  bathymetry=env.bathymetry, ssp=env.ssp,
                                  bottom=grain)
    crust_env = uacpy.Environment(name='crust1', bathymetry=env.bathymetry,
                                  ssp=env.ssp, bottom=crust)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    grain_env.plot(ax=axes[0], show_bottom_colorbar=False)
    axes[0].set_title("Grain-size half-space (surficial · high-freq)")
    crust_env.plot(ax=axes[1], show_bottom_colorbar=False)
    axes[1].set_title("CRUST1.0 layered elastic (deep · low-freq)")
    fig.suptitle("Seabed model comparison — grain size vs sediment layers",
                 fontsize='large', fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'example_37_bottom_comparison.png', dpi=130,
                bbox_inches='tight')
    plt.close(fig)

    # Every geoacoustic property of the elastic CRUST1.0 as its own section
    fig, _ = uacpy.plot.plot_bottom_properties(crust_env)
    fig.suptitle("CRUST1.0 seabed properties along A→B (cp · cs · ρ · αp · αs)",
                 fontsize='large', fontweight='bold')
    fig.savefig(OUT / 'example_37_bottom_properties.png', dpi=130,
                bbox_inches='tight')
    plt.close(fig)

    surficial = grain.halfspace_at(range=float(grain.ranges[0]))
    column = crust.columns[0]
    print(f"  seabed at A: grain-size half-space c_p="
          f"{surficial.sound_speed:.0f} m/s, ρ={surficial.density:.2f}, "
          f"α={surficial.attenuation:.2f} dB/λ, no shear")
    print(f"               CRUST1.0 {len(column.layers)} layer(s) over "
          f"basement c_p={column.halfspace.sound_speed:.0f}, "
          f"c_s={column.halfspace.shear_speed:.0f} m/s")
else:
    print("  seabed comparison: [skipped] needs "
          "./install.sh --data sediment,crust1")

# ── An under-ice Arctic transect, the same composite with a different map ───
if data.is_installed('seaice'):
    ice_a, ice_b = (84.0, 0.0), (87.0, 40.0)      # central Arctic pack
    month = datetime.date.fromisoformat(DATE).month
    try:
        # The ice canopy rides on env.surface (drawn on the environment panel;
        # the TL run collapses it to one top boundary, with a notice)
        ice_env = data.fetch_environment(
            ice_a, date=DATE, transect_to=ice_b, n_points=TRANSECT_POINTS,
            bathymetry_sources=BATHY_SOURCE,
            range_dependent_ssp=True, ssp_n_points=SSP_POINTS,
            range_dependent_bottom=True, bottom_sources='local',
            bottom_n_points=BOTTOM_POINTS,
            range_dependent_surface=True, surface_n_points=BOTTOM_POINTS,
            with_absorption=True)
        ice_track = data.fetch_sea_ice_concentration_transect(
            ice_a, ice_b, month=month, n_points=BOTTOM_POINTS)
        ice_grid = data.fetch_sea_ice_grid(month)
    except uacpy.DataFetchError as exc:   # a sea-ice fetch failed: say why
        print(f"  sea-ice overview: [skipped] {exc.message.splitlines()[0]}")
    else:
        ice_tl, ice_source, ice_receiver = run_tl(ice_env)

        # The same composite, the left panel swapped for the NSIDC sea-ice map
        fig, _ = uacpy.plot.plot_overview(
            ice_env, ice_grid, map_fn=uacpy.plot.plot_sea_ice_map,
            transect=(ice_a, ice_b), tl=ice_tl,
            source=ice_source, receiver=ice_receiver,
            sea_ice=ice_track,
            map_title="Arctic sea ice (NSIDC climatology)",
            tl_title=f"Transmission loss (Bellhop, {FREQ_HZ:g} Hz)",
            env_title=f"Under-ice environment A→B "
                      f"({int(np.nanmean(ice_track.data) * 100)}% ice)",
            title="uacpy — under-ice environment, central Arctic")
        fig.savefig(OUT / 'example_37_sea_ice.png', dpi=130,
                    bbox_inches='tight')
        plt.close(fig)
else:
    print("  sea ice: [skipped] needs ./install.sh --data seaice")

if env.data_sources:
    print("\nData sources (attribution required):")
    print(data.citations(env))
