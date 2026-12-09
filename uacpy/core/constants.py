"""
The physics reference every layer of uacpy reads.

The reference sea water every default describes, the dB reference pressures
and the neper-to-dB factor. A constant with a narrower owner lives with it:
deck-format limits in
:mod:`uacpy.core.deck_limits`, the boundary types in :mod:`uacpy.core.boundary`,
the Earth radius in :mod:`uacpy.core.geo`,
model defaults in ``uacpy.models._defaults``, Acoustics-Toolbox letters in
:mod:`uacpy.io.at_codes`.
"""

import math

__all__ = [
    'REFERENCE_TEMPERATURE', 'REFERENCE_SALINITY', 'REFERENCE_DEPTH',
    'REFERENCE_PH', 'PH_MIN', 'PH_MAX', 'DEFAULT_SOUND_SPEED',
    'DEFAULT_WATER_DENSITY',
    'REFERENCE_PRESSURE_WATER', 'REFERENCE_PRESSURE_AIR', 'NEPER_TO_DB',
    'STANDARD_GRAVITY', 'STANDARD_ATMOSPHERE',
]


# The reference sea water every seawater-formula default describes: 10 °C,
# 35 psu, at the surface (0 m, one atmosphere), pH 8.0. One state for every
# function, so a default density, sound speed, absorption and bubble
# resonance all describe the same water.
REFERENCE_TEMPERATURE = 10.0  #: Reference sea-water temperature, °C.
REFERENCE_SALINITY = 35.0  #: Reference sea-water salinity, psu.
REFERENCE_DEPTH = 0.0  #: Reference depth, m: the surface.
REFERENCE_PH = 8.0  #: Reference sea-water pH.

# The pH scale: a value outside it is no water's.
PH_MIN = 0.0
PH_MAX = 14.0

# m/s — the field's NOMINAL water sound speed (the Jensen et al. benchmarks,
# the Acoustics-Toolbox test decks). Deliberately not the reference water's
# own speed (TEOS-10 gives 1489.8 m/s there): it is the conventional value
# every function that needs "a" water sound speed defaults to.
#: Nominal water sound speed every default reads, m/s; not the reference
#: water's own (1489.8 m/s).
DEFAULT_SOUND_SPEED = 1500.0

# g/cm³ — the reference sea water's density: IES-80 (Fofonoff 1985,
# ``core.acoustics.density``) gives 1.02695 g/cm³ (1026.95 kg/m³) at
# 10 °C, 35 psu, one atmosphere. The ONE water density of the package: what every deck writes
# for the water column unless ``Environment(water_density=...)`` says
# otherwise, what every standalone default reads, and the water a published
# seabed density RATIO (Jensen et al. Table 1.3, Hamilton, APL-UW) is
# multiplied by to become an absolute density — so a default run sees
# exactly the published ratio.
#: Reference sea-water density, g/cm³: the water column of every deck
#: unless ``Environment(water_density=...)`` sets it.
DEFAULT_WATER_DENSITY = 1.027

# SPL reference pressures for dB conversion (levels are dB re ref²).
# Underwater acoustics references 1 µPa; in-air references 20 µPa.
REFERENCE_PRESSURE_WATER = 1e-6  # Pa (1 µPa)
REFERENCE_PRESSURE_AIR = 2e-5    # Pa (20 µPa)

# Exact nepers → dB conversion (20/ln10 ≈ 8.6858896).
NEPER_TO_DB = 20.0 / math.log(10.0)

# m/s² — standard gravity (CGPM 1901, exact).
STANDARD_GRAVITY = 9.80665

# Pa — the standard atmosphere (exact).
STANDARD_ATMOSPHERE = 101325.0
