"""APL-UW TR 9407 bottom forward-loss and backscattering models (10-100 kHz).

The high-frequency seabed models of the *APL-UW High-Frequency Ocean
Environmental Acoustic Models Handbook* (TR 9407, 1994), Section IV: a lossy
Rayleigh forward-loss model (IV.B, Eqs. 29-33) and the six-parameter
backscattering model (IV.C, Eqs. 34-66) that sums interface roughness
scattering — Kirchhoff near vertical, composite roughness at low angles, an
empirical large-roughness form for gravel and rock — and sediment volume
scattering. Both take the parameters of the report's Table 1, obtained from a
sediment name (Table 2), from grain size (Eqs. 2-10) or from geoacoustics.

Equation numbers below are the report's. The relief spectrum is
``W2(K) = (h0 K)^-gamma w2`` (Eq. 7) with ``h0 = 1 cm`` and ``w2`` in cm^4, so
every acoustic wavenumber in the roughness equations is used in cm^-1.

References
----------
APL-UW (1994). *High-Frequency Ocean Environmental Acoustic Models Handbook*,
Technical Report APL-UW TR 9407, Section IV (Bottom).
Mourad, P.D. & Jackson, D.R. (1989). "High frequency sonar equation models
for bottom backscatter and forward loss", Proc. OCEANS '89, 1168-1175 (the
model's basis, TR 9407 ref. 9).
Jackson, D.R., Winebrenner, D.P. & Ishimaru, A. (1986). "Application of the
composite roughness model to high-frequency bottom backscattering", J. Acoust.
Soc. Am. 79, 1410-1422 (the Kirchhoff integral; restated as Eqs. h.1-h.4 of
Chakraborty, B. & Kodagali, V.N., US Patent 6,549,853 B2, 2003).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields, replace
from typing import Dict, Optional, Union, cast

import numpy as np
from scipy.special import erf, gamma as _gamma, hankel1

from uacpy.core.boundary import BoundaryProperties
from uacpy.core._repr import FieldsRepr
from uacpy.core.bottom import Bottom, SeabedColumn
from uacpy.core.sediment import (
    apl_uw_density_ratio, apl_uw_sound_speed_ratio, hamilton_attenuation)
from uacpy.core.acoustics.levels import transmission_loss_dB
from uacpy.core.constants import DEFAULT_SOUND_SPEED, DEFAULT_WATER_DENSITY
from uacpy.core._export import CarrierExport
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   ValidityWarning)
from uacpy.core._validate import require_positive_finite_scalar
from uacpy.core._warn_frames import USER_FRAME_SKIP

__all__ = [
    'BottomParameters',
    'apl_uw_bottom_loss',
    'apl_uw_bottom_backscatter',
    'APL_UW_SEDIMENTS',
    'TABLE_WATER_SOUND_SPEED',
]

#: Water sound speed the report's Table 3 and Figure 2 were computed with
#: (TR 9407 p. IV-21), and the value of ``c1`` — the water sound speed, p. IV-8
#: "All subscripts 1 refer to water" — the report states it used in determining
#: the loss parameter from Eq. 4 (p. IV-9). It reproduces Table 2's printed
#: loss-parameter column, where 1500 m/s reproduces none of it.
TABLE_WATER_SOUND_SPEED = 1528.0

#: Reference length of the relief spectrum, cm (Eq. 7).
_H0_CM = 1.0
#: Spectral exponent assigned in the absence of measurements (Eq. 8).
_DEFAULT_SPECTRAL_EXPONENT = 3.25
#: Grain-size range over which Eqs. 2-10 are defined (p. IV-8).
_GRAIN_SIZE_RANGE = (-1.0, 9.0)
#: Recommended limits on the inputs (Section IV.A.8, p. IV-17).
_LIMITS = {
    'density_ratio': (1.0, 3.0),
    'speed_ratio': (0.8, 3.0),
    'loss_parameter': (0.0, 0.1),
    'volume_parameter': (0.0, 1.0),
    'spectral_exponent': (2.4, 3.9),
    'spectral_strength': (0.0, 1.0),
}
_FREQUENCY_LIMITS_HZ = (10e3, 100e3)
_WATER_SPEED_LIMITS = (1400.0, 1600.0)
#: Below this grazing angle the report recommends using the value at it
#: (IV.C.4): the strength tends to -inf as the angle tends to zero.
_MIN_GRAZING_DEG = 0.001
#: Kirchhoff cross section is used at and above this angle (Eq. 37).
_KIRCHHOFF_MIN_DEG = 40.0
#: Quadrature of the Kirchhoff integral (:func:`_kirchhoff_integral`): Gauss-
#: Legendre panels of this order, this many per decade of ``|u|``, from
#: ``_KIRCHHOFF_U_MIN`` to where ``H0`` has decayed by ``_KIRCHHOFF_DECAY``
#: e-folds. Numerical settings, measured: the integral matches its closed form
#: at alpha = 1/2, ``q / (1 + q^2)^(3/2)``, to 1e-14, and its convergent
#: power series in ``q`` (alpha < 1/2) to 1e-12, for q = 1e-3 to 1e2.
_KIRCHHOFF_GL_ORDER = 12
_KIRCHHOFF_PANELS_PER_DECADE = 8
_KIRCHHOFF_U_MIN = 1e-9
_KIRCHHOFF_DECAY = 60.0
#: Below this length scale ``q^(-1/(2 alpha))`` of the integrand, the integral
#: is its expansion in powers of ``q^(-1/alpha)`` (``J0`` expanded about 0),
#: ``_KIRCHHOFF_SERIES_TERMS`` terms; at the switch it equals the quadrature
#: to 3e-9 (measured, alpha 0.2 to 0.95). Near vertical incidence ``q`` grows
#: without bound, and the expansion carries the ``cos^2`` the cross section
#: divides by exactly.
_KIRCHHOFF_SERIES_SCALE = 1e-4
_KIRCHHOFF_SERIES_TERMS = 4
#: Interpolation reference angles (Eq. 64), degrees.
_THETA_R_DEG, _DELTA_THETA_DEG = 7.0, 0.5
#: Critical angle assigned to bottoms slower than water (Eq. 54), degrees.
_SLOW_BOTTOM_CRITICAL_DEG = 2.5613
#: Three-point Gauss-Hermite slope-averaging weights and abscissae (Eqs. 47-48).
_GH_WEIGHTS = (0.295410, 1.181636, 0.295410)
_GH_NODES = (1.224745, 0.0, -1.224745)


def _grain_size_loss_parameter(mz: float, speed_ratio: float) -> float:
    """Eq. 4 with Hamilton's alpha2/f: ``delta = (alpha2/f) nu c1 ln10 / 40 pi``
    with c1 in m/ms, the 1.528 m/ms the report states it used."""
    return (hamilton_attenuation(mz) * speed_ratio
            * (TABLE_WATER_SOUND_SPEED / 1000.0) * np.log(10.0) / (40.0 * np.pi))


def _grain_size_volume_parameter(mz: float) -> float:
    """Eq. 6."""
    return 0.002 if mz < 5.5 else 0.001


def _grain_size_spectral_strength(mz: float) -> float:
    """Eqs. 9-10: rms relief of a 100-cm track, then ``w2 = 0.00207 h^2 h0^2``
    (gamma = 3.25), cm^4."""
    h = ((2.03846 - 0.26923 * mz) / (1.0 + 0.076923 * mz) if mz < 5.0
         else 0.5)
    return 0.00207 * h ** 2 * _H0_CM ** 2


def _checked_grain_size(grain_size_phi: float, who: str) -> float:
    """``Mz`` for a caller-supplied grain size: non-finite rejected, outside
    the interval Eqs. 2-10 are defined on clamped with a warning."""
    mz = float(grain_size_phi)
    if not np.isfinite(mz):
        raise ConfigurationError(
            f"BottomParameters.{who}: grain_size_phi must be "
            f"finite; got {grain_size_phi!r}.")
    lo, hi = _GRAIN_SIZE_RANGE
    if mz < lo or mz > hi:
        warnings.warn(
            f"BottomParameters.{who}: Mz={mz:g} is outside the "
            f"{lo:g} <= Mz <= {hi:g} interval TR 9407 Eqs. 2-10 are defined "
            f"on (p. IV-8); evaluating at the nearer end.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        mz = min(max(mz, lo), hi)
    return mz


def _grain_size_from_speed_ratio(speed_ratio: float) -> float:
    """Invert Eq. 3 for Mz on [-1, 9] (monotone decreasing there): the
    report's preferred route from geoacoustics to grain size (p. IV-12)."""
    lo, hi = _GRAIN_SIZE_RANGE
    if speed_ratio >= apl_uw_sound_speed_ratio(lo):
        return lo
    if speed_ratio <= apl_uw_sound_speed_ratio(hi):
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if apl_uw_sound_speed_ratio(mid) > speed_ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class BottomParameters(FieldsRepr, CarrierExport):
    """The six seabed inputs of TR 9407 Table 1.

    Parameters
    ----------
    density_ratio : float
        ``rho``, sediment to water mass density.
    speed_ratio : float
        ``nu``, sediment to water sound speed.
    loss_parameter : float
        ``delta``, imaginary to real sediment wavenumber (``2 delta = 1/Q``).
    volume_parameter : float
        ``sigma2``, sediment volume scattering cross section over the
        sediment attenuation coefficient — an empirical surface
        parameterisation of volume scattering (Eq. 66).
    spectral_strength : float
        ``w2`` (cm^4), the relief spectrum at ``2 pi / lambda = 1 cm^-1``.
    spectral_exponent : float
        ``gamma``, the relief-spectrum power-law exponent (3.25 by default,
        Eq. 8).

    Values outside the report's recommended limits (IV.A.8) warn: they are
    "extremes suggested by a combination of numerical and physical
    considerations" that "may yield suspect results". Build one with
    :meth:`from_sediment`, :meth:`from_grain_size`, :meth:`from_geoacoustics`,
    or from a uacpy seabed with :meth:`from_bottom` / :meth:`from_environment`,
    rather than by hand where you can.

    On the export protocol: ``to_dict`` / ``from_dict`` through the
    constructor, ``to_xarray`` / ``to_netcdf`` with the fields as JSON.
    """
    density_ratio: float
    speed_ratio: float
    loss_parameter: float
    volume_parameter: float
    spectral_strength: float
    spectral_exponent: float = _DEFAULT_SPECTRAL_EXPONENT

    def __post_init__(self):
        # Plain floats, so the repr and an exported record read the same
        # whichever route (a numpy computation or a literal) built the field.
        for item in fields(self):
            object.__setattr__(self, item.name,
                               float(getattr(self, item.name)))
        for name, (lo, hi) in _LIMITS.items():
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ConfigurationError(
                    f"BottomParameters.{name} must be finite; got {value!r}.")
            strict_low = name in ('loss_parameter', 'spectral_strength')
            below = value <= lo if strict_low else value < lo
            if below or value > hi:
                warnings.warn(
                    f"BottomParameters.{name}={value:g} lies outside the "
                    f"limits TR 9407 recommends ({lo:g} {'<' if strict_low else '<='} "
                    f"{name} <= {hi:g}, Section IV.A.8): 'extreme values ... may "
                    f"yield suspect results'.",
                    ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
        # 0 < alpha < 1 (p. IV-27) is the spectral-exponent limit 2 < gamma < 4,
        # inside the recommended range; a value on or past it breaks Eqs. 36-41.
        if not 2.0 < float(self.spectral_exponent) < 4.0:
            raise ConfigurationError(
                f"BottomParameters.spectral_exponent must lie strictly between "
                f"2 and 4 (0 < alpha = gamma/2 - 1 < 1, TR 9407 p. IV-27); got "
                f"{self.spectral_exponent!r}.")

    @classmethod
    def from_grain_size(cls, grain_size_phi: float) -> 'BottomParameters':
        """The report's grain-size parameterisation (IV.A.4, Eqs. 2-10).

        ``grain_size_phi`` is the bulk mean grain size ``Mz`` in phi units,
        defined for ``-1 <= Mz <= 9``; values outside are clamped with a
        warning, the relations being fits over that interval only.
        """
        mz = _checked_grain_size(grain_size_phi, 'from_grain_size')
        # Eqs. 2, 3 and 5 are the sediment model's own relations: TR 9407
        # p. IV-9 reproduces Hamilton (1972) for Eq. 5 rather than refitting it.
        nu = apl_uw_sound_speed_ratio(mz)
        return cls(density_ratio=apl_uw_density_ratio(mz),
                   speed_ratio=nu,
                   loss_parameter=_grain_size_loss_parameter(mz, nu),
                   volume_parameter=_grain_size_volume_parameter(mz),
                   spectral_strength=_grain_size_spectral_strength(mz),
                   spectral_exponent=_DEFAULT_SPECTRAL_EXPONENT)

    @classmethod
    def from_sediment(cls, name: str) -> 'BottomParameters':
        """Defaults by sediment name, TR 9407 Table 2 (p. IV-6).

        The rock, cobble and gravel rows are the table's constants; every
        other row is the table's ``Mz`` through :meth:`from_grain_size`,
        which reproduces its printed digits. The report cautions that the
        table "does not constitute the APL-UW bottom interaction model": for
        a given name the observed scattering strength spreads by an order of
        magnitude in ``sigma2`` and ``w2``.
        """
        key = ' '.join(str(name).lower().replace('-', ' ').replace('_', ' ')
                       .split())
        try:
            entry = APL_UW_SEDIMENTS[key]
        except KeyError:
            raise ConfigurationError(
                f"BottomParameters.from_sediment: unknown sediment {name!r}. "
                f"TR 9407 Table 2 names: {', '.join(sorted(APL_UW_SEDIMENTS))}."
            ) from None
        if isinstance(entry, BottomParameters):
            return entry
        return cls.from_grain_size(entry)

    @classmethod
    def from_geoacoustics(cls, *, sound_speed: float, density: float,
                          attenuation: float,
                          water_sound_speed: float,
                          water_density: float,
                          grain_size_phi: Optional[float] = None,
                          volume_parameter: Optional[float] = None,
                          spectral_strength: Optional[float] = None,
                          spectral_exponent: float = _DEFAULT_SPECTRAL_EXPONENT,
                          ) -> 'BottomParameters':
        """From measured surficial geoacoustics (IV.A.5).

        ``rho`` and ``nu`` are the ratios to the water; ``delta`` comes from
        the attenuation in dB per wavelength (``alpha = 40 pi log10(e) delta``,
        the definition behind Eq. 4). The two parameters geoacoustics cannot
        give, ``sigma2`` and ``w2``, are taken from grain size when supplied,
        otherwise from the grain size that inverts the sound-speed relation
        Eq. 3 — "the preferred means of determining Mz" (p. IV-12) — unless
        given explicitly. A supplied ``grain_size_phi`` is held to the same
        interval :meth:`from_grain_size` holds it to: non-finite is refused,
        and outside ``-1 <= Mz <= 9`` it is clamped with a warning, the two
        parameters it feeds being ones the report says the backscattering
        strength is particularly sensitive to (p. IV-5).

        ``delta`` here is built from the attenuation alone, with no ``c1``,
        while :meth:`from_grain_size` builds it through Eq. 4 at the ``c1`` the
        report used (``TABLE_WATER_SOUND_SPEED``). Give the same seabed to both
        and their ``delta`` differ by the ratio of that ``c1`` to the water
        sound speed the attenuation was scaled by, this method's being the
        smaller — 1528/1500 - 1 = 1.87 % apart when the
        geoacoustics came from
        :func:`uacpy.core.sediment.grain_size_to_geoacoustics` under
        ``model='apl-uw'`` at its 1500 m/s default. ``rho`` and ``nu`` agree
        exactly.
        """
        nu = float(sound_speed) / float(water_sound_speed)
        rho = float(density) / float(water_density)
        delta = float(attenuation) * np.log(10.0) / (40.0 * np.pi)
        if grain_size_phi is not None:
            mz = _checked_grain_size(grain_size_phi, 'from_geoacoustics')
        else:
            # The inversion is a bisection over the interval, so it cannot
            # leave it and needs no guard of its own.
            mz = _grain_size_from_speed_ratio(nu)
        return cls(
            density_ratio=rho, speed_ratio=nu, loss_parameter=delta,
            volume_parameter=(float(volume_parameter) if volume_parameter is not None
                              else _grain_size_volume_parameter(mz)),
            spectral_strength=(float(spectral_strength) if spectral_strength is not None
                               else _grain_size_spectral_strength(mz)),
            spectral_exponent=float(spectral_exponent))

    @classmethod
    def from_bottom(cls, bottom, *, water_sound_speed: float,
                    water_density: float = DEFAULT_WATER_DENSITY,
                    range: float = 0.0, method: str = 'auto',
                    ) -> 'BottomParameters':
        """From a uacpy seabed — the bridge from ``uacpy.data`` to this model.

        ``bottom`` is a :class:`~uacpy.core.boundary.BoundaryProperties`, a
        :class:`~uacpy.core.bottom.SeabedColumn` or a range-dependent
        :class:`~uacpy.core.bottom.Bottom` (read at ``range`` in m, nearest
        column). The **surficial** material is what scatters at these
        frequencies, so a layered column contributes its top layer and a
        pure half-space its half-space.

        ``method`` picks the route to the six parameters:

        - ``'geoacoustics'`` — :meth:`from_geoacoustics` on the boundary's
          ``sound_speed``, ``density`` and ``attenuation`` (dB/wavelength)
          against the given water values: ``rho``, ``nu`` and ``delta`` are
          the seabed's own, the ones the propagation engines read. The two
          parameters geoacoustics cannot give, ``sigma2`` and ``w2``, come
          from the boundary's ``grain_size_phi`` when it carries one, else
          from the grain size that inverts Eq. 3. Shear is not part of the
          handbook's fluid model and is ignored.
        - ``'grain-size'`` — all six from the handbook's own relations
          (Eqs. 2-10) on the boundary's ``grain_size_phi``, whatever
          geoacoustics the boundary carries. Raises ``ConfigurationError``
          when the boundary has none.
        - ``'auto'`` (default) — ``'geoacoustics'``. Every half-space
          carries the three geoacoustic numbers — a preset its table's, a
          seabed built from a grain size the ones that grain size was
          converted to — so the scattering model reads the seabed the
          propagation engines read.

        The two routes differ wherever the boundary's geoacoustics are not
        the handbook's relations on its grain size. A seabed built under
        ``bottom_model='apl-uw'`` carries the handbook's ``rho`` and ``nu``,
        so they agree on those and differ in ``delta`` by the ``c1`` factor
        :meth:`from_geoacoustics` describes. A preset, or a seabed converted
        by the default ``'hamilton'`` relations, does not: the ``'silt'``
        preset is ``nu = 1.050``, ``rho = 1.70`` where Eqs. 2-3 give its
        grain size ``nu = 0.989``, ``rho = 1.149`` — 2.1 dB against 19.3 dB
        of bottom loss at 10 degrees grazing. The handbook's ``rho(Mz)`` and
        ``nu(Mz)`` were fitted to reflection and backscattering data, not to
        measured geoacoustics (Jackson & Richardson, 2007, *High-Frequency
        Seafloor Acoustics*, Sect. 11.2.1: "ad hoc relations" that give
        lower sound-speed and density ratios than the geoacoustic
        regressions on fine-grained sediments), so ``'grain-size'`` is the
        route that reproduces the handbook's own curves.

        ``water_sound_speed`` (m/s) and ``water_density`` (g/cm³) are the water
        at the seafloor the ratios are formed against;
        :meth:`from_environment` reads them off an ``Environment``.
        """
        if method not in ('auto', 'grain-size', 'geoacoustics'):
            raise ConfigurationError(
                f"BottomParameters.from_bottom: method must be 'auto', "
                f"'grain-size' or 'geoacoustics'; got {method!r}.")
        if isinstance(bottom, Bottom):
            column = bottom.at(range=range)
        elif isinstance(bottom, SeabedColumn):
            column = bottom
        elif isinstance(bottom, BoundaryProperties):
            column = SeabedColumn.from_halfspace(bottom)
        else:
            raise ConfigurationError(
                f"BottomParameters.from_bottom: expected a BoundaryProperties, "
                f"SeabedColumn or Bottom; got {type(bottom).__name__}.")
        top = column.at(depth=0.0)
        if top.acoustic_type != 'half-space':
            raise ConfigurationError(
                f"BottomParameters.from_bottom: the seabed is "
                f"{top.acoustic_type!r}, which carries no sediment to "
                f"parameterise.",
                remediation="Give the seabed a half-space (a grain size, a "
                            "sediment class or explicit cp / rho / "
                            "attenuation), or use from_sediment(name).")
        mz = top.grain_size_phi
        if method == 'grain-size':
            if mz is None:
                raise ConfigurationError(
                    "BottomParameters.from_bottom: method='grain-size' needs "
                    "a boundary with grain_size_phi, and this one has none.",
                    remediation="Use method='geoacoustics' (or 'auto'), or "
                                "build the seabed from a grain size.")
            return cls.from_grain_size(mz)
        # 'auto' and 'geoacoustics': rho, nu and delta from the boundary's
        # own numbers, the grain size (when there is one) for sigma2 and w2.
        # A resolved half-space or sediment layer always carries the three
        # (BoundaryProperties fills unset ones with its defaults);
        # BoundaryProperties declares them Optional (None means "unset" at
        # construction), so the casts narrow them to float for the type
        # checker.
        return cls.from_geoacoustics(
            sound_speed=cast(float, top.sound_speed),
            density=cast(float, top.density),
            attenuation=cast(float, top.attenuation),
            water_sound_speed=water_sound_speed, water_density=water_density,
            grain_size_phi=mz)

    @classmethod
    def from_environment(cls, env, *, range: float = 0.0,
                         method: str = 'auto') -> 'BottomParameters':
        """From an :class:`~uacpy.core.environment.Environment`.

        :meth:`from_bottom` on ``env.bottom`` at ``range`` (m), with the water
        sound speed read from ``env`` at the seafloor under that range and
        ``env.water_density`` — so a seabed fetched by
        :func:`uacpy.data.fetch_environment` (``bottom_sources=`` and, for
        the handbook's own relations, ``bottom_model='apl-uw'``) drives the
        scattering model in one call.
        """
        depth = float(env.bathymetry.eval(range=range))
        water_c = float(np.asarray(env.ssp.sound_speed_at(depth, range=range)).ravel()[0])
        return cls.from_bottom(env.bottom, water_sound_speed=water_c,
                               water_density=float(env.water_density),
                               range=range, method=method)

    def replace(self, **changes) -> 'BottomParameters':
        """A copy with some fields replaced (e.g. a fitted ``sigma2``)."""
        return replace(self, **changes)


def _rock(speed_ratio: float, spectral_strength: float) -> BottomParameters:
    return BottomParameters(density_ratio=2.5, speed_ratio=speed_ratio,
                            loss_parameter=0.01374, volume_parameter=0.002,
                            spectral_strength=spectral_strength,
                            spectral_exponent=_DEFAULT_SPECTRAL_EXPONENT)


#: TR 9407 Table 2: a ready :class:`BottomParameters` for the rock and cobble
#: rows, the table's ``Mz`` for every other row (see ``from_sediment``).
#: Annotated because the two value kinds are the whole point: without it a
#: checker reads the values as ``object`` and cannot see that the branch after
#: ``from_sediment``'s ``isinstance`` is left with the grain size.
APL_UW_SEDIMENTS: Dict[str, Union[BottomParameters, float]] = {
    'rough rock': _rock(2.5, 0.20693),
    'rock': _rock(2.5, 0.01862),
    # Table 2 prints the cobble/gravel/pebble w2 as 0.0160 and a fifth digit
    # that is not legible; 0.0160 is used. It reproduces the report's Table 3
    # cobble columns (10-100 kHz, every angle) within 0.1 dB, and any fifth
    # digit within 0.15 dB.
    'cobble': _rock(1.8, 0.0160),
    'gravel': _rock(1.8, 0.0160),
    'pebble': _rock(1.8, 0.0160),
    'sandy gravel': -1.0,
    'very coarse sand': -0.5,
    'muddy sandy gravel': 0.0,
    'coarse sand': 0.5,
    'gravelly sand': 0.5,
    'gravelly muddy sand': 1.0,
    'medium sand': 1.5,
    'muddy gravel': 2.0,
    'fine sand': 2.5,
    'silty sand': 2.5,
    'muddy sand': 3.0,
    'very fine sand': 3.5,
    'clayey sand': 4.0,
    'coarse silt': 4.5,
    'sandy silt': 5.0,
    'gravelly mud': 5.0,
    'medium silt': 5.5,
    'sand silt clay': 5.5,
    'sandy mud': 6.0,
    'fine silt': 6.5,
    'clayey silt': 6.5,
    'sandy clay': 7.0,
    'very fine silt': 7.5,
    'silty clay': 8.0,
    'clay': 9.0,
}


def _grazing(who: str, grazing_deg) -> np.ndarray:
    theta = np.asarray(grazing_deg, dtype=float)
    if np.any(~np.isfinite(theta) | (theta < 0.0) | (theta > 90.0)):
        raise ConfigurationError(
            f"{who}: grazing angles must be finite and within 0-90 deg "
            f"(TR 9407 IV.A.8); got {theta!r}.")
    return theta


def _rayleigh(theta_rad, p: BottomParameters):
    """Eqs. 30-33: ``R``, ``P`` for the lossy Rayleigh coefficient.

    Written in the report's ratio notation, because the volume term needs
    its ``P`` and ``kappa`` as well; ``R`` is the package's fluid
    coefficient in the report's phase convention,
    ``conj(uacpy.acoustics.reflection_coeff(theta, sound_speed=nu*c_w,
    density=rho*rho_w, attenuation=40*pi*log10(e)*delta,
    water_sound_speed=c_w, water_density=rho_w))`` for any water (pinned in
    test_sonar.py)."""
    kappa = (1.0 + 1j * p.loss_parameter) / p.speed_ratio
    # The report defines the root as the one whose phase is half the
    # argument's (IV.B.3) — numpy's principal square root.
    P = np.sqrt(kappa ** 2 - np.cos(theta_rad) ** 2 + 0j)
    y = p.density_ratio * np.sin(theta_rad) / P
    return (y - 1.0) / (y + 1.0), P, kappa


def apl_uw_bottom_loss(grazing_deg, params: BottomParameters):
    """Bottom forward reflection loss, TR 9407 IV.B (Eqs. 29-33), dB.

    ``r0 = -20 log10 |R(theta)|`` with the lossy Rayleigh coefficient of a
    fluid half-space, ``R = (y-1)/(y+1)``, ``y = rho sin(theta) / P``,
    ``P = sqrt(kappa^2 - cos^2 theta)``, ``kappa = (1 + i delta)/nu``. Uses
    ``rho``, ``nu`` and ``delta`` only, and has no frequency dependence. The
    report's accuracy statement (IV.B.2): data at 20-30 kHz and 5-30 deg
    grazing, errors about equal to the loss itself on soft bottoms (a
    predicted 8 dB at 5 deg matched to within 6 dB) and 1-2 dB on hard sand.
    The model neglects roughness, so on rough bottoms it under-predicts the
    energy lost from the specular direction (IV.B.2, p. IV-20).

    The number is the package's fluid reflection loss in the handbook's
    ratios: ``-20 log10 |uacpy.acoustics.reflection_coeff(grazing_deg,
    sound_speed=nu*c_w, density=rho*rho_w, attenuation=40*pi*log10(e)*delta,
    water_sound_speed=c_w, water_density=rho_w)|`` for any water ``c_w``,
    ``rho_w`` (equal to rounding), and :func:`uacpy.acoustics.bottom_loss_curve`
    for the same material. This function takes the APL-UW model's own
    parameter record. A bottom that reflects nothing (``R = 0``) is
    ``+inf``, as :attr:`~uacpy.core.results.ReflectionCoefficient.dB`
    gives it.

    Parameters
    ----------
    grazing_deg : float or array
        Grazing angle from the horizontal, 0-90 degrees.
    params : BottomParameters
    """
    theta = np.deg2rad(_grazing('apl_uw_bottom_loss', grazing_deg))
    R, _, _ = _rayleigh(theta, params)
    return transmission_loss_dB(R)


def _shadowing(theta_rad, s):
    """Eqs. 43-45; unity for ``t > 2`` as IV.C.4 recommends."""
    t = np.tan(theta_rad) / s
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = (np.exp(-t ** 2) / np.sqrt(np.pi) - t * (1.0 - erf(t))) / (4.0 * t)
        S = (1.0 - np.exp(-2.0 * Q)) / (2.0 * Q)
    return np.where(t > 2.0, 1.0, S)


def _slope_average(theta_deg, cross_section, theta_s_deg):
    """Eqs. 46-49: three-point Gauss-Hermite average of a cross section over
    bottom slope; an argument below 0 deg is set to 0 (where the cross
    sections vanish), above 90 deg to 90 deg (p. IV-30)."""
    total = np.zeros_like(theta_deg, dtype=float)
    for weight, node in zip(_GH_WEIGHTS, _GH_NODES):
        arg = np.clip(theta_deg - node * theta_s_deg, 0.0, 90.0)
        total = total + weight * cross_section(np.deg2rad(arg))
    return total / np.sqrt(np.pi)


def _kirchhoff_integral(q, alpha):
    """``I(q) = ∫_0^∞ exp(-q u^(2 alpha)) J0(u) u du`` for each ``q > 0``.

    ``J0`` is the real part of ``H0^(1)`` on the real axis, and
    ``H0^(1)(u) exp(-q u^(2 alpha)) u`` is analytic in the sector
    ``0 <= arg u <= phi``, where both factors decay (``H0^(1)`` by its
    large-argument form, JKPS Eq. 2.39; the exponential while
    ``2 alpha phi < pi/2``). The path therefore moves onto the ray
    ``u = t e^(i phi)``, as JKPS §2.4.4.2 closes its wavenumber integral in
    the upper half plane, and the integrand decays as ``exp(-t sin phi)``
    instead of oscillating:
    ``I = Re[e^(2 i phi) ∫_0^∞ H0^(1)(t e^(i phi))
    exp(-q t^(2 alpha) e^(2 i alpha phi)) t dt]``, with
    ``phi = min(pi/4, pi/(8 alpha))``.
    """
    beta = 2.0 * alpha
    phi = min(np.pi / 4.0, np.pi / (4.0 * beta))
    u_max = _KIRCHHOFF_DECAY / np.sin(phi)
    n_panels = int(np.ceil(np.log10(u_max / _KIRCHHOFF_U_MIN)
                           * _KIRCHHOFF_PANELS_PER_DECADE))
    edges = np.geomspace(_KIRCHHOFF_U_MIN, u_max, n_panels + 1)
    x, w = np.polynomial.legendre.leggauss(_KIRCHHOFF_GL_ORDER)
    lo, hi = edges[:-1, None], edges[1:, None]
    t = (0.5 * (hi - lo) * x + 0.5 * (hi + lo)).ravel()
    weights = (0.5 * (hi - lo) * w).ravel()
    kernel = hankel1(0, t * np.exp(1j * phi)) * t * weights * np.exp(2j * phi)
    t_beta = t ** beta * np.exp(1j * beta * phi)
    q = np.asarray(q, dtype=float).ravel()
    out = np.empty(q.shape)
    # Blocks of q keep the (q, node) matrix to a few MB.
    for start in range(0, q.size, 1024):
        block = q[start:start + 1024, None]
        out[start:start + 1024] = np.real(np.exp(-block * t_beta) @ kernel)
    return out


def _kirchhoff_cross_section(theta_rad, qc, alpha, R90_sq):
    """The Kirchhoff backscattering cross section of a power-law relief:

    ``sigma_kr = |R(90°)|^2 / (8 pi sin^2 theta cos^2 theta) I(q)``,
    ``q = sin^2 theta cos^(-2 alpha) theta q_c``, with ``I`` the integral of
    :func:`_kirchhoff_integral` (Jackson, Winebrenner & Ishimaru 1986, as
    restated in US Patent 6,549,853 B2, Eqs. h.1-h.4; its ``q`` coefficient
    is TR 9407's ``q_c``, Eq. 38). TR 9407 p. IV-27: "The Kirchhoff
    approximation yields an integral for the backscattering cross section …
    which must be integrated numerically or otherwise approximated"; its
    Eq. 37 is that approximation, exact at alpha = 1/2. Where the integrand's
    length scale ``q^(-1/(2 alpha))`` is below ``_KIRCHHOFF_SERIES_SCALE``,
    ``I / cos^2 theta`` is summed from the expansion
    ``I = Σ_n (-1)^n Γ((n+1)/alpha) q^(-(n+1)/alpha) / (2 alpha 4^n n!^2)``
    written in ``Q = q_c sin^2 theta``, which holds at vertical incidence
    (``Γ(1/alpha) q_c^(-1/alpha) / (2 alpha)`` there).
    """
    theta = np.asarray(theta_rad, dtype=float)
    sin2 = np.sin(theta) ** 2
    cos = np.cos(theta)
    big_q = qc * sin2                              # q = big_q / cos^(2 alpha)
    beta = 2.0 * alpha
    out = np.empty(theta.shape)
    series = big_q ** (-1.0 / beta) * cos < _KIRCHHOFF_SERIES_SCALE
    if np.any(series):
        n = np.arange(_KIRCHHOFF_SERIES_TERMS)[:, None]
        coef = ((-1.0) ** n * _gamma((n + 1.0) / alpha)
                / (beta * 4.0 ** n * _gamma(n + 1.0) ** 2))
        bq, c = big_q[series], cos[series]
        out[series] = np.sum(coef * bq ** (-(n + 1.0) / alpha) * c ** (2 * n),
                             axis=0) / sin2[series]
    quad = ~series
    if np.any(quad):
        q = big_q[quad] * cos[quad] ** (-beta)
        out[quad] = _kirchhoff_integral(q, alpha) / (sin2[quad] * cos[quad] ** 2)
    return R90_sq * out / (8.0 * np.pi)


def _interp(x):
    """Eq. 57 with the IV.C.4 clamps (``f = 1`` below -40, ``0`` above 40)."""
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(x))


def apl_uw_bottom_backscatter(grazing_deg, frequency: float,
                              params: BottomParameters, *,
                              water_sound_speed: float = DEFAULT_SOUND_SPEED):
    """Bottom backscattering strength, TR 9407 IV.C (Eqs. 34-66), dB.

    ``S_b = 10 log10(sigma_r + sigma_v)``: interface-roughness scattering
    ``sigma_r`` — the Kirchhoff approximation near vertical (Eqs. 35-40),
    the composite-roughness approximation with shadowing and slope
    averaging elsewhere (Eqs. 41-52), an empirical large-roughness form for
    gravel and rock (Eqs. 53-56), joined by the logistic interpolations of
    Eqs. 57-64 — plus sediment volume scattering ``sigma_v`` (Eqs. 65-66).

    Parameters
    ----------
    grazing_deg : float or array
        Grazing angle from the horizontal, 0-90 degrees. Below 0.001 deg the
        value at 0.001 deg is returned, as IV.C.4 recommends: the strength
        tends to -inf at zero grazing.
    frequency : float
        Acoustic frequency (Hz). The report's band is 10-100 kHz; outside it
        the call warns.
    params : BottomParameters
        The six Table 1 inputs.
    water_sound_speed : float
        Sound speed just above the bottom (m/s), which sets the acoustic
        wavenumber ``k = 2 pi f / c1`` (p. IV-5). The report's Table 3 and
        Figure 2 used 1528 m/s (``TABLE_WATER_SOUND_SPEED``).

    Returns
    -------
    ndarray
        Backscattering strength (dB), the shape of ``grazing_deg``.

    Notes
    -----
    Model uncertainty (IV.C.3): about 3 dB for well-characterised sand and
    silt above 5 deg grazing, 5 and 10 dB when poorly characterised, about
    10 dB for rock and gravel above 15 deg and more below. For soft bottoms
    (``Mz > 3``) the output is most sensitive to ``sigma2``, which is best
    fitted to backscatter data; for harder ones to ``gamma`` and ``w2``.

    **The Kirchhoff term is the integral, not Eq. 37.** TR 9407 (p. IV-27)
    states that the Kirchhoff approximation "yields an integral for the
    backscattering cross section … which must be integrated numerically or
    otherwise approximated", and its Eq. 37 is that approximation, exact
    only at ``gamma = 3`` (``alpha = 1/2``). Here the integral itself
    (Jackson, Winebrenner & Ishimaru 1986) is evaluated, with the report's
    ``C_h^2``, ``q_c`` and ``|R(90°)|^2`` (Eqs. 36, 38) and the report's
    40 deg lower limit for this branch. At the ``gamma = 3.25`` of every
    Table 3 cell (and of ``from_sediment`` / ``from_grain_size``) the
    integral lies 3.6 dB above Eq. 37 near vertical, the level Table 3
    prints; at other ``spectral_exponent`` values it follows the integral,
    with no further assumption.
    """
    theta_deg = _grazing('apl_uw_bottom_backscatter', grazing_deg)
    f = require_positive_finite_scalar(
        frequency, "apl_uw_bottom_backscatter", "frequency", " Hz")
    c1 = require_positive_finite_scalar(
        water_sound_speed, "apl_uw_bottom_backscatter", "water_sound_speed",
        " m/s")
    lo, hi = _FREQUENCY_LIMITS_HZ
    if not lo <= f <= hi:
        warnings.warn(
            f"apl_uw_bottom_backscatter: frequency {f:g} Hz is outside the "
            f"{lo/1e3:g}-{hi/1e3:g} kHz band TR 9407 recommends (IV.A.8); the "
            f"model was fitted there and carries no accuracy statement outside.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    lo, hi = _WATER_SPEED_LIMITS
    if not lo <= c1 <= hi:
        warnings.warn(
            f"apl_uw_bottom_backscatter: water_sound_speed {c1:g} m/s is "
            f"outside the {lo:g}-{hi:g} m/s range TR 9407 recommends (IV.A.8).",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)

    p = params
    theta_deg = np.maximum(theta_deg, _MIN_GRAZING_DEG)
    theta = np.deg2rad(theta_deg)
    rho, nu, delta = p.density_ratio, p.speed_ratio, p.loss_parameter
    gamma_, w2 = p.spectral_exponent, p.spectral_strength
    k = 2.0 * np.pi * f / (c1 * 100.0)          # cm^-1, see module docstring

    R90, _, _ = _rayleigh(np.pi / 2.0, p)
    R90_sq = float(np.abs(R90) ** 2)

    # --- Kirchhoff approximation: the integral of Eqs. 35-38 ------------------
    alpha = gamma_ / 2.0 - 1.0
    ch2 = (2.0 * np.pi * w2 * _gamma(2.0 - alpha) * 2.0 ** (-2.0 * alpha)
           / (_H0_CM ** gamma_ * alpha * (1.0 - alpha) * _gamma(1.0 + alpha)))
    qc = ch2 * 2.0 ** (1.0 - 2.0 * alpha) * k ** (2.0 * (1.0 - alpha))
    # Eq. 39's constant enters the Kirchhoff/composite interpolation below.
    a = (8.0 * alpha ** 2 * _gamma(1.0 / (2.0 * alpha) + 0.5)
         / (_gamma(0.5) * _gamma(1.0 / alpha) * _gamma(1.0 / (2.0 * alpha)))
         ) ** (2.0 * alpha)
    sigma_kr = np.zeros(theta.shape)
    kirchhoff = theta_deg >= _KIRCHHOFF_MIN_DEG
    sigma_kr[kirchhoff] = _kirchhoff_cross_section(theta[kirchhoff], qc, alpha,
                                                   R90_sq)

    # --- composite roughness, Eqs. 41-52 --------------------------------------
    s2 = ((2.0 * np.pi * w2 * _H0_CM ** (-gamma_)) ** (1.0 / alpha)
          / (2.0 * (1.0 - alpha)) * (k ** 2 / alpha) ** ((1.0 - alpha) / alpha))
    s = float(np.sqrt(s2))
    theta_s_deg = s * 180.0 / np.pi                       # Eq. 49
    kappa = (1.0 + 1j * delta) / nu

    def sigma_pr(th):                                     # Eqs. 50-52
        P = np.sqrt(kappa ** 2 - np.cos(th) ** 2 + 0j)
        Y = (((rho - 1.0) ** 2 * np.cos(th) ** 2 + rho ** 2 - kappa ** 2)
             / (rho * np.sin(th) + P) ** 2)
        K = np.sqrt(4.0 * k ** 2 * np.cos(th) ** 2 + (k / 10.0) ** 2)
        W2 = (_H0_CM * K) ** (-gamma_) * w2                # Eq. 7
        return 4.0 * k ** 4 * np.sin(th) ** 4 * np.abs(Y) ** 2 * W2

    shadow = _shadowing(theta, s)
    sigma_cr = shadow * _slope_average(theta_deg, sigma_pr, theta_s_deg)

    # --- large roughness, Eqs. 53-56 -----------------------------------------
    theta_c = (np.degrees(np.arccos(1.0 / nu)) if nu >= 1.001
               else _SLOW_BOTTOM_CRITICAL_DEG)
    m = 0.7263 * s ** (-1.0 / 3.0)
    sigma_1 = (0.04682 * s ** 1.25 * nu ** 3.25
               * ((1.0 - 2.0 / rho) * nu ** (-2.0) + 1.0) ** 2
               / (1.0 + 3.54 * theta_s_deg / theta_c))
    crit = 1.0 + 0.81 * theta_c ** 2 / theta_deg ** 2
    sigma_lr = (sigma_1 * np.sin(np.deg2rad(180.0 / crit)) ** m
                + 0.0260 * R90_sq
                / (s2 * (1.0 + (theta_deg - 90.0) ** 2 / (2.6 * theta_s_deg ** 2)) ** 1.9
                   * crit))

    # --- interpolations, Eqs. 57-64 -------------------------------------------
    c4 = 1000.0 ** (1.0 / (1.0 + alpha)) * (a * qc ** 2) ** (1.0 / alpha)
    cos_kdb = (1.0 / c4 + 4.0) ** (-0.25)
    fx = _interp((np.cos(theta) - cos_kdb) / 0.0125)
    sigma_mr = fx * sigma_kr + (1.0 - fx) * sigma_cr
    fy = _interp((np.degrees(np.arctan(s)) - _THETA_R_DEG) / _DELTA_THETA_DEG)
    sigma_r = fy * sigma_mr + (1.0 - fy) * sigma_lr

    # --- sediment volume scattering, Eqs. 65-66 -------------------------------
    sigma2 = p.volume_parameter

    def sigma_pv(th):
        R, P, _ = _rayleigh(th, p)
        with np.errstate(divide='ignore', invalid='ignore'):
            out = (5.0 * delta * sigma2 * np.abs(1.0 - R ** 2) ** 2 * np.sin(th) ** 2
                   / (nu * np.log(10.0) * np.abs(P) ** 2 * np.imag(P)))
        return np.where(np.isfinite(out), out, 0.0)

    sigma_v = shadow * _slope_average(theta_deg, sigma_pv, theta_s_deg)

    with np.errstate(divide='ignore'):
        return 10.0 * np.log10(sigma_r + sigma_v)
