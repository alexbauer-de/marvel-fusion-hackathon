"""The hackathon brief's cases and fixed settings, as P-marvel-fusion-hackathon/pages/challenge states them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    """One of the three wavelength cases, named as the registry P-marvel-fusion-hackathon/registries/cases names it."""

    name: str
    wavelength_nm: float
    energy_mj: float
    """The delivered laser energy the case allows, in MJ."""

    @property
    def wavelength_cm(self) -> float:
        """The wavelength in cm, as MULTI-IFE's `wl` takes it."""
        return self.wavelength_nm * 1e-7

    @property
    def critical_density(self) -> float:
        """The critical electron density in cm⁻³, n_c = 1.115e21 / λ², λ in µm."""
        return 1.115e21 / (self.wavelength_nm / 1000.0) ** 2


CASES = {case.name: case for case in (Case("351nm", 351.0, 1.0), Case("527nm", 527.0, 1.5),
                                      Case("1053nm", 1053.0, 2.0))}

MAX_POWER_TW = 330.0
WINDOW_NS = (0.0, 15.0)
MIN_SPACING_NS = 0.1
END_TIME_S = 100e-9

RAYS = 100
BEAM_EXPONENT = 8.0
FWHM_PER_RADIUS = 1.78
"""The beam's fwhm over the target's initial outer radius R₀."""
RMAX_PER_RADIUS = 3.55

FIXED_PARAMETERS = {
    "igeo": 3,      # spherical
    "flf": 0.06,    # Spitzer–Härm flux limiter
    "model": 0,     # classical electron collisions
    "zmin": 0.1,
    "iradia": 1,    # multigroup radiation diffusion
    "ileft": 1,     # symmetric centre
    "iright": 0,    # free outer boundary
    "alphal": 0.0,  # no radiation bath: nothing reflected or coupled in at either boundary
    "alphar": 0.0,
    "betal": 0.0,
    "betar": 0.0,
}

FORBIDDEN_MATERIALS = frozenset({"CH", "HDC"})

SCORING_DT_CELLS = 400
SCORING_ABLATOR_CELL_CM = 0.15e-4
