"""A design, a solid DT sphere with ablator layers and a laser pulse, and its check against the brief."""

import math
from dataclasses import dataclass

from laser_fusion import brief
from laser_fusion.materials import DT_ICE_DENSITY, MATERIALS

MAX_PULSE_POINTS = 100
"""MULTI-IFE's pulse table holds at most 100 points."""


@dataclass(frozen=True)
class Layer:
    """An ablator layer outside the DT."""

    material: str
    thickness_cm: float
    density: float
    """Its initial density in g/cm³."""


@dataclass(frozen=True)
class Pulse:
    """The laser power, linear between points, in TW against ns."""

    times_ns: tuple[float, ...]
    powers_tw: tuple[float, ...]

    def energy_mj(self) -> float:
        """The delivered energy, the integral of the linear power history, in MJ."""
        total = sum((t1 - t0) * (p0 + p1) / 2 for t0, t1, p0, p1 in
                    zip(self.times_ns, self.times_ns[1:], self.powers_tw, self.powers_tw[1:]))
        return total * 1e-3  # TW·ns = kJ

    def scaled_to(self, energy_mj: float) -> "Pulse":
        """The same shape carrying the given energy.
        Args:
            energy_mj: The energy to carry, in MJ.
        Returns:
            The pulse with every power scaled by one factor.
        """
        factor = energy_mj / self.energy_mj()
        return Pulse(self.times_ns, tuple(power * factor for power in self.powers_tw))


@dataclass(frozen=True)
class Design:
    """A solid DT sphere of radius `dt_radius_cm`, its ablator layers centre outward, and its pulse, for one case."""

    case: str
    dt_radius_cm: float
    ablators: tuple[Layer, ...]
    pulse: Pulse
    dt_density: float = DT_ICE_DENSITY

    @property
    def outer_radius_cm(self) -> float:
        """The initial outer radius R₀, ablators included, which sets the beam."""
        return self.dt_radius_cm + sum(layer.thickness_cm for layer in self.ablators)


def violations(design: Design, energy_tolerance: float = 1e-3) -> list[str]:
    """Check a design against the brief's ranges and fixed values, P-marvel-fusion-hackathon/R-inside-the-brief.
    Args:
        design: The design.
        energy_tolerance: The relative deviation of the pulse energy from the case's budget still accepted.
    Returns:
        One sentence per violation; none for a valid design.
    """
    found = []
    case = brief.CASES.get(design.case)
    if case is None:
        found.append(f"case {design.case!r} is none of {', '.join(brief.CASES)}")
    if not design.dt_radius_cm > 0 or not design.dt_density > 0:
        found.append("the DT sphere needs a positive radius and density")
    for index, layer in enumerate(design.ablators, 1):
        if layer.material in brief.FORBIDDEN_MATERIALS or layer.material not in MATERIALS:
            found.append(f"layer {index}'s material {layer.material!r} is forbidden or has no tables")
        elif layer.material == "DT":
            found.append(f"layer {index} is DT; the DT is one solid sphere at the centre")
        if not layer.thickness_cm > 0 or not layer.density > 0:
            found.append(f"layer {index} needs a positive thickness and density")

    times, powers = design.pulse.times_ns, design.pulse.powers_tw
    if len(times) != len(powers) or not 2 <= len(times) <= MAX_PULSE_POINTS:
        found.append(f"the pulse needs 2 to {MAX_PULSE_POINTS} points, as many times as powers")
        return found
    if powers[0] != 0 or powers[-1] != 0:
        found.append("the pulse starts and ends at P = 0")
    if min(times) < brief.WINDOW_NS[0] or max(times) > brief.WINDOW_NS[1]:
        found.append(f"the pulse lies outside {brief.WINDOW_NS[0]}–{brief.WINDOW_NS[1]} ns")
    if any(t1 - t0 < brief.MIN_SPACING_NS - 1e-9 for t0, t1 in zip(times, times[1:])):
        found.append(f"pulse points lie closer than {brief.MIN_SPACING_NS} ns or out of order")
    if any(not 0 <= power <= brief.MAX_POWER_TW for power in powers):
        found.append(f"the power leaves 0–{brief.MAX_POWER_TW} TW")
    if case is not None and not math.isclose(design.pulse.energy_mj(), case.energy_mj, rel_tol=energy_tolerance):
        found.append(f"the pulse carries {design.pulse.energy_mj():.4f} MJ, not the case's {case.energy_mj} MJ")
    return found
