"""The search space E-jax-port's searches share: 40 pulse powers at fixed times, the DT radius, and the beryllium
thickness, as 42 numbers in [0, 1].

A point `u` maps to a design inside the brief (P-marvel-fusion-hackathon/R-inside-the-brief): the pulse is a table of
42 points, 0 and 15 ns at zero power and 40 points evenly between them, 0.366 ns apart; its powers are `u[:40]` times
330 TW, then scaled by one factor so that the pulse, clipped at 330 TW, carries the case's energy exactly. The DT
radius and the beryllium thickness span the ranges E-pipeline-check drew its designs from. A point whose powers cannot
carry the energy under the clip keeps the largest energy they can, and its design fails `violations`.

    from laser_fusion import searchspace
    design = searchspace.design_of(u, "351nm")
    u0 = searchspace.point_of(design)            # a design's nearest point, its pulse sampled at the fixed times
    starts = searchspace.starts("351nm", 256)    # the baseline first, then uniform draws, the same for every search
"""

import numpy as np

from laser_fusion import brief
from laser_fusion.design import Design, Layer, Pulse
from laser_fusion.materials import MATERIALS

POWERS = 40
TIMES_NS = tuple(float(t) for t in np.linspace(brief.WINDOW_NS[0], brief.WINDOW_NS[1], POWERS + 2))
"""Every point of the pulse table: the window's ends at zero power and 40 points evenly between them."""
DT_RADIUS_CM = (0.06, 0.15)
BE_THICKNESS_CM = (10e-4, 60e-4)
DIMENSIONS = POWERS + 2
NAMES = tuple(f"power_{j:02d}" for j in range(1, POWERS + 1)) + ("dt_radius", "be_thickness")
SEED = 20261201


def _energy_mj(powers_tw: np.ndarray) -> float:
    """The energy of the table's interior powers, zero at both ends, linear between points."""
    full = np.concatenate([[0.0], powers_tw, [0.0]])
    return float(np.sum(np.diff(TIMES_NS) * (full[1:] + full[:-1]) / 2)) * 1e-3


def powers_of(raw_tw: np.ndarray, energy_mj: float) -> np.ndarray:
    """Scale raw powers by one factor so that, clipped at the brief's maximum, they carry the energy.
    Args:
        raw_tw: The 40 interior powers before scaling, at least 0.
        energy_mj: The energy to carry.
    Returns:
        The powers; if no factor reaches the energy under the clip, those that carry the most.
    """
    raw = np.maximum(np.asarray(raw_tw, np.float64), 0.0)
    clipped = lambda factor: np.minimum(factor * raw, brief.MAX_POWER_TW)  # noqa: E731
    if not np.any(raw > 0):
        return np.zeros_like(raw)
    low, high = 0.0, brief.MAX_POWER_TW / raw[raw > 0].min()
    if _energy_mj(clipped(high)) <= energy_mj:
        return clipped(high)
    for _ in range(200):
        middle = (low + high) / 2
        if _energy_mj(clipped(middle)) < energy_mj:
            low = middle
        else:
            high = middle
        if high - low <= 1e-15 * high:
            break
    return clipped(high)


def design_of(u: np.ndarray, case: str) -> Design:
    """The design of a point.
    Args:
        u: 42 numbers in [0, 1]; values outside are clipped into it.
        case: The case, such as 351nm.
    Returns:
        The design; check it with `violations`.
    """
    u = np.clip(np.asarray(u, np.float64), 0.0, 1.0)
    powers = powers_of(u[:POWERS] * brief.MAX_POWER_TW, brief.CASES[case].energy_mj)
    radius = DT_RADIUS_CM[0] + u[POWERS] * (DT_RADIUS_CM[1] - DT_RADIUS_CM[0])
    thickness = BE_THICKNESS_CM[0] + u[POWERS + 1] * (BE_THICKNESS_CM[1] - BE_THICKNESS_CM[0])
    pulse = Pulse(TIMES_NS, (0.0, *(float(p) for p in powers), 0.0))
    return Design(case, float(radius), (Layer("Be", float(thickness), MATERIALS["Be"].solid_density),), pulse)


def point_of(design: Design) -> np.ndarray:
    """A design's nearest point: its pulse sampled at the fixed times, its radius and thickness normalised.
    Args:
        design: A design of one beryllium layer.
    Returns:
        42 numbers in [0, 1]; `design_of` rescales its powers to the case's energy.
    """
    powers = np.interp(TIMES_NS[1:-1], design.pulse.times_ns, design.pulse.powers_tw) / brief.MAX_POWER_TW
    (layer,) = design.ablators
    radius = (design.dt_radius_cm - DT_RADIUS_CM[0]) / (DT_RADIUS_CM[1] - DT_RADIUS_CM[0])
    thickness = (layer.thickness_cm - BE_THICKNESS_CM[0]) / (BE_THICKNESS_CM[1] - BE_THICKNESS_CM[0])
    return np.clip(np.concatenate([powers, [radius, thickness]]), 0.0, 1.0)


def baseline(case: str) -> np.ndarray:
    """E-pipeline-check's baseline design of a case as a point: foot at 10 TW, drive at 300 TW from 8 ns, DT radius
    1 mm, beryllium 25 µm."""
    foot_end, drive_start, fall_ns = 5.0, 8.0, 0.1
    head = Pulse((0.0, 0.2, foot_end, drive_start), (0.0, 10.0, 10.0, 300.0))
    flat = (brief.CASES[case].energy_mj * 1e3 - head.energy_mj() * 1e3 - 300.0 * fall_ns / 2) / 300.0
    pulse = Pulse((*head.times_ns, drive_start + flat, drive_start + flat + fall_ns),
                  (*head.powers_tw, 300.0, 0.0))
    design = Design(case, 0.1, (Layer("Be", 25e-4, MATERIALS["Be"].solid_density),), pulse)
    return point_of(design)


def starts(case: str, count: int, seed: int = SEED) -> np.ndarray:
    """The starts every search of a case uses: the baseline first, then uniform draws.
    Args:
        case: The case.
        count: How many.
        seed: The draws' seed.
    Returns:
        (count, 42) points.
    """
    generator = np.random.default_rng([seed, list(brief.CASES).index(case)])
    return np.concatenate([baseline(case)[None], generator.uniform(0.0, 1.0, (count - 1, DIMENSIONS))])[:count]
