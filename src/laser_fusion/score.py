"""The volume-averaged ρR the brief scores, P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np

FOUR_THIRDS_PI = 4.0 / 3.0 * np.pi


@dataclass(frozen=True)
class Score:
    """The best volume-averaged ρR found, and where and when."""

    rhor: float
    """3 M(R) / (4π R²), in g/cm²."""
    radius_cm: float
    mass_fraction: float
    """M(R) over the whole DT mass."""
    time_s: float = float("nan")


def volume_averaged_rhor(x: np.ndarray, rho: np.ndarray, dt_cells: int, *, interfaces_only: bool = False) -> Score:
    """Maximise 3 M(R) / (4π R²) over every R up to the DT's radius that holds at least half the DT mass.

    A cell has one density, so inside it M(R)/R² falls and then rises: the maximum lies on an interface or at R½, the
    radius holding exactly half the mass, which is found inside its cell.
    Args:
        x: The interface radii from the centre outward, in cm, one more than the cells.
        rho: The cell densities, in g/cm³.
        dt_cells: How many cells, from the centre, are DT.
        interfaces_only: Read ρR only on interfaces, as a scorer that ignores R½ would, at most the exact value.
    Returns:
        The best ρR and the radius and mass fraction it is reached at.
    """
    x = np.asarray(x, dtype=np.float64)[:dt_cells + 1]
    rho = np.asarray(rho, dtype=np.float64)[:dt_cells]
    mass = np.cumsum(rho * FOUR_THIRDS_PI * (x[1:] ** 3 - x[:-1] ** 3))
    half = mass[-1] / 2
    first = int(np.searchsorted(mass, half))  # the cell holding R½
    radii, masses = x[first + 1:], mass[first:]
    if not interfaces_only:
        below = mass[first - 1] if first > 0 else 0.0
        r_half = np.cbrt(x[first] ** 3 + (half - below) / (FOUR_THIRDS_PI * rho[first]))
        radii, masses = np.concatenate([[r_half], radii]), np.concatenate([[half], masses])
    values = 3 * masses / (4 * np.pi * radii ** 2)
    best = int(np.argmax(values))
    return Score(float(values[best]), float(radii[best]), float(masses[best] / mass[-1]))


def best_over_time(records: Iterable[dict[str, np.ndarray]], dt_cells: int, *, interfaces_only: bool = False) -> Score:
    """Maximise the volume-averaged ρR over a run's records.
    Args:
        records: The run's records, each with `TIME`, the interface radii `X`, and the cell densities `R`.
        dt_cells: How many cells, from the centre, are DT.
        interfaces_only: As for `volume_averaged_rhor`.
    Returns:
        The best ρR over all records, with its time.
    """
    best = Score(-np.inf, np.nan, np.nan)
    for record in records:
        score = volume_averaged_rhor(record["X"], record["R"], dt_cells, interfaces_only=interfaces_only)
        if score.rhor > best.rhor:
            best = Score(score.rhor, score.radius_cm, score.mass_fraction, float(record["TIME"][0]))
    return best


def line_rhor(x: np.ndarray, rho: np.ndarray, dt_cells: int) -> float:
    """∫ρ dr over the DT, as MULTI-IFE's `RHORDT` sums it: each DT cell's density times its width.
    Args:
        x: The interface radii from the centre outward, in cm.
        rho: The cell densities, in g/cm³.
        dt_cells: How many cells, from the centre, are DT.
    Returns:
        The line integral, in g/cm².
    """
    x = np.asarray(x, dtype=np.float64)[:dt_cells + 1]
    rho = np.asarray(rho, dtype=np.float64)[:dt_cells]
    return float(np.sum(rho * np.diff(x)))
