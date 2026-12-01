import numpy as np
import pytest

from laser_fusion.score import FOUR_THIRDS_PI, best_over_time, line_rhor, volume_averaged_rhor


def test_uniform_sphere_scores_rho_times_radius():
    x = np.linspace(0.0, 0.1, 401)
    score = volume_averaged_rhor(x, np.full(400, 300.0), 400)
    assert score.rhor == pytest.approx(30.0, rel=1e-12)
    assert score.radius_cm == pytest.approx(0.1)
    assert score.mass_fraction == pytest.approx(1.0)


def _brute_force(x, rho, samples=200_001):
    """Sample R densely between the half-mass radius and the DT's edge, with M(R) exact inside each cell."""
    mass = np.concatenate([[0.0], np.cumsum(rho * FOUR_THIRDS_PI * (x[1:] ** 3 - x[:-1] ** 3))])
    radii = np.linspace(x[0], x[-1], samples)[1:]
    cell = np.clip(np.searchsorted(x, radii) - 1, 0, len(rho) - 1)
    enclosed = mass[cell] + rho[cell] * FOUR_THIRDS_PI * (radii ** 3 - x[cell] ** 3)
    allowed = enclosed >= mass[-1] / 2
    return np.max(3 * enclosed[allowed] / (4 * np.pi * radii[allowed] ** 2))


@pytest.mark.parametrize("seed", range(20))
def test_exact_score_matches_dense_sampling_of_the_radius(seed):
    rng = np.random.default_rng(seed)
    cells = int(rng.integers(3, 40))
    x = np.concatenate([[0.0], np.cumsum(rng.uniform(0.1, 1.0, cells))]) * 1e-2
    rho = np.exp(rng.normal(3.0, 1.5, cells))
    exact = volume_averaged_rhor(x, rho, cells).rhor
    sampled = _brute_force(x, rho)
    assert sampled <= exact * (1 + 1e-12)
    assert sampled == pytest.approx(exact, rel=1e-4)
    assert volume_averaged_rhor(x, rho, cells, interfaces_only=True).rhor <= exact * (1 + 1e-12)


def test_a_dense_core_in_thin_gas_peaks_at_the_half_mass_radius_inside_its_cell():
    # The core holds 40 % of the mass, the thin cell around it 60 %: M(R)/R² falls through that cell, so the best
    # radius is the one holding exactly half, inside the cell, which a scorer reading interfaces misses.
    x = np.array([0.0, 0.05, 1.0])
    rho = np.array([3200.0, 0.6])
    exact, interfaces = volume_averaged_rhor(x, rho, 2), volume_averaged_rhor(x, rho, 2, interfaces_only=True)
    assert 0.05 < exact.radius_cm < 1.0
    assert exact.mass_fraction == pytest.approx(0.5)
    assert exact.rhor > interfaces.rhor


def test_cells_beyond_the_dt_are_ignored():
    x = np.linspace(0.0, 0.1, 11)
    rho = np.full(10, 50.0)
    with_ablator = volume_averaged_rhor(np.append(x, [0.11, 0.12]), np.append(rho, [1e4, 1e4]), 10)
    alone = volume_averaged_rhor(x, rho, 10)
    assert (with_ablator.rhor, with_ablator.radius_cm) == (alone.rhor, alone.radius_cm)


def test_best_over_time_keeps_the_highest_record_and_its_time():
    x = np.linspace(0.0, 0.1, 5)
    records = [{"TIME": np.array([t]), "X": x * scale, "R": np.full(4, 10.0 / scale ** 3)}
               for t, scale in ((1e-9, 1.0), (2e-9, 0.5), (3e-9, 0.8))]
    best = best_over_time(records, 4)
    assert best.time_s == 2e-9
    assert best.rhor == pytest.approx(10.0 / 0.5 ** 3 * 0.05)


def test_line_rhor_sums_each_dt_cells_density_times_its_width():
    x = np.array([0.0, 0.01, 0.03, 0.06, 0.1])
    rho = np.array([100.0, 50.0, 10.0, 1.85])
    assert line_rhor(x, rho, 3) == pytest.approx(100 * 0.01 + 50 * 0.02 + 10 * 0.03)
