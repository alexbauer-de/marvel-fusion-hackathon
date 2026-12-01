"""Design families a search varies, each a map from the unit cube to designs, and one candidate's evaluation on
MULTI-IFE, stopped early once the compression is over.

A family names its parameters with their ranges, linear or logarithmic; a search moves in the unit cube, so that one
spread suits every parameter. Every pulse starts and ends at zero power and carries its case's energy exactly: its
shape is scaled by the one factor that delivers that energy, with every power clipped at the brief's 330 TW, so that
the energy a clipped peak loses moves into the rest of the drive.
"""

import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from laser_fusion import brief, multi
from laser_fusion.deck import SCORING, Zoning, tables_of, write_deck
from laser_fusion.design import Design, Layer, Pulse, violations
from laser_fusion.materials import MATERIALS
from laser_fusion.multi import HistoryFollower
from laser_fusion.score import volume_averaged_rhor

SEARCH_ZONING = Zoning(100, 0.6e-4)
"""A quarter of the scoring cells, which E-pipeline-check found to rank designs as the scoring cells do."""
MAX_STEP_S = 10e-12
"""The longest time step, at which the delivered energy MULTI-IFE reports matches the pulse's (E-pipeline-check)."""
OUTPUT_INTERVAL_S = 0.02e-9
FREE_KNOTS = 12
"""The free pulse's points, its first and last at zero power."""
RISE_NS = 0.1
POLL_S = 0.25


@dataclass(frozen=True)
class Parameter:
    """One coordinate of a family, its range, and whether it is searched on a log scale."""

    name: str
    unit: str
    low: float
    high: float
    log: bool = False

    def value(self, u: float) -> float:
        """Map a unit coordinate, clipped to [0, 1], into the range."""
        u = min(1.0, max(0.0, float(u)))
        if self.log:
            return math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        return self.low + u * (self.high - self.low)

    def unit_of(self, value: float) -> float:
        """Map a value into the unit coordinate, clipped to [0, 1]."""
        if self.log:
            u = (math.log(value) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        else:
            u = (value - self.low) / (self.high - self.low)
        return min(1.0, max(0.0, u))


GEOMETRY = (Parameter("dt_radius", "cm", 0.02, 0.2, log=True), Parameter("be_thickness", "cm", 3e-4, 150e-4, log=True))
TUNGSTEN = Parameter("w_thickness", "cm", 0.1e-4, 3e-4, log=True)
FREE_PULSE = (Parameter("duration", "ns", 3.0, 14.5), Parameter("knot_warp", "1", 0.4, 1.6),
              *(Parameter(f"log_power_{k}", "1", -2.5, 0.0) for k in range(1, FREE_KNOTS - 1)))
"""The free pulse: its duration, the exponent that places knot k at duration × (k/11)^warp, and the log10 of each inner
knot's power relative to the others, before the pulse is scaled to the case's energy."""
KIDDER_PULSE = (Parameter("picket_over_foot", "1", 1.0, 30.0, log=True), Parameter("picket_width", "ns", 0.1, 1.0),
                Parameter("foot_end", "ns", 1.0, 10.0), Parameter("ramp_to_tc", "ns", 1.0, 8.0),
                Parameter("ramp_exponent", "1", 1.0, 3.75), Parameter("cutoff_fraction", "1", 0.5, 0.995),
                Parameter("hold", "ns", 0.0, 4.0))
"""The Kidder pulse: a picket over the foot, the foot until its end, then P ∝ (1 − t²/t_c²)^(−a) from the foot's end
toward t_c = foot end + ramp_to_tc, cut at the given fraction of the way to t_c, held there for `hold`, then off."""
PICKETS_PULSE = (*(Parameter(f"log_picket_{k}", "1", -2.0, 0.0) for k in range(1, 4)),
                 Parameter("picket_width", "ns", 0.1, 0.6), Parameter("picket_spacing", "ns", 0.3, 2.0),
                 Parameter("log_foot", "1", -3.0, -1.0), Parameter("foot_end", "ns", 2.0, 12.0),
                 Parameter("ramp", "ns", 0.5, 4.0), Parameter("hold", "ns", 0.3, 4.0))
"""Three pickets, each a log10 power relative to the drive's, of one width and starting `picket_spacing` apart; then a
foot until `foot_end`, a linear ramp to the drive, and the drive held for `hold`."""
DOUBLE_PULSE = (Parameter("log_first", "1", -2.0, 0.0), Parameter("first_rise", "ns", 0.1, 2.0),
                Parameter("first_length", "ns", 0.3, 5.0), Parameter("gap", "ns", 0.2, 6.0),
                Parameter("second_rise", "ns", 0.1, 3.0), Parameter("second_length", "ns", 0.3, 5.0))
"""Two pulses with a gap of zero power between them: the first's log10 power relative to the second's, each with its
linear rise and its length at full power, each falling to zero in 0.1 ns."""
PULSES = {"free": FREE_PULSE, "kidder": KIDDER_PULSE, "pickets": PICKETS_PULSE, "double": DOUBLE_PULSE}


@dataclass(frozen=True)
class Family:
    """A family of designs: an ablator, optionally a tungsten shield inside it, and a pulse shape."""

    name: str
    tungsten: bool
    pulse: str
    """One of `PULSES`: `free`, `kidder`, `pickets`, or `double`."""
    ablator: str = "Be"

    @property
    def thickness(self) -> str:
        """The ablator thickness's parameter name, `be_thickness` for beryllium."""
        return f"{self.ablator.lower()}_thickness"

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        geometry = (GEOMETRY[0], Parameter(self.thickness, "cm", 3e-4, 150e-4, log=True))
        return (*geometry, *((TUNGSTEN,) if self.tungsten else ()), *PULSES[self.pulse])

    def values(self, u: np.ndarray) -> dict[str, float]:
        """The physical values of a unit vector, by parameter name."""
        return {parameter.name: parameter.value(x) for parameter, x in zip(self.parameters, u)}

    def design(self, case: str, u: np.ndarray) -> Design:
        """Make the design a unit vector stands for.
        Args:
            case: The case's name, such as 351nm.
            u: The unit vector, one coordinate per parameter.
        Returns:
            The design, its pulse carrying the case's energy where 330 TW allows; check it with `violations`.
        """
        values = self.values(u)
        layers = []
        if self.tungsten:
            layers.append(Layer("W", values["w_thickness"], MATERIALS["W"].solid_density))
        layers.append(Layer(self.ablator, values[self.thickness], MATERIALS[self.ablator].solid_density))
        times, shape = SHAPES[self.pulse](values)
        return Design(case, values["dt_radius"], tuple(layers), carry(times, shape, brief.CASES[case].energy_mj))

    def unit_of(self, values: dict[str, float]) -> np.ndarray:
        """The unit vector of physical values, such as a start's."""
        return np.array([parameter.unit_of(values[parameter.name]) for parameter in self.parameters])


FAMILIES = {family.name: family for family in (
    Family("free-be", False, "free"), Family("free-be-w", True, "free"), Family("kidder-be", False, "kidder"),
    Family("free-al", False, "free", "Al"), Family("free-si", False, "free", "Si"),
    Family("pickets-be", False, "pickets"), Family("double-be", False, "double"))}
"""The families by name; the first three are those of plan version 1, unchanged since."""


def free_shape(values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """The free pulse's times and relative powers, its points kept 0.1 ns apart inside the window."""
    k = np.arange(FREE_KNOTS) / (FREE_KNOTS - 1)
    times = values["duration"] * k ** values["knot_warp"]
    powers = np.array([0.0, *(10 ** values[f"log_power_{i}"] for i in range(1, FREE_KNOTS - 1)), 0.0])
    return _spaced(times), powers


def kidder_shape(values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """The Kidder pulse's times and relative powers, the foot at 1, the ramp sampled densest toward its cut-off."""
    picket = values["picket_over_foot"]
    picket_end = RISE_NS + values["picket_width"]
    foot_end = max(values["foot_end"], picket_end + 2 * RISE_NS + 0.1)
    t_c = foot_end + values["ramp_to_tc"]
    cutoff = foot_end + values["cutoff_fraction"] * (t_c - foot_end)
    times = [0.0, RISE_NS, picket_end, picket_end + RISE_NS, foot_end]
    powers = [0.0, picket, picket, 1.0, 1.0]
    samples = min(40, max(2, int((cutoff - foot_end) / 0.1)))
    gaps = (t_c - foot_end) * ((t_c - cutoff) / (t_c - foot_end)) ** (np.arange(1, samples + 1) / samples)
    base = 1.0 - (foot_end / t_c) ** 2
    for t in t_c - gaps:
        if t - times[-1] >= 0.1:
            times.append(float(t))
            powers.append(float((base / (1.0 - (t / t_c) ** 2)) ** values["ramp_exponent"]))
    if values["hold"] >= 0.1:
        times.append(times[-1] + values["hold"])
        powers.append(powers[-1])
    times.append(times[-1] + RISE_NS)
    powers.append(0.0)
    return _spaced(np.array(times)), np.array(powers)


def pickets_shape(values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """The picket train's times and relative powers, the drive at 1."""
    width = values["picket_width"]
    spacing = max(values["picket_spacing"], width + 3 * RISE_NS)
    times, powers = [0.0], [0.0]
    foot = 10 ** values["log_foot"]
    for k in range(1, 4):
        start = (k - 1) * spacing
        power = 10 ** values[f"log_picket_{k}"]
        if k > 1:
            times.append(start)
            powers.append(foot)
        times += [start + RISE_NS, start + RISE_NS + width, start + 2 * RISE_NS + width]
        powers += [power, power, foot]
    foot_end = max(values["foot_end"], times[-1] + RISE_NS)
    drive = foot_end + values["ramp"]
    times += [foot_end, drive, drive + values["hold"], drive + values["hold"] + RISE_NS]
    powers += [foot, 1.0, 1.0, 0.0]
    return _spaced(np.array(times)), np.array(powers)


def double_shape(values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """The double pulse's times and relative powers, the second pulse at 1."""
    first = 10 ** values["log_first"]
    t1 = values["first_rise"]
    t2 = t1 + values["first_length"]
    t3 = t2 + RISE_NS
    t4 = t3 + values["gap"]
    t5 = t4 + values["second_rise"]
    t6 = t5 + values["second_length"]
    return _spaced(np.array([0.0, t1, t2, t3, t4, t5, t6, t6 + RISE_NS])), np.array(
        [0.0, first, first, 0.0, 0.0, 1.0, 1.0, 0.0])


SHAPES = {"free": free_shape, "kidder": kidder_shape, "pickets": pickets_shape, "double": double_shape}


def _spaced(times: np.ndarray) -> np.ndarray:
    """Keep points at least 0.1 ns apart, pushing later ones on, and squeeze them into the window should they leave it."""
    times = np.array(times, dtype=np.float64)
    for index in range(1, len(times)):
        times[index] = max(times[index], times[index - 1] + brief.MIN_SPACING_NS + 1e-6)
    if times[-1] > brief.WINDOW_NS[1]:
        times = times * (brief.WINDOW_NS[1] / times[-1])
    return np.round(times, 6)


def carry(times: np.ndarray, shape: np.ndarray, energy_mj: float) -> Pulse:
    """Scale a pulse shape to carry an energy, every power clipped at 330 TW.
    Args:
        times: The points' times, in ns.
        shape: The relative powers, zero at both ends.
        energy_mj: The energy to carry, in MJ.
    Returns:
        The pulse; where even 330 TW throughout cannot carry the energy, the most it can, which the check refuses.
    """
    def energy(scale: float) -> float:
        return Pulse(tuple(times), tuple(np.minimum(scale * shape, brief.MAX_POWER_TW))).energy_mj()

    low, high = 0.0, brief.MAX_POWER_TW / max(float(shape.max()), 1e-12)
    while energy(high) < energy_mj and high < 1e12:
        high *= 4
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if energy(middle) < energy_mj else (low, middle)
    powers = np.minimum(high * shape, brief.MAX_POWER_TW)
    powers[0] = powers[-1] = 0.0
    return Pulse(tuple(float(t) for t in times), tuple(float(p) for p in powers))


def peak_intensity(design: Design) -> float:
    """The pulse's peak power over the initial target's surface, in W/cm²."""
    return max(design.pulse.powers_tw) * 1e12 / (4 * math.pi * design.outer_radius_cm ** 2)


def i_lambda_squared(design: Design) -> float:
    """The peak intensity times the wavelength squared, in W µm²/cm²."""
    return peak_intensity(design) * (brief.CASES[design.case].wavelength_nm / 1000.0) ** 2


@dataclass(frozen=True)
class Settings:
    """How a candidate runs: its build, cells, and whether it stops once compression is over."""

    build: str = multi.SEARCH_BUILD
    zoning: Zoning = SEARCH_ZONING
    early_stop: bool = True
    end_time_s: float = brief.END_TIME_S
    timeout_s: float = 900.0
    keep_directory: Path | None = None
    """Where to keep the run's input and printed output; None keeps nothing."""
    energy_budget: bool = True
    """Refuse a design whose pulse misses its case's energy; False runs it anyway, as an energy scan must, while every
    other check of the brief still refuses."""


RESCORE = Settings(build="standard", zoning=SCORING, early_stop=False, timeout_s=1800.0)
"""A rescore: the standard build on the scoring cells to the brief's end, the only value a claim may use."""


def evaluate(design: Design, settings: Settings = Settings()) -> dict:
    """Run a design and read its best volume-averaged ρR.

    With `early_stop`, the run is stopped once the laser is off, the ρR has fallen below half its best, and at least
    1 ns has passed since that best: the compression is then over, and the rest of the run only follows the burnt-out
    target expanding.
    Args:
        design: The design; a design the brief's check refuses is not run and scores zero.
        settings: The build, cells, and stopping.
    Returns:
        Its ρR and where and when it was reached, whether it ran as far as it had to, its peak Iλ², its convergence
        ratio, the CPU-free wall time, and the brief's violations.
    """
    found = [found for found in violations(design) if settings.energy_budget or "not the case's" not in found]
    result = {"rhor": 0.0, "rhor_time_ns": None, "rhor_radius_cm": None, "rhor_mass_fraction": None,
              "convergence": None, "i_lambda_squared": i_lambda_squared(design),
              "peak_intensity": peak_intensity(design), "violations": found, "completed": False, "stopped_early": False,
              "wall_s": 0.0, "t_end_ns": 0.0, "ended": ""}
    if found:
        result["ended"] = "refused by the brief's check"
        return result
    installation = multi.Installation(multi.DEFAULT_HOME / "MULTI-IFE-2015", settings.build)
    if not installation.executable.exists():
        installation = multi.install(build=settings.build)
    deck = write_deck(design, settings.zoning, OUTPUT_INTERVAL_S, settings.end_time_s, MAX_STEP_S)
    directory = Path(tempfile.mkdtemp(prefix="cand-", dir=os.environ.get("LASER_FUSION_SCRATCH")))
    started = time.monotonic()
    laser_off_ns = design.pulse.times_ns[-1]
    best = None
    last_time_s = 0.0
    try:
        process = multi.start(installation, deck, tables_of(design), directory)
        follower = HistoryFollower(directory / "fort.10")
        stop = False
        while True:
            running = process.poll() is None
            for record in follower.poll():
                time_s = float(record["TIME"][0])
                last_time_s = time_s
                if not (np.all(np.isfinite(record["X"])) and np.all(np.isfinite(record["R"]))):
                    continue
                score = volume_averaged_rhor(record["X"], record["R"], settings.zoning.dt_cells)
                if best is None or score.rhor > best[0].rhor:
                    best = (score, time_s)
                if (settings.early_stop and time_s * 1e9 > laser_off_ns and score.rhor < 0.5 * best[0].rhor
                        and time_s - best[1] > 1e-9):
                    stop = True
            if stop or not running:
                break
            if time.monotonic() - started > settings.timeout_s:
                result["ended"] = f"stopped after {settings.timeout_s:.0f} s"
                break
            time.sleep(POLL_S)
        if process.poll() is None:
            process.kill()
            process.wait()
        stdout = (directory / "stdout.txt").read_text(encoding="utf-8", errors="replace")
        terminated = "normal program termination" in stdout
        result["stopped_early"] = stop
        result["completed"] = stop or (terminated and process.returncode == 0)
        if not result["ended"]:
            result["ended"] = ("stopped once compression was over" if stop else
                               "normal program termination" if terminated else stdout[-500:])
        if settings.keep_directory is not None:
            settings.keep_directory.mkdir(parents=True, exist_ok=True)
            for name in ("fort.12", "stdout.txt"):
                if (directory / name).exists():
                    shutil.copyfile(directory / name, settings.keep_directory / name)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    result["wall_s"] = time.monotonic() - started
    result["t_end_ns"] = last_time_s * 1e9
    if best is not None and result["completed"]:
        score, time_s = best
        result |= {"rhor": score.rhor, "rhor_time_ns": time_s * 1e9, "rhor_radius_cm": score.radius_cm,
                   "rhor_mass_fraction": score.mass_fraction, "convergence": design.dt_radius_cm / score.radius_cm}
    return result


def describe(design: Design) -> dict:
    """A design as plain data, enough to write its input again."""
    return {"case": design.case, "dt_radius_cm": design.dt_radius_cm, "dt_density": design.dt_density,
            "ablators": [{"material": layer.material, "thickness_cm": layer.thickness_cm, "density": layer.density}
                         for layer in design.ablators],
            "pulse": {"times_ns": list(design.pulse.times_ns), "powers_tw": list(design.pulse.powers_tw)}}


def design_of(described: dict) -> Design:
    """The design `describe` wrote."""
    return Design(described["case"], described["dt_radius_cm"],
                  tuple(Layer(layer["material"], layer["thickness_cm"], layer["density"])
                        for layer in described["ablators"]),
                  Pulse(tuple(described["pulse"]["times_ns"]), tuple(described["pulse"]["powers_tw"])),
                  described["dt_density"])
