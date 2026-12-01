"""Run one simulation of E-pipeline-check as one Breadcrumbs run, named by its label in `designs.specs()`.

The run opens before MULTI-IFE starts and follows its time history as it is written: at every record it records ρR
with its radius, mass fraction, and best so far, our ∫ρ dr beside the code's own, and the laser's energies, and
reports progress in simulated nanoseconds. Once the code ends it records the printed energy balance, the CPU time, and
for a design the candidate and its evaluation, then keeps the input, the printed output, the cells' profiles every
0.1 ns, and the whole history, compressed, as artifacts.

    uv run python experiments/E-pipeline-check/run_one.py z100-351nm-d2 --lean
    uv run python experiments/E-pipeline-check/run_one.py 2015CPC --smoke 1e-10
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import breadcrumbs as bc
import numpy as np
import psutil

from designs import (DRAWN_RANGES, EXPERIMENT, MAX_STEP_S, OUTPUT_INTERVAL_S, PROFILE_INTERVAL_S, SAMPLE_INTERVAL_S,
                     ZONINGS, Spec, find, input_of)
from laser_fusion import brief, multi
from laser_fusion.design import violations
from laser_fusion.multi import HistoryFollower, read_energies
from laser_fusion.score import line_rhor, volume_averaged_rhor

RUNS = Path(__file__).resolve().parents[2] / ".local" / "runs" / "E-pipeline-check"
"""Each run's working directory, ignored by Git and outside what the recorder captures."""
ERG_PER_KJ = 1e10
ERG_PER_S_PER_TW = 1e19
POLL_S = 2.0
TIMEOUT_S = 4 * 3600.0
"""A run still going after four hours is stopped; the plan expects at most half an hour."""
ENERGIES = ("enie0", "enii0", "enia0", "enki0", "enie", "enii", "enia", "enki", "delas", "derad", "defus",
            "radoutl", "radinl", "radoutr", "radinr", "laser", "alphas", "fusion", "neutrons")
"""The energies of the printed balance, in erg; `itry`, `istep`, and the relative `error` are not energies."""
PROFILES = {"X": "radius_cm", "R": "density", "TE": "electron_temperature_ev", "TI": "ion_temperature_ev",
            "PT": "pressure"}
"""The cells' quantities kept every 0.1 ns, as `fort.10` labels them and as `profiles.npz` names them."""

UNITS = {"t_ns": "ns", "rhor.avg": "g/cm2", "rhor.best": "g/cm2", "rhor.radius_um": "um", "rhor.mass_fraction": "1",
         "rhor.line": "g/cm2", "rhor.code": "g/cm2", "laser.incident_kj": "kJ", "laser.absorbed_kj": "kJ",
         "laser.reflected": "1", "laser.transmitted": "1", "laser.power_tw": "TW"}


def main() -> None:
    """Run the labelled simulation, recorded."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("label", help="the run's label, such as 2015IND or z100-351nm-d2")
    parser.add_argument("--smoke", type=float, metavar="END_S",
                        help="a smoke run ending at this simulated time, recorded under the experiment but no stage")
    parser.add_argument("--max-step", type=float, metavar="S",
                        help="a smoke run's longest time step, instead of the experiment's")
    parser.add_argument("--lean", action="store_true",
                        help="keep no full history, and record per-record metrics but ρR and time every 0.1 ns only")
    parser.add_argument("--small", action="store_true",
                        help="lean, and keep no profiles either: only metrics, the input, and the printed output")
    arguments = parser.parse_args()
    spec = find(arguments.label)
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    if arguments.max_step is not None and arguments.smoke is None:
        parser.error("--max-step changes a smoke run only")
    if arguments.smoke is None:
        os.environ["BC_STAGE"], os.environ["BC_ARM"] = spec.stage, spec.arm
    else:
        os.environ.pop("BC_STAGE", None), os.environ.pop("BC_ARM", None)
    suffix = "" if arguments.max_step is None else f"-step{arguments.max_step:g}"
    directory = RUNS / ("smoke" if arguments.smoke is not None else spec.stage) / (spec.label + suffix)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    run(spec, directory, arguments.smoke, arguments.max_step, arguments.lean or arguments.small, arguments.small)


def run(spec: Spec, directory: Path, end_time_s: float | None, max_step_s: float | None = None,
        lean: bool = False, small: bool = False) -> None:
    """Run and record one simulation.
    Args:
        spec: The run.
        directory: Its working directory, empty.
        end_time_s: An earlier end for a smoke run, or None.
        max_step_s: A smoke run's longest time step, or None for the experiment's.
        lean: Keep no full history, and record the per-record metrics but ρR and time every 0.1 ns only.
        small: Lean, and keep no profiles either (D-rerun-on-cluster).
    """
    installation = multi.install()
    step = MAX_STEP_S if max_step_s is None else max_step_s
    given = input_of(spec, installation, end_time_s, step)
    method = {"name": "multi-ife", "experiment": EXPERIMENT, **spec.describe(), "smoke": end_time_s is not None,
              "end_time_s": given.end_time_s, "dt_cells": given.dt_cells,
              "output_interval_s": None if spec.example else OUTPUT_INTERVAL_S,
              "max_step_s": None if spec.example else step, "lean": lean, "small": small,
              "executable_sha256": hashlib.sha256(installation.executable.read_bytes()).hexdigest(),
              "compiler": _compiler_version()}
    with bc.run(project="laser-fusion", method=method, total=given.end_time_s * 1e9, unit="ns simulated") as record:
        print(f"{spec.label}: {spec.stage}/{spec.arm} in {directory}", flush=True)
        candidate = None
        if spec.design is not None:
            record.set_topology(_topology())
            record.set_problem(_problem(spec, given.end_time_s, step))
            shape = spec.shape
            candidate = record.candidates([[shape.dt_radius_cm, shape.be_thickness_cm, shape.foot_tw,
                                            shape.drive_start_ns]])
        summary = _simulate(record, spec, given, installation, directory, lean, keep_profiles=not small)
        if candidate is not None and summary.get("rhor") is not None:
            # a design whose state turned non-finite before its first record gives no ρR, and no evaluation
            evaluations = record.evaluations(candidate, [{key: summary[key] for key in (
                "rhor", "rhor_time_ns", "rhor_radius_um", "rhor_mass_fraction", "completed")}])
            record.metrics({"rhor": [summary["rhor"]], "is_feasible": [not summary["violations"]]},
                           evaluations=evaluations, objective=record.objective_id)
        _keep(record, directory, summary, keep_history=not lean)
        if not summary["completed"]:
            raise RuntimeError(f"{spec.label} did not run to its end: {summary['ended']}")
    print(f"{spec.label}: done, best ρR {summary.get('rhor')} g/cm², {summary['cpu_s']:.0f} s CPU", flush=True)


def _simulate(record, spec: Spec, given, installation, directory: Path, lean: bool, keep_profiles: bool = True) -> dict:
    """Run MULTI-IFE, recording its records as they are written.
    Returns:
        The run's summary: completion, best ρR, energies, CPU time, and sizes.
    """
    before = os.times()
    started = time.monotonic()
    process = multi.start(installation, given.deck, given.tables, directory)
    watched = psutil.Process(process.pid)
    follower = HistoryFollower(directory / "fort.10")
    state = _State(given.dt_cells, keep_profiles=keep_profiles and spec.example is None,
                   sample_s=SAMPLE_INTERVAL_S if lean else 0.0)
    cpu_seen = 0.0
    try:
        while process.poll() is None:
            if time.monotonic() - started > TIMEOUT_S:
                raise TimeoutError(f"{spec.label} ran longer than {TIMEOUT_S / 3600:.0f} h")
            time.sleep(POLL_S)
            try:
                times = watched.cpu_times()
                cpu_seen = times.user + times.system
            except psutil.Error:
                pass
            state.take(record, follower.poll())
        state.take(record, follower.poll())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    after = os.times()
    cpu_children = (after.children_user + after.children_system) - (before.children_user + before.children_system)
    stdout = (directory / "stdout.txt").read_text(encoding="utf-8", errors="replace")
    energies = read_energies(stdout)
    terminated = "normal program termination" in stdout
    finite = state.nonfinite_records == 0 and all(np.isfinite(value) for value in energies.values())
    ended = ("normal program termination" if finite else
             f"normal program termination, but {state.nonfinite_records} records and the energy balance hold "
             f"non-finite values") if terminated else stdout[-2000:]
    summary = {
        "label": spec.label, "stage": spec.stage, "arm": spec.arm, "design_label": spec.design_label,
        "returncode": process.returncode, "completed": process.returncode == 0 and terminated and finite,
        "ended": ended, "records": state.records, "nonfinite_records": state.nonfinite_records,
        "t_end_ns": state.last_time_s * 1e9,
        "cpu_s": cpu_children if cpu_children > 0 else cpu_seen, "wall_s": time.monotonic() - started,
        "energies_erg": energies, "steps": energies.get("istep"), "tries": energies.get("itry"),
        "energy_error": energies.get("error"), "peak_power_tw": state.peak_power_tw,
        "line_check_max_relative": state.line_check_max,
        "violations": violations(spec.design) if spec.design is not None else [],
    }
    if state.best is not None:
        summary |= {"rhor": state.best.rhor, "rhor_time_ns": state.best.time_s * 1e9,
                    "rhor_radius_um": state.best.radius_cm * 1e4, "rhor_mass_fraction": state.best.mass_fraction}
    if state.profiles:
        state.save_profiles(directory / "profiles.npz", follower.coordinates)
    run_metrics = {"cpu_s": summary["cpu_s"], "wall_s": summary["wall_s"], "records": state.records,
                   "nonfinite_records": state.nonfinite_records, "t_end_ns": summary["t_end_ns"],
                   "completed": summary["completed"]}
    run_metrics |= {f"energy.{name}_kj": energies[name] / ERG_PER_KJ for name in ENERGIES
                    if name in energies and np.isfinite(energies[name])}
    run_metrics |= {f"energy.{name}": energies[name] for name in ("istep", "itry", "error")
                    if name in energies and np.isfinite(energies[name])}
    if state.peak_power_tw is not None:
        run_metrics["laser.peak_power_tw"] = state.peak_power_tw
    if state.line_check_max is not None:
        run_metrics["rhor.line_check_max"] = state.line_check_max
    if state.best is not None:
        run_metrics["rhor.final_best"] = state.best.rhor
    units = {"cpu_s": "s", "wall_s": "s", "t_end_ns": "ns", "laser.peak_power_tw": "TW", "rhor.final_best": "g/cm2",
             **{f"energy.{name}_kj": "kJ" for name in ENERGIES}}
    record.metrics(run_metrics, units={name: unit for name, unit in units.items() if name in run_metrics})
    return summary


class _State:
    """What follows the records of one run: the best ρR so far, the profiles kept, and the checks."""

    def __init__(self, dt_cells: int, keep_profiles: bool, sample_s: float = 0.0):
        self.dt_cells = dt_cells
        self.keep_profiles = keep_profiles
        self.sample_s = sample_s
        """Record the per-record metrics but ρR and time this often; 0 records all at every record."""
        self.next_sample_s = 0.0
        self.sampled_time_s = self.sampled_laser = None
        self.records = 0
        self.nonfinite_records = 0
        self.best = None
        self.last_time_s = 0.0
        self.last_laser = None
        self.peak_power_tw = None
        self.line_check_max = None
        self.next_profile_s = 0.0
        self.profiles: list[dict[str, np.ndarray]] = []

    def take(self, record, records: list[dict[str, np.ndarray]]) -> None:
        """Record each new record's metrics, in order.
        Args:
            record: The run's recorder.
            records: The records completed since the last call.
        """
        for quantities in records:
            if not all(np.all(np.isfinite(value)) for value in quantities.values()):
                self.nonfinite_records += 1
            time_s = float(quantities["TIME"][0])
            laser = float(quantities["LASER"][0])
            sampled = time_s >= self.next_sample_s - 1e-15
            values = {"t_ns": time_s * 1e9}
            if sampled:
                values |= {"laser.incident_kj": laser / ERG_PER_KJ,
                           "laser.absorbed_kj": float(quantities["DELAS"][0]) / ERG_PER_KJ,
                           "laser.reflected": float(quantities["REF"][0]),
                           "laser.transmitted": float(quantities["TRA"][0])}
                if self.sampled_laser is not None and time_s > self.sampled_time_s:
                    # the mean power since the last sampled record, so that summing power × interval over the
                    # sampled records gives the delivered energy
                    values["laser.power_tw"] = ((laser - self.sampled_laser) / (time_s - self.sampled_time_s)
                                                / ERG_PER_S_PER_TW)
                self.sampled_time_s, self.sampled_laser = time_s, laser
                self.next_sample_s = time_s + self.sample_s
            if self.last_laser is not None and time_s > self.last_time_s:
                power = (laser - self.last_laser) / (time_s - self.last_time_s) / ERG_PER_S_PER_TW
                self.peak_power_tw = power if self.peak_power_tw is None else max(self.peak_power_tw, power)
            if self.dt_cells > 0 and np.all(np.isfinite(quantities["X"])) and np.all(np.isfinite(quantities["R"])):
                score = volume_averaged_rhor(quantities["X"], quantities["R"], self.dt_cells)
                if self.best is None or score.rhor > self.best.rhor:
                    self.best = type(score)(score.rhor, score.radius_cm, score.mass_fraction, time_s)
                ours, theirs = line_rhor(quantities["X"], quantities["R"], self.dt_cells), float(quantities["RHORDT"][0])
                deviation = abs(ours - theirs) / theirs if theirs > 0 else 0.0
                self.line_check_max = deviation if self.line_check_max is None else max(self.line_check_max, deviation)
                values["rhor.avg"] = score.rhor
                if sampled:
                    values |= {"rhor.best": self.best.rhor, "rhor.radius_um": score.radius_cm * 1e4,
                               "rhor.mass_fraction": score.mass_fraction, "rhor.line": ours, "rhor.code": theirs}
            if self.keep_profiles and time_s >= self.next_profile_s - 1e-15:
                self.profiles.append({"time_s": np.float64(time_s),
                                      **{name: quantities[label].astype(np.float32) for label, name in PROFILES.items()}})
                self.next_profile_s = time_s + PROFILE_INTERVAL_S
            record.metrics(values, step=self.records, units={name: UNITS[name] for name in values})
            record.progress(time_s * 1e9)
            self.records += 1
            self.last_time_s, self.last_laser = time_s, laser

    def save_profiles(self, path: Path, coordinates: dict[str, np.ndarray] | None) -> None:
        """Save the profiles kept, one row per snapshot, with the cells' and interfaces' mass coordinates.
        Args:
            path: The `.npz` file.
            coordinates: The history's first section.
        """
        arrays = {name: np.stack([snapshot[name] for snapshot in self.profiles]) for name in self.profiles[0]}
        if coordinates:
            arrays |= {"cell_mass": coordinates["CMC"], "interface_mass": coordinates["CMI"]}
        np.savez_compressed(path, **arrays)


def _keep(record, directory: Path, summary: dict, keep_history: bool = True) -> None:
    """Compress the history and the printed output, write the summary, and keep each as an artifact, measuring the
    size of every kind of data the plan keeps; a lean run keeps no history."""
    sizes = {}
    history = directory / "fort.10"
    if history.exists() and not keep_history:
        sizes["fort10_mb"] = history.stat().st_size / 1e6
        history.unlink()
    if history.exists():
        sizes["fort10_mb"] = history.stat().st_size / 1e6
        with open(history, "rb") as source, gzip.open(directory / "fort.10.gz", "wb", compresslevel=6) as target:
            shutil.copyfileobj(source, target, 1 << 24)
        history.unlink()
    with open(directory / "stdout.txt", "rb") as source, gzip.open(directory / "stdout.txt.gz", "wb") as target:
        shutil.copyfileobj(source, target)
    (directory / "stdout.txt").unlink()
    kept = {"fort.12": "input", "stdout.txt.gz": "log", "profiles.npz": "profiles", "fort.10.gz": "history"}
    for name in kept:
        if (directory / name).exists():
            sizes[name.replace(".", "_") + "_mb"] = (directory / name).stat().st_size / 1e6
    summary["sizes_mb"] = sizes
    (directory / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    record.metrics({f"size.{name}": value for name, value in sizes.items()},
                   units={f"size.{name}": "MB" for name in sizes})
    for name, category in kept.items():
        if (directory / name).exists():
            record.artifact(directory / name, category=category)
    record.artifact(directory / "summary.json", category="result")


def _topology() -> bc.Topology:
    """The four coordinates this experiment's designs vary."""
    return bc.Topology([bc.Parameter("dt_radius", "cm"), bc.Parameter("be_thickness", "cm"),
                        bc.Parameter("foot_power", "TW"), bc.Parameter("drive_start", "ns")],
                       properties={"family": "solid DT sphere in one Be layer at 1.85 g/cm3, DT at 0.25 g/cm3; pulse "
                                             "up to the foot in 0.2 ns, foot until 3 ns before the drive, ramp to "
                                             "300 TW, held until the case's energy is spent, off in 0.1 ns",
                                   "ranges": {key: list(value) for key, value in DRAWN_RANGES.items()}})


def _problem(spec: Spec, end_time_s: float, max_step_s: float) -> bc.Problem:
    """MULTI-IFE on one case at one zoning, scored by the volume-averaged ρR."""
    zoning = ZONINGS[spec.zoning]
    simulator = bc.Simulator("multi-ife", settings={
        "release": "m150304", "case": spec.case, "wavelength_nm": brief.CASES[spec.case].wavelength_nm,
        "energy_mj": brief.CASES[spec.case].energy_mj, "dt_cells": zoning.dt_cells,
        "ablator_cell_cm": zoning.ablator_cell_cm, "output_interval_s": OUTPUT_INTERVAL_S, "end_time_s": end_time_s,
        "max_step_s": max_step_s,
        "fixed": brief.FIXED_PARAMETERS})
    objective = bc.Objective("volume-averaged-rhor", direction="max", settings={
        "registry": "P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor", "unit": "g/cm2"})
    return bc.Problem(simulator=simulator, objective=objective, metadata={"case": spec.case, "zoning": spec.zoning})


def _compiler_version() -> str:
    """The Fortran compiler's first line of `--version`."""
    try:
        return subprocess.run(["gfortran", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        return "unknown"


if __name__ == "__main__":
    main()
