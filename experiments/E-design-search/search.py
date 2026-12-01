"""One search of E-design-search as one Breadcrumbs run: CMA-ES over one family's designs at one wavelength, a whole
generation evaluated at once on the node's cores on the search cells, its best rescored on the scoring cells with the
standard build every ten generations.

The eighteen searches are numbered 0 to 17, three families at three wavelengths from two starts each; a job array's
task runs the search of its index. Every generation writes the run's ten best designs so far, and every rescore its
design, to `<out>/<label>/`, where the finalists read them; both are kept as artifacts too.

    uv run python experiments/E-design-search/search.py 0 --until 2026-12-01T15:15:00+01:00
    uv run python experiments/E-design-search/search.py 0 --generations 2 --workers 4 --smoke
"""

import argparse
import json
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import breadcrumbs as bc
import cma
import numpy as np

from laser_fusion import brief
from laser_fusion.design import Pulse
from laser_fusion.search import (FAMILIES, MAX_STEP_S, OUTPUT_INTERVAL_S, RESCORE, SEARCH_ZONING, Family, Settings,
                                 describe,
                                 evaluate)

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-design-search"
STAGE = "search"
CASES = tuple(brief.CASES)
STARTS = ("plain", "picket")
SIGMA0 = 0.25
"""The initial spread in the unit cube: wide, as the plan asks."""
RESCORE_EVERY = 10
STALL_WINDOW_S = 20 * 60
STALL_GAIN = 0.01
TOP = 10


@dataclass(frozen=True)
class Search:
    """One of the eighteen searches."""

    index: int
    family: str
    case: str
    start: str

    @property
    def label(self) -> str:
        return f"{self.family}-{self.case}-{self.start}"

    @property
    def seed(self) -> int:
        return 20261201 + self.index


FIRST = ("free-be", "free-be-w", "kidder-be")
"""The families of plan version 1, searches 0 to 17."""
ADDED = ("free-al", "free-si", "pickets-be", "double-be")
"""The families plan version 2 adds: searches 18 to 29 from the plain start on Warpdrive, 30 to 41 from the picket
start on MareNostrum 5."""


def searches() -> list[Search]:
    """Every search, numbered as the job arrays' tasks: the first eighteen with starts outermost, then the added
    families' plain starts, then their picket starts."""
    found = []
    for start in STARTS:
        for case in CASES:
            for family in FIRST:
                found.append(Search(len(found), family, case, start))
    for start in STARTS:
        for case in CASES:
            for family in ADDED:
                found.append(Search(len(found), family, case, start))
    return found


def start_vector(family: Family, case: str, start: str) -> np.ndarray:
    """Where a search starts in the unit cube: the plain baseline of E-pipeline-check, or a variant with a picket and a
    lower, longer foot, each expressed in the family's parameters.
    Args:
        family: The family.
        case: The case.
        start: `plain` or `picket`.
    Returns:
        The unit vector.
    """
    values = {"dt_radius": 0.1, "be_thickness": 25e-4, "w_thickness": 0.5e-4, "al_thickness": 17e-4,
              "si_thickness": 20e-4}
    if family.pulse == "pickets":
        values |= ({"log_picket_1": -0.7, "log_picket_2": -0.8, "log_picket_3": -1.0, "picket_width": 0.3,
                    "picket_spacing": 1.0, "log_foot": -1.5, "foot_end": 6.0, "ramp": 2.5, "hold": 1.5}
                   if start == "plain" else
                   {"log_picket_1": -0.5, "log_picket_2": -0.5, "log_picket_3": -0.5, "picket_width": 0.2,
                    "picket_spacing": 0.6, "log_foot": -2.0, "foot_end": 7.0, "ramp": 2.0, "hold": 1.0})
        return family.unit_of(values)
    if family.pulse == "double":
        values |= ({"log_first": -1.0, "first_rise": 0.3, "first_length": 4.0, "gap": 1.0, "second_rise": 2.0,
                    "second_length": 2.0} if start == "plain" else
                   {"log_first": -0.5, "first_rise": 0.2, "first_length": 1.0, "gap": 2.0, "second_rise": 1.5,
                    "second_length": 4.5})
        return family.unit_of(values)
    if family.pulse == "kidder":
        values |= ({"picket_over_foot": 1.0, "picket_width": 0.3, "foot_end": 5.0, "ramp_to_tc": 3.5,
                    "ramp_exponent": 2.0, "cutoff_fraction": 0.9, "hold": 1.5} if start == "plain" else
                   {"picket_over_foot": 6.0, "picket_width": 0.5, "foot_end": 6.0, "ramp_to_tc": 4.0,
                    "ramp_exponent": 2.5, "cutoff_fraction": 0.93, "hold": 1.0})
        return family.unit_of(values)
    # The free pulse sampled from a reference pulse at its knots.
    if start == "plain":
        reference = Pulse((0.0, 0.2, 5.0, 8.0, 9.6, 9.7), (0.0, 10.0, 10.0, 300.0, 300.0, 0.0))
        duration, warp = 9.7, 0.7
    else:
        reference = Pulse((0.0, 0.1, 0.6, 0.7, 6.0, 9.0, 10.4, 10.5), (0.0, 60.0, 60.0, 5.0, 5.0, 330.0, 330.0, 0.0))
        duration, warp = 10.5, 0.7
    values |= {"duration": duration, "knot_warp": warp}
    knots = duration * (np.arange(12) / 11) ** warp
    powers = np.interp(knots, reference.times_ns, reference.powers_tw)
    for k in range(1, 11):
        values[f"log_power_{k}"] = float(np.clip(np.log10(max(powers[k], 1e-6) / max(reference.powers_tw)), -2.5, 0.0))
    return family.unit_of(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("index", type=int, help="which of the eighteen searches, 0 to 17")
    parser.add_argument("--until", help="when the search ends, ISO 8601 with its offset; else after --generations")
    parser.add_argument("--generations", type=int, help="end after this many generations")
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 2))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("E_DESIGN_SEARCH_OUT",
                                                                         Path.home() / "e-design-search")))
    parser.add_argument("--smoke", action="store_true", help="record under the experiment but no stage or arm")
    arguments = parser.parse_args()
    search = searches()[arguments.index]
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    if arguments.smoke:
        os.environ.pop("BC_STAGE", None), os.environ.pop("BC_ARM", None)
    else:
        os.environ["BC_STAGE"], os.environ["BC_ARM"] = STAGE, search.family
    until = datetime.fromisoformat(arguments.until).timestamp() if arguments.until else None
    run(search, until, arguments.generations, max(2, arguments.workers), arguments.out / search.label,
        arguments.smoke)


def run(search: Search, until: float | None, generations: int | None, workers: int, out: Path, smoke: bool) -> None:
    """Run one search, recorded, until its deadline, its generations, or its stall."""
    family = FAMILIES[search.family]
    population = workers - 1  # one core stays free for the rescore
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    total_s = (until - started) if until else None
    method = {"name": "cma-es", "experiment": EXPERIMENT, "search": search.label, "index": search.index,
              "family": search.family, "case": search.case, "start": search.start, "seed": search.seed,
              "population": population, "sigma0": SIGMA0, "bounds": "unit cube", "smoke": smoke,
              "search_build": Settings().build, "search_zoning": {"dt_cells": SEARCH_ZONING.dt_cells,
                                                     "ablator_cell_cm": SEARCH_ZONING.ablator_cell_cm},
              "restarts": "BIPOP, large populations up to 8 times the default", "rescore_every": RESCORE_EVERY, "rescore_build": RESCORE.build, "max_step_s": MAX_STEP_S,
              "output_interval_s": OUTPUT_INTERVAL_S, "early_stop": "laser off, ρR under half its best, 1 ns after it",
              "until": until, "stall": {"window_s": STALL_WINDOW_S, "gain": STALL_GAIN},
              "parameters": [{"name": p.name, "unit": p.unit, "low": p.low, "high": p.high, "log": p.log}
                             for p in family.parameters]}
    with bc.run(project="laser-fusion", method=method, total=total_s, unit="s" if total_s else None) as record:
        record.set_topology(bc.Topology([bc.Parameter(p.name, p.unit) for p in family.parameters],
                                        properties={"family": search.family, "case": search.case}))
        record.set_problem(bc.Problem(
            simulator=bc.Simulator("multi-ife", settings={
                "release": "m150304", "build": Settings().build, "case": search.case, "dt_cells": SEARCH_ZONING.dt_cells,
                "ablator_cell_cm": SEARCH_ZONING.ablator_cell_cm, "max_step_s": MAX_STEP_S,
                "output_interval_s": OUTPUT_INTERVAL_S, "fixed": brief.FIXED_PARAMETERS}),
            objective=bc.Objective("volume-averaged-rhor", direction="max", settings={
                "registry": "P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor", "unit": "g/cm2",
                "zoning": "search cells"}),
            metadata={"case": search.case, "family": search.family}))
        print(f"{search.label}: λ = {population}, {len(family.parameters)} parameters, out {out}", flush=True)
        _search(record, search, family, until, generations, workers, population, out, started)


def _search(record, search: Search, family: Family, until: float | None, generations: int | None, workers: int,
            population: int, out: Path, started: float) -> None:
    archive: list[tuple[float, np.ndarray, dict]] = []  # (search ρR, unit vector, result)
    rescored: list[tuple[float, float]] = []  # (time, rescored best so far)
    best_rescored = 0.0
    rescored_keys: set[bytes] = set()
    pending: Future | None = None
    pending_meta = None
    x0 = start_vector(family, search.case, search.start)
    restarts = 0
    used_starts: set[str] = set()
    bipop = Bipop(population, len(family.parameters), search.seed)
    es = _strategy(x0, SIGMA0, population, search.seed)
    generation = 0
    with ProcessPoolExecutor(max_workers=population) as pool, ThreadPoolExecutor(max_workers=1) as rescorer:
        while True:
            unit = es.ask()
            designs = [family.design(search.case, np.asarray(u)) for u in unit]
            results = list(pool.map(evaluate, designs))
            values = [result["rhor"] for result in results]
            es.tell(unit, [-value for value in values])
            bipop.spent(len(unit))
            physical = [[family.values(u)[p.name] for p in family.parameters] for u in unit]
            candidates = record.candidates(np.array(physical, dtype=np.float64), step=generation)
            outputs = [{key: result[key] for key in ("rhor", "rhor_time_ns", "rhor_radius_cm", "rhor_mass_fraction",
                                                     "convergence", "i_lambda_squared", "peak_intensity",
                                                     "completed", "stopped_early", "wall_s", "t_end_ns")
                        if result[key] is not None}
                       | {"violations": len(result["violations"]), "population": len(unit), "restart": restarts}
                       for result in results]
            evaluations = record.evaluations(candidates, outputs)
            record.metrics({"rhor": values, "is_feasible": [not result["violations"] for result in results]},
                           evaluations=evaluations, objective=record.objective_id)
            for u, value, result in zip(unit, values, results):
                archive.append((value, np.asarray(u, dtype=np.float64), result))
            archive.sort(key=lambda item: -item[0])
            del archive[200:]
            best_value, best_u, best_result = archive[0]
            elapsed = time.time() - started
            completed = sum(result["completed"] for result in results)
            record.metrics({"generation": generation, "rhor.search_best": best_value,
                            "rhor.generation_best": max(values), "generation.completed": completed,
                            "generation.wall_s_max": max(result["wall_s"] for result in results),
                            "sigma": float(es.sigma), "restarts": restarts, "population": len(unit),
                            "t_h": elapsed / 3600},
                           step=generation, units={"rhor.search_best": "g/cm2", "rhor.generation_best": "g/cm2",
                                                   "generation.wall_s_max": "s"})
            if until:
                record.progress(min(elapsed, until - started))
            _write_top(out, search, family, archive)
            print(f"{datetime.now():%H:%M:%S} gen {generation}: best {best_value:.4f}, gen best {max(values):.4f}, "
                  f"{completed}/{len(results)} completed, σ {es.sigma:.3f}", flush=True)

            # A finished rescore is recorded; a new one starts every ten generations on the leader, if new.
            if pending is not None and pending.done():
                best_rescored = _take_rescore(record, pending, pending_meta, out, best_rescored, rescored)
                pending = None
            if pending is None and generation % RESCORE_EVERY == 0 and best_value > 0:
                key = best_u.tobytes()
                if key not in rescored_keys:
                    rescored_keys.add(key)
                    design = family.design(search.case, best_u)
                    directory = out / "rescores" / f"gen{generation:04d}"
                    pending = rescorer.submit(evaluate, design, replace(RESCORE, keep_directory=directory))
                    pending_meta = (generation, design, best_value, family.values(best_u), directory)

            generation += 1
            now = time.time()
            if generations is not None and generation >= generations:
                break
            if until is not None and now >= until:
                break
            if rescored and now - started > STALL_WINDOW_S + 300:
                earlier = [value for moment, value in rescored if moment <= now - STALL_WINDOW_S]
                if earlier and best_rescored < (1 + STALL_GAIN) * max(earlier) and pending is None:
                    print(f"stalled: rescored best {best_rescored:.4f} rose under 1 % in 20 minutes", flush=True)
                    break
            if es.stop():
                restarts += 1
                stopped = dict(es.stop())
                x0, sigma, size, regime = bipop.restart()
                handed = _handed_start(out, search, family, used_starts)
                if handed is not None:
                    x0, sigma, size, regime = handed, 0.1, population, "handed"
                print(f"CMA-ES stopped ({stopped}); BIPOP restart {restarts}, {regime}: λ = {size}, σ = {sigma:.3f}",
                      flush=True)
                es = _strategy(x0, sigma, size, search.seed + 1000 * restarts)
        # Rescore the final leader too, should it be new, waiting for it unless past the deadline by far.
        if pending is not None:
            best_rescored = _take_rescore(record, pending, pending_meta, out, best_rescored, rescored)
        best_value, best_u, _ = archive[0]
        if best_u.tobytes() not in rescored_keys and best_value > 0:
            design = family.design(search.case, best_u)
            directory = out / "rescores" / f"gen{generation:04d}"
            meta = (generation, design, best_value, family.values(best_u), directory)
            future = rescorer.submit(evaluate, design, replace(RESCORE, keep_directory=directory))
            best_rescored = _take_rescore(record, future, meta, out, best_rescored, rescored)
    record.metrics({"rhor.rescored_final_best": best_rescored, "generations": generation},
                   units={"rhor.rescored_final_best": "g/cm2"})
    for name in ("top.json", "rescores.json"):
        if (out / name).exists():
            record.artifact(out / name, category="result")
    print(f"{search.label}: done after {generation} generations, rescored best {best_rescored:.4f} g/cm²", flush=True)


class Bipop:
    """BIPOP restarts (Hansen 2009): once a descent stops, the next starts from a random point, either with a
    population twice the last large one and the initial spread, or with a small population and a spread up to a
    hundred times smaller, whichever regime has spent fewer evaluations; the first descent counts as large."""

    def __init__(self, population: int, dimension: int, seed: int, largest: int = 8):
        self.default = population
        self.dimension = dimension
        self.generator = np.random.default_rng(seed + 7)
        self.large_runs = 0
        self.largest = largest
        """The large population grows at most to this multiple of the default."""
        self.budget = {"large": 0, "small": 0}
        self.regime = "large"

    def spent(self, evaluations: int) -> None:
        self.budget[self.regime] += evaluations

    def restart(self) -> tuple[np.ndarray, float, int, str]:
        """Choose the next descent: its start, spread, population, and regime."""
        x0 = self.generator.uniform(0.0, 1.0, self.dimension)
        large = self.default * min(2 ** self.large_runs, self.largest)
        if self.budget["large"] <= self.budget["small"]:
            self.large_runs += 1
            self.regime = "large"
            return x0, SIGMA0, self.default * min(2 ** self.large_runs, self.largest), "large"
        self.regime = "small"
        u = self.generator.uniform()
        size = max(4, int(self.default * (0.5 * large / self.default) ** (u ** 2)))
        return x0, SIGMA0 * 10 ** (-2 * self.generator.uniform()), size, "small"


def _handed_start(out: Path, search: Search, family: Family, used: set[str]) -> np.ndarray | None:
    """The best start another experiment handed to this family and case not used yet, from
    `<out>/../starts/<family>-<case>.json`, a list of entries with `parameters` and `search_rhor`; None if there is
    none."""
    path = out.parent / "starts" / f"{search.family}-{search.case}.json"
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for entry in sorted(entries, key=lambda entry: -float(entry.get("search_rhor") or 0.0)):
        key = json.dumps(entry.get("parameters"), sort_keys=True)
        if key not in used:
            used.add(key)
            try:
                return family.unit_of(entry["parameters"])
            except (KeyError, TypeError, ValueError):
                continue
    return None


def _strategy(x0: np.ndarray, sigma: float, population: int, seed: int) -> cma.CMAEvolutionStrategy:
    return cma.CMAEvolutionStrategy(list(np.clip(x0, 0.0, 1.0)), sigma, {
        "bounds": [0.0, 1.0], "popsize": population, "seed": seed, "verbose": -9, "tolfun": 1e-4, "tolx": 1e-3})


def _take_rescore(record, future: Future, meta, out: Path, best_rescored: float,
                  rescored: list[tuple[float, float]]) -> float:
    """Record a rescore once it ends, keep its design, and return the rescored best so far."""
    generation, design, search_value, values, directory = meta
    result = future.result()
    best_rescored = max(best_rescored, result["rhor"])
    rescored.append((time.time(), best_rescored))
    entry = {"generation": generation, "search_rhor": search_value, "rescored_rhor": result["rhor"],
             "completed": result["completed"], "ended": result["ended"], "rhor_time_ns": result["rhor_time_ns"],
             "convergence": result["convergence"], "i_lambda_squared": result["i_lambda_squared"],
             "wall_s": result["wall_s"], "violations": result["violations"], "parameters": values,
             "design": describe(design), "input": str(directory / "fort.12")}
    path = out / "rescores.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    entries.append(entry)
    path.write_text(json.dumps(entries, indent=1, default=float), encoding="utf-8")
    record.metrics({"rhor.rescored": result["rhor"], "rhor.rescored_best": best_rescored,
                    "rhor.rescored_search": search_value, "rescore.wall_s": result["wall_s"],
                    "rescore.i_lambda_squared": result["i_lambda_squared"]},
                   step=generation, units={"rhor.rescored": "g/cm2", "rhor.rescored_best": "g/cm2",
                                           "rhor.rescored_search": "g/cm2", "rescore.wall_s": "s",
                                           "rescore.i_lambda_squared": "W um2/cm2"})
    if (directory / "fort.12").exists():
        record.artifact(directory / "fort.12", category="input", step=generation)
    print(f"{datetime.now():%H:%M:%S} rescore of gen {generation}: {result['rhor']:.4f} g/cm² on the scoring cells "
          f"(search {search_value:.4f}), {result['wall_s']:.0f} s, {result['ended']}", flush=True)
    return best_rescored


def _write_top(out: Path, search: Search, family: Family, archive) -> None:
    """Write the ten best distinct designs so far, by their search ρR, for the finalists."""
    top, seen = [], set()
    for value, u, result in archive:
        key = np.round(u, 6).tobytes()
        if key in seen or value <= 0:
            continue
        seen.add(key)
        design = family.design(search.case, u)
        top.append({"search": search.label, "family": search.family, "case": search.case, "search_rhor": value,
                    "i_lambda_squared": result["i_lambda_squared"], "convergence": result["convergence"],
                    "parameters": family.values(u), "design": describe(design)})
        if len(top) == TOP:
            break
    partial = out / "top.json.partial"
    partial.write_text(json.dumps(top, indent=1, default=float), encoding="utf-8")
    os.replace(partial, out / "top.json")


if __name__ == "__main__":
    main()
