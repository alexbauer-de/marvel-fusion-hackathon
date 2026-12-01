"""One job of E-broad-screen: successive halving over structurally varied designs, on all of the job's cores at once.

A screen job (`screen <task>`, tasks 0 to 15) takes one pulse shape, task % 4, and one quarter of its sample, task // 4:
for beryllium with and without a tungsten shield and every wavelength, 256 points of a Latin hypercube in the
family's unit cube. Rung 1 runs them on z50, an eighth of the scoring cells, stopped once compression is over. Once a
fifth of a wavelength's designs have run, each design in its top 1 % so far goes to rung 2, the search cells, ahead
of the remaining screen; the job's two best per wavelength on the search cells go to rung 3, the scoring cells with
the standard build to 100 ns. Each rung is a Breadcrumbs run of its own stage: screen, promote, confirm.

A ladder job (`ladder <task>`, tasks 0 and 1) runs the first six points of every structure and wavelength of two pulse
shapes on z50 with and without the stop and on the search cells, and the first of each on the scoring cells: the
calibrate stage.

Every result is appended to `<out>/<job>/<rung>.jsonl` as it arrives, and kept as an artifact at the end.

    uv run python experiments/E-broad-screen/screen.py screen 0 --out runs/E-broad-screen
    uv run python experiments/E-broad-screen/screen.py screen 0 --smoke 2 --workers 4
"""

import argparse
import json
import math
import multiprocessing
import os
import time
import zlib
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import breadcrumbs as bc
import numpy as np

from laser_fusion import brief, multi
from laser_fusion.deck import SCORING, Zoning
from laser_fusion.design import Design
from laser_fusion.search import (ABLATORS, FAMILIES, MAX_STEP_S, OUTPUT_INTERVAL_S, PULSES, SEARCH_ZONING, Settings,
                                 describe, evaluate, family_name)

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-broad-screen"
ARMS = {"free": "free", "kidder": "kidder", "pickets": "pickets", "two-pulse": "double"}
"""The screen's arms by name, each a pulse shape of the shared package."""
CASES = tuple(brief.CASES)
SHARDS = 4
PER_SHARD = 256
LADDER_POINTS = 12
SCREEN_ABLATORS = ("Be",)
"""Aluminium and silicon are left out: with the brief's 30-group DT and beryllium opacities, MULTI-IFE stops at once
on their tables, "frequency not found in tables" in its opacity routine."""
SEED = 20261201
SEARCH_BUILD = multi.SEARCH_BUILD
"""E-optimised-build's pick for searches: computes every design's best ρR exactly as the standard build, about twice
as fast."""
Z50 = Zoning(50, 1.2e-4)
RUNGS = {
    "z50": Settings(build=SEARCH_BUILD, zoning=Z50, early_stop=True, timeout_s=600.0),
    "z50-full": Settings(build=SEARCH_BUILD, zoning=Z50, early_stop=False, timeout_s=900.0),
    "search": Settings(build=SEARCH_BUILD, zoning=SEARCH_ZONING, early_stop=True, timeout_s=900.0),
    "scoring": Settings(build="standard", zoning=SCORING, early_stop=False, timeout_s=2400.0),
}
PRIORITY = ("scoring", "search", "z50-full", "z50")
"""Which rung's waiting runs start first when a core frees."""
STAGE_OF = {"z50": "screen", "search": "promote", "scoring": "confirm"}
ARM_OF_STAGE = {"promote": "top-1pct", "confirm": "best"}
TOP_FRACTION = 0.01
PROMOTE_AFTER = 0.2
CONFIRM = 2
CONFIRM_AFTER = 0.6
MAX_SCORED_DT_RADIUS_CM = 0.12
"""The top-up leaves out larger spheres: every design with a DT radius of 1.30 mm or more crashed on the scoring cells
at its first step, every one of 1.06 mm or less ran (E-broad-screen's confirmations at 14:43)."""
CONFIRM_CAP = 4
"""At most this many scoring runs per wavelength before the job's end, when its final two best are confirmed anyway."""
OUTPUTS = ("rhor", "rhor_time_ns", "rhor_radius_cm", "rhor_mass_fraction", "convergence", "i_lambda_squared",
           "peak_intensity", "completed", "stopped_early", "wall_s", "t_end_ns")


@dataclass
class Item:
    """One design on one rung."""

    index: int
    family: str
    case: str
    u: np.ndarray
    rung: str

    @property
    def design(self) -> Design:
        return FAMILIES[self.family].design(self.case, self.u)


def sample(family: str, case: str, shard: int, count: int = PER_SHARD) -> np.ndarray:
    """A Latin hypercube of `count` points in the family's unit cube, one per shard, the same on every machine."""
    dimensions = len(FAMILIES[family].parameters)
    rng = np.random.default_rng([SEED, zlib.crc32(f"{family}/{case}".encode("utf-8")), shard])
    strata = np.stack([rng.permutation(count) for _ in range(dimensions)], axis=1)
    return (strata + rng.random((count, dimensions))) / count


def structures(pulse: str) -> list[str]:
    """The pulse's families: every screened ablator, without and with tungsten."""
    return [family_name(pulse, ablator, tungsten) for ablator in SCREEN_ABLATORS for tungsten in (False, True)]


def layout(pulse: str) -> list[tuple[str, str]]:
    """The recorded parameters of a pulse's families, shared by all six: DT radius, the ablator's and the tungsten's
    thickness, zero where there is none, then the pulse's."""
    return [("dt_radius", "cm"), ("ablator_thickness", "cm"), ("w_thickness", "cm"),
            *((p.name, p.unit) for p in PULSES[pulse])]


def physical(item: Item, pulse: str) -> list[float]:
    """An item's recorded parameters, in the pulse's layout."""
    family = FAMILIES[item.family]
    values = family.values(item.u)
    return [values["dt_radius"], values[family.thickness], values.get("w_thickness", 0.0),
            *(values[p.name] for p in PULSES[pulse])]


def recorder(stage: str, environment: dict[str, str], method: dict, total: int | None, layout_: list, label: str,
             pulses: list[str], queue) -> None:
    """Record one stage's run in a process of its own, as Breadcrumbs keeps one recording per process: take batches,
    metrics, progress, and artifacts from the queue until None arrives."""
    os.environ.update(environment)
    with bc.run(project="laser-fusion", method=method, total=total, unit="designs" if total else None) as record:
        record.set_topology(bc.Topology([bc.Parameter(name, unit) for name, unit in layout_],
                                        properties={"pulses": ",".join(pulses), "job": label}))
        record.set_problem(bc.Problem(
            simulator=bc.Simulator("multi-ife", settings={"release": "m150304", "max_step_s": MAX_STEP_S,
                                                          "output_interval_s": OUTPUT_INTERVAL_S,
                                                          "fixed": brief.FIXED_PARAMETERS}),
            objective=bc.Objective("volume-averaged-rhor", direction="max", settings={
                "registry": "P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor", "unit": "g/cm2"}),
            metadata={"job": label, "stage": stage}))
        while (message := queue.get()) is not None:
            kind = message[0]
            if kind == "batch":
                _, rows, outputs, values, feasible = message
                candidates = record.candidates(np.array(rows, dtype=np.float64))
                evaluations = record.evaluations(candidates, outputs)
                record.metrics({"rhor": values, "is_feasible": feasible}, evaluations=evaluations,
                               objective=record.objective_id)
            elif kind == "metrics":
                record.metrics(message[1], units=message[2])
            elif kind == "progress":
                record.progress(message[1])
            elif kind == "artifact":
                record.artifact(Path(message[1]), category=message[2])


class Job:
    """One job's designs, rungs, and records."""

    def __init__(self, kind: str, task: int, out: Path, smoke: int | None, per_shard: int = PER_SHARD,
                 shard_base: int = 0, results: Path | None = None, topup: int = 6) -> None:
        self.kind, self.task, self.smoke = kind, task, smoke
        self.items: list[Item] = []
        if kind == "topup":
            self.init_topup(task, out, results, topup)
            return
        if kind == "screen":
            self.arm = list(ARMS)[task % len(ARMS)]
            self.shard = shard_base + task // len(ARMS)
            pulses = [ARMS[self.arm]]
            self.label = f"screen-{self.arm}-{self.shard}"
        else:
            self.arm = "ladder"
            self.shard = 0
            pulses = [ARMS[arm] for arm in list(ARMS)[2 * task:2 * task + 2]]
            self.label = f"ladder-{task}"
        count = smoke or (per_shard if kind == "screen" else LADDER_POINTS)
        for pulse in pulses:
            for family in structures(pulse):
                for case in CASES:
                    for u in sample(family, case, self.shard, per_shard)[:count]:
                        self.items.append(Item(len(self.items), family, case, u, "z50"))
        self.pulses = pulses
        self.out = out / self.label
        self.out.mkdir(parents=True, exist_ok=True)
        self.queues = {rung: deque() for rung in PRIORITY}
        self.results: dict[str, dict[int, dict]] = {rung: {} for rung in PRIORITY}
        self.promoted: set[int] = set()
        self.confirmed: set[int] = set()
        self.final_promoted = self.final_confirmed = False
        self.records: dict[str, object] = {}
        self.processes: list = []
        self.pending: dict[str, list[tuple[Item, dict]]] = {rung: [] for rung in PRIORITY}
        if kind == "screen":
            # Round-robin over structures and wavelengths, so that every wavelength reaches its first promotions early.
            per = {}
            for item in self.items:
                per.setdefault((item.family, item.case), []).append(item)
            self.queues["z50"].extend(item for rank in range(count) for group in per.values() for item in group[rank:rank + 1])
        else:
            for item in self.items:
                for rung in ("z50", "z50-full", "search"):
                    self.queues[rung].append(replace(item, rung=rung))
            first = {}
            for item in self.items:
                first.setdefault((item.family, item.case), item)
            self.queues["scoring"].extend(replace(item, rung="scoring") for item in first.values())

    def init_topup(self, task: int, out: Path, results: Path, count: int) -> None:
        """The confirm stage's top-up: the best designs on the search cells of every job, per wavelength, that no
        scoring run completed yet, rescored on the scoring cells; for the confirmations a crash or a job's cap left
        out. Task k of 0 to 2 takes the k-th wavelength alone; any other task, every wavelength."""
        self.smoke, self.arm, self.shard, self.label = None, "best", 0, f"topup-{task}"
        self.items, self.pulses = [], list(PULSES)
        done = set()
        for path in sorted(results.glob("*/scoring.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                done.add(json.dumps(row["u"]))
        rows = []
        for path in sorted(results.glob("*/search.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if ((row.get("rhor") or 0) > 0 and json.dumps(row["u"]) not in done
                        and row["parameters"]["dt_radius"] <= MAX_SCORED_DT_RADIUS_CM):
                    rows.append(row)
        for case in ([CASES[task]] if 0 <= task < len(CASES) else CASES):
            for row in sorted((r for r in rows if r["case"] == case), key=lambda r: -r["rhor"])[:count]:
                self.items.append(Item(len(self.items), row["family"], case, np.array(row["u"]), "scoring"))
        self.out = out / self.label
        self.out.mkdir(parents=True, exist_ok=True)
        self.queues = {rung: deque() for rung in PRIORITY}
        self.queues["scoring"].extend(self.items)
        self.results = {rung: {} for rung in PRIORITY}
        self.promoted, self.confirmed = set(), set()
        self.final_promoted = self.final_confirmed = True
        self.records, self.processes = {}, []
        self.pending = {rung: [] for rung in PRIORITY}
        self.kind = "topup"

    # Scheduling

    def run(self, workers: int) -> None:
        started = time.monotonic()
        inflight = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while inflight or any(self.queues.values()):
                while len(inflight) < workers:
                    item = next((self.queues[rung].popleft() for rung in PRIORITY if self.queues[rung]), None)
                    if item is None:
                        break
                    settings = self.settings(item)
                    inflight[pool.submit(evaluate, item.design, settings)] = item
                if not inflight:
                    break
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for future in done:
                    item = inflight.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:  # a crashed evaluation scores zero, and the job goes on
                        result = {"rhor": 0.0, "completed": False, "ended": f"error: {error!r}", "violations": []}
                    self.take(item, result)
                self.flush(force=False)
        self.flush(force=True)
        print(f"{self.label}: all rungs ended after {(time.monotonic() - started) / 60:.1f} min", flush=True)

    def settings(self, item: Item) -> Settings:
        settings = RUNGS[item.rung]
        if self.smoke and item.rung == "scoring":
            settings = replace(RUNGS["search"], build="standard", early_stop=False)
        if item.rung == "scoring":
            settings = replace(settings, keep_directory=self.out / "confirmed" / f"{item.index:05d}-{item.family}-{item.case}")
        return settings

    def take(self, item: Item, result: dict) -> None:
        self.results[item.rung][item.index] = result
        row = {"job": self.label, "index": item.index, "family": item.family, "case": item.case, "rung": item.rung,
               "u": [float(x) for x in item.u], "parameters": FAMILIES[item.family].values(item.u),
               **{key: result.get(key) for key in OUTPUTS}, "ended": result.get("ended"),
               "violations": result.get("violations", [])}
        if item.rung == "scoring":
            row["design"] = describe(item.design)
        with open(self.out / f"{item.rung}.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(row, default=float) + "\n")
        self.pending[item.rung].append((item, result))
        if self.kind == "screen":
            self.advance(item)

    def advance(self, item: Item) -> None:
        """Promote and confirm as the results arrive."""
        if item.rung == "z50":
            self.promote(item.case, final=False)
            if len(self.results["z50"]) == len(self.items) and not self.final_promoted:
                self.final_promoted = True
                for case in CASES:
                    self.promote(case, final=True)
        if item.rung in ("z50", "search"):
            self.confirm(item.case, final=False)
            if (self.final_promoted and not self.queues["search"]
                    and all(index in self.results["search"] for index in self.promoted) and not self.final_confirmed):
                self.final_confirmed = True
                for case in CASES:
                    self.confirm(case, final=True)

    def promote(self, case: str, final: bool) -> None:
        total = sum(1 for item in self.items if item.case == case)
        done = [(self.results["z50"][item.index]["rhor"], item) for item in self.items
                if item.case == case and item.index in self.results["z50"]]
        if not final and len(done) < PROMOTE_AFTER * total:
            return
        fraction = TOP_FRACTION if not self.smoke else 0.25
        count = math.ceil(fraction * (total if final else len(done)))
        for value, item in sorted(done, key=lambda pair: -pair[0])[:count]:
            if value > 0 and item.index not in self.promoted:
                self.promoted.add(item.index)
                self.queues["search"].append(replace(item, rung="search"))

    def confirm(self, case: str, final: bool) -> None:
        total = sum(1 for item in self.items if item.case == case)
        screened = sum(1 for item in self.items if item.case == case and item.index in self.results["z50"])
        if not final and screened < CONFIRM_AFTER * total:
            return
        mine = [item for item in self.items if item.case == case]
        if not final and sum(1 for item in mine if item.index in self.confirmed) >= CONFIRM_CAP:
            return
        done = sorted(((self.results["search"][item.index]["rhor"], item) for item in mine
                       if item.index in self.results["search"]), key=lambda pair: -pair[0])
        for value, item in done[:CONFIRM]:
            if value > 0 and item.index not in self.confirmed:
                self.confirmed.add(item.index)
                self.queues["scoring"].append(replace(item, rung="scoring"))

    # Recording

    def open(self, stack: ExitStack) -> None:
        """Open one Breadcrumbs run per stage the job serves, each with its stage and arm in its environment."""
        stages = {"ladder": ["calibrate"], "topup": ["confirm"]}.get(self.kind, ["screen", "promote", "confirm"])
        for stage in stages:
            pulse = self.pulses[0]
            method = {"name": "successive-halving", "experiment": EXPERIMENT, "stage": stage, "job": self.label,
                      "arm": ARM_OF_STAGE.get(stage, self.arm), "pulses": self.pulses, "shard": self.shard,
                      "sample": "latin hypercube per family, case and shard", "seed": SEED, "smoke": self.smoke,
                      "per_shard": PER_SHARD, "top_fraction": TOP_FRACTION, "promote_after": PROMOTE_AFTER,
                      "confirm": CONFIRM, "confirm_after": CONFIRM_AFTER, "max_step_s": MAX_STEP_S,
                      "output_interval_s": OUTPUT_INTERVAL_S,
                      "early_stop": "laser off, ρR under half its best, 1 ns after it",
                      "rungs": {rung: {"build": s.build, "dt_cells": s.zoning.dt_cells,
                                       "ablator_cell_cm": s.zoning.ablator_cell_cm, "early_stop": s.early_stop}
                                for rung, s in RUNGS.items()},
                      "families": [f for p in self.pulses for f in structures(p)]}
            total = len(self.items) if stage in ("screen", "calibrate") else None
            environment = {} if self.smoke else {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": stage,
                                                 "BC_ARM": ARM_OF_STAGE.get(stage, self.arm)}
            queue = multiprocessing.get_context("spawn").Queue()
            process = multiprocessing.get_context("spawn").Process(
                target=recorder, args=(stage, environment, method, total,
                                       layout(pulse)[:3] if self.kind == "topup" else layout(pulse), self.label,
                                       self.pulses, queue))
            process.start()
            self.records[stage] = queue
            self.processes.append(process)
        print(f"{self.label}: {len(self.items)} designs, runs for {', '.join(self.records)}", flush=True)

    def flush(self, force: bool) -> None:
        """Record the results waiting, in batches."""
        for rung, waiting in self.pending.items():
            if not waiting or (not force and rung == "z50" and len(waiting) < 64):
                continue
            stage = "calibrate" if self.kind == "ladder" else STAGE_OF.get(rung)
            record = self.records.get(stage)
            self.pending[rung] = []
            if record is None:
                continue
            pulse_of = {f: p for p in self.pulses for f in structures(p)}
            rows = [physical(item, pulse_of[item.family]) for item, _ in waiting]
            if self.kind == "topup":
                rows = [row[:3] for row in rows]
            outputs = [{key: float(result[key]) for key in OUTPUTS if result.get(key) is not None}
                       | {"violations": float(len(result.get("violations", []))),
                          "case": float(CASES.index(item.case)), "ablator": float(ABLATORS.index(FAMILIES[item.family].ablator)),
                          "tungsten": float(FAMILIES[item.family].tungsten),
                          "pulse": float(list(PULSES).index(FAMILIES[item.family].pulse)),
                          "rung": float(PRIORITY.index(rung)), "index": float(item.index)}
                       for item, result in waiting]
            record.put(("batch", rows, outputs, [float(result.get("rhor") or 0.0) for _, result in waiting],
                        [not result.get("violations") for _, result in waiting]))
            if stage in ("screen", "calibrate"):
                record.put(("progress", len(self.results["z50"])))
            if stage == "confirm":
                for item, result in waiting:
                    print(f"confirmed {item.family} {item.case} #{item.index}: {result.get('rhor', 0):.4f} g/cm² "
                          f"(search {self.results['search'].get(item.index, {}).get('rhor', float('nan')):.4f}), "
                          f"{result.get('ended')}", flush=True)
                    best = max((r.get("rhor") or 0.0) for i, r in self.results["scoring"].items()
                               if self.items[i].case == item.case)
                    record.put(("metrics", {f"rhor.rescored_best.{item.case}": best,
                                            "rhor.rescored": float(result.get("rhor") or 0.0)},
                                {f"rhor.rescored_best.{item.case}": "g/cm2", "rhor.rescored": "g/cm2"}))

    def keep(self) -> None:
        """Keep each rung's results, and the confirmed designs' inputs, as artifacts of their runs."""
        for rung in PRIORITY:
            path = self.out / f"{rung}.jsonl"
            stage = "calibrate" if self.kind == "ladder" else STAGE_OF.get(rung)
            if path.exists() and stage in self.records:
                self.records[stage].put(("artifact", str(path), "result"))
        if "confirm" in self.records:
            for fort12 in sorted((self.out / "confirmed").glob("*/fort.12")):
                self.records["confirm"].put(("artifact", str(fort12), "input"))
        for queue in self.records.values():
            queue.put(None)
        for process in self.processes:
            process.join()
        failed = [process.exitcode for process in self.processes if process.exitcode]
        if failed:
            raise SystemExit(f"a recorder failed: exit codes {failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kind", choices=("screen", "ladder", "topup"))
    parser.add_argument("task", type=int, nargs="?", default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 2))
    parser.add_argument("--out", type=Path, default=Path("runs") / "E-broad-screen")
    parser.add_argument("--smoke", type=int, help="only this many points per structure and wavelength, unplaced")
    parser.add_argument("--per-shard", type=int, default=PER_SHARD, help="points per structure, wavelength and job")
    parser.add_argument("--shard-base", type=int, default=0, help="the first shard's number, for jobs adding breadth")
    parser.add_argument("--results", type=Path, help="for a top-up: the directory of every job's results")
    parser.add_argument("--topup", type=int, default=6, help="for a top-up: designs per wavelength")
    arguments = parser.parse_args()
    job = Job(arguments.kind, arguments.task, arguments.out, arguments.smoke, arguments.per_shard,
              arguments.shard_base, arguments.results, arguments.topup)
    with ExitStack() as stack:
        job.open(stack)
        try:
            job.run(arguments.workers)
        finally:
            job.keep()


if __name__ == "__main__":
    main()
