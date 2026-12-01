"""The finalists of E-design-search: gather every search's rescored designs and ten best, rescore those not rescored
yet on the scoring cells with the standard build, and write each wavelength's best inside the brief as its submission.

Everything lives below the searches' output directory, `~/e-design-search` on the cluster that ran them:

    <label>/rescores.json, <label>/top.json   each search's rescores and ten best (search.py)
    handed/<case>/*.json, polish/<case>/*.json designs other experiments hand over, already rescored
    candidates/*.json                          designs other experiments hand over to be rescored here
    finalists/designs.json                     the designs to rescore (`designs`)
    finalists/results/<job>_<task>.json        their rescores, one file per array task (`rescore`)
    submissions/<name>/<case>/                 each wavelength's pick: fort.12, design.json, and the ranking (`pick`)

    python finalists.py designs                       # list the designs not rescored yet
    python finalists.py rescore                       # one array task's share of them, recorded
    python finalists.py pick --name provisional       # each wavelength's best rescored design so far
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from laser_fusion import brief
from laser_fusion.check import check
from laser_fusion.deck import SCORING, write_deck
from laser_fusion.design import violations
from laser_fusion.search import MAX_STEP_S, OUTPUT_INTERVAL_S, RESCORE, design_of, evaluate

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-design-search"
OUT = Path(os.environ.get("E_DESIGN_SEARCH_OUT", Path.home() / "e-design-search"))
TOP = 10


def _read(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _key(design: dict) -> str:
    return json.dumps(design, sort_keys=True)


def rescored(out: Path = OUT) -> list[dict]:
    """Every design rescored on the scoring cells with the standard build so far: the searches' rescores, the
    finalists' results, and what other experiments handed over, each with its origin."""
    found = []
    for path in sorted(out.glob("*/rescores.json")):
        for entry in _read(path):
            found.append(entry | {"origin": f"search {path.parent.name}, generation {entry['generation']}"})
    for path in sorted((out / "finalists" / "results").glob("*.json")):
        found += _read(path)
    for kind in ("handed", "polish"):
        for path in sorted((out / kind).glob("*/*.json")):
            for entry in _read(path):
                found.append(entry | {"origin": f"{kind} {path.parent.name}/{path.name}: {entry.get('search', '')}",
                                      "completed": entry.get("completed", True)})
    return found


def candidates(out: Path = OUT, top: int = TOP) -> list[dict]:
    """The designs to rescore: every search's ten best, and those handed over in `candidates/`, not rescored yet."""
    done = {_key(entry["design"]) for entry in rescored(out)}
    found, seen = [], set()
    for path in sorted(out.glob("*/top.json")):
        for rank, entry in enumerate(_read(path)[:top]):
            key = _key(entry["design"])
            if key in done or key in seen:
                continue
            seen.add(key)
            found.append(entry | {"origin": f"search {path.parent.name}, rank {rank + 1}"})
    for path in sorted((out / "candidates").glob("*.json")):
        for entry in _read(path):
            key = _key(entry["design"])
            if key in done or key in seen:
                continue
            seen.add(key)
            found.append(entry | {"origin": f"candidates {path.name}: {entry.get('search', '')}"})
    return found


def rescore(task: int, tasks: int, workers: int, out: Path = OUT) -> None:
    """Rescore this task's share of `finalists/designs.json` on its cores, recorded as one Breadcrumbs run."""
    import breadcrumbs as bc

    entries = _read(out / "finalists" / "designs.json")[task::tasks]
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    os.environ.setdefault("BC_STAGE", "finalists")
    os.environ["BC_ARM"] = "rescore"
    designs = [design_of(entry["design"]) for entry in entries]
    method = {"name": "rescore", "experiment": EXPERIMENT, "task": task, "tasks": tasks, "designs": len(entries),
              "build": RESCORE.build, "dt_cells": SCORING.dt_cells, "ablator_cell_cm": SCORING.ablator_cell_cm,
              "max_step_s": MAX_STEP_S, "output_interval_s": OUTPUT_INTERVAL_S, "end_time_s": brief.END_TIME_S}
    results_dir = out / "finalists" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local"
    with bc.run(project="laser-fusion", method=method, total=len(entries), unit="designs") as record:
        finished = []
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(evaluate, design, RESCORE) for design in designs]
            for index, (entry, future) in enumerate(zip(entries, futures)):
                result = future.result()
                finished.append(entry | {"rescored_rhor": result["rhor"], "completed": result["completed"],
                                         "ended": result["ended"], "rhor_time_ns": result["rhor_time_ns"],
                                         "convergence": result["convergence"],
                                         "i_lambda_squared": result["i_lambda_squared"], "wall_s": result["wall_s"],
                                         "t_end_ns": result["t_end_ns"], "violations": result["violations"]})
                record.metrics({"rhor.avg": result["rhor"], "rescore.wall_s": result["wall_s"],
                                "rescore.i_lambda_squared": result["i_lambda_squared"],
                                "rescore.completed": result["completed"]}, step=index,
                               units={"rhor.avg": "g/cm2", "rescore.wall_s": "s",
                                      "rescore.i_lambda_squared": "W um2/cm2"})
                record.progress(index + 1)
                path = results_dir / f"{job}_{task:03d}.json"
                partial = path.with_suffix(".partial")
                partial.write_text(json.dumps(finished, indent=1, default=float), encoding="utf-8")
                os.replace(partial, path)
                print(f"{index + 1}/{len(entries)} {entry['origin']}: {result['rhor']:.4f} g/cm², "
                      f"{result['wall_s']:.0f} s, {result['ended']}", flush=True)
        record.artifact(results_dir / f"{job}_{task:03d}.json", category="result")


def pick(name: str, out: Path = OUT, keep: int = 5) -> dict[str, list[dict]]:
    """Write each wavelength's best rescored design inside the brief, run to its end, as its submission.
    Returns:
        Each case's ranking, best first, at most `keep` long.
    """
    ranking: dict[str, list[dict]] = {case: [] for case in brief.CASES}
    seen = set()
    for entry in sorted(rescored(out), key=lambda entry: -float(entry.get("rescored_rhor") or 0.0)):
        design = design_of(entry["design"])
        key = _key(entry["design"])
        if key in seen or not entry.get("completed") or violations(design) or not entry.get("rescored_rhor"):
            continue
        seen.add(key)
        if len(ranking[design.case]) < keep:
            ranking[design.case].append(entry)
    for case, entries in ranking.items():
        folder = out / "submissions" / name / case
        folder.mkdir(parents=True, exist_ok=True)
        best = None
        for entry in entries:
            deck = write_deck(design_of(entry["design"]), SCORING, OUTPUT_INTERVAL_S, brief.END_TIME_S, MAX_STEP_S)
            verdict = check(deck, case)
            entry["check"] = verdict or "inside the brief"
            if not verdict and best is None:
                best = entry
                (folder / "fort.12").write_text(deck, encoding="utf-8")
        if best is None:
            continue
        (folder / "design.json").write_text(json.dumps(best, indent=1, default=float), encoding="utf-8")
        (folder / "ranking.json").write_text(json.dumps(entries, indent=1, default=float), encoding="utf-8")
        print(f"{case}: {best['rescored_rhor']:.4f} g/cm² from {best.get('origin')}, {best['check']}, Iλ² "
              f"{best.get('i_lambda_squared') or 0:.2e}; next "
              + ", ".join(f"{entry['rescored_rhor']:.4f}" for entry in entries[1:]), flush=True)
    return ranking


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    designs = commands.add_parser("designs", help="list every search's ten best not rescored yet")
    designs.add_argument("--top", type=int, default=TOP)
    run = commands.add_parser("rescore", help="rescore one array task's share of the designs, recorded")
    run.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    run.add_argument("--tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    run.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))
    chosen = commands.add_parser("pick", help="write each wavelength's best rescored design as its submission")
    chosen.add_argument("--name", default="provisional")
    arguments = parser.parse_args()
    if arguments.command == "designs":
        found = candidates(top=arguments.top)
        path = OUT / "finalists" / "designs.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, indent=1, default=float), encoding="utf-8")
        print(f"{len(found)} designs to rescore in {path}")
    elif arguments.command == "rescore":
        rescore(arguments.task, arguments.tasks, arguments.workers)
    else:
        pick(arguments.name)


if __name__ == "__main__":
    sys.exit(main())
