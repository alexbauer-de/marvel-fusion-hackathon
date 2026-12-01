"""Rerun each polish's best step design that its own run could not rerun in full before the hand-off, from the
candidates and evaluations its Breadcrumbs run left in the cluster's spool, all at once, and hand on those that beat
their start, as the polishes do.

    .venv/bin/python experiments/E-final-polish/rescue.py <polish logs...> --workers 12
"""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from laser_fusion.design import violations
from laser_fusion.search import FAMILIES, RESCORE, describe, evaluate

SPOOL = Path(os.environ.get("BC_SPOOL_RUNS", "/data/breadcrumbs_v1/spool/runs/date=2026-12-01"))
POLISH = Path(os.environ.get("E_FINAL_POLISH_DIR", Path.home() / "e-design-search" / "polish"))


def read_jsonl(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.glob("part-*.jsonl*")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def best_of(log: Path) -> dict | None:
    """The run's id, label, family, case, start and best completed step design inside the brief."""
    text = log.read_text(encoding="utf-8", errors="replace")
    run = re.search(r"recording run ([0-9a-f-]+)", text)
    starts = re.findall(r"^(\S+): start (.+?), ([a-z0-9-]+), rescored ([0-9.]+)$", text, re.M)
    if not run or not starts:
        return None
    label, key, family_name, start_rhor = starts[-1]
    family = FAMILIES[family_name]
    case = next(c for c in ("351nm", "527nm", "1053nm") if f"-{c}-" in f"-{label}-")
    folder = SPOOL / f"run_id={run.group(1)}"
    candidates = {row["candidate_id"]: row["parameters"] for row in read_jsonl(folder / "candidates")}
    best = None
    for row in read_jsonl(folder / "evaluations"):
        out = row["outputs"]
        parameters = candidates.get(row["candidate_id"])
        if (parameters is None or len(parameters) != len(family.parameters) or not out.get("completed")
                or out.get("violations", 1) != 0):
            continue
        if best is None or out["rhor"] > best[0]:
            best = (out["rhor"], parameters)
    if best is None:
        return None
    values = {p.name: v for p, v in zip(family.parameters, best[1])}
    return {"label": label, "family": family_name, "case": case, "start": key, "start_rescored_rhor": float(start_rhor),
            "polish_rhor": best[0], "parameters": values, "unit": [float(u) for u in family.unit_of(values)]}


def rerun(item: dict) -> dict:
    family = FAMILIES[item["family"]]
    design = family.design(item["case"], np.array(item["unit"]))
    directory = POLISH / item["case"] / "inputs" / f"rescue-{item['label']}"
    result = evaluate(design, replace(RESCORE, keep_directory=directory))
    return item | {"search": item["start"].split("@")[0], "search_rhor": item["polish_rhor"],
                   "rescored_rhor": result["rhor"], "method": item["label"].split("-")[0],
                   "run": f"rescue-{item['label']}", "slot": "-".join(item["label"].split("-")[1:3]),
                   "completed": result["completed"], "ended": result["ended"],
                   "rhor_time_ns": result["rhor_time_ns"], "i_lambda_squared": result["i_lambda_squared"],
                   "convergence": result["convergence"], "violations": violations(design),
                   "wall_s": result["wall_s"], "design": describe(design), "input": str(directory / "fort.12")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    arguments = parser.parse_args()
    items = []
    for log in arguments.logs:
        item = best_of(log)
        if item is None:
            continue
        handed = []
        for path in (POLISH / item["case"] / "runs").glob("*.json"):
            handed += [e for e in json.loads(path.read_text(encoding="utf-8")) if e.get("run") == item["label"]]
        if any(abs(float(e.get("polish_rhor", 0)) - item["polish_rhor"]) < 1e-9 for e in handed):
            print(f"{item['label']}: best {item['polish_rhor']:.4f} already rerun", flush=True)
            continue
        if item["polish_rhor"] <= item["start_rescored_rhor"]:
            continue
        print(f"{item['label']}: rerunning its best {item['polish_rhor']:.4f} (start {item['start_rescored_rhor']:.4f})",
              flush=True)
        items.append(item)
    with ProcessPoolExecutor(max_workers=max(1, min(arguments.workers, len(items) or 1))) as pool:
        for entry in pool.map(rerun, items):
            handed = entry["completed"] and not entry["violations"] and \
                entry["rescored_rhor"] > entry["start_rescored_rhor"]
            print(f"{entry['run']}: full rerun {entry['rescored_rhor']:.4f} (step {entry['polish_rhor']:.4f}, start "
                  f"{entry['start_rescored_rhor']:.4f}), {entry['wall_s']:.0f} s{', handed on' if handed else ''}",
                  flush=True)
            if handed:
                path = POLISH / entry["case"] / "runs" / f"{entry['run']}.json"
                partial = path.with_name(path.name + ".partial")
                partial.write_text(json.dumps([entry], indent=1, default=float), encoding="utf-8")
                os.replace(partial, path)
                from importlib import import_module
                import sys
                sys.argv = ["polish.py", "merge"]
                polish = import_module("polish")
                polish.merge(POLISH)


if __name__ == "__main__":
    main()
