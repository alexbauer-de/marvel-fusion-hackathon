"""Hand over a running E-jax-port search's leaders: read its candidates and evaluations from the bucket as the cluster
uploads them, take the best distinct designs inside the brief, and write them as entries that other experiments'
finalists read (E-design-search's format: search, family, case, search_rhor, parameters, and the design described as
plain data).

Run it with the research command's interpreter, which reads the bucket; it imports this project's code from `src/`:

    ~/.local/share/uv/tools/feyer-breadcrumbs-research/bin/python experiments/E-jax-port/leaders.py \\
        --run 8c3e9589 --case 351nm --count 5 --out leaders.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
from breadcrumbs.models.store import PREFIX  # noqa: E402
from breadcrumbs.research import boards  # noqa: E402

from laser_fusion import searchspace  # noqa: E402
from laser_fusion.design import violations  # noqa: E402

EXPERIMENT = "P-marvel-fusion-hackathon/T-differentiable-multi/E-jax-port"
DISTINCT = 0.02
"""Designs closer than this in every coordinate of [0, 1] count as one."""


def describe(design) -> dict:
    """A design as plain data, as E-design-search's laser_fusion.search.describe writes it."""
    return {"case": design.case, "dt_radius_cm": design.dt_radius_cm, "dt_density": design.dt_density,
            "ablators": [{"material": layer.material, "thickness_cm": layer.thickness_cm, "density": layer.density}
                         for layer in design.ablators],
            "pulse": {"times_ns": list(design.pulse.times_ns), "powers_tw": list(design.pulse.powers_tw)}}


def records(store, run, kind: str) -> list[dict]:
    """A run's candidates or evaluations, as its recorder wrote them to the bucket."""
    base = f"{PREFIX}runs/date={run.started:%Y-%m-%d}/run_id={run.run_id}/{kind}/"
    found = []
    for item in store.list(base + "**"):
        key = getattr(item, "key", item)
        found += [json.loads(line) for line in store.read(key).decode("utf-8").splitlines() if line.strip()]
    return found


def leaders(run_prefix: str, case: str, count: int, search: str) -> list[dict]:
    """The best distinct designs inside the brief that a run has evaluated so far."""
    runs = boards.runs(EXPERIMENT)
    run = next(row for row in runs.itertuples() if row.run_id.startswith(run_prefix))
    store = boards.bucket()
    points = {row["candidate_id"]: np.array(row["parameters"], float) for row in records(store, run, "candidates")}
    scored = []
    for row in records(store, run, "evaluations"):
        outputs = row.get("outputs") or {}
        rhor = outputs.get("rhor")
        if row["candidate_id"] in points and outputs.get("completed") and rhor is not None and math.isfinite(rhor):
            scored.append((float(rhor), points[row["candidate_id"]]))
    scored.sort(key=lambda item: -item[0])
    chosen = []
    for rhor, u in scored:
        design = searchspace.design_of(u, case)
        if violations(design) or any(np.max(np.abs(u - other)) < DISTINCT for _, other, _ in chosen):
            continue
        chosen.append((rhor, u, design))
        if len(chosen) == count:
            break
    return [{"search": search, "family": "searchspace-42", "case": case, "search_rhor": rhor,
             "parameters": {"u": list(map(float, u)), "run_id": run.run_id, "build": "o3-exact", "zoning": "z100"},
             "design": describe(design)} for rhor, u, design in chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="the run's ID or its first characters")
    parser.add_argument("--case", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    entries = leaders(arguments.run, arguments.case, arguments.count, f"jax-port cma-es {arguments.case}")
    partial = arguments.out.with_name(arguments.out.name + ".partial")
    partial.write_text(json.dumps(entries, indent=1), encoding="utf-8")
    partial.replace(arguments.out)
    print(f"{len(entries)} leaders, search ρR {[round(entry['search_rhor'], 4) for entry in entries]} → {arguments.out}")


if __name__ == "__main__":
    main()
