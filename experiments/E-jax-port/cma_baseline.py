"""E-jax-port's derivative-free baseline: CMA-ES over the 42-number search space on one case, with the search build
and zoning, for a fixed wall time on a node's cores; then its five best designs rescored with the standard build at
the scoring zoning. One recorded run.

It starts its mean at the case's baseline (`searchspace.baseline`), the first of the starts every search shares, with
a step size of 0.2 and a population of 32, bounded to [0, 1]. A design that fails the brief or whose run fails scores
ρR = 0, below every design that runs. A generation waits for its slowest design.

    uv run python experiments/E-jax-port/cma_baseline.py 351nm --build o3-exact --zoning z100 --hours 2 --workers 32
"""

import argparse
import gzip
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import breadcrumbs as bc  # noqa: E402
import cma  # noqa: E402
import numpy as np  # noqa: E402
from common import EXPERIMENT, ZONINGS, problem, record_results, topology  # noqa: E402

from laser_fusion import evaluate, multi, searchspace  # noqa: E402
from laser_fusion.deck import SCORING  # noqa: E402

STAGE, ARM = "cma-baseline", "cma-fortran"
RESCORED = 5


def score(result: dict) -> float:
    """The value CMA-ES minimises: −ρR for a design that runs inside the brief, 0 otherwise."""
    return -result["rhor"] if result["completed"] and not result["violations"] and math.isfinite(result["rhor"]) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case")
    parser.add_argument("--build", required=True)
    parser.add_argument("--zoning", required=True, choices=ZONINGS)
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--popsize", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=searchspace.SEED)
    parser.add_argument("--smoke", action="store_true", help="record under the experiment but no stage")
    arguments = parser.parse_args()
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": ARM}
    if arguments.smoke:
        os.environ.pop("BC_STAGE"), os.environ.pop("BC_ARM")
    case, zoning, build = arguments.case, ZONINGS[arguments.zoning], arguments.build
    budget_s = arguments.hours * 3600
    method = {"name": "cma-es", "experiment": EXPERIMENT, "stage": STAGE, "arm": ARM, "case": case, "build": build,
              "zoning": arguments.zoning, "hours": arguments.hours, "workers": arguments.workers,
              "popsize": arguments.popsize, "sigma": arguments.sigma, "seed": arguments.seed,
              "start": "searchspace.baseline", "bounds": [0, 1], "infeasible_score": 0.0,
              "rescored": {"count": RESCORED, "build": "standard", "zoning": "scoring"}, "smoke": arguments.smoke}
    scratch = Path(tempfile.mkdtemp(prefix="cma-"))
    multi.install(build=build), multi.install()  # built once, before the threads start runs
    with bc.run(project="laser-fusion", method=method, total=budget_s / 3600, unit="hours of search") as record:
        record.set_topology(topology())
        record.set_problem(problem(case, arguments.zoning, build))
        strategy = cma.CMAEvolutionStrategy(searchspace.baseline(case), arguments.sigma, {
            "popsize": arguments.popsize, "bounds": [0, 1], "seed": arguments.seed, "verbose": -9})
        started = time.monotonic()
        evaluated: list[tuple[float, list[float]]] = []
        best = -math.inf
        generation = 0
        with ThreadPoolExecutor(max_workers=arguments.workers) as pool, \
                gzip.open(scratch / "candidates.jsonl.gz", "wt", encoding="utf-8") as candidates:
            while time.monotonic() - started < budget_s:
                points = strategy.ask()
                results = list(pool.map(lambda point: evaluate.one(searchspace.design_of(point, case), zoning, build,
                                                                   scratch=scratch), points))
                values = [score(result) for result in results]
                strategy.tell(points, values)
                elapsed_h = (time.monotonic() - started) / 3600
                record_results(record, points, results, step=generation)
                for point, result, value in zip(points, results, values):
                    evaluated.append((-value, list(map(float, point))))
                    candidates.write(json.dumps({"generation": generation, "t_h": elapsed_h, "u": list(map(float, point)),
                                                 "rhor": result["rhor"], "feasible": value < 0,
                                                 "seconds": result["seconds"]}) + "\n")
                best = max(best, -min(values))
                record.metrics({"rhor.best": best, "t_h": elapsed_h, "evaluations": len(evaluated),
                                "sigma": float(strategy.sigma)}, step=generation, units={"rhor.best": "g/cm2"})
                record.progress(elapsed_h)
                generation += 1
        leaders = sorted(evaluated, key=lambda item: -item[0])[:RESCORED]
        designs = [searchspace.design_of(np.array(point), case) for _, point in leaders]
        rescored = evaluate.many(designs, SCORING, "standard", workers=RESCORED, scratch=scratch)
        summary = {"case": case, "build": build, "zoning": arguments.zoning, "generations": generation,
                   "evaluations": len(evaluated), "best_search_rhor": best,
                   "leaders": [{"u": point, "search_rhor": value, "scored_rhor": result["rhor"],
                                "violations": result["violations"], "energy_kj": result.get("laser", math.nan) / 1e10}
                               for (value, point), result in zip(leaders, rescored)]}
        (scratch / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        record.artifact(scratch / "summary.json", category="result")
        record.artifact(scratch / "candidates.jsonl.gz", category="candidates")
        scored = [entry["scored_rhor"] for entry in summary["leaders"] if math.isfinite(entry["scored_rhor"])]
        record.metrics({"rhor.search_best": best, "generations": generation, "evaluations": len(evaluated),
                        **({"rhor.scored_best": max(scored)} if scored else {})},
                       units={"rhor.search_best": "g/cm2", "rhor.scored_best": "g/cm2"})
    print(f"{case}: {generation} generations, {len(evaluated)} designs, best search ρR {best:.5f}, "
          f"rescored {[round(entry['scored_rhor'], 5) for entry in summary['leaders']]}", flush=True)


if __name__ == "__main__":
    main()
