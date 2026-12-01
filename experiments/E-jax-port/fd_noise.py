"""E-jax-port's noise check: central finite differences of the Fortran's best ρR on a case's baseline, in all 42
coordinates of the search space, at one step size, with the search build and zoning; one recorded run per case and
step size.

The step moves a coordinate by `h` in [0, 1], that is by `h` times its range; where that leaves [0, 1], as for a power
at zero, the difference is one-sided from the baseline's own value. The stage's analysis compares the gradients of
neighbouring step sizes by their cosine.

    uv run python experiments/E-jax-port/fd_noise.py 351nm 1e-3 --build o3-exact --zoning z100 --workers 6
    uv run python experiments/E-jax-port/fd_noise.py commands --build o3-exact --zoning z100 > slurm/logs/fd.txt
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import breadcrumbs as bc  # noqa: E402
import numpy as np  # noqa: E402
from common import EXPERIMENT, ZONINGS, problem, record_results, topology  # noqa: E402

from laser_fusion import brief, evaluate, multi, searchspace  # noqa: E402

STAGE, ARM = "fd-noise", "fd-noise"
STEPS = (1e-2, 1e-3, 1e-4)


def plan(u0: np.ndarray, h: float) -> list[tuple[int, int]]:
    """The perturbations, each a coordinate and a sign, those that stay in [0, 1]."""
    return [(i, sign) for i in range(searchspace.DIMENSIONS) for sign in (1, -1) if 0.0 <= u0[i] + sign * h <= 1.0]


def gradient(f0: float, values: dict[tuple[int, int], float], h: float) -> list[float]:
    """Central differences where both sides exist, one-sided from the baseline's value otherwise."""
    found = []
    for i in range(searchspace.DIMENSIONS):
        up, down = values.get((i, 1)), values.get((i, -1))
        if up is not None and down is not None:
            found.append((up - down) / (2 * h))
        elif up is not None:
            found.append((up - f0) / h)
        elif down is not None:
            found.append((f0 - down) / h)
        else:
            found.append(math.nan)
    return found


def run(case: str, h: float, build: str, zoning: str, workers: int, smoke: bool = False) -> None:
    """Evaluate the baseline and its perturbations at one step size, recorded as one run."""
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": ARM}
    if smoke:
        os.environ.pop("BC_STAGE"), os.environ.pop("BC_ARM")
    u0 = searchspace.baseline(case)
    perturbations = plan(u0, h)
    points = [u0] + [u0 + sign * h * np.eye(searchspace.DIMENSIONS)[i] for i, sign in perturbations]
    method = {"name": "finite-differences", "experiment": EXPERIMENT, "stage": STAGE, "arm": ARM, "case": case,
              "h": h, "build": build, "zoning": zoning, "points": len(points), "workers": workers,
              "start": "searchspace.baseline", "one_sided_where_outside": True}
    multi.install(build=build), multi.install()  # built once, before the threads start runs
    with bc.run(project="laser-fusion", method=method, total=len(points), unit="evaluations") as record:
        record.set_topology(topology())
        record.set_problem(problem(case, zoning, build))
        results: list[dict | None] = [None] * len(points)
        scratch = Path(tempfile.mkdtemp(prefix="fd-"))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate.one, searchspace.design_of(point, case), ZONINGS[zoning], build,
                                   scratch=scratch): index for index, point in enumerate(points)}
            for done, future in enumerate(as_completed(futures), 1):
                index = futures[future]
                results[index] = future.result()
                record_results(record, [points[index]], [results[index]], step=index)
                record.progress(done)
        f0 = results[0]["rhor"]
        values = {key: results[index + 1]["rhor"] for index, key in enumerate(perturbations)}
        grad = gradient(f0, values, h)
        summary = {"case": case, "h": h, "build": build, "zoning": zoning, "f0": f0, "gradient": grad,
                   "perturbations": perturbations, "values": [values[key] for key in perturbations],
                   "failed": sum(not result["completed"] for result in results), "names": list(searchspace.NAMES)}
        path = scratch / "summary.json"
        path.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        record.artifact(path, category="result")
        norm = float(np.sqrt(np.nansum(np.square(grad))))
        record.metrics({"rhor.base": f0, "gradient.norm": norm, "failed": summary["failed"]},
                       units={"rhor.base": "g/cm2"})
    print(f"{case} h={h:g}: ρR {f0:.5f}, |∇| {norm:.4g}, {summary['failed']} failed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case", help="a case, or `commands` to print the stage as a command file")
    parser.add_argument("h", nargs="?", type=float)
    parser.add_argument("--build", required=True)
    parser.add_argument("--zoning", required=True, choices=ZONINGS)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="record under the experiment but no stage")
    arguments = parser.parse_args()
    if arguments.case == "commands":
        for case in brief.CASES:
            for h in STEPS:
                print(f"BC_ARM={ARM} .venv/bin/python experiments/E-jax-port/fd_noise.py {case} {h:g} "
                      f"--build {arguments.build} --zoning {arguments.zoning}")
        return
    run(arguments.case, arguments.h, arguments.build, arguments.zoning, arguments.workers, arguments.smoke)


if __name__ == "__main__":
    main()
