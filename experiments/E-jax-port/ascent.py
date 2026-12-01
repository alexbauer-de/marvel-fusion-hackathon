"""E-jax-port, stage gradients-lite, arm ascent-leaders: gradient ascent from a given point, the direction from the lite
port's gradient of the best ρR, the step chosen by the Fortran itself; one recorded run per start.

Each iteration takes the port's gradient at the current point (`integrate.run_scan`, z100 cells, lite physics, runs to
`--end-ns`), scales it so that its largest coordinate is 1, and evaluates the points `--steps` times that along it,
clipped into [0, 1], with the Fortran (`laser_fusion.evaluate.one`, build o3-exact, z100), in parallel threads; the
best of them becomes the current point if it beats the current value. When none does, the steps shrink threefold and
the same gradient is tried again; after a gain by the largest step, they grow twofold. Every Fortran evaluation is
recorded as a candidate, and after each iteration the best so far (u, ρR) is written to `--out`.

    .venv/bin/python experiments/E-jax-port/ascent.py --leaders ~/jax-port-351nm-leaders.json --index 0 --minutes 33
"""

import argparse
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
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from common import EXPERIMENT, ZONINGS, problem, record_results, topology  # noqa: E402

from laser_fusion import evaluate, multi, searchspace  # noqa: E402
from laser_fusion.jaxmulti import integrate, search  # noqa: E402

STAGE, ARM = "gradients-lite", "ascent-leaders"
BUILD, ZONING = "o3-exact", "z100"


def gradient_function(case: str, tables: dict, cells: int, end_s: float, max_steps: int):
    """The lite port's best ρR and its gradient at a point, compiled once."""
    def objective(u):
        p, s, e = search.init_of(u, case, tables, cells, end_time_s=end_s)
        run = integrate.run_scan(p, s, e, integrate.LITE, max_steps=max_steps)
        return run.best_rhor, (run.s.time, run.steps, run.best_time)

    return jax.jit(jax.value_and_grad(objective, has_aux=True))


def fortran(points, case: str, scratch: Path) -> list[dict]:
    """The Fortran's results for points, all at once in threads."""
    designs = [searchspace.design_of(point, case) for point in points]
    with ThreadPoolExecutor(max_workers=len(designs)) as pool:
        return list(pool.map(lambda design: evaluate.one(design, ZONINGS[ZONING], BUILD, scratch=scratch), designs))


def value(result: dict) -> float:
    """A result's ρR where it ran inside the brief, −∞ otherwise."""
    good = result["completed"] and not result["violations"] and math.isfinite(result["rhor"])
    return result["rhor"] if good else -math.inf


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--leaders", type=Path, required=True, help="a JSON list of entries with parameters.u")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--case", default="351nm")
    parser.add_argument("--minutes", type=float, default=33.0, help="no iteration starts after this")
    parser.add_argument("--until", default=None, help="HH:MM local time; no iteration starts after it either")
    parser.add_argument("--steps", type=lambda text: [float(s) for s in text.split(",")], default=[0.005, 0.015, 0.05])
    parser.add_argument("--end-ns", type=float, default=20.0)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=None, help="the best so far; slurm/logs/ascent-<index>.json")
    parser.add_argument("--smoke", action="store_true", help="record under the experiment but no stage")
    arguments = parser.parse_args(argv)
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": ARM}
    if arguments.smoke:
        os.environ.pop("BC_STAGE"), os.environ.pop("BC_ARM")
    began = time.monotonic()
    case = arguments.case
    leader = json.loads(arguments.leaders.read_text(encoding="utf-8"))[arguments.index]
    u = np.clip(np.asarray(leader["parameters"]["u"], np.float64), 0.0, 1.0)
    out = arguments.out or Path("slurm") / "logs" / f"ascent-{arguments.index}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cells = search.be_cells(u)
    tables = search.material_tables()
    end_s = arguments.end_ns * 1e-9
    multi.install(build=BUILD)
    scratch = Path(tempfile.mkdtemp(prefix="ascent-"))
    method = {"name": "gradient-ascent", "experiment": EXPERIMENT, "stage": STAGE, "arm": ARM, "case": case,
              "start": {"leaders": arguments.leaders.name, "index": arguments.index,
                        "search_rhor": leader.get("search_rhor"), "search": leader.get("search")},
              "direction": "jax.grad of the lite port's best rho R (run_scan, z100), scaled to max |g| = 1",
              "end_time_s": end_s, "max_steps": arguments.max_steps, "be_cells": cells, "steps": arguments.steps,
              "shrink": 3, "grow": 2, "line_search": {"build": BUILD, "zoning": ZONING}, "minutes": arguments.minutes,
              "smoke": arguments.smoke}
    gradient_at = gradient_function(case, tables, cells, end_s, arguments.max_steps)
    with bc.run(project="laser-fusion", method=method, total=arguments.minutes, unit="minutes") as record:
        record.set_topology(topology())
        record.set_problem(problem(case, ZONING, BUILD))
        best_u, best, scale, gradient, port = u, None, 1.0, None, None
        iteration = 0
        history = []
        def going() -> bool:
            if arguments.until and time.strftime("%H:%M") >= arguments.until:
                return False
            return (time.monotonic() - began) / 60 < arguments.minutes

        while going():
            started = time.monotonic()
            if gradient is None:
                (port, (end, steps, best_time)), g = jax.block_until_ready(gradient_at(jnp.asarray(best_u)))
                g = np.asarray(g)
                port, port_end, port_steps = float(port), float(end), int(steps)
                if not np.all(np.isfinite(g)) or not np.any(g):
                    print(f"iteration {iteration}: the port's gradient is not usable; stop", flush=True)
                    break
                gradient = g / np.max(np.abs(g))
                gradient_s = time.monotonic() - started
            points = [np.clip(best_u + step * scale * gradient, 0.0, 1.0) for step in arguments.steps]
            if best is None:
                points = [best_u] + points
            results = fortran(points, case, scratch)
            record_results(record, points, results, step=iteration)
            values = [value(result) for result in results]
            if best is None:
                best = values.pop(0)
                if not math.isfinite(best):
                    best = float(leader.get("search_rhor") or -math.inf)
                points.pop(0)
            winner = int(np.argmax(values))
            gained = values[winner] > best
            if gained:
                best_u, best, gradient = points[winner], values[winner], None
                if winner == len(points) - 1:
                    scale *= 2
            else:
                scale /= 3
            elapsed = (time.monotonic() - began) / 60
            entry = {"iteration": iteration, "minutes": elapsed, "best_rhor": best, "u": list(map(float, best_u)),
                     "tried": [float(v) for v in values], "steps": [float(s * scale) for s in arguments.steps],
                     "gained": bool(gained), "port_rhor": port, "port_end_ns": port_end * 1e9,
                     "port_steps": port_steps, "gradient_s": gradient_s, "iteration_s": time.monotonic() - started}
            history.append(entry)
            out.write_text(json.dumps({"index": arguments.index, "start_rhor": leader.get("search_rhor"),
                                       "best_rhor": best, "u": list(map(float, best_u)), "iterations": history},
                                      indent=1), encoding="utf-8")
            record.metrics({"rhor.best": best, "t_h": elapsed / 60, "port.rhor": port, "step_scale": scale,
                            "gained": float(gained)}, step=iteration, units={"rhor.best": "g/cm2"})
            record.progress(elapsed)
            print(f"iteration {iteration}: best ρR {best:.5f}, tried {[round(v, 5) for v in values]}, "
                  f"scale {scale:g}, port ρR {port:.5f} to {port_end * 1e9:.1f} ns, {entry['iteration_s']:.0f} s",
                  flush=True)
            iteration += 1
        summary = {"index": arguments.index, "start_rhor": leader.get("search_rhor"), "best_rhor": best,
                   "u": list(map(float, best_u)), "iterations": history}
        (scratch / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        record.artifact(scratch / "summary.json", category="result")
        record.metrics({"rhor.final_best": best, "iterations": iteration}, units={"rhor.final_best": "g/cm2"})
    return summary


if __name__ == "__main__":
    main()
