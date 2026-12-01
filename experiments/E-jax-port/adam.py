"""E-jax-port, stage gradients-lite: Adam over the 42-number search space from the 256 starts every search shares,
maximising the best volume-averaged ρR of the JAX port's run, the gradients through `integrate.run_scan`, for a fixed
wall time on one GPU; then its five best designs rescored with the Fortran's standard build at the scoring zoning.
One recorded run.

Each start is a search of its own, all of them taken together: a step evaluates every start's ρR and its gradient
(vmapped, `--batch` starts at a time), records the points as candidates, and moves each by Adam, ascending, then clips
it into [0, 1]. The energy is the parameterisation's (`jaxmulti.search`). Before the search, a gradient check: the
gradient on `--check-starts` starts against central differences of the port's ρR along a few coordinates.

The learning rate starts at 0.02 in u and decays on a cosine over the wall time to a tenth: Adam's step is about the
learning rate in each coordinate whatever the gradient's size, so 0.02 moves a power by about 7 TW and the radius by
18 µm a step; with the tens of steps two hours allow, each coordinate can travel a quarter of its range, enough to
refine 256 spread starts, while the objective's kinks (the time-step control, the best ρR over time) do not throw a
start across the space. The cosine is over the wall time, as the number of steps is not known in advance.

The runs end at `--end-ns` (20 ns by default, after every stagnation the space's pulses, all over by 15 ns, give),
not the brief's 100 ns: `run_scan` keeps every step's state for the backward pass, about 0.1 MB a step and start, so
the steps are memory. A run longer than `--max-steps` stops short and counts as not completed; the rescoring runs to
100 ns.

    uv run --group jax python experiments/E-jax-port/adam.py 351nm --physics lite --hours 2

A design whose ρR or gradient is not finite keeps its point, and its candidate has no value.
"""

import argparse
import gzip
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import breadcrumbs as bc  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from common import EXPERIMENT, problem, record_results, topology  # noqa: E402

from laser_fusion import brief, evaluate, multi, searchspace  # noqa: E402
from laser_fusion.deck import SCORING  # noqa: E402
from laser_fusion.design import violations  # noqa: E402
from laser_fusion.jaxmulti import integrate, search  # noqa: E402

STAGE = "gradients-lite"
ARMS = {"lite": "adam-lite", "full": "adam-full"}
PHYSICS = {"lite": integrate.LITE, "full": integrate.FULL}
RESCORED = 5
BETAS = (0.9, 0.999)
EPSILON = 1e-8


def objective_of(case: str, tables: dict, cells: int, physics: integrate.Physics, end_s: float, max_steps: int):
    """The function a search ascends: a point's best ρR in the port's run, with (end time, steps, best time) beside."""
    def objective(u):
        p, s, e = search.init_of(u, case, tables, cells, end_time_s=end_s)
        run = integrate.run_scan(p, s, e, physics, max_steps=max_steps)
        return run.best_rhor, (run.s.time, run.steps, run.best_time)

    return objective


def evaluator(case: str, tables: dict, cells: int, physics: integrate.Physics, end_s: float, max_steps: int,
              batch: int):
    """The port's best ρR and its gradient for points, `batch` at a time, compiled once.
    Returns:
        A function of (k, 42) points giving (rhor (k,), gradient (k, 42), end time (k,), steps (k,), best time (k,)).
    """
    objective = objective_of(case, tables, cells, physics, end_s, max_steps)
    compiled = jax.jit(jax.vmap(jax.value_and_grad(objective, has_aux=True)))

    def evaluate_points(points):
        points = np.asarray(points, np.float64)
        outputs = []
        for first in range(0, len(points), batch):
            chunk = points[first:first + batch]
            padded = np.concatenate([chunk, np.repeat(chunk[-1:], batch - len(chunk), axis=0)])
            (rhor, (end, steps, best_time)), gradient = compiled(jnp.asarray(padded))
            outputs.append([np.asarray(value)[:len(chunk)] for value in (rhor, gradient, end, steps, best_time)])
        return tuple(np.concatenate(parts) for parts in zip(*outputs))

    return evaluate_points


def gradient_check(evaluate_points, starts: np.ndarray, coordinates: list[int], steps: tuple[float, ...]) -> dict:
    """The gradient at a few starts against central differences of the port's ρR along a few coordinates, within
    [0, 1] (one-sided at a bound).
    Returns:
        Per start and coordinate the gradient, the differences per step size, and their relative deviations.
    """
    points, keys = [], []
    for index, start in enumerate(starts):
        for k in coordinates:
            for h in steps:
                low, high = start.copy(), start.copy()
                low[k], high[k] = max(0.0, start[k] - h), min(1.0, start[k] + h)
                points += [low, high]
                keys.append((index, k, h, high[k] - low[k]))
    rhor, gradient, *_ = evaluate_points(np.concatenate([starts, np.array(points)]))
    values = rhor[len(starts):]
    entries = []
    for number, (index, k, h, width) in enumerate(keys):
        difference = (values[2 * number + 1] - values[2 * number]) / width
        ad = float(gradient[index, k])
        # relative to the larger of the two, or to a billionth of the start's whole gradient where both vanish
        scale = max(abs(difference), abs(ad), 1e-9 * float(np.linalg.norm(gradient[index])), 1e-300)
        entries.append({"start": index, "coordinate": k, "h": h, "gradient": ad, "difference": float(difference),
                        "relative": abs(ad - difference) / scale})
    finite = bool(np.all(np.isfinite(gradient[:len(starts)])))
    return {"finite": finite, "rhor": list(map(float, rhor[:len(starts)])), "entries": entries}


def learning_rate(fraction: float, start: float, end: float) -> float:
    """A cosine from `start` to `end` over the fraction of the wall time spent."""
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * min(1.0, max(0.0, fraction))))


def adam(u, gradient, m, v, count, rate):
    """One Adam step up the gradient, the points clipped into [0, 1]; rows whose gradient is not finite stay.
    Args:
        u, gradient, m, v: (k, 42).
        count: (k,) the steps each row has taken before this one.
        rate: The learning rate.
    Returns:
        (u, m, v, count).
    """
    finite = np.all(np.isfinite(gradient), axis=1)
    g = np.where(finite[:, None], gradient, 0.0)
    count = count + finite
    m = np.where(finite[:, None], BETAS[0] * m + (1 - BETAS[0]) * g, m)
    v = np.where(finite[:, None], BETAS[1] * v + (1 - BETAS[1]) * g * g, v)
    safe = np.maximum(count, 1)[:, None]
    m_hat = m / (1 - BETAS[0] ** safe)
    v_hat = v / (1 - BETAS[1] ** safe)
    moved = np.clip(u + rate * m_hat / (np.sqrt(v_hat) + EPSILON), 0.0, 1.0)
    return np.where(finite[:, None], moved, u), m, v, count


def results_of(points, rhor, end, steps, best_time, end_s: float, seconds: float, case: str) -> list[dict]:
    """The evaluations as `common.record_results` takes them: ρR where finite, completed where the run reached the end."""
    found = []
    for point, value, reached, count, when in zip(points, rhor, end, steps, best_time):
        finite = bool(np.isfinite(value))
        found.append({"rhor": float(value) if finite else math.nan,
                      "rhor_time_ns": float(when) * 1e9 if finite else math.nan,
                      "completed": finite and bool(reached >= end_s * (1 - 1e-12)), "steps": int(count),
                      "seconds": seconds, "violations": violations(searchspace.design_of(point, case))})
    return found


def search_run(record, arguments, evaluate_points, scratch: Path, rescore=None) -> dict:
    """The search inside a recorded run: the gradient check, Adam for the wall time, the rescoring.
    Args:
        record: The run's recorder.
        arguments: The parsed arguments.
        evaluate_points: `evaluator`'s function.
        scratch: Where the artifacts are written.
        rescore: `evaluate.many`'s stand-in, for tests.
    Returns:
        The summary.
    """
    case, end_s = arguments.case, arguments.end_ns * 1e-9
    rescore = rescore or evaluate.many
    starts = searchspace.starts(case, arguments.starts)
    started = time.monotonic()
    check = gradient_check(evaluate_points, starts[:arguments.check_starts], arguments.check_coordinates,
                           tuple(arguments.check_h))
    (scratch / "gradient_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    record.artifact(scratch / "gradient_check.json", category="result")
    deviations = [entry["relative"] for entry in check["entries"] if math.isfinite(entry["relative"])]
    record.metrics({"gradcheck.finite": float(check["finite"]),
                    **({"gradcheck.relative_median": float(np.median(deviations)),
                        "gradcheck.relative_max": float(np.max(deviations))} if deviations else {}),
                    "gradcheck.seconds": time.monotonic() - started})
    print(f"gradient check: finite {check['finite']}, relative deviations "
          f"{[round(entry['relative'], 6) for entry in check['entries']]}", flush=True)
    budget_s = arguments.hours * 3600
    u = starts.copy()
    m, v, count = np.zeros_like(u), np.zeros_like(u), np.zeros(len(u), int)
    evaluated: list[tuple[float, list[float]]] = []
    best = -math.inf
    step = 0
    started = time.monotonic()
    with gzip.open(scratch / "candidates.jsonl.gz", "wt", encoding="utf-8") as candidates:
        while time.monotonic() - started < budget_s:
            begun = time.monotonic()
            rhor, gradient, end, steps, best_time = evaluate_points(u)
            seconds = (time.monotonic() - begun) / len(u)
            elapsed_h = (time.monotonic() - started) / 3600
            results = results_of(u, rhor, end, steps, best_time, end_s, seconds, case)
            record_results(record, u, results, step=step)
            finite = np.isfinite(rhor)
            for point, value, result in zip(u, rhor, results):
                if np.isfinite(value):
                    evaluated.append((float(value), list(map(float, point))))
                candidates.write(json.dumps({"step": step, "t_h": elapsed_h, "u": list(map(float, point)),
                                             "rhor": result["rhor"], "completed": result["completed"],
                                             "feasible": not result["violations"]}) + "\n")
            if finite.any():
                best = max(best, float(np.max(rhor[finite])))
            norms = np.linalg.norm(np.where(np.isfinite(gradient), gradient, 0.0), axis=1)
            rate = learning_rate((time.monotonic() - started) / budget_s, arguments.lr, arguments.lr_final)
            record.metrics({"rhor.best": best, "rhor.mean": float(np.mean(rhor[finite])) if finite.any() else math.nan,
                            "t_h": elapsed_h, "grad.norm": float(np.median(norms)), "grad.norm_max": float(np.max(norms)),
                            "lr": rate, "not_finite": int(np.sum(~finite | ~np.all(np.isfinite(gradient), axis=1))),
                            "stopped_short": int(np.sum(end < end_s * (1 - 1e-12))), "step_seconds": seconds * len(u)},
                           step=step, units={"rhor.best": "g/cm2", "rhor.mean": "g/cm2"})
            record.progress(elapsed_h)
            print(f"step {step}: best ρR {best:.5f}, mean {np.mean(rhor[finite]) if finite.any() else math.nan:.5f}, "
                  f"|g| {np.median(norms):.3g}, lr {rate:.4f}, {seconds * len(u):.0f} s", flush=True)
            u, m, v, count = adam(u, gradient, m, v, count, rate)
            step += 1
    leaders = sorted(evaluated, key=lambda item: -item[0])[:arguments.rescore]
    designs = [searchspace.design_of(np.array(point), case) for _, point in leaders]
    rescored = rescore(designs, SCORING, "standard", workers=max(1, len(designs)), scratch=scratch) if designs else []
    summary = {"case": case, "physics": arguments.physics, "steps": step, "evaluations": len(evaluated),
               "best_search_rhor": best, "gradient_check": check,
               "leaders": [{"u": point, "search_rhor": value, "scored_rhor": result["rhor"],
                            "violations": result["violations"], "energy_kj": result.get("laser", math.nan) / 1e10}
                           for (value, point), result in zip(leaders, rescored)]}
    (scratch / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    record.artifact(scratch / "summary.json", category="result")
    record.artifact(scratch / "candidates.jsonl.gz", category="candidates")
    scored = [entry["scored_rhor"] for entry in summary["leaders"] if math.isfinite(entry["scored_rhor"])]
    record.metrics({"rhor.search_best": best, "steps": step, "evaluations": len(evaluated),
                    **({"rhor.scored_best": max(scored)} if scored else {})},
                   units={"rhor.search_best": "g/cm2", "rhor.scored_best": "g/cm2"})
    return summary


def jax_problem(case: str, physics: str, end_s: float, max_steps: int, cells: int) -> bc.Problem:
    """`common.problem` for the port: MULTI-IFE m150304 in JAX at the search zoning, its runs cut at `end_s`."""
    base = problem(case, "z100", f"jax-{physics}")
    settings = {**base.simulator.settings, "port": "laser_fusion.jaxmulti", "physics": physics, "end_time_s": end_s,
                "max_steps": max_steps, "be_cells": cells}
    return bc.Problem(simulator=bc.Simulator("multi-ife-jax", settings=settings), objective=base.objective,
                      metadata={**base.metadata, "physics": physics})


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case")
    parser.add_argument("--physics", choices=PHYSICS, default="lite")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--starts", type=int, default=256)
    parser.add_argument("--batch", type=int, default=64, help="starts vmapped at once")
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--lr-final", type=float, default=0.002)
    parser.add_argument("--end-ns", type=float, default=20.0)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--be-cells", type=int, default=None, help="by default the most any start takes at z100")
    parser.add_argument("--check-starts", type=int, default=3)
    parser.add_argument("--check-coordinates", type=lambda text: [int(k) for k in text.split(",")],
                        default=[5, 22, 40, 41], help="a foot power, a drive power, the DT radius, the Be thickness")
    parser.add_argument("--check-h", type=lambda text: [float(h) for h in text.split(",")], default=[1e-3, 1e-4])
    parser.add_argument("--rescore", type=int, default=RESCORED)
    parser.add_argument("--tables", type=Path, default=None, help="MULTI-IFE's tables; the installation's by default")
    parser.add_argument("--smoke", action="store_true", help="record under the experiment but no stage")
    return parser.parse_args(argv)


def main(argv=None, rescore=None) -> dict:
    arguments = parse(argv)
    arm = ARMS[arguments.physics]
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": arm}
    if arguments.smoke:
        os.environ.pop("BC_STAGE"), os.environ.pop("BC_ARM")
    case = arguments.case
    starts = searchspace.starts(case, arguments.starts)
    cells = arguments.be_cells or search.be_cells(starts)
    tables = search.material_tables(arguments.tables)
    end_s = arguments.end_ns * 1e-9
    method = {"name": "adam", "experiment": EXPERIMENT, "stage": STAGE, "arm": arm, "case": case,
              "physics": arguments.physics, "hours": arguments.hours, "starts": arguments.starts,
              "start": "searchspace.starts", "seed": searchspace.SEED, "batch": arguments.batch, "lr": arguments.lr,
              "lr_final": arguments.lr_final, "schedule": "cosine over the wall time", "betas": list(BETAS),
              "epsilon": EPSILON, "bounds": [0, 1], "projection": "clip after each step", "zoning": "z100",
              "be_cells": cells, "end_time_s": end_s, "max_steps": arguments.max_steps,
              "gradient": "jax.grad through integrate.run_scan", "device": jax.default_backend(),
              "check": {"starts": arguments.check_starts, "coordinates": arguments.check_coordinates,
                        "h": arguments.check_h},
              "rescored": {"count": arguments.rescore, "build": "standard", "zoning": "scoring"},
              "smoke": arguments.smoke}
    scratch = Path(tempfile.mkdtemp(prefix="adam-"))
    if rescore is None:
        multi.install()  # the standard build, before the rescoring's threads start runs
    evaluate_points = evaluator(case, tables, cells, PHYSICS[arguments.physics], end_s, arguments.max_steps,
                                min(arguments.batch, arguments.starts))
    with bc.run(project="laser-fusion", method=method, total=arguments.hours, unit="hours of search") as record:
        record.set_topology(topology())
        record.set_problem(jax_problem(case, arguments.physics, end_s, arguments.max_steps, cells))
        summary = search_run(record, arguments, evaluate_points, scratch, rescore)
    print(f"{case} {arm}: {summary['steps']} steps, {summary['evaluations']} designs, best search ρR "
          f"{summary['best_search_rhor']:.5f}, rescored {[round(entry['scored_rhor'], 5) for entry in summary['leaders']]}",
          flush=True)
    return summary


if __name__ == "__main__":
    main()
