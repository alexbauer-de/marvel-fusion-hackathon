"""E-jax-port, stage port-lite, arm jax-lite-gradient: the lite port's gradient of the best ρR at each case's baseline,
in all 42 coordinates, against the Fortran's finite-difference gradient at h = 1e-3 from stage fd-noise; their cosine
per case. One recorded run.

Two steps, as the clusters that run the port may not reach the bucket:

    <Python with breadcrumbs.research> experiments/E-jax-port/gradcheck.py fortran --out .local/fd-1e-3.json
    .venv/bin/python experiments/E-jax-port/gradcheck.py port --fortran .local/fd-1e-3.json

`fortran` reads the fd-noise runs' candidates and evaluations from the bucket and forms each case's gradient as the
stage's analysis notebook does (central differences, one-sided at a bound). `port` takes the port's gradient
(`integrate.run_scan`, z100 cells, lite physics, runs to `--end-ns`, longer where the best ρR comes late) and records
the run, with summary.json holding both gradients and the cosines.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

CASES = ("351nm", "527nm", "1053nm")
STAGE, ARM = "port-lite", "jax-lite-gradient"
H = 1e-3


def fortran(out: Path) -> None:
    """The fd-noise runs' gradients at h = 1e-3, per case, from the bucket, as the stage's notebook forms them."""
    from breadcrumbs.models.store import PREFIX
    from breadcrumbs.research import boards
    from common import EXPERIMENT

    store = boards.bucket()

    def records(run, kind):
        base = f"{PREFIX}runs/date={run.started:%Y-%m-%d}/run_id={run.run_id}/{kind}/"
        found = []
        for item in store.list(base + "**"):
            key = getattr(item, "key", item)
            found += [json.loads(line) for line in store.read(key).decode("utf-8").splitlines() if line.strip()]
        return found

    def method_of(run):
        key = f"{PREFIX}runs/date={run.started:%Y-%m-%d}/run_id={run.run_id}/events/part-000000.events.v1.jsonl"
        for line in store.read(key).decode("utf-8").splitlines():
            record = json.loads(line).get("record", {})
            if record.get("name") == "recording_started":
                return record["run_info"]["method"]
        return {}

    def gradient(run):
        candidates = {row["candidate_id"]: row for row in records(run, "candidates")}
        values = {row["candidate_id"]: row.get("outputs", {}).get("rhor") for row in records(run, "evaluations")}
        rows = [(row.get("step"), np.array(row["parameters"], float), values.get(key)) for key, row in candidates.items()]
        base = [row for row in rows if row[0] == 0]
        u0, f0 = base[0][1], base[0][2]
        moves = {}
        for step, u, value in rows:
            if step == 0 or value is None:
                continue
            delta = u - u0
            i = int(np.argmax(np.abs(delta)))
            moves[(i, int(np.sign(delta[i])))] = (value, abs(delta[i]))
        g = np.full(len(u0), np.nan)
        for i in range(len(u0)):
            up, down = moves.get((i, 1)), moves.get((i, -1))
            if up and down:
                g[i] = (up[0] - down[0]) / (up[1] + down[1])
            elif up:
                g[i] = (up[0] - f0) / up[1]
            elif down:
                g[i] = (f0 - down[0]) / down[1]
        return u0, f0, g

    runs = boards.runs(EXPERIMENT)
    runs = runs[(runs["stage"] == "fd-noise") & (runs["state"] == "succeeded")]
    found = {}
    for run in runs.itertuples():
        method = method_of(run)
        if method.get("case") in CASES and method.get("h") is not None and abs(float(method["h"]) - H) < 1e-12:
            u0, f0, g = gradient(run)
            found[method["case"]] = {"run_id": run.run_id, "h": H, "u0": u0.tolist(), "rhor": f0,
                                     "gradient": g.tolist(), "build": method.get("build"), "zoning": method.get("zoning")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=1), encoding="utf-8")
    print({case: (entry["run_id"], round(float(np.linalg.norm(entry["gradient"])), 4)) for case, entry in found.items()})


def cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def port(arguments) -> dict:
    """The port's gradients at the baselines, against the Fortran's; one recorded run."""
    import breadcrumbs as bc
    import jax
    import jax.numpy as jnp
    from common import EXPERIMENT, problem, topology

    from laser_fusion import searchspace
    from laser_fusion.jaxmulti import integrate, search

    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": ARM}
    if arguments.smoke:
        os.environ.pop("BC_STAGE"), os.environ.pop("BC_ARM")
    reference = json.loads(arguments.fortran.read_text(encoding="utf-8"))
    tables = search.material_tables()
    cases = [case for case in arguments.cases if case in reference]
    method = {"name": "gradient-check", "experiment": EXPERIMENT, "stage": STAGE, "arm": ARM, "cases": cases,
              "port": "jax.grad of the best rho R through integrate.run_scan, lite physics, z100",
              "end_ns": arguments.end_ns, "max_steps": arguments.max_steps,
              "reference": {case: {"run_id": reference[case]["run_id"], "h": reference[case]["h"],
                                   "build": reference[case].get("build"), "zoning": reference[case].get("zoning")}
                            for case in cases}, "smoke": arguments.smoke}
    scratch = Path(tempfile.mkdtemp(prefix="gradcheck-"))
    results = {}
    with bc.run(project="laser-fusion", method=method, total=len(cases), unit="cases") as record:
        record.set_topology(topology())
        record.set_problem(problem(cases[0], "z100", "jax-lite"))
        for number, case in enumerate(cases):
            u0 = searchspace.baseline(case)
            cells = search.be_cells(u0)
            end_ns = arguments.end_ns
            while True:
                started = time.monotonic()

                def objective(u):
                    p, s, e = search.init_of(u, case, tables, cells, end_time_s=end_ns * 1e-9)
                    run = integrate.run_scan(p, s, e, integrate.LITE, max_steps=arguments.max_steps)
                    return run.best_rhor, (run.s.time, run.steps, run.best_time)

                (rhor, (end, steps, best_time)), g = jax.block_until_ready(
                    jax.jit(jax.value_and_grad(objective, has_aux=True))(jnp.asarray(u0)))
                seconds = time.monotonic() - started
                late = float(best_time) > 0.9 * end_ns * 1e-9 or float(end) < end_ns * 1e-9 * (1 - 1e-9)
                if not late or end_ns >= arguments.longest_ns:
                    break
                end_ns *= 2  # the best ρR came near the end: run longer
            g = np.asarray(g)
            theirs = np.asarray(reference[case]["gradient"], float)
            usable = np.isfinite(theirs) & np.isfinite(g)
            entry = {"u0": u0.tolist(), "port_rhor": float(rhor), "port_best_time_ns": float(best_time) * 1e9,
                     "port_end_ns": float(end) * 1e9, "port_steps": int(steps), "end_ns": end_ns, "seconds": seconds,
                     "fortran_rhor": reference[case]["rhor"], "port_gradient": g.tolist(), "fortran_gradient":
                     theirs.tolist(), "cosine": cosine(g[usable], theirs[usable]),
                     "norm_ratio": float(np.linalg.norm(g[usable]) / np.linalg.norm(theirs[usable])),
                     "coordinates": int(usable.sum())}
            results[case] = entry
            print(f"{case}: cosine {entry['cosine']:.4f}, |port|/|fortran| {entry['norm_ratio']:.3f}, port ρR "
                  f"{entry['port_rhor']:.5f} at {entry['port_best_time_ns']:.2f} ns (end {end_ns:g} ns), Fortran ρR "
                  f"{entry['fortran_rhor']:.5f}, {seconds:.0f} s", flush=True)
            record.metrics({f"cosine.{case}": entry["cosine"], f"norm_ratio.{case}": entry["norm_ratio"],
                            f"port_rhor.{case}": entry["port_rhor"]}, step=number)
            record.progress(number + 1)
            if arguments.out:
                arguments.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
        summary = {"cases": results, "cosines": {case: entry["cosine"] for case, entry in results.items()},
                   "gate": {"bar": 0.9, "holds": bool(results) and all(entry["cosine"] >= 0.9
                                                                        for entry in results.values())}}
        (scratch / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        record.artifact(scratch / "summary.json", category="result")
        record.metrics({"cosine.min": min(summary["cosines"].values()) if results else math.nan})
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    reader = commands.add_parser("fortran", help="the Fortran's gradients from the bucket")
    reader.add_argument("--out", type=Path, required=True)
    checker = commands.add_parser("port", help="the port's gradients and the cosines, recorded")
    checker.add_argument("--fortran", type=Path, required=True)
    checker.add_argument("--cases", type=lambda text: text.split(","), default=list(CASES))
    checker.add_argument("--end-ns", type=float, default=20.0)
    checker.add_argument("--longest-ns", type=float, default=40.0)
    checker.add_argument("--max-steps", type=int, default=6000)
    checker.add_argument("--out", type=Path, default=None, help="the per-case results as they come")
    checker.add_argument("--smoke", action="store_true", help="record under the experiment but no stage")
    arguments = parser.parse_args(argv)
    if arguments.command == "fortran":
        fortran(arguments.out)
    else:
        port(arguments)


if __name__ == "__main__":
    main()
