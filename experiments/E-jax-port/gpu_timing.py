"""E-jax-port: a timing smoke of the JAX port on one GPU, to size stage gradients-lite's Adam search: compile times,
the time and memory of one Adam step (value and gradient through `integrate.run_scan`) at several batch sizes, and
how many time steps the shared starts' runs take to 20 and to 100 ns. Recorded under the experiment with no stage.

In order, each part only while the budget (`--budget-min`) allows, its cost estimated from what came before:

1. A forward `integrate.run` of the first `--starts` shared starts, vmapped, to 20 ns and then in 20 ns chunks on to
   100 ns: the steps each start takes and its best ρR, which the starts' designs are also recorded with.
2. An Adam step at the largest batch, `run_scan` as long as the slowest of those starts needs to 20 ns: compile, run,
   and memory.
3. At the smaller batches, a short `run_scan` (`--probe-steps`), for the time a step costs.
4. A compilation alone at the largest batch as long as 100 ns needs, for its memory.

Under vmap, `run_scan`'s skipped steps cost as much as taken ones (a batched `lax.cond` becomes a select), so an Adam
step at a batch costs `max_steps` steps of the whole batch; the 100 ns costs follow from the measured time a step costs
and the measured steps.

    .venv/bin/python experiments/E-jax-port/gpu_timing.py 351nm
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

import adam  # noqa: E402
import breadcrumbs as bc  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from common import EXPERIMENT, record_results, topology  # noqa: E402

from laser_fusion import searchspace  # noqa: E402
from laser_fusion.design import violations  # noqa: E402
from laser_fusion.jaxmulti import integrate, search  # noqa: E402

def memory() -> dict:
    """The device's allocator statistics: bytes in use and their peak so far."""
    stats = jax.devices()[0].memory_stats() or {}
    return {key: int(stats[key]) for key in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if key in stats}


def analysis(compiled) -> dict:
    """XLA's own account of a compiled program's memory."""
    try:
        found = compiled.memory_analysis()
    except Exception:  # not every backend gives one
        return {}
    keys = ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes", "generated_code_size_in_bytes")
    return {key: int(getattr(found, key)) for key in keys if hasattr(found, key)}


def timed(function, *arguments):
    begun = time.perf_counter()
    result = jax.block_until_ready(function(*arguments))
    return result, time.perf_counter() - begun


def compile_timed(function, *arguments):
    begun = time.perf_counter()
    compiled = jax.jit(function).lower(*arguments).compile()
    return compiled, time.perf_counter() - begun


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case")
    parser.add_argument("--physics", choices=adam.PHYSICS, default="lite")
    parser.add_argument("--starts", type=int, default=64)
    parser.add_argument("--batches", type=lambda text: [int(b) for b in text.split(",")], default=[1, 16, 64])
    parser.add_argument("--probe-steps", type=int, default=200)
    parser.add_argument("--budget-min", type=float, default=22.0)
    parser.add_argument("--chunks-ns", type=lambda text: [float(t) for t in text.split(",")],
                        default=[20.0, 40.0, 60.0, 80.0, 100.0],
                        help="the forward run's chunk ends; the first and the last are the end times compared")
    parser.add_argument("--reserve-min", type=float, default=15.0, help="kept from the forward run for the gradients")
    parser.add_argument("--tables", type=Path, default=None)
    arguments = parser.parse_args(argv)
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    os.environ.pop("BC_STAGE", None), os.environ.pop("BC_ARM", None)  # a smoke: under the experiment, no stage
    began = time.monotonic()
    budget = arguments.budget_min * 60

    def left() -> float:
        return budget - (time.monotonic() - began)

    case, physics = arguments.case, adam.PHYSICS[arguments.physics]
    ends = arguments.chunks_ns
    END_NS = (ends[0], ends[-1])
    starts = searchspace.starts(case, arguments.starts)
    cells = search.be_cells(searchspace.starts(case, 256))  # the full search's count
    tables = search.material_tables(arguments.tables)
    largest = max(arguments.batches)
    device = jax.devices()[0]
    method = {"name": "gpu-timing", "experiment": EXPERIMENT, "case": case, "physics": arguments.physics,
              "starts": arguments.starts, "batches": arguments.batches, "probe_steps": arguments.probe_steps,
              "budget_min": arguments.budget_min, "chunks_ns": arguments.chunks_ns, "be_cells": cells, "zoning": "z100", "smoke": True,
              "device": {"platform": device.platform, "kind": getattr(device, "device_kind", "")}}
    found: dict = {"method": method, "forward": {}, "grad": {}, "estimates": {}}
    scratch = Path(tempfile.mkdtemp(prefix="gpu-timing-"))
    print(f"device {device.platform} {getattr(device, 'device_kind', '')}, {cells} Be cells", flush=True)

    with bc.run(project="laser-fusion", method=method, total=arguments.budget_min, unit="minutes") as record:
        record.set_topology(topology())
        record.set_problem(adam.jax_problem(case, arguments.physics, END_NS[1] * 1e-9, 0, cells))

        # 1. the forward run of the starts, in chunks
        u = jnp.asarray(starts)

        def begin(u):
            return integrate.start(*search.init_of(u, case, tables, cells, end_time_s=END_NS[1] * 1e-9))

        def advance(u, run_, t_end):
            p = search.init_of(u, case, tables, cells, end_time_s=END_NS[1] * 1e-9)[0]
            return integrate.resume(p, run_, physics, t_end)

        begin_compiled, begin_s = compile_timed(jax.vmap(begin), u)
        run_, _ = timed(begin_compiled, u)
        advance_compiled, advance_s = compile_timed(jax.vmap(advance, in_axes=(0, 0, None)), u, run_,
                                                    jnp.asarray(ends[0] * 1e-9))
        forward = found["forward"] = {"batch": len(starts), "compile_s": begin_s + advance_s, "chunks": []}
        print(f"forward: compiled in {forward['compile_s']:.0f} s", flush=True)
        reached, per_step = 0.0, None
        for end_ns in ends:
            if per_step is not None and per_step * 2500 > left() - arguments.reserve_min * 60:
                break
            before = np.asarray(run_.steps).max()
            run_, seconds = timed(advance_compiled, u, run_, jnp.asarray(end_ns * 1e-9))
            steps = np.asarray(run_.steps)
            per_step = seconds / max(1, steps.max() - before)
            reached = end_ns
            chunk = {"end_ns": end_ns, "seconds": seconds, "steps_max": int(steps.max()),
                     "steps_median": float(np.median(steps)), "steps": steps.tolist(),
                     "best_rhor": np.asarray(run_.best_rhor).tolist(),
                     "best_time_ns": (np.asarray(run_.best_time) * 1e9).tolist(), "memory": memory()}
            forward["chunks"].append(chunk)
            print(f"forward to {end_ns:g} ns: {seconds:.0f} s, steps max {steps.max()} median {np.median(steps):.0f}",
                  flush=True)
        forward["seconds_per_batch_step"] = per_step
        forward["reached_ns"] = reached
        final = forward["chunks"][-1]
        results = [{"rhor": rhor if math.isfinite(rhor) else math.nan, "rhor_time_ns": when,
                    "completed": bool(reached >= END_NS[1] and math.isfinite(rhor)), "steps": int(count),
                    "seconds": final["seconds"] / len(starts),
                    "violations": violations(searchspace.design_of(point, case))}
                   for point, rhor, when, count in zip(starts, final["best_rhor"], final["best_time_ns"],
                                                       final["steps"])]
        record_results(record, starts, results, step=0)
        steps20 = np.asarray(forward["chunks"][0]["steps"])
        steps100 = np.asarray(final["steps"]) if reached >= END_NS[1] else None
        record.metrics({"forward.compile_s": forward["compile_s"], "forward.reached_ns": reached,
                        "forward.seconds_per_batch_step": per_step, "steps20.max": int(steps20.max()),
                        "steps20.median": float(np.median(steps20)),
                        **({"steps100.max": int(steps100.max()), "steps100.median": float(np.median(steps100))}
                           if steps100 is not None else {})})

        # 2.–4. Adam steps: value and gradient through run_scan
        def grad_case(batch: int, max_steps: int, run: bool = True) -> dict:
            objective = adam.objective_of(case, tables, cells, physics, END_NS[1] * 1e-9, max_steps)
            function = jax.vmap(jax.value_and_grad(objective, has_aux=True))
            points = jnp.asarray(np.resize(starts, (batch, starts.shape[1])))
            compiled, compile_s = compile_timed(function, points)
            entry = {"batch": batch, "max_steps": max_steps, "compile_s": compile_s, "analysis": analysis(compiled)}
            if run:
                ((rhor, (end, steps, _)), gradient), seconds = timed(compiled, points)
                entry |= {"seconds": seconds, "seconds_per_step": seconds / max_steps, "memory": memory(),
                          "finite": bool(np.all(np.isfinite(np.asarray(gradient)))),
                          "end_ns": (np.asarray(end) * 1e9).tolist(), "rhor": np.asarray(rhor).tolist()}
            found["grad"][f"b{batch}-s{max_steps}" + ("" if run else "-compiled")] = entry
            print(f"grad batch {batch}, {max_steps} steps: compiled in {compile_s:.0f} s"
                  + (f", ran in {entry['seconds']:.1f} s" if run else ""), flush=True)
            prefix = f"grad.b{batch}.s{max_steps}" + ("" if run else ".compiled")
            record.metrics({f"{prefix}.{key}": value for key, value in entry.items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)})
            return entry

        need20 = int(math.ceil(steps20.max() * 1.05 / 100) * 100)
        compile_guess = forward["compile_s"] * 2
        main_entry = None
        if left() > compile_guess + need20 * per_step * 6:
            main_entry = grad_case(largest, need20)
        elif left() > compile_guess + arguments.probe_steps * per_step * 6:
            main_entry = grad_case(largest, arguments.probe_steps)
        compile_guess = max(compile_guess, main_entry["compile_s"] if main_entry else 0)
        for batch in sorted((b for b in arguments.batches if b != largest), reverse=True):
            if left() > compile_guess * 1.2 + 60:
                grad_case(batch, arguments.probe_steps)
        need100 = int(math.ceil(steps100.max() * 1.05 / 100) * 100) if steps100 is not None else None
        if need100 and need100 > (main_entry or {}).get("max_steps", 0) and left() > compile_guess * 1.2:
            grad_case(largest, need100, run=False)  # its memory alone

        # estimates: an Adam step at each batch and end time, from the time a step costs and the steps needed
        for key, entry in found["grad"].items():
            if "seconds_per_step" not in entry:
                continue
            batch = entry["batch"]
            for end_ns, steps in ((END_NS[0], steps20), (END_NS[1], steps100)):
                if steps is None:
                    continue
                groups = [steps[np.random.default_rng(k).permutation(len(steps))[:batch]].max() for k in range(200)]
                need = float(np.median(groups)) * 1.05
                found["estimates"][f"b{batch}-{end_ns:g}ns"] = {
                    "batch": batch, "end_ns": end_ns, "max_steps": need, "adam_step_s": need * entry["seconds_per_step"],
                    "from": key}
        (scratch / "timing.json").write_text(json.dumps(found, indent=1, default=float), encoding="utf-8")
        record.artifact(scratch / "timing.json", category="result")
        record.metrics({f"estimate.{key}.adam_step_s": value["adam_step_s"] for key, value in found["estimates"].items()})
    print(json.dumps({key: value for key, value in found.items() if key != "forward"}, default=float), flush=True)
    return found


if __name__ == "__main__":
    main()
