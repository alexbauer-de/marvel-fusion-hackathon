"""E-jax-port, stages port-lite and port-full: one of E-pipeline-check's twelve designs run in the JAX port to 100 ns
under jit on a CPU, as one Breadcrumbs run, its best volume-averaged ρR to compare with the Fortran's with the same
physics (the census's no-ion-conduction arm for the lite port, which leaves out burn and ion heat conduction).

    uv run --group jax python experiments/E-jax-port/port_lite.py commands > port-lite.txt   # laser_fusion.cluster
    uv run --group jax python experiments/E-jax-port/port_lite.py one 351nm-d2 [--physics full] [--threads N]
    uv run --group jax python experiments/E-jax-port/port_lite.py one 351nm-baseline --smoke 0.05

A run records its progress in simulated nanoseconds every `--chunk-ns`, and at the end the best ρR over the records
`fort.10` would hold (every 0.02 ns, `rhor.final_best`) and over every step (`rhor.best_any_step`), the energies, the
steps and tries, the wall and compile times, and whether it completed, with a small `summary.json` as its only
artifact. A state that turns non-finite ends the run as not completed. The tables come from the MULTI-IFE home
(`LASER_FUSION_MULTI_HOME`). `--threads N` caps XLA's CPU threads (set before JAX starts); the port is mostly
sequential, so one or two suffice.
"""

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "E-pipeline-check"))

EXPERIMENT = "P-marvel-fusion-hackathon/T-differentiable-multi/E-jax-port"
ARMS = {"lite": ("port-lite", "jax-lite"), "full": ("port-full", "jax-full")}
"""Each physics' stage and arm."""
RUNS = HERE.parents[1] / ".local" / "runs" / "E-jax-port"
SCRIPT = "experiments/E-jax-port/port_lite.py"
ERG_PER_KJ = 1e10


def designs() -> dict:
    """E-pipeline-check's twelve designs by label, as the census runs them."""
    from census import twelve

    return twelve()


def commands(physics: str) -> list[str]:
    """One command line per design for `laser_fusion.cluster batch`, run from the project's directory."""
    _, arm = ARMS[physics]
    option = "" if physics == "lite" else " --physics full"
    return [f"BC_ARM={arm} .venv/bin/python {SCRIPT} one {label}{option}" for label in designs()]


def limit_threads(threads: int | None) -> None:
    """Cap XLA's CPU threads; must run before JAX starts."""
    if threads is None:
        return
    # XLA's CPU thread pool has no flag of its own on Linux, where a flag without "--" is read as a file name: one
    # thread turns Eigen's pool off; more leave XLA to size its pool, the job's CPUs bounding it
    flags = "--xla_cpu_multi_thread_eigen=false" if threads == 1 else ""
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flags).strip()


def one(label: str, physics_name: str, smoke_ns: float | None, chunk_ns: float) -> dict:
    """Run and record one design."""
    import breadcrumbs as bc
    import jax
    import jax.numpy as jnp
    import numpy as np

    import designs as pipeline  # E-pipeline-check's settings
    from laser_fusion import brief, multi
    from laser_fusion.deck import SCORING
    from laser_fusion.jaxmulti import integrate, init_design, tables
    from laser_fusion.materials import MATERIALS

    case, shape = designs()[label]
    design = shape.design(case)
    stage, arm = ARMS[physics_name]
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    if smoke_ns is None:
        os.environ["BC_STAGE"], os.environ["BC_ARM"] = stage, arm
    else:  # a smoke run is recorded under the experiment but no stage, as E-pipeline-check's are
        os.environ.pop("BC_STAGE", None), os.environ.pop("BC_ARM", None)
    end_s = brief.END_TIME_S if smoke_ns is None else smoke_ns * 1e-9
    physics = integrate.LITE if physics_name == "lite" else integrate.FULL
    directory = RUNS / ("smoke" if smoke_ns is not None else stage) / label
    directory.mkdir(parents=True, exist_ok=True)
    method = {"name": "multi-ife-jax", "experiment": EXPERIMENT, "stage": None if smoke_ns else stage,
              "arm": None if smoke_ns else arm, "design_label": label, "case": case, "shape": asdict(shape),
              "zoning": {"name": "scoring", **asdict(SCORING)}, "max_step_s": pipeline.MAX_STEP_S,
              "output_interval_s": pipeline.OUTPUT_INTERVAL_S, "end_time_s": end_s, "smoke": smoke_ns is not None,
              "physics": {"name": physics_name, **asdict(physics)}, "port": "laser_fusion.jaxmulti, float64, jit",
              "jax": jax.__version__, "jaxlib": __import__("jaxlib").__version__,
              "platform": {"system": platform.platform(), "machine": platform.machine(),
                           "processor": platform.processor(), "python": platform.python_version(),
                           "devices": [str(device) for device in jax.devices()]},
              "xla_flags": os.environ.get("XLA_FLAGS", ""),
              "measurement": "the port against the Fortran with the same physics; never a candidate"}
    with bc.run(project="laser-fusion", method=method, total=end_s * 1e9, unit="ns simulated") as record:
        print(f"{label}: {stage if smoke_ns is None else 'smoke'}/{arm} to {end_s * 1e9:g} ns", flush=True)
        begun = time.perf_counter()
        directory_tables = multi.DEFAULT_HOME / "MULTI-IFE-2015" / "tables"
        names = list(dict.fromkeys(["DT"] + [layer.material for layer in design.ablators]))
        definitions = [tables.definition_of(MATERIALS[name], prefix="") for name in names]
        mats = dict(zip(names, tables.read_material_data(definitions, directory=directory_tables)))
        p, s, e = init_design.init(design, SCORING, tables=mats, output_interval_s=pipeline.OUTPUT_INTERVAL_S,
                                   end_time_s=end_s, max_step_s=pipeline.MAX_STEP_S)
        run = integrate.start(p, s, e)

        def advance(p, run, t_end):
            return integrate.resume(p, run, physics, t_end)

        compiling = time.perf_counter()
        compiled = jax.jit(advance).lower(p, run, 0.0).compile()
        compile_s = time.perf_counter() - compiling
        t, finite, ended = 0.0, True, ""
        while float(run.s.time) < end_s:
            t = min(end_s, t + chunk_ns * 1e-9)
            run = jax.block_until_ready(compiled(p, run, t))
            finite = all(bool(jnp.all(jnp.isfinite(getattr(run.s, name)))) for name in ("time", "x", "v", "r", "ee",
                                                                                        "ei"))
            if not finite:
                ended = f"the state turned non-finite by step {int(run.steps)}"
                break
            record.progress(float(run.s.time) * 1e9)
            print(f"{float(run.s.time) * 1e9:8.3f} ns  steps {int(run.steps):6d}  tries {int(run.tries):6d}  "
                  f"best ρR {float(run.best_rhor):.5f}  records' {float(run.record_rhor):.5f}  "
                  f"{time.perf_counter() - begun:6.0f} s", flush=True)
        wall_s = time.perf_counter() - begun
        completed = finite and float(run.s.time) >= end_s
        summary = {"label": label, "case": case, "stage": stage, "arm": arm, "smoke": smoke_ns is not None,
                   "completed": completed, "ended": ended, "t_end_ns": float(run.s.time) * 1e9,
                   "rhor": float(run.record_rhor), "rhor_time_ns": float(run.record_time) * 1e9,
                   "rhor_best_any_step": float(run.best_rhor), "rhor_best_any_step_time_ns": float(run.best_time) * 1e9,
                   "records": int(run.records), "istep": int(run.steps), "itry": int(run.tries),
                   "wall_s": wall_s, "compile_s": compile_s,
                   **{f"{name}_kj": float(getattr(run.e, name)) / ERG_PER_KJ for name in ("delas", "laser", "derad")}}
        metrics = {"wall_s": wall_s, "compile_s": compile_s, "completed": completed, "t_end_ns": summary["t_end_ns"],
                   "energy.istep": summary["istep"], "energy.itry": summary["itry"]}
        metrics |= {f"energy.{name}_kj": summary[f"{name}_kj"] for name in ("delas", "laser", "derad")
                    if np.isfinite(summary[f"{name}_kj"])}
        if np.isfinite(summary["rhor"]):
            metrics["rhor.final_best"] = summary["rhor"]
        if np.isfinite(summary["rhor_best_any_step"]):
            metrics["rhor.best_any_step"] = summary["rhor_best_any_step"]
        units = {"wall_s": "s", "compile_s": "s", "t_end_ns": "ns", "rhor.final_best": "g/cm2",
                 "rhor.best_any_step": "g/cm2", **{f"energy.{name}_kj": "kJ" for name in ("delas", "laser", "derad")}}
        record.metrics(metrics, units={name: unit for name, unit in units.items() if name in metrics})
        (directory / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        record.artifact(directory / "summary.json", category="result")
    print(json.dumps(summary), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    subcommands = parser.add_subparsers(dest="command", required=True)
    running = subcommands.add_parser("one", help="run and record one design")
    running.add_argument("label", help="a design of E-pipeline-check's twelve, such as 351nm-baseline or 351nm-d2")
    running.add_argument("--physics", choices=tuple(ARMS), default="lite")
    running.add_argument("--threads", type=int, default=None, help="cap XLA's CPU threads")
    running.add_argument("--smoke", type=float, metavar="END_NS", help="a smoke run to this simulated time")
    running.add_argument("--chunk-ns", type=float, default=1.0, help="simulated time between progress records")
    listing = subcommands.add_parser("commands", help="print the twelve runs as a command file")
    listing.add_argument("--physics", choices=tuple(ARMS), default="lite")
    arguments = parser.parse_args()
    if arguments.command == "commands":
        print("\n".join(commands(arguments.physics)))
        return
    limit_threads(arguments.threads or (int(os.environ["PORT_THREADS"]) if os.environ.get("PORT_THREADS") else None))
    one(arguments.label, arguments.physics, arguments.smoke, min(arguments.chunk_ns, arguments.smoke or 1e9))


if __name__ == "__main__":
    main()
