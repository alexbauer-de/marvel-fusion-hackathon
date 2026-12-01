"""Evaluate designs with MULTI-IFE for a search: one run per design in a scratch directory, the best volume-averaged
ρR read from its history, small data kept, many at once on a machine's cores.

    from laser_fusion import evaluate
    from laser_fusion.deck import Zoning
    found = evaluate.many(designs, Zoning(100, 0.6e-4), build="o3-exact", workers=32)

A search records its evaluations itself, as candidates of its own Breadcrumbs run; this module records nothing.
Its values are search values, labelled with their build and zoning (P-marvel-fusion-hackathon/R-claim-at-scoring-zoning).
"""

import math
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from laser_fusion import brief, multi
from laser_fusion.deck import Zoning, tables_of, write_deck
from laser_fusion.design import Design, violations
from laser_fusion.score import best_over_time

OUTPUT_INTERVAL_S = 0.02e-9
"""A record every 0.02 ns, as E-pipeline-check's design runs."""
MAX_STEP_S = 10e-12
"""The 10 ps longest step every design run of the programme takes since E-pipeline-check's decision."""
TIMEOUT_S = 1800.0


def one(design: Design, zoning: Zoning, build: str = "standard", max_step_s: float = MAX_STEP_S,
        scratch: Path | None = None) -> dict:
    """Run one design and score it.
    Args:
        design: The design.
        zoning: Its cells.
        build: One of `multi.BUILDS`.
        max_step_s: The longest time step.
        scratch: Where its run directory goes, deleted afterwards; the system's temporary directory by default.
    Returns:
        `rhor`, its time and radius, `violations`, `completed`, the energies MULTI-IFE printed (`delas`, `laser`,
        `derad`, `defus`, in erg), `steps`, and `seconds`; `rhor` is NaN where the run failed or a value was not
        finite, and every design that fails `violations` is still run, so that a search sees its value.
    """
    installation = multi.install(build=build)
    started = time.monotonic()
    directory = Path(tempfile.mkdtemp(prefix="multi-", dir=scratch))
    found = {"violations": violations(design), "completed": False, "rhor": math.nan, "rhor_time_ns": math.nan,
             "rhor_radius_um": math.nan}
    try:
        history = multi.run(installation, write_deck(design, zoning, OUTPUT_INTERVAL_S, brief.END_TIME_S, max_step_s),
                            tables_of(design), directory, timeout_s=TIMEOUT_S)
        stdout = (directory / "stdout.txt").read_text(encoding="utf-8", errors="replace")
        energies = multi.read_energies(stdout)
        best = best_over_time(multi.read_records(history), dt_cells=zoning.dt_cells)
        finite = np.isfinite(best.rhor) and all(np.isfinite(value) for value in energies.values())
        found |= {key: energies.get(key, math.nan) for key in ("delas", "laser", "derad", "defus")}
        found |= {"steps": energies.get("istep"), "completed": bool(finite and "normal program termination" in stdout)}
        if finite:
            found |= {"rhor": float(best.rhor), "rhor_time_ns": float(best.time_s * 1e9),
                      "rhor_radius_um": float(best.radius_cm * 1e4)}
    except Exception as error:  # a failed run is a value for the search, not an end of it
        found["error"] = f"{type(error).__name__}: {error}"[:500]
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    found["seconds"] = time.monotonic() - started
    return found


def many(designs: list[Design], zoning: Zoning, build: str = "standard", workers: int = 1,
         max_step_s: float = MAX_STEP_S, scratch: Path | None = None, done=None) -> list[dict]:
    """Run designs, `workers` at a time, each one process on one core.
    Args:
        designs: The designs.
        zoning: Their cells.
        build: One of `multi.BUILDS`.
        workers: How many run at once.
        max_step_s: The longest time step.
        scratch: Where run directories go.
        done: Called as `done(index, found)` as each ends, such as to record it at once.
    Returns:
        Each design's result, in the designs' order.
    """
    multi.install(build=build)
    results: list[dict | None] = [None] * len(designs)

    def task(index: int) -> None:
        results[index] = one(designs[index], zoning, build, max_step_s, scratch)
        if done is not None:
            done(index, results[index])

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(task, range(len(designs))))
    return results
