"""One loop of E-surrogate-search's stage `propose` as one Breadcrumbs run: an ensemble trained on E-design-search's
candidates of one family and case proposes a batch as large as the node's cores less one, the batch runs on the search
cells with the search build, the ensemble learns from it, and round after round until the deadline; every third round
the best design not yet rescored runs on the scoring cells with the standard build beside the next rounds.

Six loops, numbered 0 to 5: free-be-w at 351, 527 and 1053 nm, then kidder-be. Every round writes the loop's ten best
designs to `<out>/<label>/top.json` and every rescore to `rescores.json`, in E-design-search's entries, from which
they are handed to its finalists.

    uv run python experiments/E-surrogate-search/loop.py 0 --data candidates.json --until 2026-12-01T15:15:00+01:00
    uv run python experiments/E-surrogate-search/loop.py 0 --data candidates.json --rounds 1 --workers 2 --smoke
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path

import breadcrumbs as bc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surrogate import Ensemble, load, propose  # noqa: E402

from laser_fusion import brief, multi  # noqa: E402
from laser_fusion.search import (FAMILIES, MAX_STEP_S, OUTPUT_INTERVAL_S, RESCORE, SEARCH_ZONING, Settings,  # noqa: E402
                                 describe, evaluate)

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-surrogate-search"
STAGE = "propose"
LOOPS = [("free-be-w", case) for case in brief.CASES] + [("kidder-be", case) for case in brief.CASES]
ARMS = {"free-be-w": "ucb-free", "kidder-be": "ucb-kidder"}
KAPPA = 1.0
FIRST_STEPS = 1500
ROUND_STEPS = 300
RESCORE_EVERY = 3
TOP = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("index", type=int, help="which loop, 0 to 5")
    parser.add_argument("--data", type=Path, required=True, help="the searches' candidates, from extract.py")
    parser.add_argument("--until", help="when the loop ends, ISO 8601 with its offset; else after --rounds")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 2))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("E_SURROGATE_OUT",
                                                                         Path.home() / "e-surrogate-search")))
    parser.add_argument("--smoke", action="store_true", help="record under the experiment but no stage or arm")
    arguments = parser.parse_args()
    family, case = LOOPS[arguments.index]
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    if arguments.smoke:
        os.environ.pop("BC_STAGE", None), os.environ.pop("BC_ARM", None)
    else:
        os.environ["BC_STAGE"], os.environ["BC_ARM"] = STAGE, ARMS[family]
    until = datetime.fromisoformat(arguments.until).timestamp() if arguments.until else None
    label = f"{family}-{case}"
    run(arguments.index, family, case, arguments.data, until, arguments.rounds, max(2, arguments.workers),
        arguments.out / label, arguments.smoke)


def run(index: int, family_name: str, case: str, data_path: Path, until: float | None, rounds: int | None,
        workers: int, out: Path, smoke: bool) -> None:
    family = FAMILIES[family_name]
    batch = workers - 1  # one core stays for the rescore
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    total_s = (until - started) if until else None
    data = load(data_path, family_name, case)
    seed = 20261201 + 100 * index
    method = {"name": "surrogate-ucb", "experiment": EXPERIMENT, "loop": f"{family_name}-{case}", "index": index,
              "family": family_name, "case": case, "seed": seed, "batch": batch, "kappa": KAPPA,
              "ensemble": {"members": 5, "hidden": [256, 256], "activation": "silu", "target": "log rhor",
                           "first_steps": FIRST_STEPS, "round_steps": ROUND_STEPS, "minibatch": 256, "rate": 1e-3},
              "proposal": {"starts": 256, "anchors": "the 32 best designs so far", "trust_box_half_width": 0.1,
                           "steps": 150, "rate": 0.01, "min_rms_distance": 0.02},
              "searches_data": {"file": data_path.name, "designs": int(len(data.rhor)),
                                "searches": sorted(set(data.search.tolist()))},
              "smoke": smoke, "search_build": multi.SEARCH_BUILD,
              "search_zoning": {"dt_cells": SEARCH_ZONING.dt_cells, "ablator_cell_cm": SEARCH_ZONING.ablator_cell_cm},
              "rescore_every": RESCORE_EVERY, "rescore_build": RESCORE.build, "max_step_s": MAX_STEP_S,
              "output_interval_s": OUTPUT_INTERVAL_S, "until": until,
              "parameters": [{"name": p.name, "unit": p.unit, "low": p.low, "high": p.high, "log": p.log}
                             for p in family.parameters]}
    with bc.run(project="laser-fusion", method=method, total=total_s, unit="s" if total_s else None) as record:
        record.set_topology(bc.Topology([bc.Parameter(p.name, p.unit) for p in family.parameters],
                                        properties={"family": family_name, "case": case}))
        record.set_problem(bc.Problem(
            simulator=bc.Simulator("multi-ife", settings={
                "release": "m150304", "build": multi.SEARCH_BUILD, "case": case, "dt_cells": SEARCH_ZONING.dt_cells,
                "ablator_cell_cm": SEARCH_ZONING.ablator_cell_cm, "max_step_s": MAX_STEP_S,
                "output_interval_s": OUTPUT_INTERVAL_S, "fixed": brief.FIXED_PARAMETERS}),
            objective=bc.Objective("volume-averaged-rhor", direction="max", settings={
                "registry": "P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor", "unit": "g/cm2",
                "zoning": "search cells"}),
            metadata={"case": case, "family": family_name}))
        print(f"{family_name}-{case}: batch {batch}, {len(data.rhor)} designs of the searches, out {out}", flush=True)
        _loop(record, family_name, case, data, until, rounds, workers, batch, out, started, seed)


def _loop(record, family_name: str, case: str, data, until, rounds, workers: int, batch: int, out: Path,
          started: float, seed: int) -> None:
    family = FAMILIES[family_name]
    known = data.x.copy()
    good = data.rhor > 0
    x_train, y_train = data.x[good], np.log(data.rhor[good])
    searches_best = float(data.rhor.max(initial=0.0))
    ensemble = Ensemble(known.shape[1], seed=seed)
    loss = ensemble.fit(x_train, y_train, FIRST_STEPS)
    record.metrics({"fit.loss": loss, "searches.best": searches_best, "searches.designs": len(data.rhor)}, step=0,
                   units={"searches.best": "g/cm2"})
    own: list[dict] = []  # every own design with its result
    rescored_keys: set[bytes] = set()
    best_rescored = 0.0
    pending: Future | None = None
    pending_entry: dict | None = None
    simulate = partial(evaluate, settings=Settings(build=multi.SEARCH_BUILD))
    round_index = 0
    with ProcessPoolExecutor(max_workers=batch) as pool, ThreadPoolExecutor(max_workers=1) as rescorer:
        while True:
            best_x = x_train[np.argsort(-y_train)[:32]]
            unit, mean, spread = propose(ensemble, family, case, known, best_x, batch, kappa=KAPPA,
                                         seed=seed + round_index)
            designs = [family.design(case, u) for u in unit]
            results = list(pool.map(simulate, designs))
            values = [result["rhor"] for result in results]
            physical = [[family.values(u)[p.name] for p in family.parameters] for u in unit]
            candidates = record.candidates(np.array(physical, dtype=np.float64), step=round_index)
            outputs = [{key: result[key] for key in ("rhor", "rhor_time_ns", "rhor_radius_cm", "rhor_mass_fraction",
                                                     "convergence", "i_lambda_squared", "peak_intensity",
                                                     "completed", "stopped_early", "wall_s", "t_end_ns")
                        if result[key] is not None}
                       | {"violations": len(result["violations"]), "predicted_rhor": float(np.exp(m)),
                          "predicted_log_spread": float(s)}
                       for result, m, s in zip(results, mean, spread)]
            evaluations = record.evaluations(candidates, outputs)
            record.metrics({"rhor": values, "is_feasible": [not result["violations"] for result in results],
                            "rhor.predicted": [float(np.exp(m)) for m in mean]},
                           evaluations=evaluations, objective=record.objective_id)
            for u, value, result, m, s in zip(unit, values, results, mean, spread):
                own.append({"u": np.asarray(u), "rhor": value, "result": result, "predicted": float(np.exp(m)),
                            "spread": float(s)})
            known = np.vstack([known, unit])
            fresh = np.array(values) > 0
            if fresh.any():
                x_train = np.vstack([x_train, unit[fresh]])
                y_train = np.concatenate([y_train, np.log(np.array(values)[fresh])])
            loss = ensemble.fit(x_train, y_train, ROUND_STEPS, rescale=False)
            ranked = sorted(own, key=lambda item: -item["rhor"])
            own_best = ranked[0]["rhor"]
            elapsed = time.time() - started
            completed = sum(result["completed"] for result in results)
            record.metrics({"round": round_index, "rhor.search_best": own_best, "rhor.round_best": max(values),
                            "rhor.predicted_mean": float(np.exp(mean).mean()), "round.completed": completed,
                            "round.wall_s_max": max(result["wall_s"] for result in results), "fit.loss": loss,
                            "t_h": elapsed / 3600},
                           step=round_index + 1, units={"rhor.search_best": "g/cm2", "rhor.round_best": "g/cm2",
                                                        "rhor.predicted_mean": "g/cm2", "round.wall_s_max": "s"})
            if until:
                record.progress(min(elapsed, until - started))
            _write_top(out, family_name, case, ranked)
            print(f"{datetime.now():%H:%M:%S} round {round_index}: best {own_best:.4f} (searches {searches_best:.4f}), "
                  f"round {max(values):.4f}, predicted {np.exp(mean).max():.4f}, {completed}/{len(results)} completed",
                  flush=True)

            if pending is not None and pending.done():
                best_rescored = _take_rescore(record, pending, pending_entry, out, best_rescored)
                pending = None
            if pending is None and round_index % RESCORE_EVERY == 0:
                leader = next((item for item in ranked if item["u"].tobytes() not in rescored_keys
                               and item["rhor"] > 0), None)
                if leader is not None:
                    rescored_keys.add(leader["u"].tobytes())
                    directory = out / "rescores" / f"round{round_index:04d}"
                    design = family.design(case, leader["u"])
                    pending = rescorer.submit(evaluate, design, replace(RESCORE, keep_directory=directory))
                    pending_entry = _entry(family_name, case, leader) | {"round": round_index,
                                                                           "input": str(directory / "fort.12")}
            round_index += 1
            if rounds is not None and round_index >= rounds:
                break
            if until is not None and time.time() >= until:
                break
        if pending is not None:
            best_rescored = _take_rescore(record, pending, pending_entry, out, best_rescored)
    record.metrics({"rhor.rescored_final_best": best_rescored, "rounds": round_index,
                    "rhor.search_final_best": max((item["rhor"] for item in own), default=0.0)},
                   units={"rhor.rescored_final_best": "g/cm2", "rhor.search_final_best": "g/cm2"})
    for name in ("top.json", "rescores.json"):
        if (out / name).exists():
            record.artifact(out / name, category="result")
    print(f"{family_name}-{case}: done after {round_index} rounds, rescored best {best_rescored:.4f} g/cm²", flush=True)


def _entry(family_name: str, case: str, item: dict) -> dict:
    """A design in E-design-search's entries for its finalists."""
    family = FAMILIES[family_name]
    return {"search": f"surrogate {family_name} {case}", "family": family_name, "case": case,
            "search_rhor": item["rhor"], "predicted_rhor": item["predicted"],
            "i_lambda_squared": item["result"]["i_lambda_squared"], "convergence": item["result"]["convergence"],
            "parameters": family.values(item["u"]), "design": describe(family.design(case, item["u"]))}


def _take_rescore(record, future: Future, entry: dict, out: Path, best_rescored: float) -> float:
    """Record a rescore once it ends, keep its entry, and return the rescored best so far."""
    result = future.result()
    best_rescored = max(best_rescored, result["rhor"])
    entry = entry | {"rescored_rhor": result["rhor"], "completed": result["completed"], "ended": result["ended"],
                     "rhor_time_ns": result["rhor_time_ns"], "convergence": result["convergence"],
                     "i_lambda_squared": result["i_lambda_squared"], "wall_s": result["wall_s"],
                     "violations": result["violations"], "rescored_at": time.time()}
    path = out / "rescores.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    entries.append(entry)
    _write(path, entries)
    step = entry["round"]
    record.metrics({"rhor.rescored": result["rhor"], "rhor.rescored_best": best_rescored,
                    "rhor.rescored_search": entry["search_rhor"], "rescore.wall_s": result["wall_s"],
                    "rescore.i_lambda_squared": result["i_lambda_squared"]},
                   step=step, units={"rhor.rescored": "g/cm2", "rhor.rescored_best": "g/cm2",
                                     "rhor.rescored_search": "g/cm2", "rescore.wall_s": "s",
                                     "rescore.i_lambda_squared": "W um2/cm2"})
    if Path(entry["input"]).exists():
        record.artifact(Path(entry["input"]), category="input", step=step)
    print(f"{datetime.now():%H:%M:%S} rescore of round {step}: {result['rhor']:.4f} g/cm² on the scoring cells "
          f"(search {entry['search_rhor']:.4f}), {result['wall_s']:.0f} s, {result['ended']}", flush=True)
    return best_rescored


def _write_top(out: Path, family_name: str, case: str, ranked: list[dict]) -> None:
    """Write the loop's ten best distinct designs so far, by their search-cell ρR."""
    top = [_entry(family_name, case, item) for item in ranked if item["rhor"] > 0][:TOP]
    _write(out / "top.json", top)


def _write(path: Path, value) -> None:
    partial_path = path.with_name(path.name + ".partial")
    partial_path.write_text(json.dumps(value, indent=1, default=float), encoding="utf-8")
    os.replace(partial_path, path)


if __name__ == "__main__":
    main()
