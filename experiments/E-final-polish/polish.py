"""E-final-polish: polish each wavelength's best rescored designs of E-design-search on the scoring cells with the
standard build, by finite-difference gradients with a line search or by a pattern search, and hand every fully
rescored improvement to E-design-search's finalists.

    polish.py pick                       # at 15:00: each wavelength's two best rescored designs into picks.json
    polish.py pick --repick              # at 15:16: a better final rescore replaces each wavelength's weaker start
    polish.py report                     # the ratio check: how unevenly the search cells misjudge designs
    polish.py scan 351nm-1               # the smoke's step scan and early-stop timing on a start
    polish.py run gradient 351nm-1 --steps-until 2026-12-01T15:31:00+01:00
    polish.py merge                      # rebuild every polish/<case>/polished.json from the runs' own files

Folders, on the cluster: E-design-search's searches in `$E_DESIGN_SEARCH_OUT` (default ~/e-design-search), one
folder per search, `<family>-<case>-<start>/rescores.json`; this experiment's picks in `<out>/polish/picks.json`; each
polish run's improvements in `<out>/polish/<case>/runs/<run>.json` with their inputs beside; the hand-off file
`<out>/polish/<case>/polished.json`, the merge of its case's runs, which the finalists read at about 15:36.
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from laser_fusion import brief
from laser_fusion.deck import SCORING
from laser_fusion.design import violations
from laser_fusion.polish import central_differences, choose_step, make
from laser_fusion.search import (FAMILIES, MAX_STEP_S, OUTPUT_INTERVAL_S, RESCORE, SEARCH_ZONING, Settings, describe,
                                 design_of, evaluate)

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-final-polish"
CASES = tuple(brief.CASES)
STEP = Settings(build=os.environ.get("POLISH_STEP_BUILD", "standard"), zoning=SCORING, early_stop=True,
                timeout_s=900.0)
"""A polish step: the standard build on the scoring cells, stopped once compression is over (the smoke checks that
this leaves ρR unchanged); every improvement is then rerun in full with RESCORE."""
SCAN_STEPS = (0.001, 0.003, 0.01, 0.03)
CLIMB_STEP = 0.003
"""The climb's central-difference step in the unit cube, inside the 0.001–0.01 E-jax-port found clean on z100."""
STARTS_PER_CASE = 2


POLISH_DIR: Path | None = None
"""Where picks and polished designs go; None for `<out>/polish`, the hand-off; the smoke gives a folder of its own."""


def default_out() -> Path:
    return Path(os.environ.get("E_DESIGN_SEARCH_OUT", Path.home() / "e-design-search"))


def polish_dir(out: Path) -> Path:
    return POLISH_DIR if POLISH_DIR is not None else out / "polish"


def parse_label(name: str) -> tuple[str, str, str] | None:
    """A search folder's family, case and start, or None for a folder that is no search."""
    for case in CASES:
        marker = f"-{case}-"
        if marker in name:
            family, start = name.split(marker, 1)
            if family in FAMILIES:
                return family, case, start
    return None


def rescored_designs(out: Path) -> list[dict]:
    """Every completed rescore of every search inside the brief, with its search's label, family and case."""
    found = []
    for path in sorted(out.glob("*/rescores.json")):
        parsed = parse_label(path.parent.name)
        if parsed is None:
            continue
        family, case, _ = parsed
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for entry in entries:
            if entry.get("completed") and not entry.get("violations") and float(entry.get("rescored_rhor") or 0) > 0:
                found.append(entry | {"search": path.parent.name, "family": family, "case": case,
                                      "key": f"{path.parent.name}@{entry.get('generation')}"})
    return found


def fingerprint(entry: dict) -> str:
    return json.dumps({k: round(float(v), 6) for k, v in sorted(entry["parameters"].items())})


def ranked_designs(out: Path) -> list[dict]:
    """E-design-search's live ranking: each case's best distinct designs from every source, rescored on the scoring
    cells with the standard build; those of a known family only."""
    found = []
    for case in CASES:
        path = out / "submissions" / "live" / case / "ranking.json"
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for entry in entries:
            if entry.get("family") in FAMILIES and float(entry.get("rescored_rhor") or 0) > 0:
                origin = str(entry.get("origin") or "ranking")
                labels = [word for word in re.split(r"[\s,;:@#()]+", origin) if parse_label(word)]
                search = labels[0] if labels else origin
                found.append(entry | {"case": case, "search": search, "key": f"{origin}#{fingerprint(entry)[:60]}"})
    return found


def polished_entries(out: Path, case: str) -> list[dict]:
    try:
        return json.loads((polish_dir(out) / case / "polished.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def slot_of(entry: dict) -> str:
    if entry.get("slot"):
        return entry["slot"]
    run, case = str(entry.get("run", "")), str(entry.get("case", ""))
    return f"{case}-{run.split(case + '-', 1)[1].split('-', 1)[0]}" if case and case + "-" in run else run


def best_polished(out: Path, case: str) -> float:
    path = polish_dir(out) / case / "polished.json"
    try:
        return max((float(entry["rescored_rhor"]) for entry in json.loads(path.read_text(encoding="utf-8"))),
                   default=0.0)
    except (OSError, ValueError):
        return 0.0


def pick(out: Path, repick: bool) -> dict:
    """Write picks.json: each case's two best rescored designs from different searches; on a re-pick, a design better
    than both starts and than every polished design so far replaces the weaker start."""
    path = polish_dir(out) / "picks.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": 0, "slots": {}}
    designs = rescored_designs(out) + ranked_designs(out)
    slots = dict(previous["slots"])
    for case in CASES:
        ranked = sorted((d for d in designs if d["case"] == case), key=lambda d: -float(d["rescored_rhor"]))
        if not repick or not all(f"{case}-{k}" in slots for k in range(1, STARTS_PER_CASE + 1)):
            chosen, searches, prints = [], set(), set()
            for entry in ranked:
                if entry["search"] not in searches and fingerprint(entry) not in prints:
                    chosen.append(entry)
                    searches.add(entry["search"])
                    prints.add(fingerprint(entry))
                if len(chosen) == STARTS_PER_CASE:
                    break
            for k, entry in enumerate(chosen, 1):
                slots[f"{case}-{k}"] = entry
            continue
        # A climb whose full rerun beats its start and what that start's polishes reached takes the start's place.
        polished = polished_entries(out, case)
        for k in range(1, STARTS_PER_CASE + 1):
            slot = f"{case}-{k}"
            climbs = [e for e in polished if e.get("method") == "climb" and slot_of(e) == slot
                      and e.get("start") == slots[slot]["key"]]
            if not climbs:
                continue
            climbed = max(climbs, key=lambda e: float(e["rescored_rhor"]))
            reached = max([float(slots[slot]["rescored_rhor"])] +
                          [float(e["rescored_rhor"]) for e in polished
                           if e.get("method") in ("gradient", "pattern") and slot_of(e) == slot])
            if float(climbed["rescored_rhor"]) > reached:
                slots[slot] = climbed | {"search": f"climb-{slot}", "key": f"{climbed['run']}@{climbed['round']}"}
                print(f"{slot}: the climb's {float(climbed['rescored_rhor']):.4f} replaces its start (reached "
                      f"{reached:.4f})")
        current = [slots[f"{case}-{k}"] for k in range(1, STARTS_PER_CASE + 1)]
        bar = max(max(float(c["rescored_rhor"]) for c in current), best_polished(out, case))
        keys = {c["key"] for c in current} | {fingerprint(c) for c in current}
        fresh = [d for d in ranked if d["key"] not in keys and fingerprint(d) not in keys
                 and float(d["rescored_rhor"]) > bar]
        if fresh:
            weaker = min(range(STARTS_PER_CASE), key=lambda k: float(current[k]["rescored_rhor"]))
            slots[f"{case}-{weaker + 1}"] = fresh[0]
            print(f"{case}: slot {weaker + 1} switches to {fresh[0]['key']} at {float(fresh[0]['rescored_rhor']):.4f}"
                  f" (bar {bar:.4f})")
    picks = {"version": previous["version"] + 1, "picked_at": datetime.now().astimezone().isoformat(),
             "slots": slots}
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, picks)
    for slot, entry in sorted(slots.items()):
        print(f"{slot}: {entry['key']} rescored {float(entry['rescored_rhor']):.4f} g/cm2")
    return picks


def report(out: Path) -> None:
    """The ratio check: rescored ρR over search ρR across every rescore, per case."""
    designs = rescored_designs(out)
    for case in CASES:
        ratios = [float(d["rescored_rhor"]) / float(d["search_rhor"]) for d in designs
                  if d["case"] == case and float(d.get("search_rhor") or 0) > 0]
        if ratios:
            print(f"{case}: {len(ratios)} rescores, rescored/search ratio median {np.median(ratios):.3f}, "
                  f"min {min(ratios):.3f}, max {max(ratios):.3f}, std {np.std(ratios):.3f}")


def start_of(out: Path, slot: str) -> tuple[dict, int] | None:
    path = polish_dir(out) / "picks.json"
    try:
        picks = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entry = picks["slots"].get(slot)
    return (entry, picks["version"]) if entry else None


def _write_json(path: Path, data) -> None:
    partial = path.with_name(path.name + f".{os.getpid()}.partial")
    partial.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    os.replace(partial, path)


def merge(polish: Path) -> None:
    """Rebuild each case's polished.json from its runs' files, best first."""
    for case in CASES:
        folder = polish / case
        entries = []
        for path in sorted((folder / "runs").glob("*.json")):
            try:
                entries.extend(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        if entries or folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            entries.sort(key=lambda entry: -float(entry["rescored_rhor"]))
            _write_json(folder / "polished.json", entries)


def scan(out: Path, slot: str, workers: int) -> None:
    """The smoke's step scan: central differences on three coordinates at four steps, early-stopped, and the start run
    once early-stopped and once in full, all at once; recorded as one run."""
    import breadcrumbs as bc

    entry, _ = start_of(out, slot)
    family = FAMILIES[entry["family"]]
    x = family.unit_of(entry["parameters"])
    names = [p.name for p in family.parameters]
    pulse_coordinate = len(names) - 1 - len(names) // 4
    coordinates = [0, 1, pulse_coordinate]
    jobs = [("centre", None, None, x)]
    for i in coordinates:
        for h in SCAN_STEPS:
            for side in (1, -1):
                point = x.copy()
                point[i] = min(1.0, max(0.0, point[i] + side * h))
                jobs.append(("difference", i, h * side, point))
    os.environ["BC_EXPERIMENT"], os.environ["BC_STAGE"], os.environ["BC_ARM"] = EXPERIMENT, "smoke", "step-scan"
    method = {"name": "step-scan", "experiment": EXPERIMENT, "slot": slot, "start": entry["key"],
              "coordinates": [names[i] for i in coordinates], "steps": list(SCAN_STEPS), "build": STEP.build,
              "zoning": "scoring", "max_step_s": MAX_STEP_S, "output_interval_s": OUTPUT_INTERVAL_S}
    with bc.run(project="laser-fusion", method=method) as record:
        record.set_topology(bc.Topology([bc.Parameter(p.name, p.unit) for p in family.parameters],
                                        properties={"family": family.name, "case": entry["case"]}))
        designs = [family.design(entry["case"], point) for *_, point in jobs]
        settings = [STEP] * len(jobs)
        designs.append(designs[0])
        settings.append(RESCORE)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate, designs, settings))
        full = results.pop()
        centre = results[0]
        values = {}
        for (kind, i, signed, _), result in zip(jobs[1:], results[1:]):
            values[(i, abs(signed), 1 if signed > 0 else -1)] = result["rhor"]
        differences = central_differences(values)
        forward = {(i, h): (values[(i, h, 1)] - centre["rhor"]) / h for (i, h, side) in values if side == 1}
        step = choose_step(differences, list(SCAN_STEPS))
        cosine = _cosine([differences.get((i, step), 0.0) for i in coordinates],
                         [forward.get((i, step), 0.0) for i in coordinates])
        summary = {"centre.early_stopped.rhor": centre["rhor"], "centre.full.rhor": full["rhor"],
                   "centre.early_stopped.wall_s": centre["wall_s"], "centre.full.wall_s": full["wall_s"],
                   "start.rescored_rhor": float(entry["rescored_rhor"]), "step.chosen": step,
                   "forward.cosine": cosine, "failed": sum(not r["completed"] for r in results + [full])}
        for (i, h), value in sorted(differences.items()):
            summary[f"difference.{names[i]}.{h:g}"] = value
        record.metrics(summary)
        for key, value in summary.items():
            print(f"{key}: {value}")
        saves = 1 - centre["wall_s"] / max(full["wall_s"], 1e-9)
        print(f"early stop saves {saves:.0%}, ρR {'unchanged' if centre['rhor'] == full['rhor'] else 'CHANGED'}; "
              f"start's own rescore {float(entry['rescored_rhor']):.6f}, full here {full['rhor']:.6f}")


def _cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))


def run(arm: str, slot: str, out: Path, steps_until: float, hand_off_by: float, workers: int, step: float,
        central: bool, early_stop: bool, rounds: int | None, smoke: bool, rerun_s: float = 300.0) -> None:
    """One polish: wait for its start, polish until `steps_until`, rerun each new best in full on a core of its own,
    and keep the improvements where the finalists read them."""
    import breadcrumbs as bc

    width = max(1, workers - 1)  # one core stays free for the full reruns
    climbing = arm == "climb"
    if climbing:
        step, central = CLIMB_STEP, True
    case = slot.rsplit("-", 1)[0]
    tag = os.environ.get("POLISH_TAG", "")
    label = f"{arm}-{slot}" + (f"-{tag}" if tag else "") + ("-smoke" if smoke else "")
    folder = polish_dir(out) / case
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    print(f"{label}: waiting for its start in {polish_dir(out) / 'picks.json'}", flush=True)
    while (found := start_of(out, slot)) is None:
        if time.time() > steps_until:
            print("no start before the end; nothing to polish", flush=True)
            return
        time.sleep(5)
    entry, version = found
    # The smoke's gate writes its choices beside the picks; they hold over the command line's.
    try:
        chosen = json.loads((polish_dir(out) / "settings.json").read_text(encoding="utf-8"))
        if not climbing:
            step = float(chosen.get("step", step))
            central = bool(chosen.get("central", central))
        early_stop = bool(chosen.get("early_stop", early_stop))
        rerun_s = float(chosen.get("rerun_s", rerun_s))
        if chosen.get("steps_until") and not climbing:
            steps_until = datetime.fromisoformat(chosen["steps_until"]).timestamp()
        print(f"{label}: the smoke's settings: step {step}, central {central}, early stop {early_stop}, "
              f"full rerun {rerun_s:.0f} s, steps until {datetime.fromtimestamp(steps_until):%H:%M:%S}", flush=True)
    except (OSError, ValueError):
        pass
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    os.environ["BC_STAGE"], os.environ["BC_ARM"] = (("smoke", "dry-run") if smoke else
                                                    ("climb", "climb") if climbing else ("polish", arm))
    step_settings = replace(STEP, early_stop=early_stop, zoning=SEARCH_ZONING if climbing else STEP.zoning)
    started = time.time()
    method = {"name": arm, "experiment": EXPERIMENT, "slot": slot, "width": width, "step": step, "central": central,
              "early_stop": early_stop, "build": STEP.build, "rerun_build": RESCORE.build,
              "zoning": "search" if climbing else "scoring", "max_step_s": MAX_STEP_S,
              "output_interval_s": OUTPUT_INTERVAL_S, "steps_until": steps_until, "smoke": smoke}
    with bc.run(project="laser-fusion", method=method, total=max(steps_until - started, 1.0), unit="s") as record:
        record.set_problem(bc.Problem(
            simulator=bc.Simulator("multi-ife", settings={"release": "m150304", "build": STEP.build, "case": case,
                                                          "dt_cells": step_settings.zoning.dt_cells,
                                                          "ablator_cell_cm": step_settings.zoning.ablator_cell_cm,
                                                          "max_step_s": MAX_STEP_S,
                                                          "output_interval_s": OUTPUT_INTERVAL_S,
                                                          "fixed": brief.FIXED_PARAMETERS}),
            objective=bc.Objective("volume-averaged-rhor", direction="max", settings={
                "registry": "P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor", "unit": "g/cm2",
                "zoning": "scoring cells", "early_stop": early_stop}),
            metadata={"case": case, "slot": slot}))
        improvements: list[dict] = []
        topology_set = False
        rescorer = ThreadPoolExecutor(max_workers=1)
        pending: tuple[Future, dict] | None = None
        best_rescored = 0.0
        round_index = 0
        with ProcessPoolExecutor(max_workers=width) as pool:
            while True:
                family = FAMILIES[entry["family"]]
                if not topology_set:
                    record.set_topology(bc.Topology([bc.Parameter(p.name, p.unit) for p in family.parameters],
                                                    properties={"family": family.name, "case": case}))
                    topology_set = True
                x0 = family.unit_of(entry["parameters"])
                start_rescored = float(entry["rescored_rhor"])
                kept = _kept(folder / "runs" / f"{label}.json", entry["key"])
                if kept is not None:
                    x0 = np.asarray(kept["unit"], dtype=np.float64)
                    improvements.append(kept)
                    best_rescored = max(best_rescored, float(kept["rescored_rhor"]))
                    print(f"{label}: resuming from its kept {float(kept['rescored_rhor']):.4f}", flush=True)
                print(f"{label}: start {entry['key']}, {family.name}, rescored {start_rescored:.4f}", flush=True)
                # The start itself runs as the steps do, on the rerun core beside the first round, so that steps
                # compare like with like; no method's first proposal needs its value.
                if pending is not None:
                    best_rescored = _take_rerun(record, pending, folder, label, improvements, best_rescored,
                                                round_index, hand_off_by)
                    pending = None
                centre_future = rescorer.submit(evaluate, family.design(case, x0), step_settings)
                centre = None
                polisher = make(arm, x0, float("nan"), width, step=step, central=central)
                switched = False
                while time.time() < steps_until and (rounds is None or round_index < rounds):
                    points, kinds = polisher.propose()
                    designs = [family.design(case, point) for point in points]
                    results = list(pool.map(evaluate, designs, [step_settings] * len(designs)))
                    values = [result["rhor"] for result in results]
                    if centre is None:
                        centre = centre_future.result()
                        polisher.fx = centre["rhor"]
                        record.metrics({"rhor.start": centre["rhor"], "rhor.start_rescored": start_rescored},
                                       step=round_index, units={"rhor.start": "g/cm2", "rhor.start_rescored": "g/cm2"})
                        print(f"{label}: start on the steps' settings {centre['rhor']:.4f}", flush=True)
                    improved = polisher.tell(values)
                    _record_round(record, family, points, kinds, results, round_index)
                    record.metrics({"rhor.polish_best": polisher.fx, "round": round_index,
                                    "round.wall_s_max": max(result["wall_s"] for result in results),
                                    "gain.polish_pct": 100 * (polisher.fx / max(centre["rhor"], 1e-12) - 1)},
                                   step=round_index, units={"rhor.polish_best": "g/cm2", "round.wall_s_max": "s"})
                    record.progress(min(time.time() - started, steps_until - started))
                    print(f"{datetime.now():%H:%M:%S} round {round_index} ({kinds[0].split(':')[0]}): best "
                          f"{polisher.fx:.4f}, round best {max(values):.4f}, "
                          f"{sum(r['completed'] for r in results)}/{len(results)} completed", flush=True)
                    round_index += 1
                    # A finished full rerun is kept; a new best goes to the rerun core when it is free.
                    if pending is not None and pending[0].done():
                        best_rescored = _take_rerun(record, pending, folder, label, improvements, best_rescored,
                                                    round_index, hand_off_by)
                        pending = None
                    in_time = time.time() + rerun_s < hand_off_by
                    if improved and pending is None and in_time:
                        pending = _start_rerun(rescorer, family, case, polisher.x, polisher.fx, entry, arm, label,
                                               folder, round_index, start_rescored)
                    elif (pending is None and in_time and polisher.fx > centre["rhor"]
                          and not _rerun_of(improvements, polisher.x)):
                        pending = _start_rerun(rescorer, family, case, polisher.x, polisher.fx, entry, arm, label,
                                               folder, round_index, start_rescored)
                    newer = start_of(out, slot)
                    if newer is not None and newer[1] != version:
                        version = newer[1]
                        if newer[0]["key"] != entry["key"]:
                            entry, switched = newer[0], True
                            print(f"{label}: re-picked; switching to {entry['key']}", flush=True)
                            break
                if centre is None:
                    centre = centre_future.result()
                    polisher.fx = centre["rhor"]
                if not switched:
                    break
            # The last best, rerun in full should it be new, waiting for it unless past the hand-off.
            if pending is not None:
                best_rescored = _take_rerun(record, pending, folder, label, improvements, best_rescored, round_index,
                                            hand_off_by)
                pending = None
            if polisher.fx > centre["rhor"] and not _rerun_of(improvements, polisher.x) and \
                    time.time() + rerun_s < hand_off_by:
                pending = _start_rerun(rescorer, family, case, polisher.x, polisher.fx, entry, arm, label, folder,
                                       round_index, start_rescored)
                best_rescored = _take_rerun(record, pending, folder, label, improvements, best_rescored, round_index,
                                            hand_off_by)
        rescorer.shutdown(wait=False)
        merge(polish_dir(out))
        record.metrics({"rhor.polished_final_best": best_rescored, "rounds": round_index},
                       units={"rhor.polished_final_best": "g/cm2"})
        runs_file = folder / "runs" / f"{label}.json"
        if runs_file.exists():
            record.artifact(runs_file, category="result")
    print(f"{label}: done after {round_index} rounds, best full rerun {best_rescored:.4f} g/cm2", flush=True)


def _record_round(record, family, points, kinds, results, round_index) -> None:
    physical = [[family.values(point)[p.name] for p in family.parameters] for point in points]
    try:
        candidates = record.candidates(np.array(physical, dtype=np.float64), step=round_index)
    except ValueError:  # a re-pick switched to another family than the run's topology: record the values alone
        record.metrics({"rhor.round": [result["rhor"] for result in results]}, step=round_index)
        return
    outputs = [{key: float(result[key]) if result[key] is not None else float("nan")
                for key in ("rhor", "rhor_time_ns", "rhor_radius_cm", "rhor_mass_fraction", "convergence",
                            "i_lambda_squared", "peak_intensity", "wall_s", "t_end_ns")}
               | {"completed": float(result["completed"]), "violations": float(len(result["violations"])),
                  "kind": float(["difference", "line", "poll", "pattern"].index(kind.split(":")[0]))}
               for kind, result in zip(kinds, results)]
    outputs = [{key: value for key, value in output.items() if value == value} for output in outputs]
    evaluations = record.evaluations(candidates, outputs)
    record.metrics({"rhor": [result["rhor"] for result in results],
                    "is_feasible": [not result["violations"] for result in results]},
                   evaluations=evaluations, objective=record.objective_id)


def _kept(path: Path, start: str) -> dict | None:
    """The best improvement a run kept from a start before it was requeued, or None."""
    try:
        entries = [entry for entry in json.loads(path.read_text(encoding="utf-8"))
                   if entry.get("start") == start and "unit" in entry]
    except (OSError, ValueError):
        return None
    return max(entries, key=lambda entry: float(entry["rescored_rhor"]), default=None)


def _rerun_of(improvements: list[dict], x: np.ndarray) -> bool:
    return any(np.array_equal(np.asarray(item["unit"]), x) for item in improvements)


def _start_rerun(rescorer, family, case, x, polish_value, entry, arm, label, folder, round_index, start_rescored):
    slot = f"{case}-{label.split(case + '-', 1)[1].split('-', 1)[0]}"
    design = family.design(case, np.array(x))
    directory = folder / "inputs" / f"{label}-r{round_index:03d}"
    future = rescorer.submit(evaluate, design, replace(RESCORE, keep_directory=directory))
    meta = {"family": family.name, "case": case, "design": design, "unit": [float(v) for v in x],
            "parameters": family.values(np.array(x)), "polish_rhor": polish_value, "start": entry["key"],
            "start_rescored_rhor": start_rescored, "method": arm, "run": label, "slot": slot,
            "round": round_index,
            "directory": directory}
    return future, meta


def _take_rerun(record, pending, folder, label, improvements, best_rescored, round_index,
                hand_off_by: float | None = None) -> float:
    """Keep a full rerun once it ends: a completed one inside the brief that beats its start goes to the hand-off; one
    not ended by the hand-off is left behind."""
    future, meta = pending
    try:
        result = future.result(timeout=None if hand_off_by is None else max(1.0, hand_off_by - time.time()))
    except TimeoutError:
        print(f"{datetime.now():%H:%M:%S} full rerun of round {meta['round']} not ended by the hand-off; left out",
              flush=True)
        return best_rescored
    design = meta["design"]
    found = violations(design)
    entry = {"search": meta["start"].split("@")[0], "family": meta["family"], "case": meta["case"],
             "search_rhor": meta["polish_rhor"], "polish_rhor": meta["polish_rhor"],
             "rescored_rhor": result["rhor"], "start_rescored_rhor": meta["start_rescored_rhor"],
             "start": meta["start"], "method": meta["method"], "run": meta["run"], "slot": meta["slot"],
             "round": meta["round"],
             "completed": result["completed"], "ended": result["ended"], "rhor_time_ns": result["rhor_time_ns"],
             "i_lambda_squared": result["i_lambda_squared"], "convergence": result["convergence"],
             "violations": found, "wall_s": result["wall_s"], "parameters": meta["parameters"],
             "unit": meta["unit"], "design": describe(design), "input": str(meta["directory"] / "fort.12")}
    improvements.append(entry)
    record.metrics({"rhor.rerun": result["rhor"], "rhor.rerun_polish": meta["polish_rhor"],
                    "rerun.wall_s": result["wall_s"]},
                   step=round_index, units={"rhor.rerun": "g/cm2", "rhor.rerun_polish": "g/cm2", "rerun.wall_s": "s"})
    handed = (result["completed"] and not found and result["rhor"] > meta["start_rescored_rhor"])
    print(f"{datetime.now():%H:%M:%S} full rerun: {result['rhor']:.4f} g/cm2 (polish {meta['polish_rhor']:.4f}, "
          f"start {meta['start_rescored_rhor']:.4f}), {result['wall_s']:.0f} s, {result['ended']}"
          f"{', handed on' if handed else ''}", flush=True)
    if handed:
        best_rescored = max(best_rescored, result["rhor"])
        record.metrics({"rhor.polished_best": best_rescored}, step=round_index, units={"rhor.polished_best": "g/cm2"})
        kept = [item for item in improvements if item["completed"] and not item["violations"]
                and item["rescored_rhor"] > item["start_rescored_rhor"]]
        _write_json(folder / "runs" / f"{label}.json", kept)
        merge(folder.parent)
        if Path(entry["input"]).exists():
            record.artifact(Path(entry["input"]), category="input", step=round_index)
    return best_rescored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=default_out(), help="E-design-search's folder of searches")
    parser.add_argument("--polish-dir", type=Path, help="where picks and polished designs go; default <out>/polish")
    commands = parser.add_subparsers(dest="command", required=True)
    picking = commands.add_parser("pick")
    picking.add_argument("--repick", action="store_true")
    commands.add_parser("report")
    commands.add_parser("merge")
    scanning = commands.add_parser("scan")
    scanning.add_argument("slot")
    scanning.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()))
    running = commands.add_parser("run")
    running.add_argument("arm", choices=("gradient", "pattern", "climb"))
    running.add_argument("slot", help="<case>-<rank>, such as 351nm-1")
    running.add_argument("--steps-until", required=True, help="ISO 8601 with its offset")
    running.add_argument("--hand-off-by", help="ISO 8601 with its offset; default 4 minutes after --steps-until")
    running.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()))
    running.add_argument("--step", type=float, default=float(os.environ.get("POLISH_STEP", 0.01)))
    running.add_argument("--forward", action="store_true", default=os.environ.get("POLISH_FORWARD") == "1")
    running.add_argument("--full-steps", action="store_true", default=os.environ.get("POLISH_FULL_STEPS") == "1",
                         help="run every step to 100 ns instead of stopping once compression is over")
    running.add_argument("--rounds", type=int)
    running.add_argument("--rerun-s", type=float, default=300.0, help="how long a full rerun takes, for its deadline")
    running.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    out = arguments.out
    global POLISH_DIR
    POLISH_DIR = arguments.polish_dir or (Path(os.environ["E_FINAL_POLISH_DIR"]).expanduser()
                                          if os.environ.get("E_FINAL_POLISH_DIR") else None)
    if arguments.command == "pick":
        pick(out, arguments.repick)
    elif arguments.command == "report":
        report(out)
    elif arguments.command == "merge":
        merge(polish_dir(out))
    elif arguments.command == "scan":
        scan(out, arguments.slot, arguments.workers)
    else:
        steps_until = datetime.fromisoformat(arguments.steps_until).timestamp()
        hand_off_by = (datetime.fromisoformat(arguments.hand_off_by).timestamp() if arguments.hand_off_by
                       else steps_until + 240)
        run(arguments.arm, arguments.slot, out, steps_until, hand_off_by, arguments.workers, arguments.step,
            not arguments.forward, not arguments.full_steps, arguments.rounds, arguments.smoke, arguments.rerun_s)


if __name__ == "__main__":
    main()
