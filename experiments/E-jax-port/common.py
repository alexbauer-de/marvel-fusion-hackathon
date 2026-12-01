"""What E-jax-port's searches and checks share: the experiment's name, the zonings by their picks' names, and how a
run records the designs it evaluates as candidates of the 42-number search space."""

import math

import breadcrumbs as bc

from laser_fusion import brief, searchspace
from laser_fusion.deck import SCORING, Zoning

EXPERIMENT = "P-marvel-fusion-hackathon/T-differentiable-multi/E-jax-port"
ZONINGS = {"z50": Zoning(50, 1.2e-4), "z100": Zoning(100, 0.6e-4), "z200": Zoning(200, 0.3e-4), "scoring": SCORING}
"""E-pipeline-check's zonings, by the names its pick `zoning/search-zoning` gives."""


def topology() -> bc.Topology:
    """The search space's 42 coordinates, each in [0, 1]."""
    return bc.Topology([bc.Parameter(name, "1") for name in searchspace.NAMES], properties={
        "family": "a solid DT sphere in one Be layer; 40 pulse powers at fixed times between zero ends, scaled to "
                  "the case's energy under the 330 TW clip (laser_fusion.searchspace)",
        "times_ns": list(searchspace.TIMES_NS), "dt_radius_cm": list(searchspace.DT_RADIUS_CM),
        "be_thickness_cm": list(searchspace.BE_THICKNESS_CM)})


def problem(case: str, zoning: str, build: str) -> bc.Problem:
    """MULTI-IFE on one case at one zoning and build, scored by the volume-averaged ρR, a search value."""
    simulator = bc.Simulator("multi-ife", settings={
        "release": "m150304", "case": case, "build": build, "zoning": zoning,
        "dt_cells": ZONINGS[zoning].dt_cells, "ablator_cell_cm": ZONINGS[zoning].ablator_cell_cm,
        "max_step_s": 10e-12, "end_time_s": brief.END_TIME_S, "fixed": brief.FIXED_PARAMETERS})
    objective = bc.Objective("volume-averaged-rhor", direction="max", settings={
        "registry": "P-marvel-fusion-hackathon/registries/objectives/volume-averaged-rhor", "unit": "g/cm2"})
    return bc.Problem(simulator=simulator, objective=objective, metadata={"case": case, "zoning": zoning, "build": build})


def record_results(record, points, results, step: int | None = None) -> None:
    """Record evaluated points as candidates with their evaluations and ρR.
    Args:
        record: The run's recorder.
        points: The points, (k, 42).
        results: Each point's `laser_fusion.evaluate.one` result.
        step: The search's step, such as its generation.
    """
    candidates = record.candidates([list(map(float, point)) for point in points], step=step)
    keys = ("rhor", "rhor_time_ns", "rhor_radius_um", "completed", "steps", "seconds")
    outputs = [{key: result[key] for key in keys
                if result.get(key) is not None and not (isinstance(result[key], float) and not math.isfinite(result[key]))}
               for result in results]
    evaluations = record.evaluations(candidates, outputs)
    evaluations = list(evaluations) if not isinstance(evaluations, (str, bytes)) else [evaluations]
    finite = [index for index, result in enumerate(results) if math.isfinite(result["rhor"])]
    if finite:
        record.metrics({"rhor": [results[index]["rhor"] for index in finite],
                        "is_feasible": [not results[index]["violations"] and results[index]["completed"] for index in finite]},
                       evaluations=[evaluations[index] for index in finite], objective=record.objective_id)
    failed = [result.get("error") for result in results if result.get("error")]
    if failed:
        print(f"{len(failed)} of {len(results)} evaluations failed; the first: {failed[0]}", flush=True)
