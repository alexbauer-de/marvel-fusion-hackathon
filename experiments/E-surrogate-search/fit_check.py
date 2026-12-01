"""E-surrogate-search's stage `fit-check` as one Breadcrumbs run: fit each family's and wavelength's ensemble on
E-design-search's candidates with a fifth of them held out, and measure how well it ranks the held-out designs.

The gate's split holds out a random 20 % of each search run's candidates; a stricter split, each search's latest 20 %
by generation, shows how well the ensemble ranks designs newer than any it saw, as the loop needs. Spearman's ρ is
read over all held-out designs and within their better half by simulated ρR, the gate's measure.

    uv run python experiments/E-surrogate-search/fit_check.py candidates.json fit.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import breadcrumbs as bc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surrogate import Ensemble, load, spearman  # noqa: E402

from laser_fusion import brief  # noqa: E402

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-surrogate-search"
FAMILIES = ("free-be-w", "kidder-be")
STEPS = 1500
BAR = 0.6


def split(data, kind: str, seed: int) -> np.ndarray:
    """Which designs are held out: a random fifth of each search's (`random`), or each search's latest fifth."""
    g = np.random.default_rng(seed)
    held = np.zeros(len(data.rhor), dtype=bool)
    for search in np.unique(data.search):
        mine = np.flatnonzero(data.search == search)
        if kind == "random":
            held[g.choice(mine, int(round(0.2 * len(mine))), replace=False)] = True
        else:
            held[mine[data.step[mine] > np.quantile(data.step[mine], 0.8)]] = True
    return held


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    if arguments.smoke:
        os.environ.pop("BC_STAGE", None), os.environ.pop("BC_ARM", None)
    else:
        os.environ["BC_STAGE"], os.environ["BC_ARM"] = "fit-check", "ensemble-fit"
    method = {"name": "ensemble-fit", "experiment": EXPERIMENT, "families": FAMILIES, "cases": list(brief.CASES),
              "ensemble": {"members": 5, "hidden": [256, 256], "activation": "silu", "target": "log rhor",
                           "steps": STEPS, "minibatch": 256, "rate": 1e-3},
              "splits": {"random": "a random 20 % of each search run's candidates (the gate)",
                         "latest": "each search run's latest 20 % by generation"},
              "gate": f"Spearman rho >= {BAR} within the better half of held-out designs", "data": arguments.data.name}
    report = []
    with bc.run(project="laser-fusion", method=method) as record:
        for index, (family, case) in enumerate((f, c) for c in brief.CASES for f in FAMILIES):
            data = load(arguments.data, family, case)
            entry = {"family": family, "case": case, "designs": int(len(data.rhor)),
                     "scored": int((data.rhor > 0).sum()), "best": float(data.rhor.max(initial=0.0))}
            for kind in ("random", "latest"):
                held = split(data, kind, 20261201 + index)
                train, test = ~held & (data.rhor > 0), held & (data.rhor > 0)
                ensemble = Ensemble(data.x.shape[1], seed=20261201 + index)
                ensemble.fit(data.x[train], np.log(data.rhor[train]), STEPS)
                mean, spread = ensemble.predict(data.x[test])
                truth = data.rhor[test]
                better = truth >= np.median(truth)
                entry[kind] = {"trained": int(train.sum()), "held_out": int(test.sum()),
                               "spearman": spearman(mean, truth), "spearman_top": spearman(mean[better], truth[better]),
                               "rmse_log": float(np.sqrt(((mean - np.log(truth)) ** 2).mean())),
                               "spread_mean": float(spread.mean()),
                               "predicted": np.exp(mean).tolist(), "simulated": truth.tolist()}
                key = f"{family}.{case}.{kind}"
                record.metrics({f"fit.spearman_top.{key}": entry[kind]["spearman_top"],
                                f"fit.spearman.{key}": entry[kind]["spearman"],
                                f"fit.rmse_log.{key}": entry[kind]["rmse_log"],
                                f"fit.trained.{key}": entry[kind]["trained"]})
            entry["passes"] = bool(entry["random"]["spearman_top"] >= BAR)
            print(f"{family:10s} {case:7s} {entry['designs']:5d} designs: ρ top half {entry['random']['spearman_top']:+.3f}"
                  f" (latest {entry['latest']['spearman_top']:+.3f}), ρ all {entry['random']['spearman']:+.3f}"
                  f" (latest {entry['latest']['spearman']:+.3f}), {'passes' if entry['passes'] else 'below the bar'}",
                  flush=True)
            report.append(entry)
        arguments.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        record.artifact(arguments.out, category="result")


if __name__ == "__main__":
    main()
