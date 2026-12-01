"""Hand E-broad-screen's best designs to E-design-search, in the files its searches and finalists read.

Reads every job's `search.jsonl` and `scoring.jsonl` under a directory, and writes under another, merging with what is
there, each file written whole and then renamed:

- `handed/<case>/broad-screen.json`: every design confirmed on the scoring cells that ran to the end and passes the
  brief's check, best first, which E-design-search's finalists rank beside their own;
- `candidates/broad-screen.json`: the best designs on the search cells not confirmed yet, five per wavelength, for its
  finalists to rescore themselves;
- `starts/<family>-<case>.json`: the three best on the search cells of each family whose searches read starts, and
  wavelength, merged with the starts other experiments handed.

    uv run python experiments/E-broad-screen/handoff.py <results> <e-design-search directory>
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from laser_fusion.design import violations
from laser_fusion.search import FAMILIES, describe, design_of

CANDIDATES_PER_CASE = 5
STARTS_PER_FAMILY = 3
END_NS = 99.9
STARTS_FAMILIES = ("pickets-be", "double-be")
"""The families whose E-design-search searches read handed starts, at a restart."""


def rows(results: Path, rung: str) -> list[dict]:
    """Every row of one rung, from every job's file; a line cut off by a running job is skipped."""
    found = []
    for path in sorted(results.glob(f"*/{rung}.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue
    return found


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1, default=float), encoding="utf-8")
    os.replace(partial, path)


def entry(row: dict) -> dict:
    """A design as E-design-search's hand-off files hold it."""
    design = design_of(row["design"]) if "design" in row else FAMILIES[row["family"]].design(row["case"], np.array(row["u"]))
    return {"search": f"E-broad-screen/{row['job']}#{row['index']}", "family": row["family"], "case": row["case"],
            "parameters": row["parameters"], "design": describe(design), "search_rhor": row.get("search_rhor"),
            "completed": row.get("completed"), "i_lambda_squared": row.get("i_lambda_squared"),
            "convergence": row.get("convergence"), "violations": violations(design)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("target", type=Path)
    arguments = parser.parse_args()
    search = {(row["job"], row["index"]): row for row in rows(arguments.results, "search") if (row.get("rhor") or 0) > 0}
    scoring = rows(arguments.results, "scoring")
    confirmed = set()
    cases = sorted({row["case"] for row in search.values()} | {row["case"] for row in scoring})
    for case in cases:
        handed = []
        for row in scoring:
            if row["case"] != case:
                continue
            confirmed.add((row["job"], row["index"]))
            if not row.get("completed") or (row.get("t_end_ns") or 0) < END_NS or not (row.get("rhor") or 0) > 0:
                continue
            row = dict(row, search_rhor=search.get((row["job"], row["index"]), {}).get("rhor"))
            item = entry(row) | {"rescored_rhor": row["rhor"]}
            if not item["violations"]:
                handed.append(item)
        handed.sort(key=lambda item: -item["rescored_rhor"])
        write(arguments.target / "handed" / case / "broad-screen.json", handed)
        print(f"{case}: {len(handed)} confirmed, best {handed[0]['rescored_rhor']:.4f} g/cm² ({handed[0]['family']})"
              if handed else f"{case}: none confirmed yet")
    candidates = []
    for case in cases:
        ranked = sorted((row for key, row in search.items() if row["case"] == case and key not in confirmed),
                        key=lambda row: -row["rhor"])
        candidates += [entry(dict(row, search_rhor=row["rhor"])) for row in ranked[:CANDIDATES_PER_CASE]]
    write(arguments.target / "candidates" / "broad-screen.json", [item for item in candidates if not item["violations"]])
    for family in STARTS_FAMILIES:
        for case in cases:
            ranked = sorted((row for row in search.values() if row["family"] == family and row["case"] == case),
                            key=lambda row: -row["rhor"])[:STARTS_PER_FAMILY]
            if not ranked:
                continue
            path = arguments.target / "starts" / f"{family}-{case}.json"
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing = []
            seen = {json.dumps(item.get("parameters"), sort_keys=True) for item in existing}
            for row in ranked:
                if json.dumps(row["parameters"], sort_keys=True) not in seen:
                    existing.append({"parameters": row["parameters"], "search_rhor": row["rhor"],
                                     "source": f"E-broad-screen/{row['job']}#{row['index']}"})
            write(path, existing)
    print(f"{len(candidates)} candidates; starts for {', '.join(STARTS_FAMILIES)}")


if __name__ == "__main__":
    main()
