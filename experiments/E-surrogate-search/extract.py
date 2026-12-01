"""Gather E-design-search's simulated candidates from a cluster's Breadcrumbs spool into one small JSON file, the data
E-surrogate-search's ensembles learn from.

It reads each run's start event to find the searches of the given families, then pairs each candidate's parameters
with its evaluation's outputs. It needs only Python's standard library, so that it runs on a login node without the
project's environment:

    python3 extract.py /data/breadcrumbs_v1/spool candidates.json --families free-be-w kidder-be
"""

import argparse
import json
from pathlib import Path

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-design-search"


def lines(directory: Path):
    """Every JSON record of a run's record kind, uploaded or not, skipping a line still being written."""
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir()):
        if ".jsonl" not in path.name:
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def method_of(run: Path) -> dict | None:
    """The method a run started with, from its first event, or None."""
    for record in lines(run / "events"):
        info = (record.get("record") or {}).get("run_info") or {}
        if "method" in info:
            return info["method"] or {}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--families", nargs="+", default=["free-be-w", "kidder-be"])
    parser.add_argument("--dates", nargs="+", default=["2026-12-01"])
    arguments = parser.parse_args()
    rows = []
    for date in arguments.dates:
        for run in sorted((arguments.spool / "runs" / f"date={date}").glob("run_id=*")):
            method = method_of(run)
            if not method or method.get("experiment") != EXPERIMENT or method.get("smoke"):
                continue
            if method.get("family") not in arguments.families:
                continue
            parameters = {record["candidate_id"]: (record["parameters"], record.get("step"))
                          for record in lines(run / "candidates") if "candidate_id" in record}
            for record in lines(run / "evaluations"):
                outputs = record.get("outputs")
                found = parameters.get(record.get("candidate_id"))
                if not outputs or found is None or "rhor" not in outputs:
                    continue
                rows.append({"run": run.name.split("=", 1)[1], "search": method.get("search"),
                             "family": method["family"], "case": method["case"], "step": found[1],
                             "parameters": found[0], "rhor": outputs["rhor"],
                             "completed": outputs.get("completed"), "violations": outputs.get("violations", 0)})
    arguments.out.write_text(json.dumps(rows), encoding="utf-8")
    counts = {}
    for row in rows:
        key = f"{row['family']}-{row['case']}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"rows": len(rows), "by_pair": counts}))


if __name__ == "__main__":
    main()
