"""Hand the loops' designs to E-design-search's finalists: each loop's best designs from the cluster it ran on to
`~/e-design-search/candidates/surrogate-<family>-<case>.json` on the finalists' cluster, and every design a loop
rescored itself to `~/e-design-search/handed/<case>/surrogate-search.json`, each written whole before it replaces the
file, as E-design-search asked.

    uv run python experiments/E-surrogate-search/handover.py --source gcp --target warpdrive --top 5
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

LOOPS = [("free-be-w", "351nm"), ("free-be-w", "527nm"), ("free-be-w", "1053nm"), ("kidder-be", "351nm"),
         ("kidder-be", "527nm"), ("kidder-be", "1053nm")]


def fetch(host: str, path: str) -> list:
    """A JSON list from a file on a cluster, empty if there is none."""
    found = subprocess.run(["ssh", host, f"cat {path} 2>/dev/null || true"], capture_output=True, text=True,
                           encoding="utf-8", check=True).stdout
    return json.loads(found) if found.strip() else []


def put(host: str, path: str, value: list, scratch: Path) -> None:
    """Write a JSON list to a cluster's file whole: copy it beside the file, then rename it into place."""
    local = scratch / Path(path).name
    local.write_text(json.dumps(value, indent=1), encoding="utf-8")
    directory = str(Path(path).parent)
    subprocess.run(["ssh", host, f"mkdir -p {directory}"], check=True)
    subprocess.run(["scp", "-q", str(local), f"{host}:{path}.partial"], check=True)
    subprocess.run(["ssh", host, f"mv {path}.partial {path}"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default="gcp", help="the cluster the loops ran on")
    parser.add_argument("--target", default="warpdrive", help="the cluster of E-design-search's finalists")
    parser.add_argument("--top", type=int, default=5)
    arguments = parser.parse_args()
    rescored_by_case: dict[str, list] = {}
    with tempfile.TemporaryDirectory() as scratch:
        for family, case in LOOPS:
            label = f"{family}-{case}"
            top = fetch(arguments.source, f"e-surrogate-search/{label}/top.json")
            rescored = fetch(arguments.source, f"e-surrogate-search/{label}/rescores.json")
            if top:
                put(arguments.target, f"e-design-search/candidates/surrogate-{label}.json", top[:arguments.top],
                    Path(scratch))
            if rescored:
                rescored_by_case.setdefault(case, []).extend(rescored)
            print(f"{label}: {min(len(top), arguments.top)} designs handed on, {len(rescored)} rescored", flush=True)
        for case, entries in rescored_by_case.items():
            put(arguments.target, f"e-design-search/handed/{case}/surrogate-search.json", entries, Path(scratch))


if __name__ == "__main__":
    main()
