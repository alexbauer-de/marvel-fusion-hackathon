"""Run E-pipeline-check's runs on this machine, up to `--workers` at a time, in the order `designs.specs()` queues them:
the examples and the baselines first, then the zoning stage from its longest runs to its shortest.

Each run is its own process, `run_one.py <label>`, with BC_EXPERIMENT, BC_STAGE, and BC_ARM in its environment, and
its console output in `<runs>/logs/<label>.log`. A run whose `summary.json` says it completed is not run again, so the
launcher can be started again after a stop.

    uv run python experiments/E-pipeline-check/launch.py --workers 14
    uv run python experiments/E-pipeline-check/launch.py --only 2015CPC 351nm-baseline
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from designs import EXPERIMENT, specs
from run_one import RUNS

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Launch the runs and wait for all of them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=14, help="runs at a time")
    parser.add_argument("--stages", nargs="+", default=["examples", "scoring-baselines", "zoning"])
    parser.add_argument("--only", nargs="+", help="these labels alone")
    parser.add_argument("--again", action="store_true", help="run them even where an earlier run completed")
    parser.add_argument("--lean", action="store_true", help="lean runs: no full history, fewer per-record metrics")
    parser.add_argument("--small", action="store_true", help="small runs: lean, and no profiles")
    arguments = parser.parse_args()
    queue = [spec for spec in specs() if spec.stage in arguments.stages
             and (arguments.only is None or spec.label in arguments.only)
             and (arguments.again or not _completed(spec))]
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    _say(f"{len(queue)} runs to go, {arguments.workers} at a time")
    running: dict[str, subprocess.Popen] = {}
    failed = []
    while queue or running:
        while queue and len(running) < arguments.workers:
            spec = queue.pop(0)
            environment = os.environ | {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": spec.stage, "BC_ARM": spec.arm}
            with open(RUNS / "logs" / f"{spec.label}.log", "w", encoding="utf-8") as log:
                command = [sys.executable, str(HERE / "run_one.py"), spec.label]
                command += ["--lean"] * arguments.lean + ["--small"] * arguments.small
                running[spec.label] = subprocess.Popen(command,
                                                       cwd=HERE, env=environment, stdout=log,
                                                       stderr=subprocess.STDOUT)
            _say(f"started {spec.label} ({spec.stage}/{spec.arm}); {len(queue)} waiting")
        time.sleep(5)
        for label, process in list(running.items()):
            if process.poll() is not None:
                del running[label]
                if process.returncode != 0:
                    failed.append(label)
                _say(f"{'ended' if process.returncode == 0 else 'FAILED'} {label} (exit {process.returncode}); "
                     f"{len(running)} running, {len(queue)} waiting")
    _say(f"all ended; {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")


def _completed(spec) -> bool:
    """Whether a run already completed, as its summary says."""
    summary = RUNS / spec.stage / spec.label / "summary.json"
    return summary.exists() and json.loads(summary.read_text(encoding="utf-8")).get("completed") is True


def _say(text: str) -> None:
    """Print a line with the time."""
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


if __name__ == "__main__":
    main()
