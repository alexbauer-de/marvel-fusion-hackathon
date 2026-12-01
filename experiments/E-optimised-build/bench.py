"""Run E-optimised-build: E-pipeline-check's four examples and twelve designs at the scoring zoning once per build of
MULTI-IFE, each as one Breadcrumbs run through E-pipeline-check's own runner, up to `--workers` at a time.

The runs of one input follow each other across the builds in the queue, so that every build meets the same load. A
run whose `summary.json` says it completed is not run again, so the script can be started again after a stop.

    uv run python experiments/E-optimised-build/bench.py --workers 8
    uv run python experiments/E-optimised-build/bench.py one o3 2015IND

The second pass times the builds again on a quiet laptop, four at a time, keeping only the small data, without the
design no build runs (E-optimised-build/D-retime-on-quiet-laptop):

    uv run python experiments/E-optimised-build/bench.py --workers 4 --into timing --light --skip scoring-1053nm-d3

The cluster stage runs the same fifteen inputs on a cluster node through `laser_fusion.cluster`, from a command file
that keeps each input's four builds in one task of the array, one after another:

    uv run python experiments/E-optimised-build/bench.py --stage cluster --into cluster --light \\
        --skip scoring-1053nm-d3 commands --tasks 1 > slurm/logs/e-optimised-build-cluster.txt
"""

import argparse
import dataclasses
import functools
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E-pipeline-check"))  # its designs and runner, reused unchanged

import designs  # noqa: E402
import run_one  # noqa: E402
from laser_fusion import multi  # noqa: E402

EXPERIMENT = "P-marvel-fusion-hackathon/T-scoring-pipeline/E-optimised-build"
STAGE = "builds"
STAGES = ("builds", "cluster")
BUILDS = ("standard", "o2", "o3", "o3-exact")
LABELS = [spec.label for spec in designs.specs() if spec.stage == "examples" or spec.zoning == "scoring"]
assert len(LABELS) == 16, LABELS  # the four examples, the three baselines, and the nine drawn designs
MAX_STEP_S = 10e-12
"""The design runs' longest time step, as E-pipeline-check's rerun and every later search take it
(E-optimised-build/D-ten-ps-eleven-designs); the examples keep their own."""
RUNS = HERE.parents[1] / ".local" / "runs" / "E-optimised-build"
"""Each run's working directory, ignored by Git and outside what the recorder captures."""


def main() -> None:
    """Launch every run not completed yet, or run one."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=8, help="runs at a time")
    parser.add_argument("--into", default="", help="a pass's own directory under the runs', such as timing")
    parser.add_argument("--light", action="store_true",
                        help="keep only the metrics, the input, and the printed output: no history, no profiles")
    parser.add_argument("--skip", action="append", default=[], choices=LABELS, help="an input to leave out")
    parser.add_argument("--stage", default=STAGE, choices=STAGES, help="the stage the runs belong to")
    commands = parser.add_subparsers(dest="command")
    single = commands.add_parser("one", help="run one input with one build, as the launcher starts it")
    single.add_argument("build", choices=BUILDS)
    single.add_argument("label", choices=LABELS)
    listing = commands.add_parser("commands", help="print a command file for laser_fusion.cluster's batches")
    listing.add_argument("--tasks", type=int, default=1, help="the tasks of the array that shares the file")
    arguments = parser.parse_args()
    if arguments.command == "one":
        one(arguments.build, arguments.label, arguments.into, arguments.light, arguments.stage)
    elif arguments.command == "commands":
        print(command_file(arguments.tasks, arguments.into, arguments.light, arguments.skip, arguments.stage), end="")
    else:
        launch(arguments.workers, arguments.into, arguments.light, arguments.skip)


def one(build: str, label: str, into: str = "", light: bool = False, stage: str = STAGE) -> None:
    """Run one input with one build, recorded under this experiment, its stage, and the build as its arm.
    Args:
        build: The build, one of `BUILDS`.
        label: The input, by E-pipeline-check's label.
        into: The pass's own directory under `RUNS`, or "" for the first pass's.
        light: Keep only the small data, without the history and the profiles.
        stage: The stage of the plan the run belongs to.
    """
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": stage, "BC_ARM": build}
    run_one.EXPERIMENT = EXPERIMENT  # the runner names its experiment in each run's method
    run_one.multi.install = functools.partial(multi.install, build=build)
    if light:
        _keep_small_data_only()
    spec = dataclasses.replace(designs.find(label), stage=stage, arm=build)
    directory = RUNS / into / build / label
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    run_one.run(spec, directory, None, MAX_STEP_S)


def command_file(tasks: int, into: str, light: bool, skip: list[str], stage: str) -> str:
    """Write a command file for `laser_fusion.cluster`, whose task k of `tasks` runs lines k, k + tasks, ...: the
    inputs are dealt to the tasks in turn, and each input's four builds stand on one task's consecutive lines, so that
    they run on the same node together.
    Args:
        tasks: The tasks of the array.
        into: The pass's own directory under `RUNS`.
        light: Keep only the small data.
        skip: Inputs to leave out.
        stage: The stage the runs belong to.
    Returns:
        The file's text, one command a line, `BC_ARM` first.
    """
    options = ["--stage", stage, "--into", into] + (["--light"] if light else [])
    shares: list[list[str]] = [[] for _ in range(tasks)]
    for index, label in enumerate(label for label in LABELS if label not in skip):
        for build in BUILDS:
            command = [".venv/bin/python", "experiments/E-optimised-build/bench.py", *options, "one", build, label]
            shares[index % tasks].append(f"BC_ARM={build} " + " ".join(command))
    if len({len(share) for share in shares}) != 1:
        # laser_fusion.cluster drops comments and blank lines before dealing, so a share cannot be padded.
        raise SystemExit(f"{tasks} tasks do not share the inputs evenly; choose a number that divides them")
    return "".join(share[row] + "\n" for row in range(len(shares[0])) for share in shares)


def _keep_small_data_only() -> None:
    """Have the runner keep no profiles and drop the history before it keeps the run's files, so that only the
    metrics, the input, and the printed output remain; the history is still written and followed during the run."""
    class NoProfiles(run_one._State):
        def __init__(self, dt_cells: int, keep_profiles: bool):
            super().__init__(dt_cells, keep_profiles=False)

    keep = run_one._keep

    def keep_small(record, directory: Path, summary: dict) -> None:
        (directory / "fort.10").unlink(missing_ok=True)
        keep(record, directory, summary)

    run_one._State, run_one._keep = NoProfiles, keep_small


def launch(workers: int, into: str = "", light: bool = False, skip: list[str] = ()) -> None:
    """Run every input with every build, up to `workers` at a time, and wait for all of them.
    Args:
        workers: Runs at a time.
        into: The pass's own directory under `RUNS`, or "" for the first pass's.
        light: Keep only the small data.
        skip: Inputs to leave out.
    """
    for build in BUILDS:
        multi.install(build=build)  # build each once, before runs start together
    queue = [(build, label) for label in LABELS if label not in skip for build in BUILDS
             if not _completed(build, label, into)]
    logs = RUNS / into / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    options = ["--into", into] + (["--light"] if light else [])
    _say(f"{len(queue)} runs to go, {workers} at a time{', small data only' if light else ''}")
    running: dict[tuple[str, str], subprocess.Popen] = {}
    failed = []
    while queue or running:
        while queue and len(running) < workers:
            build, label = queue.pop(0)
            with open(logs / f"{build}-{label}.log", "w", encoding="utf-8") as log:
                running[build, label] = subprocess.Popen(
                    [sys.executable, str(HERE / "bench.py"), *options, "one", build, label],
                    cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
            _say(f"started {label} with {build}; {len(queue)} waiting")
        time.sleep(1)
        for key, process in list(running.items()):
            if process.poll() is not None:
                del running[key]
                if process.returncode != 0:
                    failed.append("/".join(key))
                _say(f"{'ended' if process.returncode == 0 else 'FAILED'} {key[1]} with {key[0]}; "
                     f"{len(running)} running, {len(queue)} waiting")
    _say(f"all ended; {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")


def _completed(build: str, label: str, into: str = "") -> bool:
    """Whether a run of the pass already completed, as its summary says."""
    summary = RUNS / into / build / label / "summary.json"
    return summary.exists() and json.loads(summary.read_text(encoding="utf-8")).get("completed") is True


def _say(text: str) -> None:
    """Print a line with the time."""
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


if __name__ == "__main__":
    main()
