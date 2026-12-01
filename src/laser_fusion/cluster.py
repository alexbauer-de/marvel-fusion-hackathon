"""Run batches of MULTI-IFE runs on a cluster's CPUs: one Slurm job, or each task of an array, runs its share of a
list of commands, up to as many at a time as it has CPUs.

MULTI-IFE is one process on one core, so a batch fills a node's cores with runs; each run is a command of its own,
such as an experiment's `run_one.py <label>`, which records itself with Breadcrumbs. A command file holds one command
a line, `KEY=value` assignments first for the run's environment, such as its `BC_ARM`; `#` starts a comment. Task k of
an array of N takes lines k, k + N, k + 2N, ... so that long and short runs spread across tasks.

Every cluster that runs it needs `gfortran`, and MULTI-IFE fetched and built once in a directory every run directory
shares, which `laser_fusion.multi` takes from `LASER_FUSION_MULTI_HOME`. From the project's directory:

    dir=$(uv run python -m breadcrumbs.deliver gcp)/projects/laser-fusion
    ssh gcp "cd $dir && ~/.local/bin/uv sync --locked && LASER_FUSION_MULTI_HOME=~/multi-ife .venv/bin/python -m laser_fusion.cluster install"
    ssh gcp "cd $dir && sbatch --partition=l4 --array=0-5 --export=ALL,BC_EXPERIMENT=<experiment>,BC_STAGE=<stage> \\
        jobs/batch.sbatch <command file>"

`install` fetches and builds on the login node, which reaches the internet where compute nodes may not.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def commands_of(path: Path, task: int = 0, tasks: int = 1) -> list[tuple[dict[str, str], list[str]]]:
    """Read a command file and take one task's share of it.
    Args:
        path: The file, one command a line, `KEY=value` assignments first.
        task: This task's index, from 0.
        tasks: How many tasks share the file.
    Returns:
        Each command's environment additions and its arguments, in the file's order.
    """
    lines = [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    commands = []
    for line in lines[task::tasks]:
        words = shlex.split(line)
        environment = {}
        while words and "=" in words[0] and not words[0].startswith("-"):
            key, value = words.pop(0).split("=", 1)
            environment[key] = value
        commands.append((environment, words))
    return commands


def run_batch(commands: list[tuple[dict[str, str], list[str]]], workers: int, logs: Path) -> list[str]:
    """Run commands, `workers` at a time, each with its output in a log of its own.
    Args:
        commands: Each command's environment additions and arguments.
        workers: How many run at once.
        logs: Where each command's log goes, named by its position and last argument.
    Returns:
        The commands that failed, as their logs' names.
    """
    logs.mkdir(parents=True, exist_ok=True)
    queue = list(enumerate(commands))
    running: dict[str, subprocess.Popen] = {}
    failed = []
    _say(f"{len(queue)} commands, {workers} at a time")
    while queue or running:
        while queue and len(running) < workers:
            index, (environment, words) = queue.pop(0)
            name = f"{index:04d}-{Path(words[-1]).name if words else 'empty'}"
            with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
                running[name] = subprocess.Popen(words, env=os.environ | environment, stdout=log,
                                                 stderr=subprocess.STDOUT)
            _say(f"started {name}; {len(queue)} waiting")
        time.sleep(2)
        for name, process in list(running.items()):
            if process.poll() is not None:
                del running[name]
                if process.returncode != 0:
                    failed.append(name)
                _say(f"{'ended' if process.returncode == 0 else 'FAILED'} {name}; {len(running)} running, "
                     f"{len(queue)} waiting")
    _say(f"all ended; {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")
    return failed


def _say(text: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("install", help="fetch and build MULTI-IFE's builds where LASER_FUSION_MULTI_HOME says")
    batch = commands.add_parser("batch", help="run this task's share of a command file")
    batch.add_argument("file", type=Path)
    batch.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE") or os.cpu_count() or 1))
    batch.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    batch.add_argument("--tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    batch.add_argument("--logs", type=Path, default=Path("slurm") / "logs")
    arguments = parser.parse_args()
    if arguments.command == "install":
        from laser_fusion import multi
        for build in multi.BUILDS:
            print(multi.install(build=build).executable, flush=True)
        return
    share = commands_of(arguments.file, arguments.task, arguments.tasks)
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local"
    failed = run_batch(share, arguments.workers, arguments.logs / f"{job}_{arguments.task}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
