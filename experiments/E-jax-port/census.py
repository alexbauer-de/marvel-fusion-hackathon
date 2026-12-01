"""The physics census of E-jax-port: E-pipeline-check's twelve designs rerun on the scoring cells with radiation, ion
heat conduction, or both switched off, beside the brief's full physics, and the Fortran profiled per routine on the
three baselines, all on a cluster's CPUs (D-census-on-cluster).

The reduced-physics runs are measurements of the code, never candidates (P-marvel-fusion-hackathon/R-inside-the-brief):
they record no candidate, and their input differs from the brief's only in `iradia` or `iheation`. Each is recorded as
E-pipeline-check's runner records a lean design run, at its 10 ps longest step, but keeps small data alone: the
input, the printed output, and the summary, no profiles. The `full` arm reruns the twelve designs with the brief's
physics on the same machines rather than reading E-pipeline-check's runs, so that nothing waits for their upload.

    uv run python experiments/E-jax-port/census.py commands > census.txt    # then laser_fusion.cluster batch census.txt
    uv run python experiments/E-jax-port/census.py launch --workers 14
    uv run python experiments/E-jax-port/census.py one no-radiation--351nm-d2
    uv run python experiments/E-jax-port/census.py profile 351nm
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E-pipeline-check"))

import breadcrumbs as bc  # noqa: E402
import designs as pipeline  # noqa: E402  E-pipeline-check's designs and settings
import run_one  # noqa: E402  E-pipeline-check's recording of one MULTI-IFE run

from laser_fusion import brief, multi  # noqa: E402
from laser_fusion.deck import SCORING, tables_of, write_deck  # noqa: E402
from laser_fusion.multi import read_energies  # noqa: E402

EXPERIMENT = "P-marvel-fusion-hackathon/T-differentiable-multi/E-jax-port"
STAGE = "physics-census"
SWITCHES = {"full": {}, "no-radiation": {"iradia": 0}, "no-ion-conduction": {"iheation": 0},
            "no-radiation-no-ion-conduction": {"iradia": 0, "iheation": 0}}
"""Each reduced-physics arm's changes to the brief's input."""
PROFILE_ARM = "fortran-profile"
PROFILE_FLAGS = ("-O3", "-g", "-fno-inline")
"""-O3 as the plan's profile build, with symbols, and without inlining so that time stays with its routine."""
RUNS = HERE.parents[1] / ".local" / "runs" / "E-jax-port" / STAGE


@dataclass(frozen=True)
class CensusSpec:
    """One run of the census: an arm and one of the twelve designs; duck-types E-pipeline-check's `Spec`."""

    arm: str
    design_label: str
    case: str
    shape: pipeline.Shape
    stage: str = STAGE

    @property
    def example(self) -> str:
        """Not None, so that E-pipeline-check's runner keeps no profiles: the census keeps small data alone."""
        return ""

    @property
    def label(self) -> str:
        return f"{self.arm}--{self.design_label}"

    @property
    def design(self):
        return self.shape.design(self.case)


def twelve() -> dict[str, tuple[str, pipeline.Shape]]:
    """E-pipeline-check's twelve designs, a baseline and three drawn per case, by label."""
    designs = {f"{case}-baseline": (case, pipeline.BASELINE) for case in brief.CASES}
    designs |= {label: (label.split("-")[0], shape) for label, shape in pipeline.drawn().items()}
    return designs


def specs() -> list[CensusSpec]:
    """Every reduced-physics run, the 1053 nm designs first, as they run longest."""
    designs = sorted(twelve().items(), key=lambda item: -brief.CASES[item[1][0]].energy_mj)
    return [CensusSpec(arm, label, case, shape) for arm in SWITCHES for label, (case, shape) in designs]


def deck_of(spec: CensusSpec, switches: dict[str, int]) -> str:
    """The design's input at the scoring zoning and the 10 ps longest step, with the arm's switches applied."""
    deck = write_deck(spec.design, SCORING, pipeline.OUTPUT_INTERVAL_S, brief.END_TIME_S, pipeline.MAX_STEP_S)
    for key, value in switches.items():
        deck, count = re.subn(rf"(\b{key}\s*=\s*)\d+", rf"\g<1>{value}", deck)
        assert count == 1, f"{key} appears {count} times in the input"
    return deck


def run(spec: CensusSpec) -> None:
    """Run and record one reduced-physics simulation."""
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": spec.arm}
    installation = multi.install()
    switches = SWITCHES[spec.arm]
    given = pipeline.Input(deck_of(spec, switches), tables_of(spec.design), brief.END_TIME_S, SCORING.dt_cells)
    directory = RUNS / spec.label
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    method = {"name": "multi-ife", "experiment": EXPERIMENT, "stage": STAGE, "arm": spec.arm,
              "design_label": spec.design_label, "case": spec.case, "shape": asdict(spec.shape),
              "zoning": {"name": "scoring", **asdict(SCORING)}, "switches": switches,
              "measurement": "reduced physics, a measurement of the code and never a candidate",
              "end_time_s": brief.END_TIME_S, "output_interval_s": pipeline.OUTPUT_INTERVAL_S,
              "max_step_s": pipeline.MAX_STEP_S, "lean": True, "reuses": "E-pipeline-check run_one, designs",
              "executable_sha256": hashlib.sha256(installation.executable.read_bytes()).hexdigest(),
              "compiler": run_one._compiler_version()}
    with bc.run(project="laser-fusion", method=method, total=brief.END_TIME_S * 1e9, unit="ns simulated") as record:
        print(f"{spec.label}: {STAGE}/{spec.arm} in {directory}", flush=True)
        summary = run_one._simulate(record, spec, given, installation, directory, lean=True)
        summary["switches"] = switches
        run_one._keep(record, directory, summary, keep_history=False)
    print(f"{spec.label}: {'done' if summary['completed'] else 'ENDED EARLY: ' + summary['ended'][-200:]}, "
          f"best ρR {summary.get('rhor')} g/cm², {summary['cpu_s']:.0f} s CPU", flush=True)


def profile(case: str) -> None:
    """Profile the Fortran per routine on a case's baseline at the scoring cells, recorded as the profile arm.

    On macOS the built-in `sample` takes the stack every millisecond; elsewhere the build adds `-pg` and `gprof` reads
    its flat profile. Either gives each routine's share of the samples where it was on top of the stack (self time).
    """
    os.environ |= {"BC_EXPERIMENT": EXPERIMENT, "BC_STAGE": STAGE, "BC_ARM": PROFILE_ARM}
    sampler = "sample" if platform.system() == "Darwin" else "gprof"
    standard = multi.install()
    flags = PROFILE_FLAGS + (("-pg",) if sampler == "gprof" else ())
    executable = standard.directory / ("multi-ife-profile" + ("-pg" if sampler == "gprof" else ""))
    if not executable.exists():
        partial = f"{executable.name}.{os.getpid()}.partial"
        subprocess.run(["gfortran", *flags, "m150304.f95", "-o", partial], cwd=standard.directory, check=True)
        os.replace(standard.directory / partial, executable)
    spec = CensusSpec(PROFILE_ARM, f"{case}-baseline", case, pipeline.BASELINE)
    deck = deck_of(spec, {})
    directory = RUNS / spec.label
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    method = {"name": "multi-ife-profile", "experiment": EXPERIMENT, "stage": STAGE, "arm": PROFILE_ARM,
              "case": case, "design_label": spec.design_label, "flags": list(flags), "sampler": sampler,
              "zoning": {"name": "scoring", **asdict(SCORING)}, "max_step_s": pipeline.MAX_STEP_S,
              "end_time_s": brief.END_TIME_S, "compiler": run_one._compiler_version()}
    with bc.run(project="laser-fusion", method=method) as record:
        (directory / "fort.12").write_text(deck, encoding="utf-8")
        (directory / "tables").mkdir()
        for name in tables_of(spec.design):
            shutil.copy2(standard.tables / name, directory / "tables" / name)
        started = time.monotonic()
        with open(directory / "stdout.txt", "w", encoding="utf-8") as stdout:
            process = subprocess.Popen([str(executable)], cwd=directory, stdout=stdout, stderr=subprocess.STDOUT)
            if sampler == "sample":
                sampling = subprocess.Popen(["sample", str(process.pid), "3600", "1", "-mayDie", "-file",
                                             str(directory / "sample.txt")], stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)
            process.wait()
            if sampler == "sample":
                sampling.wait(timeout=120)
        wall_s = time.monotonic() - started
        if sampler == "sample":
            shares = _sample_shares((directory / "sample.txt").read_text(encoding="utf-8", errors="replace"))
        else:
            flat = subprocess.run(["gprof", "-b", "-p", str(executable), "gmon.out"], cwd=directory,
                                  capture_output=True, text=True, check=True).stdout
            (directory / "gprof.txt").write_text(flat, encoding="utf-8")
            shares = _gprof_shares(flat)
        energies = read_energies((directory / "stdout.txt").read_text(encoding="utf-8", errors="replace"))
        metrics = {f"profile.{name}": share for name, share in shares.items()}
        metrics |= {"wall_s": wall_s, "energy.istep": energies.get("istep"), "energy.itry": energies.get("itry")}
        record.metrics({key: value for key, value in metrics.items() if value is not None})
        summary = {"case": case, "sampler": sampler, "wall_s": wall_s, "shares": shares,
                   "steps": energies.get("istep"), "tries": energies.get("itry")}
        (directory / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        for name in ("summary.json", "sample.txt", "gprof.txt"):
            if (directory / name).exists():
                record.artifact(directory / name, category="result" if name == "summary.json" else "log")
    top = sorted(shares.items(), key=lambda item: -item[1])[:8]
    print(f"{spec.label}: {wall_s:.0f} s, {energies.get('istep')} steps; " +
          ", ".join(f"{name} {share:.1%}" for name, share in top), flush=True)


def _routine(symbol: str) -> str:
    """The Fortran routine's name from a compiled symbol, such as `__multidata_MOD_heat` → `heat`."""
    return re.sub(r"^_*multidata_MOD_", "", symbol.strip())


def _sample_shares(text: str) -> dict[str, float]:
    """Each symbol's share of the top-of-stack samples in a macOS `sample` report."""
    section = text.split("Sort by top of stack", 1)[1]
    counts: dict[str, int] = {}
    for line in section.splitlines()[1:]:
        found = re.match(r"\s+(\S.*?)\s+\(in [^)]*\)\s+(\d+)\s*$", line)
        if found is None:
            if line.strip() == "" and counts:
                break
            continue
        name = _routine(found[1])
        counts[name] = counts.get(name, 0) + int(found[2])
    total = sum(counts.values())
    return {name: count / total for name, count in counts.items()}


def _gprof_shares(flat: str) -> dict[str, float]:
    """Each routine's share of self time in `gprof -b -p`'s flat profile."""
    shares = {}
    for line in flat.splitlines():
        found = re.match(r"\s*([\d.]+)\s+[\d.]+\s+[\d.]+\s+.*?\s(\S+)\s*$", line)
        if found:
            shares[_routine(found[2])] = float(found[1]) / 100
    return shares


def commands() -> list[str]:
    """The census as lines of a command file for `laser_fusion.cluster batch`, run from the project's directory:
    every reduced-physics and full run, then a profile per case."""
    script = "experiments/E-jax-port/census.py"
    lines = [f"BC_ARM={spec.arm} .venv/bin/python {script} one {spec.label}" for spec in specs()]
    lines += [f"BC_ARM={PROFILE_ARM} .venv/bin/python {script} profile {case}" for case in brief.CASES]
    return lines


def launch(workers: int, only: list[str] | None) -> None:
    """Run every census run not completed before, `workers` at a time, each its own process, then the profiles."""
    queue = [spec.label for spec in specs() if (only is None or spec.label in only) and not _completed(spec.label)]
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    _say(f"{len(queue)} runs to go, {workers} at a time")
    running: dict[str, subprocess.Popen] = {}
    failed = []
    while queue or running:
        while queue and len(running) < workers:
            label = queue.pop(0)
            with open(RUNS / "logs" / f"{label}.log", "w", encoding="utf-8") as log:
                running[label] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "one", label],
                                                  cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
            _say(f"started {label}; {len(queue)} waiting")
        time.sleep(5)
        for label, process in list(running.items()):
            if process.poll() is not None:
                del running[label]
                if process.returncode != 0:
                    failed.append(label)
                _say(f"{'ended' if process.returncode == 0 else 'FAILED'} {label}; {len(running)} running, "
                     f"{len(queue)} waiting")
    _say(f"all ended; {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")


def _completed(label: str) -> bool:
    summary = RUNS / label / "summary.json"
    return summary.exists() and json.loads(summary.read_text(encoding="utf-8")).get("completed") is True


def _say(text: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    subcommands = parser.add_subparsers(dest="command", required=True)
    launching = subcommands.add_parser("launch", help="run every reduced-physics run not completed before")
    launching.add_argument("--workers", type=int, default=14)
    launching.add_argument("--only", nargs="+")
    subcommands.add_parser("one", help="run one census run").add_argument("label")
    subcommands.add_parser("profile", help="profile the Fortran on a case's baseline").add_argument("case")
    subcommands.add_parser("commands", help="print the census as a command file for laser_fusion.cluster")
    arguments = parser.parse_args()
    if arguments.command == "commands":
        print("\n".join(commands()))
    elif arguments.command == "launch":
        launch(arguments.workers, arguments.only)
    elif arguments.command == "one":
        run(next(spec for spec in specs() if spec.label == arguments.label))
    else:
        profile(arguments.case)


if __name__ == "__main__":
    main()
