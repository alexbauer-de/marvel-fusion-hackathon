"""The runs of E-pipeline-check: the release's four examples, a baseline design per case, nine designs drawn with seed
20261201, and the four zonings they run on, each run named by a label unique in the experiment."""

import re
from dataclasses import asdict, dataclass

import numpy as np

from laser_fusion import brief
from laser_fusion.deck import SCORING, Zoning, tables_of, write_deck
from laser_fusion.design import Design, Layer, Pulse, violations
from laser_fusion.materials import MATERIALS
from laser_fusion.multi import Installation

EXPERIMENT = "P-marvel-fusion-hackathon/T-scoring-pipeline/E-pipeline-check"
SEED = 20261201
OUTPUT_INTERVAL_S = 0.02e-9
"""Every design run writes a record every 0.02 ns; coarser intervals are read off by subsampling."""
PROFILE_INTERVAL_S = 0.1e-9
"""The cells' profiles are kept every 0.1 ns."""
MAX_STEP_S = 10e-12
"""The longest time step of every design run: at 100 ps, the delivered energy MULTI-IFE reports strayed up to 0.4 % from
the pulse's, at 10 ps by 0.001 % (D-go-on-after-examples)."""
SAMPLE_INTERVAL_S = 0.1e-9
"""A lean run records ρR and time at every record, its other per-record metrics every 0.1 ns."""

ZONINGS = {"z50": Zoning(50, 1.2e-4), "z100": Zoning(100, 0.6e-4), "z200": Zoning(200, 0.3e-4), "scoring": SCORING}
EXAMPLES = ("2015CPC", "2015PRE", "2015IND", "2015DIR")

FOOT_RISE_NS = 0.2
FOOT_TO_DRIVE_NS = 3.0
DRIVE_TW = 300.0
FALL_NS = 0.1
BERYLLIUM = MATERIALS["Be"]

DRAWN_RANGES = {"dt_radius_cm": (0.06, 0.15), "be_thickness_cm": (10e-4, 60e-4), "foot_tw": (2.0, 20.0),
                "drive_start_ns": (4.0, 10.0)}
"""The ranges the nine designs are drawn from uniformly, in the order drawn."""


@dataclass(frozen=True)
class Shape:
    """A design of the family this experiment runs: a DT sphere in one beryllium layer, driven by a foot, a ramp, and a
    flat drive at 300 TW held until the case's energy is spent."""

    dt_radius_cm: float
    be_thickness_cm: float
    foot_tw: float
    drive_start_ns: float
    """When the ramp reaches the drive; the foot ends 3 ns before."""

    def design(self, case: str) -> Design:
        """Make the design for a case.
        Args:
            case: The case's name, such as 351nm.
        Returns:
            The design, its pulse carrying the case's energy; check it with `violations`.
        """
        return Design(case, self.dt_radius_cm, (Layer("Be", self.be_thickness_cm, BERYLLIUM.solid_density),),
                      pulse(brief.CASES[case].energy_mj, self.foot_tw, self.drive_start_ns))


BASELINE = Shape(dt_radius_cm=0.1, be_thickness_cm=25e-4, foot_tw=10.0, drive_start_ns=8.0)


def pulse(energy_mj: float, foot_tw: float, drive_start_ns: float) -> Pulse:
    """Shape a pulse: up to the foot in 0.2 ns, the foot until 3 ns before the drive, a ramp to 300 TW, the drive held
    until the energy is spent, then off in 0.1 ns.
    Args:
        energy_mj: The energy it carries.
        foot_tw: The foot's power.
        drive_start_ns: When the ramp reaches the drive.
    Returns:
        The pulse; a drive too short or too late shows in `violations`.
    """
    foot_end = drive_start_ns - FOOT_TO_DRIVE_NS
    head = Pulse((0.0, FOOT_RISE_NS, foot_end, drive_start_ns), (0.0, foot_tw, foot_tw, DRIVE_TW))
    flat_ns = (energy_mj * 1e3 - head.energy_mj() * 1e3 - DRIVE_TW * FALL_NS / 2) / DRIVE_TW
    drive_end = drive_start_ns + flat_ns
    return Pulse((*head.times_ns, drive_end, drive_end + FALL_NS), (*head.powers_tw, DRIVE_TW, 0.0))


def drawn() -> dict[str, Shape]:
    """Draw three designs per case with seed 20261201, a design the brief's check refuses drawn again.
    Returns:
        Each design's shape by its label, such as 351nm-d1, in the order drawn.
    """
    generator = np.random.default_rng(SEED)
    shapes = {}
    for case in brief.CASES:
        found = 0
        while found < 3:
            shape = Shape(*(float(generator.uniform(low, high)) for low, high in DRAWN_RANGES.values()))
            if not violations(shape.design(case)):
                found += 1
                shapes[f"{case}-d{found}"] = shape
    return shapes


@dataclass(frozen=True)
class Spec:
    """One run of the experiment."""

    stage: str
    arm: str
    label: str
    """Unique in the experiment, such as z100-351nm-d2."""
    example: str | None = None
    """The release's example it reruns, such as 2015IND."""
    case: str | None = None
    shape: Shape | None = None
    zoning: str | None = None
    """One of ZONINGS."""

    @property
    def design(self) -> Design | None:
        """The design it runs, for a design run."""
        return None if self.shape is None else self.shape.design(self.case)

    @property
    def design_label(self) -> str | None:
        """The design's label across zonings, such as 351nm-d2 or 351nm-baseline."""
        return None if self.case is None else self.label.split("-", 1)[1] if self.stage == "zoning" else self.label

    def describe(self) -> dict:
        """Describe it for the run's method.
        Returns:
            Its fields, the shape and the zoning written out.
        """
        described = {key: value for key, value in asdict(self).items() if value is not None}
        if self.zoning is not None:
            described["zoning"] = {"name": self.zoning, **asdict(ZONINGS[self.zoning])}
        if self.design is not None:
            described["design_label"] = self.design_label
            described["pulse"] = {"times_ns": list(self.design.pulse.times_ns),
                                  "powers_tw": list(self.design.pulse.powers_tw)}
        return described


def specs() -> list[Spec]:
    """List every run of the experiment, in the order the launcher queues them: the examples, the baselines, then the
    zoning stage from its longest runs to its shortest.
    Returns:
        The runs.
    """
    runs = [Spec("examples", "rebuild", name, example=name) for name in EXAMPLES]
    runs += [Spec("scoring-baselines", "baseline", f"{case}-baseline", case=case, shape=BASELINE, zoning="scoring")
             for case in brief.CASES]
    designs = {f"{case}-baseline": (case, BASELINE) for case in brief.CASES}
    designs |= {label: (label.split("-")[0], shape) for label, shape in drawn().items()}
    for arm in ("scoring", "z200", "z100", "z50"):
        runs += [Spec("zoning", arm, f"{arm}-{label}", case=case, shape=shape, zoning=arm)
                 for label, (case, shape) in designs.items() if not (arm == "scoring" and label.endswith("baseline"))]
    return runs


def find(label: str) -> Spec:
    """Find a run by its label.
    Args:
        label: The label.
    Returns:
        The run; an unknown label raises KeyError.
    """
    for spec in specs():
        if spec.label == label:
            return spec
    raise KeyError(f"no run of {EXPERIMENT} is labelled {label}")


@dataclass(frozen=True)
class Input:
    """What MULTI-IFE runs: `fort.12`, the tables it reads, when it ends, and how many cells from the centre are DT."""

    deck: str
    tables: frozenset[str]
    end_time_s: float
    dt_cells: int


def input_of(spec: Spec, installation: Installation, end_time_s: float | None = None,
             max_step_s: float = MAX_STEP_S) -> Input:
    """Write a run's input.
    Args:
        spec: The run.
        installation: The built code, whose release holds the examples.
        end_time_s: An earlier end, for a smoke run; None runs to the input's own end.
        max_step_s: The longest time step of a design run; an example keeps its own.
    Returns:
        The input. An example runs as published but with `nreduce = 1`, which only stops its output averaging pairs
        of cells, so that the reader's ∫ρ dr can be checked against the code's own exactly.
    """
    if spec.example is not None:
        deck = (installation.directory / f"{spec.example}.input").read_text(encoding="utf-8")
        deck = re.sub(r"(nreduce\s*=\s*)\d+", r"\g<1>1", deck)
        if end_time_s is not None:
            deck = re.sub(r"(texit\s*=\s*)[^,\s]+", lambda found: f"{found[1]}{end_time_s:.6e}", deck)
        texit = float(re.search(r"texit\s*=\s*([^,\s]+)", deck)[1])
        tables = frozenset(re.findall(r"_file\s*=\s*'tables/([^']+)'", deck))
        return Input(deck, tables, texit, int(re.search(r"nfuel\s*=\s*(\d+)", deck)[1]))
    design = spec.design
    zoning = ZONINGS[spec.zoning]
    end = brief.END_TIME_S if end_time_s is None else end_time_s
    return Input(write_deck(design, zoning, OUTPUT_INTERVAL_S, end, max_step_s), tables_of(design), end,
                 zoning.dt_cells)
