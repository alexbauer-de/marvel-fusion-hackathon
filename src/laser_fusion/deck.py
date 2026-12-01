"""A design's MULTI-IFE input file, `fort.12`, with the brief's fixed settings and a chosen zoning.

MULTI-IFE reads each line into 80 characters and drops the rest without a word, and leaves every namelist variable an
input omits undefined, so every line here stays within 80 characters and every variable is written.
"""

import math
from dataclasses import dataclass

from laser_fusion import brief
from laser_fusion.design import Design
from laser_fusion.materials import MATERIALS

MAX_LINE = 80
CRYOGENIC_TEMPERATURE_EV = 1.6e-3
"""About 18.6 K, where DT ice layers are held."""


@dataclass(frozen=True)
class Zoning:
    """How finely a run resolves the target: uniform DT cells, and ablator cells of at most a given size."""

    dt_cells: int
    ablator_cell_cm: float


SCORING = Zoning(brief.SCORING_DT_CELLS, brief.SCORING_ABLATOR_CELL_CM)


def write_deck(design: Design, zoning: Zoning = SCORING, output_interval_s: float = 0.1e-9,
               end_time_s: float = brief.END_TIME_S, max_step_s: float = 100e-12) -> str:
    """Write the input file of a design.
    Args:
        design: The design, checked or not; check it with `violations` before claiming a result.
        zoning: The cells it is resolved with; `SCORING` is the organisers'.
        output_interval_s: The simulated time between records of `fort.10`.
        end_time_s: When the run stops; the brief's runs go to 100 ns.
        max_step_s: The longest time step; MULTI-IFE sums the delivered energy step by step at mid-step, so a step
            straddling a sharp corner of the pulse misplaces part of it, which the energy it reports shows.
    Returns:
        The contents of `fort.12`, naming its tables relative to the run directory's `tables/`.
    """
    case = brief.CASES[design.case]
    layers = [("DT", zoning.dt_cells, design.dt_radius_cm, design.dt_density)]
    layers += [(layer.material, max(1, math.ceil(layer.thickness_cm / zoning.ablator_cell_cm - 1e-9)),
                layer.thickness_cm, layer.density) for layer in design.ablators]
    radius = design.outer_radius_cm
    parameters = {
        **brief.FIXED_PARAMETERS, "xmin": 0.0, "texit": end_time_s, "nfuel": zoning.dt_cells,
        "itype": 2, "tau": 0.0, "trad": 0.0,  # the radiation bath's pulse, unused with betal = betar = 0
        "ihydro": 1, "iheation": 1, "inegpre": 1, "fheat": 8.0, "fei": 2.0, "flaser": 26.0,
        "nsplit": 5, "dtmin": 1e-18, "dtmax": max_step_s, "dtinit": 1e-13, "dtrvar": 0.1, "dttevar": 1e12,
        "dttivar": 1e12, "dtbreak": 2.0, "dtfactor": 2.0, "nexit": 100_000_000, "iwctrl": 1,
        "dt_aout": 1e6, "ns_aout": 1_000_000_000, "dt_bout": output_interval_s, "ns_bout": 1_000_000_000,
        "irad_left": 1, "irad_right": 1_000_000, "nreduce": 1,
    }
    blocks = [_namelist("parameters", parameters)]
    blocks += [_namelist("layer", {"nc": cells, "thick": thickness, "r0": density,
                                   "te0": CRYOGENIC_TEMPERATURE_EV, "ti0": CRYOGENIC_TEMPERATURE_EV,
                                   "zonpar": 1.0, "material": material})
               for material, cells, thickness, density in layers]
    for name in dict.fromkeys(material for material, *_ in layers):
        material = MATERIALS[name]
        fields = {"name": material.name, "zi": material.zi, "ai": material.ai}
        fields |= {key: f"tables/{value}" if key.endswith("_file") else value for key, value in material.tables}
        blocks.append(_namelist("material", fields))
    blocks.append(_namelist("pulse_3d", {
        "pimax": 1e19, "pitime": 1e-9, "wl": case.wavelength_cm, "itype": 4, "nr": brief.RAYS,
        "rmax": brief.RMAX_PER_RADIUS * radius, "fwhm": brief.FWHM_PER_RADIUS * radius,
        "bexp": brief.BEAM_EXPONENT}))
    blocks.append(_namelist("pulse_shape", {
        "ntab": len(design.pulse.times_ns), "mtab": 1, "expo": 1,
        "ttab": design.pulse.times_ns, "ptab": design.pulse.powers_tw}))
    deck = "\n".join(blocks) + "\n"
    assert all(len(line) <= MAX_LINE for line in deck.splitlines()), "a line exceeds MULTI-IFE's 80 characters"
    return deck


def tables_of(design: Design) -> frozenset[str]:
    """Name the table files a design's input reads.
    Args:
        design: The design.
    Returns:
        The file names below `tables/`.
    """
    names = {"DT"} | {layer.material for layer in design.ablators}
    return frozenset().union(*(MATERIALS[name].files for name in names))


def _namelist(name: str, fields: dict) -> str:
    """Write one namelist block, one field per line and long arrays over several lines."""
    lines = [f"&{name}"]
    for key, value in fields.items():
        if isinstance(value, tuple):
            values = [_value(item) for item in value]
            lines.append(f"   {key} =")
            lines += ["      " + ", ".join(values[i:i + 3]) + "," for i in range(0, len(values), 3)]
        else:
            lines.append(f"   {key} = {_value(value)},")
    return "\n".join(lines + ["/"])


def _value(value: object) -> str:
    """Write a scalar as Fortran reads it: integers bare, reals in exponent form, strings quoted."""
    if isinstance(value, str):
        return f"'{value}'"
    if isinstance(value, int):
        return str(value)
    return f"{value:.12e}"
