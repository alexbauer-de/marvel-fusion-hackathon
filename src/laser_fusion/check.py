"""Check a MULTI-IFE input file, as written, against the brief's fixed settings and ranges
(P-marvel-fusion-hackathon/R-inside-the-brief), before a design is claimed or submitted.

    python -m laser_fusion.check fort.12 351nm
"""

import math
import re
import sys
from pathlib import Path

from laser_fusion import brief
from laser_fusion.materials import MATERIALS

ENERGY_TOLERANCE = 1e-3


def namelists(text: str) -> list[tuple[str, dict[str, object]]]:
    """Read every namelist block of an input file, in order.
    Args:
        text: The contents of `fort.12`.
    Returns:
        Each block's name and its fields, arrays as tuples, strings unquoted, numbers as int or float.
    """
    blocks = []
    for name, body in re.findall(r"&(\w+)\s*(.*?)\n\s*/", text, flags=re.S):
        fields: dict[str, object] = {}
        for key, value in re.findall(r"(\w+)\s*=\s*(.*?)(?=\n\s*\w+\s*=|\Z)", body, flags=re.S):
            items = [item.strip() for item in value.replace("\n", " ").split(",") if item.strip()]
            parsed = tuple(_scalar(item) for item in items)
            fields[key] = parsed[0] if len(parsed) == 1 and key not in ("ttab", "ptab") else parsed
        blocks.append((name, fields))
    return blocks


def _scalar(text: str) -> object:
    if text.startswith("'"):
        return text.strip("'")
    try:
        return int(text)
    except ValueError:
        return float(text.replace("d", "e").replace("D", "e"))


def check(text: str, case: str) -> list[str]:
    """Check an input file against the brief.
    Args:
        text: The contents of `fort.12`.
        case: The case it is submitted for, such as 351nm.
    Returns:
        One sentence per violation; none for an input inside the brief.
    """
    found = []
    if any(len(line) > 80 for line in text.splitlines()):
        found.append("a line exceeds MULTI-IFE's 80 characters, which it cuts silently")
    blocks = namelists(text)
    by_name: dict[str, list[dict]] = {}
    for name, fields in blocks:
        by_name.setdefault(name, []).append(fields)
    expected = brief.CASES.get(case)
    if expected is None:
        return [f"case {case!r} is none of {', '.join(brief.CASES)}"]
    for name in ("parameters", "layer", "pulse_3d", "pulse_shape"):
        if name not in by_name:
            found.append(f"the input has no &{name}")
    if found:
        return found
    parameters = by_name["parameters"][0]
    for key, value in brief.FIXED_PARAMETERS.items():
        if key not in parameters or not math.isclose(float(parameters[key]), float(value), rel_tol=1e-9, abs_tol=1e-12):
            found.append(f"{key} is {parameters.get(key)!r}, not the brief's {value!r}")
    if not math.isclose(float(parameters.get("texit", 0.0)), brief.END_TIME_S, rel_tol=1e-9):
        found.append(f"the run ends at {parameters.get('texit')} s, not at 100 ns")

    layers = by_name["layer"]
    if layers[0].get("material") != "DT":
        found.append("the first layer, at the centre, is not DT")
    if int(parameters.get("nfuel", -1)) != int(layers[0].get("nc", -2)):
        found.append("nfuel differs from the DT layer's cells")
    for index, layer in enumerate(layers[1:], 2):
        material = layer.get("material")
        if material == "DT":
            found.append(f"layer {index} is DT again; the DT is one solid sphere at the centre")
        elif material in brief.FORBIDDEN_MATERIALS or material not in MATERIALS:
            found.append(f"layer {index}'s material {material!r} is forbidden or has no tables")
    for index, layer in enumerate(layers, 1):
        if not float(layer.get("thick", 0.0)) > 0 or not float(layer.get("r0", 0.0)) > 0:
            found.append(f"layer {index} needs a positive thickness and density")
    declared = {block.get("name") for block in by_name.get("material", [])}
    for layer in layers:
        if layer.get("material") not in declared:
            found.append(f"material {layer.get('material')!r} has no &material block")
    radius = sum(float(layer.get("thick", 0.0)) for layer in layers)

    beam = by_name["pulse_3d"][0]
    checks = {"itype": 4, "nr": brief.RAYS, "bexp": brief.BEAM_EXPONENT, "wl": expected.wavelength_cm,
              "fwhm": brief.FWHM_PER_RADIUS * radius, "rmax": brief.RMAX_PER_RADIUS * radius}
    for key, value in checks.items():
        if key not in beam or not math.isclose(float(beam[key]), float(value), rel_tol=1e-9):
            found.append(f"pulse_3d's {key} is {beam.get(key)!r}, not {value!r}")

    shape = by_name["pulse_shape"][0]
    times = [float(t) for t in shape.get("ttab", ())]
    powers = [float(p) for p in shape.get("ptab", ())]
    if len(times) != len(powers) or len(times) != int(shape.get("ntab", -1)) or not 2 <= len(times) <= 100:
        found.append("the pulse table's lengths disagree with ntab or leave 2–100 points")
        return found
    if powers[0] != 0 or powers[-1] != 0:
        found.append("the pulse does not start and end at P = 0")
    if min(times) < brief.WINDOW_NS[0] or max(times) > brief.WINDOW_NS[1]:
        found.append("the pulse leaves 0–15 ns")
    if any(t1 - t0 < brief.MIN_SPACING_NS - 1e-9 for t0, t1 in zip(times, times[1:])):
        found.append("pulse points lie closer than 0.1 ns or out of order")
    if any(not 0 <= p <= brief.MAX_POWER_TW for p in powers):
        found.append("the power leaves 0–330 TW")
    energy = sum((t1 - t0) * (p0 + p1) / 2 for t0, t1, p0, p1 in zip(times, times[1:], powers, powers[1:])) * 1e-3
    if not math.isclose(energy, expected.energy_mj, rel_tol=ENERGY_TOLERANCE):
        found.append(f"the pulse carries {energy:.4f} MJ, not the case's {expected.energy_mj} MJ")
    return found


def main() -> None:
    path, case = Path(sys.argv[1]), sys.argv[2]
    found = check(path.read_text(encoding="utf-8"), case)
    print("inside the brief" if not found else "\n".join(found))
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
