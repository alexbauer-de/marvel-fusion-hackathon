"""The energy scan of E-design-search: each wavelength's best design with its pulse scaled to 0.5, 1.0, 1.5 and
2.0 MJ, clipped at 330 TW with the energy moved into the rest of the drive, on the scoring cells with the standard
build, recorded as one Breadcrumbs run.

    python energy_scan.py --picks ~/e-design-search/submissions/provisional --name provisional
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from laser_fusion import brief
from laser_fusion.design import Design
from laser_fusion.search import RESCORE, carry, describe, design_of, evaluate

EXPERIMENT = "P-marvel-fusion-hackathon/T-compression-design/E-design-search"
ENERGIES_MJ = (0.5, 1.0, 1.5, 2.0)
OUT = Path(os.environ.get("E_DESIGN_SEARCH_OUT", Path.home() / "e-design-search"))


def scaled(design: Design, energy_mj: float) -> Design:
    """The design with its pulse's shape carrying another energy, clipped at 330 TW."""
    pulse = design.pulse
    shape = np.array(pulse.powers_tw) / max(pulse.powers_tw)
    return replace(design, pulse=carry(np.array(pulse.times_ns), shape, energy_mj))


def main() -> None:
    import breadcrumbs as bc

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--picks", type=Path, default=OUT / "submissions" / "provisional",
                        help="a submissions folder, one <case>/design.json each")
    parser.add_argument("--name", default="provisional")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))
    arguments = parser.parse_args()
    os.environ["BC_EXPERIMENT"] = EXPERIMENT
    os.environ["BC_STAGE"], os.environ["BC_ARM"] = "energy-scan", "scan"
    runs = []
    for case in brief.CASES:
        path = arguments.picks / case / "design.json"
        if path.exists():
            design = design_of(json.loads(path.read_text(encoding="utf-8"))["design"])
            runs += [(case, energy, scaled(design, energy)) for energy in ENERGIES_MJ]
    settings = replace(RESCORE, energy_budget=False)
    method = {"name": "energy-scan", "experiment": EXPERIMENT, "picks": arguments.name, "energies_mj": ENERGIES_MJ,
              "build": settings.build, "zoning": "scoring", "runs": len(runs)}
    out = OUT / "energy-scan" / arguments.name
    out.mkdir(parents=True, exist_ok=True)
    with bc.run(project="laser-fusion", method=method, total=len(runs), unit="runs") as record:
        with ProcessPoolExecutor(max_workers=max(1, arguments.workers)) as pool:
            futures = [pool.submit(evaluate, design, settings) for _, _, design in runs]
            rows = []
            for index, ((case, energy, design), future) in enumerate(zip(runs, futures)):
                result = future.result()
                rows.append({"case": case, "wavelength_nm": brief.CASES[case].wavelength_nm, "energy_mj": energy,
                             "delivered_mj": design.pulse.energy_mj(), "rhor": result["rhor"],
                             "completed": result["completed"], "ended": result["ended"],
                             "i_lambda_squared": result["i_lambda_squared"], "convergence": result["convergence"],
                             "violations": result["violations"], "design": describe(design)})
                record.metrics({"rhor.avg": result["rhor"], "energy_mj": energy,
                                "wavelength_nm": brief.CASES[case].wavelength_nm,
                                "completed": result["completed"]}, step=index, units={"rhor.avg": "g/cm2"})
                record.progress(index + 1)
                (out / "scan.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
                print(f"{case} at {energy} MJ: {result['rhor']:.4f} g/cm², {result['ended']}", flush=True)
        record.artifact(out / "scan.json", category="result")


if __name__ == "__main__":
    main()
