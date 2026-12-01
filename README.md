# Compressing a DT Sphere: Marvel Fusion Hackathon, 1 December 2026

Team Feyer (Alexander Bauer, solo, with AI agents). The task: compress a solid cryogenic DT sphere by laser direct
drive in the 1D radiation-hydrodynamics code MULTI-IFE so that its volume-averaged ρR = 3 M(R) / 4πR² is maximal, at
351, 527 and 1053 nm with 1.0, 1.5 and 2.0 MJ.

- **Submitted designs:** `experiments/E-design-search/submissions/`, one folder per wavelength with its MULTI-IFE input
  file `fort.12`, the design, and its ranking among the finalists.
- **The package** `src/laser_fusion/`: the brief's cases and checks (`brief`, `design`), MULTI-IFE's input file
  (`deck`), the exact volume-averaged ρR (`score`), fetching and building MULTI-IFE and running it (`multi`), batches
  on Slurm clusters (`cluster`, `evaluate`), and the searches (`search`, `polish`, `searchspace`).
- **The experiments** `experiments/`: the scoring pipeline's check, the optimised build, 18 parallel CMA-ES searches,
  a successive-halving screen, a neural-network surrogate on GPUs, a finite-difference polish on the scoring cells,
  and the start of a JAX port of MULTI-IFE.

MULTI-IFE itself (R. Ramis and J. Meyer-ter-Vehn, Comput. Phys. Commun. 203, 226 (2016)) is not included:
`laser_fusion.multi.install()` fetches it from its published releases. Runs were recorded with Feyer's Breadcrumbs
system, which this code imports; it is not public, so the code is shown here as run, not as installable.

The project's own description follows.

# Laser Fusion

Laser compression of a solid cryogenic DT sphere in MULTI-IFE, for Marvel Fusion's hackathon of 1 December 2026: a
checked design model, MULTI-IFE's input file, the run, and the volume-averaged ρR the brief scores. What is asked,
known, and decided lives in the research knowledge base, programme `P-marvel-fusion-hackathon` and domain
`M-laser-fusion`, read in the mirror `~/feyer/research/` or on the dashboard's knowledge page.

```python
from laser_fusion import multi
from laser_fusion.deck import SCORING, tables_of, write_deck
from laser_fusion.design import Design, Layer, Pulse, violations
from laser_fusion.score import best_over_time

pulse = Pulse((0.0, 2.0, 9.0, 10.0, 13.0, 13.5), (0.0, 10.0, 50.0, 300.0, 300.0, 0.0)).scaled_to(1.0)
design = Design("351nm", dt_radius_cm=0.1, ablators=(Layer("Be", 30e-4, 1.85),), pulse=pulse)
assert not violations(design)                       # P-marvel-fusion-hackathon/R-inside-the-brief

installation = multi.install()                      # fetches, verifies, and builds MULTI-IFE once
history = multi.run(installation, write_deck(design, SCORING), tables_of(design), run_directory)
print(best_over_time(multi.read_records(history), dt_cells=SCORING.dt_cells))
```

| Module | Owns |
| --- | --- |
| `brief` | the three cases and the brief's fixed settings |
| `materials` | DT and the ablator materials with tables MULTI-IFE reads: Be, Al, W, Si |
| `design` | a design, its pulse's energy, and `violations`, its check against the brief |
| `deck` | `fort.12`: every namelist variable written, every line within MULTI-IFE's 80 characters, at a `Zoning` |
| `score` | the volume-averaged ρR, exact on Lagrangian cells, and its maximum over a run |
| `multi` | fetching, verifying, and building MULTI-IFE m150304, running it, and reading `fort.10` |

**MULTI-IFE stays out of Git.** `multi.install()` fetches the CPC release from Mendeley Data, whose licence forbids
redistribution, and the brief's `Tungsten2015` and silicon tables from MULTI-3D.2026.2 on Zenodo, which the release
lacks; it checks both archives' SHA-256 and builds the code in the ignored `.local/multi-ife/` with
`gfortran m150304.f95`, the brief's standard build. It needs `gfortran` on the path; on macOS, `brew install gcc`.

**Not yet checked against a real run:** `multi.run` and `multi.read_records` follow MULTI-IFE's source, and the
reader is tested on files laid out as its writer lays them out; the track `T-scoring-pipeline` checks both on the
release's examples first.

```sh
uv run --group dev pytest
```

Each experiment's code goes in `experiments/<experiment name>/`, named as in the knowledge base.
