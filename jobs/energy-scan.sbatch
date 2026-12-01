#!/bin/bash
#SBATCH --job-name=e-design-search-energy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm/logs/%x-%j.out
# E-design-search's energy scan on this job's CPUs (experiments/E-design-search/energy_scan.py); arguments go to it.
export LASER_FUSION_MULTI_HOME="${LASER_FUSION_MULTI_HOME:-$HOME/multi-ife}"
export LD_LIBRARY_PATH="$LASER_FUSION_MULTI_HOME/MULTI-IFE-2015/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LASER_FUSION_SCRATCH="${TMPDIR:-/tmp}"
exec .venv/bin/python experiments/E-design-search/energy_scan.py "$@"
