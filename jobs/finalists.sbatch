#!/bin/bash
#SBATCH --job-name=e-design-search-finalists
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm/logs/%x-%A_%a.out
# One array task's share of E-design-search's finalists, rescored on the scoring cells with the standard build
# (experiments/E-design-search/finalists.py). Give the partition, --cpus-per-task, the array, and the time limit.
export LASER_FUSION_MULTI_HOME="${LASER_FUSION_MULTI_HOME:-$HOME/multi-ife}"
export LD_LIBRARY_PATH="$LASER_FUSION_MULTI_HOME/MULTI-IFE-2015/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LASER_FUSION_SCRATCH="${TMPDIR:-/tmp}"
exec .venv/bin/python experiments/E-design-search/finalists.py rescore "$@"
