#!/bin/bash
#SBATCH --job-name=e-design-search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm/logs/%x-%A_%a.out
# One search of E-design-search on this job's CPUs, the array task choosing which (experiments/E-design-search/search.py).
# Give the partition, --cpus-per-task, the array, and the time limit on the sbatch line; arguments go to search.py.
export LASER_FUSION_MULTI_HOME="${LASER_FUSION_MULTI_HOME:-$HOME/multi-ife}"
# A build copied from another cluster brings its own libgfortran here.
export LD_LIBRARY_PATH="$LASER_FUSION_MULTI_HOME/MULTI-IFE-2015/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LASER_FUSION_SCRATCH="${TMPDIR:-/tmp}"
exec .venv/bin/python experiments/E-design-search/search.py "${SLURM_ARRAY_TASK_ID:-0}" "$@"
