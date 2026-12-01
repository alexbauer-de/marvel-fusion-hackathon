#!/bin/bash
#SBATCH --job-name=multi-batch
#SBATCH --nodes=1
#SBATCH --output=slurm/logs/%x-%A_%a.out
#SBATCH --time=00:30:00
# A batch of MULTI-IFE runs on this node's CPUs, this task's share of a command file (laser_fusion/cluster.py).
# Give the partition, the CPUs (--cpus-per-task), the array, and the time limit on the sbatch line, or use submit.sh.
export LASER_FUSION_MULTI_HOME="${LASER_FUSION_MULTI_HOME:-$HOME/multi-ife}"
# a compiler installed in the user's home, where the cluster has none (Warpdrive: micromamba's conda-forge gfortran)
if [ -x "$HOME/fortran/bin/gfortran" ] && ! command -v gfortran >/dev/null 2>&1; then
    export PATH="$HOME/fortran/bin:$PATH"
fi
exec .venv/bin/python -m laser_fusion.cluster batch "$@"
