#!/bin/bash
# Submit a command file as an array of batches on this cluster and print the job id, for Breadcrumbs'
# tools/multicluster.py, whose lane passes the array range last:
#   bash jobs/submit.sh <cluster> <command file> <cpus> <time> <experiment> <stage> <job name> <range>
# Each task runs its share of the file, `cpus` runs at a time (laser_fusion/cluster.py). The cluster's options:
#   gcp, gcp-us   a100spot VMs (6 CPUs) for up to 6, else an H100 VM (12 CPUs), the GPU idle
#   warpdrive     cores of a GPU node, no GPU, 2 GB a CPU
#   marenostrum   20 CPUs a GPU on partition acc, so ceil(cpus / 20) GPUs, idle
set -e
cd "$(dirname "$0")/.."
cluster=$1; file=$2; cpus=$3; time=$4; experiment=$5; stage=$6; name=$7; range=$8
case $cluster in
    gcp|gcp-us)
        if [ "$cpus" -le 6 ]; then options="--partition=a100spot"; else options="--partition=h100"; fi
        options="$options --cpus-per-task=$cpus" ;;
    warpdrive)
        options="--partition=main --cpus-per-task=$cpus --mem=$((2 * cpus))G" ;;
    marenostrum)
        options="--account=ehpc884 --qos=acc_ehpc --partition=acc --gres=gpu:$(( (cpus + 19) / 20 )) --cpus-per-task=$cpus" ;;
    *)
        echo "unknown cluster $cluster" >&2; exit 2 ;;
esac
sbatch --parsable --array="$range" --time="$time" --job-name="$name" $options \
    --export=ALL,BC_EXPERIMENT="$experiment",BC_STAGE="$stage" jobs/batch.sbatch "$file" --workers "$cpus" | cut -d';' -f1
