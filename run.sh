#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAY_TMPDIR="$PWD/.rt" RAY_USAGE_STATS_ENABLED=0 RAY_DATA_DISABLE_PROGRESS_BARS=1
mkdir -p logs results "$RAY_TMPDIR"
if [[ $# -ne 2 || ! $1 =~ ^[0-9]+(,[0-9]+)*$ || ! $2 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Usage: bash run.sh PHYSICAL_GPU_IDS NEW_RUN_PREFIX'
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$1"
tag=$2
IFS=, read -ra selected <<<"$1"
declare -A seen=()
for i in "${selected[@]}"; do
    if [[ ! "$i" =~ ^(0|[1-9][0-9]*)$ || -n "${seen[$i]:-}" ]]; then
        echo "GPU IDs must be unique nonnegative integers without leading zeros" >&2
        exit 2
    fi
    seen[$i]=1
done
if [[ -e "results/${tag}_main" || -e "results/${tag}_pilot" || -e "results/${tag}_warm" ]]; then
    echo 'Choose a fresh run prefix'; exit 2
fi
nvidia-smi -i "$1" --query-gpu=index,name,uuid,memory.free,utilization.gpu --format=csv
python prepare.py
python -u bench.py "${tag}_pilot" --n 100 --reps 1 --smoke 2>&1 | tee "logs/${tag}_pilot.log"
python -u bench.py "${tag}_main" 2>&1 | tee "logs/${tag}_main.log"
export CUDA_VISIBLE_DEVICES="${selected[0]}"
python -u warm.py "${tag}_warm" 2>&1 | tee "logs/${tag}_warm.log"
python analyze.py "results/${tag}_pilot" "results/${tag}_main" "results/${tag}_warm"
python audit.py "${tag}_main" "${tag}_warm"
if (( ${#selected[@]} >= 3 )); then
    python plot.py "results/${tag}_main" "results/${tag}_warm"
fi
