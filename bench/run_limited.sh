#!/usr/bin/env bash
# Run a benchmark command with capped memory, CPU and thread count, so it cannot take the
# machine down. Usage: bench/run_limited.sh python bench/compare.py ...
#   MEM (default 16G), CPUS (default 8)
set -euo pipefail
MEM=${MEM:-16G}
CPUS=${CPUS:-8}
export RAYON_NUM_THREADS=$CPUS OMP_NUM_THREADS=$CPUS PYTHONUNBUFFERED=1
exec systemd-run --user --scope --quiet -p MemoryMax="$MEM" -p MemorySwapMax=0 \
    -p CPUQuota="$((CPUS * 100))%" nice -n 10 "$@"
