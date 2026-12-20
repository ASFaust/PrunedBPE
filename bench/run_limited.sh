#!/usr/bin/env bash
# Run a command with capped memory, CPU and thread count, so it cannot take the machine down.
# Usage: MEM=8G CPUS=4 bench/run_limited.sh python bench/compare.py ...
#   MEM (default 16G), CPUS (default 8)
# Uses a systemd user scope (hard memory and CPU caps) when available; otherwise falls back to
# ulimit -v (address space) + thread-count variables + nice, which caps memory but not CPU time.
set -euo pipefail
MEM=${MEM:-16G}
CPUS=${CPUS:-8}
export RAYON_NUM_THREADS=$CPUS OMP_NUM_THREADS=$CPUS PYTHONUNBUFFERED=1
if command -v systemd-run >/dev/null && systemd-run --user --scope --quiet true 2>/dev/null; then
    exec systemd-run --user --scope --quiet -p MemoryMax="$MEM" -p MemorySwapMax=0 \
        -p CPUQuota="$((CPUS * 100))%" nice -n 10 "$@"
fi
echo "run_limited: no systemd user scope, falling back to ulimit -v $MEM" >&2
kb=$(numfmt --from=iec "$MEM")
ulimit -v $((kb / 1024))
exec nice -n 10 "$@"
