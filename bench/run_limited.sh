#!/usr/bin/env bash
# Run a command with capped memory, CPU and thread count, so it cannot take the machine down.
# Usage: MEM=8G CPUS=4 bench/run_limited.sh python bench/compare.py ...
#   MEM (default 16G), CPUS (default 8), CPULIST (optional, e.g. 40-43: pin to exactly these cores;
#   use it to give parallel runs disjoint cores)
# Uses a systemd user scope (hard memory and CPU caps) when available. Otherwise: ulimit -v
# (address space) for memory and taskset for CPU: the command is pinned to CPUS cores, by default
# the least busy ones right now, so it cannot use more however many threads it starts.
set -euo pipefail
MEM=${MEM:-16G}
CPUS=${CPUS:-8}
if [ -n "${CPULIST:-}" ]; then  # an explicit core list decides the count
    CPUS=$(env -u OMP_NUM_THREADS taskset -c "$CPULIST" nproc)
fi
export RAYON_NUM_THREADS=$CPUS OMP_NUM_THREADS=$CPUS PRUNEDBPE_THREADS=$CPUS PYTHONUNBUFFERED=1
if [ -z "${CPULIST:-}" ] && command -v systemd-run >/dev/null \
        && systemd-run --user --scope --quiet true 2>/dev/null; then
    exec systemd-run --user --scope --quiet -p MemoryMax="$MEM" -p MemorySwapMax=0 \
        -p CPUQuota="$((CPUS * 100))%" nice -n 10 "$@"
fi

pick_cpus() {  # the $1 least busy cores over a 0.3 s sample of /proc/stat, ties broken at random
    local a b
    a=$(grep -E '^cpu[0-9]+ ' /proc/stat)
    sleep 0.3
    b=$(grep -E '^cpu[0-9]+ ' /proc/stat)
    paste <(echo "$a") <(echo "$b") \
        | awk '{ busy = 0; for (i = 2; i <= 9; i++) if (i != 5 && i != 6) busy += $(i + 11) - $i
                 print busy, substr($1, 4) }' \
        | shuf | sort -s -n -k1,1 | head -n "$1" | cut -d' ' -f2 | sort -n | paste -sd,
}

command -v taskset >/dev/null || { echo "run_limited: need systemd-run or taskset for the CPU cap" >&2; exit 1; }
total=$(nproc --all)
if [ "$CPUS" -ge "$total" ]; then
    echo "run_limited: CPUS=$CPUS would be the whole machine ($total cores)" >&2
    exit 1
fi
CPULIST=${CPULIST:-$(pick_cpus "$CPUS")}
echo "run_limited: no systemd user scope; ulimit -v $MEM, pinned to cores $CPULIST" >&2
kb=$(numfmt --from=iec "$MEM")
ulimit -v $((kb / 1024))
exec taskset -c "$CPULIST" nice -n 10 "$@"
