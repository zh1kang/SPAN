#!/bin/bash
# Read-only view of Della before submission (SPAN.md 12.1): partitions, GPU nodes, QOS limits,
# and storage quota. QOS limits and node counts change; check them before each batch of jobs.
#     bash slurm/check_cluster.sh
# Writes no file.
set -euo pipefail

echo "== partitions (sinfo)"
sinfo --format="%20P %5a %12l %6D %10t %30G %f"

if command -v shownodes >/dev/null 2>&1; then
    echo "== nodes (shownodes)"
    shownodes
fi

echo "== QOS limits (sacctmgr)"
sacctmgr --parsable2 show qos format=Name,MaxWall,MaxTRESPU,MaxJobsPU

if command -v checkquota >/dev/null 2>&1; then
    echo "== quota (checkquota)"
    checkquota
fi
