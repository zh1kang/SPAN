#!/bin/bash
# Download the pinned FineWeb-Edu files on a login or visualization node (compute nodes have no
# internet), into $SPAN_DATA_ROOT/raw:
#     cd /scratch/gpfs/JORDANAT/caleb/span/span && bash slurm/download.sh
# Hugging Face network access is on for this one command only; env.sh keeps it off elsewhere.
set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "download.sh: SLURM_JOB_ID=$SLURM_JOB_ID is set; download on a login or visualization node" >&2
    exit 1
fi
here=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=slurm/env.sh
source "$here/env.sh"
span_mkdirs
cd "$SPAN_REPO"
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 \
    "$SPAN_VENV/bin/python" scripts/prepare_data.py download --root "$SPAN_DATA_ROOT"
