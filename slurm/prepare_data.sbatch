#!/bin/bash
# Prepare splits, tokenizer, blocks, and manifests (CPU only, offline). Submit from $SPAN_REPO
# after slurm/download.sh:
#     sbatch slurm/prepare_data.sbatch [--config data_config.json]
# The CPU, memory, and time requests are starting values, not measured needs.
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "prepare_data.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/prepare_data.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "prepare_data.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi
span_check_args prepare_data.sbatch "--root" "$@"
span_mkdirs
cd "$SPAN_REPO"
"$SPAN_VENV/bin/python" scripts/prepare_data.py prepare --root "$SPAN_DATA_ROOT" "$@"
