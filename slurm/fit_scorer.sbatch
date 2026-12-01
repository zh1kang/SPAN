#!/bin/bash
# Fit the n-gram scorer and calibration, and write the train score cache (CPU only, offline).
# Submit from $SPAN_REPO after prepare_data.sbatch:
#     sbatch slurm/fit_scorer.sbatch [--shard-blocks M]
# The CPU, memory, and time requests are starting values, not measured needs.
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-fit-scorer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "fit_scorer.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/fit_scorer.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "fit_scorer.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi
span_check_args fit_scorer.sbatch "--root" "$@"
span_mkdirs
cd "$SPAN_REPO"
"$SPAN_VENV/bin/python" scripts/fit_scorer.py --root "$SPAN_DATA_ROOT" "$@"
