#!/bin/bash
# Partition split entropy with each causal rule and gain and write
# $SPAN_DATA_ROOT/reports/partition_diagnostics_<split>.json with a gate per run (CPU only,
# offline). Submit from $SPAN_REPO after fit_scorer.sbatch:
#     sbatch slurm/partition_diagnostics.sbatch [--split train|calibration]
#         [--rule feedback budget fixed] [--gain G ...] [--num-blocks N] [--K 256] [--smax 8]
#         [--bins 16]
# --split train reads one score-cache shard at a time; --split calibration rescores the
# calibration blocks with scorer/scorer.npz. --gain applies only to the feedback rule. The CPU,
# memory, and time requests are starting values, not measured needs.
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-partition-diag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "partition_diagnostics.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/partition_diagnostics.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "partition_diagnostics.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi
span_check_args partition_diagnostics.sbatch "--root" "$@"
span_mkdirs
cd "$SPAN_REPO"
"$SPAN_VENV/bin/python" scripts/partition_diagnostics.py --root "$SPAN_DATA_ROOT" "$@"
