#!/bin/bash
# End-to-end GPU smoke test (SPAN.md 13) in the gpu-test QOS (61-minute limit): tiny corpus,
# scorer, ntp and span_entropy training with interruption and resume, evaluation, generation,
# and aggregation, all on CUDA with bf16. Submit from $SPAN_REPO:
#     sbatch slurm/smoke.sbatch
# pytest files go to $ROOT/smoke/<job id>.
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="nomig&gpu80"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "smoke.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/smoke.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "smoke.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi
span_mkdirs
cd "$SPAN_REPO"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
span_check_cuda
export SPAN_SMOKE_REQUIRE_CUDA=1
# pytest creates --basetemp with a plain mkdir, so its parent must exist.
mkdir -p -- "$ROOT/smoke"
"$SPAN_VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_cli_e2e.py \
    --basetemp="$ROOT/smoke/$SLURM_JOB_ID"
