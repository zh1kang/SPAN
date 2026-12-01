#!/bin/bash
# Training-step throughput per arm and microbatch size (scripts/throughput.py) on one non-MIG
# 80 GB GPU in the gpu-test QOS (61-minute limit). Submit from $SPAN_REPO, for example:
#     sbatch slurm/throughput.sbatch --config configs/ntp.yaml --config configs/tst_fixed.yaml \
#         --config configs/span_entropy.yaml --set data.bos_id=0 \
#         --set data.scorer_identity=<scorer_hash> --microbatches 8 16 32 64
# Data comes from $SPAN_DATA_ROOT; the result is $ROOT/reports/throughput-<job id>.json.
# Options that set --root, --out, or data.root again are refused.
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-throughput
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="nomig&gpu80"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "throughput.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/throughput.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "throughput.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi
span_check_args throughput.sbatch "--root --out data.root" "$@"
span_mkdirs
cd "$SPAN_REPO"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
span_check_cuda
"$SPAN_VENV/bin/python" scripts/throughput.py --root "$SPAN_DATA_ROOT" \
    --out "$ROOT/reports/throughput-$SLURM_JOB_ID.json" "$@"
