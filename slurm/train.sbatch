#!/bin/bash
# Train one arm on one non-MIG 80 GB GPU. Submit from $SPAN_REPO:
#     sbatch slurm/train.sbatch CONFIG OUT_NAME [--set KEY=VALUE ...] [--max-steps N]
# for example: sbatch slurm/train.sbatch configs/ntp.yaml ntp-s0 --set data.bos_id=0
# The run directory is $SPAN_RUNS/OUT_NAME and data.root is $SPAN_DATA_ROOT; options that set
# --config, --out, or data.root again are refused. Submitting the same OUT_NAME again resumes
# from its checkpoint, so a run longer than --time continues in a new job.
# Della chooses the QOS from --time (gpu-short up to 24 hours).
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="nomig&gpu80"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "train.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/train.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "train.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi

# run_dir NAME: $SPAN_RUNS/NAME resolved; refuse anything that is not below $SPAN_RUNS.
run_dir() {
    local dir
    dir=$(span_resolve "$SPAN_RUNS/$1")
    if [ "$dir" = "$SPAN_RUNS" ] || ! span_under "$dir" "$SPAN_RUNS"; then
        echo "train.sbatch: run directory $dir is not below \$SPAN_RUNS=$SPAN_RUNS" >&2
        return 1
    fi
    printf '%s\n' "$dir"
}

if [ $# -lt 2 ]; then
    echo "usage: sbatch slurm/train.sbatch CONFIG OUT_NAME [train.py options]" >&2
    exit 2
fi
config=$1
out=$(run_dir "$2")
shift 2
span_check_args train.sbatch "--config --out data.root" "$@"
span_mkdirs
cd "$SPAN_REPO"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
span_check_cuda
"$SPAN_VENV/bin/python" scripts/train.py --config "$config" --out "$out" \
    --set "data.root=$SPAN_DATA_ROOT" "$@"
