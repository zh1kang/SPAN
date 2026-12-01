#!/bin/bash
# Evaluate a run's checkpoint on dev or test (both streams, bootstrap CIs) on one GPU:
#     sbatch slurm/eval.sbatch OUT_NAME SPLIT
# Writes $SPAN_RUNS/OUT_NAME/eval_SPLIT.json and records it in the run manifest.
# Slurm opens the log files below (literal paths in $SPAN_LOGS) before this script runs;
# run slurm/setup_env.sh once first, because it creates that folder.
#SBATCH --job-name=span-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="nomig&gpu80"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/caleb/span/logs/%x-%j.err
set -euo pipefail

env_sh=${SLURM_SUBMIT_DIR:-}/slurm/env.sh
if [ -z "${SLURM_SUBMIT_DIR:-}" ] || [ ! -f "$env_sh" ]; then
    echo "eval.sbatch: $env_sh not found; submit from the repository: cd \$SPAN_REPO && sbatch slurm/eval.sbatch" >&2
    exit 1
fi
# shellcheck source=slurm/env.sh
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
if [ "$(span_resolve "$SLURM_SUBMIT_DIR")" != "$SPAN_REPO" ]; then
    echo "eval.sbatch: submitted from $SLURM_SUBMIT_DIR, not from \$SPAN_REPO=$SPAN_REPO" >&2
    exit 1
fi

# run_dir NAME: $SPAN_RUNS/NAME resolved; refuse anything that is not below $SPAN_RUNS.
run_dir() {
    local dir
    dir=$(span_resolve "$SPAN_RUNS/$1")
    if [ "$dir" = "$SPAN_RUNS" ] || ! span_under "$dir" "$SPAN_RUNS"; then
        echo "eval.sbatch: run directory $dir is not below \$SPAN_RUNS=$SPAN_RUNS" >&2
        return 1
    fi
    printf '%s\n' "$dir"
}

if [ $# -ne 2 ]; then
    echo "usage: sbatch slurm/eval.sbatch OUT_NAME SPLIT" >&2
    exit 2
fi
run=$(run_dir "$1")
span_mkdirs
cd "$SPAN_REPO"
span_check_cuda
"$SPAN_VENV/bin/python" scripts/evaluate.py --run "$run" --split "$2"
