#!/bin/bash
# Build the Python environment on a Della login node (needs network; never inside a job):
#     cd /scratch/gpfs/JORDANAT/caleb/span/span && bash slurm/setup_env.sh
# Creates the directories of env.sh (with $SPAN_LOGS, where the #SBATCH --output and --error
# paths of every job script point), installs uv into $ROOT/bin if it is not on PATH (no shell
# rc file is changed), runs `uv sync --locked` into $SPAN_VENV, and checks that the node's
# NVIDIA driver supports the CUDA version torch was built for (GPU jobs check it again at start,
# because login nodes have no NVIDIA driver).
set -euo pipefail

print_cuda_pin_steps() {
    cat >&2 <<'EOF'
To use a torch build for an older CUDA version (for example CUDA 12.4: index cu124):
  1. On the development machine, add to pyproject.toml:
       [[tool.uv.index]]
       name = "pytorch-cu124"
       url = "https://download.pytorch.org/whl/cu124"
       explicit = true

       [tool.uv.sources]
       torch = [{ index = "pytorch-cu124", marker = "sys_platform == 'linux'" }]
  2. Run `uv lock` there, run the tests, and commit pyproject.toml and uv.lock.
  3. Pull on Della and run slurm/setup_env.sh again.
Pick the newest index whose CUDA version is not above the driver's "CUDA Version".
EOF
}

main() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        echo "setup_env.sh: SLURM_JOB_ID=$SLURM_JOB_ID is set; run this on a login node" >&2
        return 1
    fi
    local here uv torch_cuda
    here=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    # shellcheck source=slurm/env.sh
    source "$here/env.sh"
    span_mkdirs

    if uv=$(command -v uv); then
        :
    elif [ -x "$ROOT/bin/uv" ]; then
        uv=$ROOT/bin/uv
    else
        # An unmanaged install writes only $ROOT/bin/uv: no update receipt (the installer's
        # default is ~/.config/uv) and no change to shell rc files.
        curl -LsSf https://astral.sh/uv/install.sh |
            env UV_UNMANAGED_INSTALL="$ROOT/bin" UV_NO_MODIFY_PATH=1 sh
        uv=$ROOT/bin/uv
    fi
    (cd "$SPAN_REPO" && "$uv" sync --locked)

    torch_cuda=$("$SPAN_VENV/bin/python" -c 'import torch; print(torch.version.cuda or "")')
    if [ -z "$torch_cuda" ]; then
        echo "setup_env.sh: the installed torch has no CUDA build" >&2
        print_cuda_pin_steps
        return 1
    fi
    # Della login nodes have nvidia-smi but no driver, so `nvidia-smi -L` fails there.
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
        echo "environment ready: $SPAN_VENV (torch CUDA $torch_cuda). No NVIDIA driver on" \
            "this node; train.sbatch, eval.sbatch, and smoke.sbatch check the driver at start."
        return 0
    fi
    if ! span_check_cuda; then
        print_cuda_pin_steps
        return 1
    fi
    echo "environment ready: $SPAN_VENV"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
