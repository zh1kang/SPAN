# shellcheck shell=bash
# Della environment for SPAN (SPAN.md 12.1). Source it; it writes no file:
#     source slurm/env.sh      (interactive shells, login scripts, and every job script)
#     span_mkdirs              (creates the directories below; job scripts call it)
# ROOT defaults to /scratch/gpfs/JORDANAT/caleb and must resolve to that folder or below it.
# Every cache, temp, environment, data, run, and log directory is beneath ROOT. Python
# commands run offline; download.sh turns the Hugging Face network on for its one command.
# This file does not set -e: it is sourced into interactive shells too.

SPAN_SCRATCH=/scratch/gpfs/JORDANAT/caleb

# Absolute path with ".", "..", and repeated "/" removed (lexical; no symlinks followed).
span_normalize() {
    local rest=$1 part out=""
    case $rest in
    /*) ;;
    *) rest=$PWD/$rest ;;
    esac
    while [ -n "$rest" ]; do
        part=${rest%%/*}
        if [ "$part" = "$rest" ]; then
            rest=""
        else
            rest=${rest#*/}
        fi
        case $part in
        "" | .) ;;
        ..) out=${out%/*} ;;
        *) out=$out/$part ;;
        esac
    done
    printf '%s\n' "${out:-/}"
}

# span_normalize, then symlinks of the longest existing prefix resolved (like realpath -m).
span_resolve() {
    local head tail=""
    head=$(span_normalize "$1")
    while [ -n "$head" ] && [ ! -d "$head" ]; do
        tail=/${head##*/}$tail
        head=${head%/*}
    done
    if [ -n "$head" ]; then
        head=$(cd -P -- "$head" && pwd -P) || return 1
    fi
    case $head in
    /) head="" ;;
    esac
    head=$head$tail
    printf '%s\n' "${head:-/}"
}

# span_under PATH BASE: PATH is BASE or below it (both already resolved).
span_under() {
    case "$1/" in
    "$2"/*) return 0 ;;
    esac
    return 1
}

span_mkdirs() {
    mkdir -p -- "$HF_HOME" "$HF_HUB_CACHE" "$HF_XET_CACHE" "$HF_DATASETS_CACHE" \
        "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" \
        "$XDG_BIN_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" \
        "$UV_PYTHON_BIN_DIR" "$CONDA_PKGS_DIRS" "$TORCH_HOME" "$TRITON_CACHE_DIR" \
        "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$SPAN_RUNS" "$SPAN_LOGS"
}

# span_check_args SCRIPT OWNED ARG...: refuse an ARG that sets what the job script sets itself.
# OWNED is a space-separated list of options (--out) and config keys (data.root). argparse
# keeps the last value of an option and accepts any unique prefix of its name, so --ou=X and
# --set data.root=X after the script's own value would replace it.
span_check_args() {
    local script=$1 owned=$2 arg own
    shift 2
    for arg in "$@"; do
        for own in $owned; do
            case $own in
            --*)
                case $arg in
                --?*) case $own in "${arg%%=*}"*) ;; *) continue ;; esac ;;
                *) continue ;;
                esac
                ;;
            *)
                case $arg in
                "$own"=* | --set="$own"=*) ;;
                *) continue ;;
                esac
                ;;
            esac
            echo "$script: argument $arg sets $own, which is set by $script" >&2
            return 1
        done
    done
}

# cuda_version_ok DRIVER TORCH: 0 when TORCH major.minor <= DRIVER major.minor.
cuda_version_ok() {
    local driver_major=${1%%.*} torch_major=${2%%.*} driver_minor torch_minor
    driver_minor=${1#*.}
    driver_minor=${driver_minor%%.*}
    torch_minor=${2#*.}
    torch_minor=${torch_minor%%.*}
    if [ "$torch_major" -ne "$driver_major" ]; then
        [ "$torch_major" -lt "$driver_major" ]
        return
    fi
    [ "$torch_minor" -le "$driver_minor" ]
}

# span_check_cuda: the NVIDIA driver of this node supports the CUDA version of $SPAN_VENV's
# torch. GPU job scripts call it before Python runs; setup_env.sh calls it where nvidia-smi is.
span_check_cuda() {
    local driver torch_cuda
    torch_cuda=$("$SPAN_VENV/bin/python" -c 'import torch; print(torch.version.cuda or "")') ||
        return 1
    if [ -z "$torch_cuda" ]; then
        echo "env.sh: the torch in $SPAN_VENV has no CUDA build" >&2
        return 1
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "env.sh: nvidia-smi is not on this node; cannot check the driver for torch CUDA $torch_cuda" >&2
        return 1
    fi
    driver=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -n 1)
    if [ -z "$driver" ]; then
        echo "env.sh: no CUDA Version in the nvidia-smi header" >&2
        return 1
    fi
    if ! cuda_version_ok "$driver" "$torch_cuda"; then
        echo "env.sh: torch CUDA $torch_cuda is newer than the driver's CUDA $driver;" \
            "pin a CUDA index as slurm/setup_env.sh describes" >&2
        return 1
    fi
    echo "torch CUDA $torch_cuda, driver CUDA $driver"
}

span_env() {
    local scratch root repo
    scratch=$(span_resolve "$SPAN_SCRATCH") || return 1
    root=$(span_resolve "${ROOT:-$SPAN_SCRATCH}") || return 1
    if ! span_under "$root" "$scratch"; then
        echo "env.sh: ROOT=${ROOT:-} resolves to $root, which is not $SPAN_SCRATCH or below it" >&2
        return 1
    fi
    repo=$(span_resolve "$root/span") || return 1
    if ! span_under "$repo" "$root"; then
        echo "env.sh: SPAN_REPO $root/span resolves to $repo, which is not below ROOT=$root" >&2
        return 1
    fi
    export ROOT=$root
    # The first eight match span.data.corpus.ROOT_ENV_VARS, so configure_root_env keeps them.
    export HF_HOME=$ROOT/hf_home
    export HF_DATASETS_CACHE=$ROOT/hf_home/datasets
    export HF_HUB_CACHE=$ROOT/hf_cache
    export HF_XET_CACHE=$ROOT/hf_home/xet
    export TMPDIR=$ROOT/tmp
    export XDG_CACHE_HOME=$ROOT/xdg_cache
    # Tools such as the uv installer write config, data, state, and executables to these XDG
    # folders; their defaults are below the home directory.
    export XDG_CONFIG_HOME=$ROOT/xdg_config
    export XDG_DATA_HOME=$ROOT/xdg_data
    export XDG_STATE_HOME=$ROOT/xdg_state
    export XDG_BIN_HOME=$ROOT/bin
    export PIP_CACHE_DIR=$ROOT/pip_cache
    export CONDA_PKGS_DIRS=$ROOT/conda_pkgs
    export UV_CACHE_DIR=$ROOT/uv_cache
    export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
    export UV_PYTHON_BIN_DIR=$ROOT/bin
    export TORCH_HOME=$ROOT/torch_home
    export TRITON_CACHE_DIR=$ROOT/triton_cache
    export TORCHINDUCTOR_CACHE_DIR=$ROOT/inductor_cache
    export CUDA_CACHE_PATH=$ROOT/cuda_cache
    export SPAN_REPO=$repo
    export SPAN_VENV=$repo/.venv
    export UV_PROJECT_ENVIRONMENT=$SPAN_VENV
    export SPAN_DATA_ROOT=$ROOT
    export SPAN_RUNS=$ROOT/runs
    export SPAN_LOGS=$ROOT/logs
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
}

span_env || return 1
