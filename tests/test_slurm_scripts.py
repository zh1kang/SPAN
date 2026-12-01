"""Della scripts (SPAN.md 12.1): syntax, scratch-only paths, environment, and Slurm headers.

No Slurm command runs here; scripts run under /bin/bash with a fake PATH where they must stop
before any external command.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from span.data.corpus import ROOT_ENV_VARS

REPO = Path(__file__).resolve().parents[1]
SLURM = REPO / "slurm"
# The shared scratch folder holds other projects; SPAN writes only below BASE.
SCRATCH = "/scratch/gpfs/JORDANAT/caleb"
BASE = f"{SCRATCH}/span"
BASH = "/bin/bash"
SCRIPTS = sorted(p for p in SLURM.iterdir() if p.is_file())
NAMES = {
    "env.sh",
    "setup_env.sh",
    "check_cluster.sh",
    "download.sh",
    "prepare_data.sbatch",
    "fit_scorer.sbatch",
    "partition_diagnostics.sbatch",
    "train.sbatch",
    "eval.sbatch",
    "smoke.sbatch",
    "throughput.sbatch",
    "sync.sh",
}
SYSTEM_PATHS = {"/usr/bin/env", "/bin/bash", "/dev/null"}
ENV_VARS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_XET_CACHE",
    "HF_DATASETS_CACHE",
    "TMPDIR",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_BIN_HOME",
    "UV_PYTHON_BIN_DIR",
    "PIP_CACHE_DIR",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "CONDA_PKGS_DIRS",
    "TORCH_HOME",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "UV_PROJECT_ENVIRONMENT",
    "SPAN_REPO",
    "SPAN_VENV",
    "SPAN_DATA_ROOT",
    "SPAN_RUNS",
    "SPAN_LOGS",
)
# An absolute path: "/" not preceded by a name, variable, URL, or path character.
ABSOLUTE = re.compile(r"(?<![\w.$}~:/%-])/[\w.+%-]+(?:/[\w.+%-]*)*")


def text_of(path: Path) -> str:
    return path.read_text()


def code_lines(path: Path) -> list[str]:
    """Lines without full-line comments; #SBATCH and #! lines are kept."""
    return [
        line
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("#") or line.startswith(("#SBATCH", "#!"))
    ]


def run_bash(command: list[str], env: dict, cwd=REPO) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BASH, *command], capture_output=True, text=True, env=env, cwd=cwd, check=False
    )


def clean_env(**extra) -> dict:
    keep = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
    return {**keep, **extra}


def test_scripts_present():
    assert {p.name for p in SCRIPTS} == NAMES


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(path):
    result = run_bash(["-n", str(path)], clean_env())
    assert result.returncode == 0, result.stderr


def test_shellcheck():
    if shutil.which("shellcheck") is None:
        pytest.skip(
            "shellcheck is not installed on this machine; bash -n covers syntax"
        )
    result = subprocess.run(
        ["shellcheck", "-x", "-s", "bash", *map(str, SCRIPTS)],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_strict_mode(path):
    text = text_of(path)
    if path.name == "env.sh":
        # Sourced into interactive shells too, where set -e would end the shell on any error.
        assert not any("set -" in line for line in code_lines(path))
    else:
        assert text.startswith("#!/bin/bash\n")
        assert "\nset -euo pipefail\n" in text


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_paths_outside_base(path):
    for line in code_lines(path):
        for found in ABSOLUTE.findall(line):
            under = found == BASE or found.startswith(BASE + "/")
            assert under or found in SYSTEM_PATHS, (path.name, line)
    # Comments too: the scratch folder is named only as BASE or a path below it.
    for match in re.finditer(re.escape(SCRATCH), text_of(path)):
        rest = text_of(path)[match.end() :]
        assert re.match(r"/span(/|\b|$)", rest), (path.name, rest[:40])
    text = "\n".join(code_lines(path))
    for token in ("$HOME", "${HOME}", "~/", "/home/", ".bashrc", ".bash_profile"):
        assert token not in text, (path.name, token)
    # /tmp, .conda, .cache only as a subdirectory of a variable such as $ROOT.
    for token in ("/tmp", ".conda", ".cache"):
        for match in re.finditer(re.escape(token), text):
            before = text[: match.start()]
            assert re.search(r"\$\{?\w+\}?/?$", before), (path.name, token)


def test_absolute_path_pattern():
    line = (
        'x=/etc/passwd y=$ROOT/tmp z=https://astral.sh/uv/install.sh "/scratch/gpfs/a"'
    )
    assert ABSOLUTE.findall(line) == ["/etc/passwd", "/scratch/gpfs/a"]


def source_env(**extra) -> subprocess.CompletedProcess:
    return run_bash(["-c", "source slurm/env.sh && env"], clean_env(**extra))


def env_of(result: subprocess.CompletedProcess) -> dict[str, str]:
    return dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )


def test_env_sh_exports_under_root():
    existed = Path(SCRATCH).exists()
    result = source_env()
    assert result.returncode == 0, result.stderr
    env = env_of(result)
    assert env["ROOT"] == BASE
    for var in ENV_VARS:
        assert env[var] == BASE or env[var].startswith(BASE + "/"), var
    for var, sub in ROOT_ENV_VARS.items():
        assert env[var] == str(Path(BASE) / sub), var
    assert env["SPAN_REPO"] == f"{BASE}/span"
    assert env["SPAN_VENV"] == env["UV_PROJECT_ENVIRONMENT"] == f"{BASE}/span/.venv"
    assert env["SPAN_DATA_ROOT"] == BASE
    assert env["SPAN_RUNS"] == f"{BASE}/runs"
    assert env["SPAN_LOGS"] == f"{BASE}/logs"
    assert env["SPAN_BASE"] == BASE
    assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
    assert Path(SCRATCH).exists() == existed  # sourcing creates nothing


def test_env_sh_accepts_subdirectory_root():
    result = source_env(ROOT=f"{BASE}/trial//./a")
    assert result.returncode == 0, result.stderr
    env = env_of(result)
    assert env["ROOT"] == f"{BASE}/trial/a"
    assert env["TMPDIR"] == f"{BASE}/trial/a/tmp"
    # The #SBATCH --output and --error paths are literal, so the Slurm log folder is BASE/logs
    # for every ROOT.
    assert env["SPAN_LOGS"] == f"{BASE}/logs"
    assert env["SPAN_BASE"] == BASE


@pytest.mark.parametrize(
    "root",
    [
        "/tmp/x",
        SCRATCH,
        f"{SCRATCH}/",
        f"{SCRATCH}/other",
        f"{SCRATCH}/.cache",
        f"{BASE}/../x",
        f"{BASE}x",
        f"{SCRATCH}x",
        "/scratch/gpfs/JORDANAT",
        "relative",
    ],
)
def test_env_sh_refuses_other_root(root):
    result = source_env(ROOT=root)
    assert result.returncode != 0
    assert "not" in result.stderr and BASE in result.stderr
    assert "HF_HOME=" not in result.stdout


def test_env_sh_refuses_repo_symlink_outside_root(tmp_path):
    # A root whose span/ links elsewhere; only the repo check can catch it. The scratch
    # prefix is replaced by tmp_path through a copy of env.sh, so nothing outside tmp_path.
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (root / "span").symlink_to(tmp_path / "elsewhere")
    resolved = str(root.resolve())
    script = tmp_path / "env.sh"
    script.write_text(text_of(SLURM / "env.sh").replace(BASE, resolved))
    result = run_bash(["-c", f"source {script} && env"], clean_env(ROOT=resolved))
    assert result.returncode != 0
    assert "SPAN_REPO" in result.stderr


def cuda_ok(driver: str, torch: str) -> int:
    command = f"source slurm/env.sh && cuda_version_ok {driver} {torch}"
    return run_bash(["-c", command], clean_env()).returncode


@pytest.mark.parametrize(
    "driver, torch, ok",
    [
        ("12.4", "12.1", True),
        ("12.4", "13.0", False),
        ("13.0", "13.0", True),
        ("12.4", "12.4", True),
        ("12.4", "12.6", False),
        ("12.10", "12.9", True),
        ("11.8", "12.1", False),
    ],
)
def test_cuda_version_ok(driver, torch, ok):
    assert (cuda_ok(driver, torch) == 0) == ok


def sbatch_options(path: Path) -> dict[str, str]:
    options = {}
    for line in text_of(path).splitlines():
        if line.startswith("#SBATCH "):
            key, _, value = line.removeprefix("#SBATCH ").strip().partition("=")
            options[key] = value.strip("'\"")
    return options


def minutes(value: str) -> float:
    days, _, clock = value.rpartition("-")
    parts = [int(p) for p in clock.split(":")]
    hours, mins, secs = (
        ([0] * (3 - len(parts)) + parts) if len(parts) > 1 else (0, parts[0], 0)
    )
    return int(days or 0) * 1440 + hours * 60 + mins + secs / 60


def test_sbatch_headers():
    for name in ("train.sbatch", "eval.sbatch", "smoke.sbatch", "throughput.sbatch"):
        options = sbatch_options(SLURM / name)
        assert options["--gres"] == "gpu:1", name
        assert options["--constraint"] == "nomig&gpu80", name
        assert "--partition" not in options and "--qos" not in options, name
    assert minutes(sbatch_options(SLURM / "smoke.sbatch")["--time"]) <= 61
    # gpu-test by its time limit.
    assert sbatch_options(SLURM / "throughput.sbatch")["--time"] == "01:00:00"
    assert minutes(sbatch_options(SLURM / "train.sbatch")["--time"]) <= 24 * 60
    for name in (
        "prepare_data.sbatch",
        "fit_scorer.sbatch",
        "partition_diagnostics.sbatch",
    ):
        options = sbatch_options(SLURM / name)
        assert "--gres" not in options and "--constraint" not in options, name
        for key in ("--cpus-per-task", "--mem", "--time"):
            assert key in options, (name, key)
    for path in SLURM.glob("*.sbatch"):
        options = sbatch_options(path)
        assert "--job-name" in options, path.name
        # Slurm opens these files before the script runs: literal paths in BASE/logs, which
        # setup_env.sh creates.
        assert options["--output"] == f"{BASE}/logs/%x-%j.out", path.name
        assert options["--error"] == f"{BASE}/logs/%x-%j.err", path.name
        text = text_of(path)
        assert "setup_env.sh" in text, path.name
        assert '"$SLURM_SUBMIT_DIR/slurm/env.sh"' in text or "SLURM_SUBMIT_DIR" in text


def test_smoke_runs_cli_e2e_on_cuda():
    text = text_of(SLURM / "smoke.sbatch")
    assert "SPAN_SMOKE_REQUIRE_CUDA=1" in text
    assert "tests/test_cli_e2e.py" in text
    assert '--basetemp="$ROOT/smoke/$SLURM_JOB_ID"' in text


def test_check_cluster_read_only():
    lines = code_lines(SLURM / "check_cluster.sh")
    text = "\n".join(lines[1:])  # skip the #! line
    for target in re.findall(r"\d?>>?\s*([^\s&|;]+)", text):
        assert target == "/dev/null", target
    for command in ("mkdir", "rm", "mv", "cp", "touch", "tee", "sbatch", "scancel"):
        assert not re.search(rf"(^|[\s;|&(]){command}(\s|$)", text), command
    for command in ("sinfo", "sacctmgr", "shownodes", "checkquota"):
        assert command in text


@pytest.mark.parametrize("name", ["setup_env.sh", "download.sh"])
def test_login_only_scripts_refuse_in_job(tmp_path, name):
    empty = tmp_path / "bin"
    empty.mkdir()
    before = sorted(tmp_path.rglob("*"))
    result = run_bash(
        [str(SLURM / name)], {"PATH": str(empty), "SLURM_JOB_ID": "17"}, cwd=tmp_path
    )
    assert result.returncode != 0
    assert "SLURM_JOB_ID" in result.stderr
    assert "command not found" not in result.stderr
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("name", sorted(p.name for p in SLURM.glob("*.sbatch")))
def test_job_scripts_need_env_sh(tmp_path, name):
    empty = tmp_path / "bin"
    empty.mkdir()
    result = run_bash(
        [str(SLURM / name), "a", "b"],
        {"PATH": str(empty), "SLURM_JOB_ID": "17", "SLURM_SUBMIT_DIR": str(tmp_path)},
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "env.sh" in result.stderr
    assert "command not found" not in result.stderr


# The venv Python prints its arguments, or the torch CUDA build for `python -c ...`; nvidia-smi
# prints a header line with the driver's CUDA version. FAKE_SMI_UMD=1 gives the header of
# driver 615.71.10 (Della A100 nodes), which names it "CUDA UMD Version"; FAKE_SMI_FAIL=1 fails
# like nvidia-smi on a Della login node, which has the program but no driver.
SMI_HEADER_550 = "| NVIDIA-SMI 550.54 Driver Version: 550.54 CUDA Version: ${FAKE_DRIVER_CUDA:-12.4} |"
SMI_HEADER_615 = (
    "| NVIDIA-SMI 615.71.10              KMD Version: 615.71.10     "
    "CUDA UMD Version: ${FAKE_DRIVER_CUDA:-13.4}     |"
)
SMI_NO_DRIVER = (
    "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. "
    "Make sure that the latest NVIDIA driver is installed and running."
)
FAKE_PYTHON = (
    'if [ "$1" = -c ]; then echo "${FAKE_TORCH_CUDA:-12.1}"; else echo "python $*"; fi'
)
FAKE_NVIDIA_SMI = f"""
if [ -n "${{FAKE_SMI_FAIL:-}}" ]; then echo "{SMI_NO_DRIVER}"; exit 9; fi
if [ "${{1:-}}" = -L ]; then echo "GPU 0: NVIDIA A100 80GB PCIe (UUID: GPU-0)"; exit 0; fi
if [ -n "${{FAKE_SMI_UMD:-}}" ]; then echo "{SMI_HEADER_615}"; else echo "{SMI_HEADER_550}"; fi
"""


def fake_della(tmp_path) -> tuple[Path, dict]:
    """A copy of slurm/ under ROOT=tmp/root/span with BASE replaced by ROOT, a fake venv Python,
    and a fake nvidia-smi."""
    root = (tmp_path / "root").resolve()
    repo = root / "span"
    (repo / "slurm").mkdir(parents=True)
    for path in SCRIPTS:
        (repo / "slurm" / path.name).write_text(text_of(path).replace(BASE, str(root)))
    bin_dir = repo / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in [
        (bin_dir / "python", FAKE_PYTHON),
        (tools / "nvidia-smi", FAKE_NVIDIA_SMI),
    ]:
        name.write_text(f"#!/bin/bash\n{body}\n")
        name.chmod(0o755)
    path = f"{tools}:{os.environ['PATH']}"
    env = {"PATH": path, "SLURM_JOB_ID": "5", "SLURM_SUBMIT_DIR": str(repo)}
    return repo, env


def test_train_and_eval_sbatch_arguments(tmp_path):
    repo, env = fake_della(tmp_path)
    root = repo.parent
    result = run_bash(
        [
            str(repo / "slurm/train.sbatch"),
            "configs/ntp.yaml",
            "ntp-s0",
            "--set",
            "seed=1",
        ],
        env,
        cwd=repo,
    )
    assert result.returncode == 0, result.stderr
    assert (
        f"python scripts/train.py --config configs/ntp.yaml --out {root}/runs/ntp-s0 "
        f"--set data.root={root} --set seed=1"
    ) in result.stdout
    assert (root / "logs").is_dir() and (root / "tmp").is_dir()

    result = run_bash(
        [str(repo / "slurm/eval.sbatch"), "ntp-s0", "test"], env, cwd=repo
    )
    assert result.returncode == 0, result.stderr
    assert (
        f"python scripts/evaluate.py --run {root}/runs/ntp-s0 --split test"
        in result.stdout
    )

    for name in ("../escape", "", "."):
        result = run_bash(
            [str(repo / "slurm/train.sbatch"), "configs/ntp.yaml", name], env, cwd=repo
        )
        assert result.returncode != 0, name
        assert "python" not in result.stdout, name
    other = tmp_path / "other"
    other.mkdir()
    (other / "slurm").mkdir()
    (other / "slurm" / "env.sh").write_text(text_of(repo / "slurm" / "env.sh"))
    result = run_bash(
        [str(repo / "slurm/train.sbatch"), "configs/ntp.yaml", "x"],
        {**env, "SLURM_SUBMIT_DIR": str(other)},
        cwd=other,
    )
    assert result.returncode != 0 and "SPAN_REPO" in result.stderr


def test_smoke_and_cpu_jobs_run_their_commands(tmp_path):
    repo, env = fake_della(tmp_path)
    root = repo.parent
    result = run_bash([str(repo / "slurm/smoke.sbatch")], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert (
        "python -m pytest -q -p no:cacheprovider tests/test_cli_e2e.py "
        f"--basetemp={root}/smoke/5"
    ) in result.stdout
    # pytest creates --basetemp with a plain mkdir, so its parent must exist.
    assert (root / "smoke").is_dir()
    result = run_bash([str(repo / "slurm/prepare_data.sbatch")], env, cwd=repo)
    assert f"python scripts/prepare_data.py prepare --root {root}" in result.stdout
    result = run_bash([str(repo / "slurm/fit_scorer.sbatch")], env, cwd=repo)
    assert f"python scripts/fit_scorer.py --root {root}" in result.stdout
    result = run_bash([str(repo / "slurm/partition_diagnostics.sbatch")], env, cwd=repo)
    assert f"python scripts/partition_diagnostics.py --root {root}" in result.stdout


@pytest.mark.parametrize(
    "name, args",
    [
        ("train.sbatch", ["configs/ntp.yaml", "x", "--out", "/home/u/r"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--out=/home/u/r"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--ou", "/home/u/r"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--config", "other.yaml"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--set", "data.root=/home/u"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--set=data.root=/home/u"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--set", "data={root: /home/u}"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--set=data={root: /home/u}"]),
        ("train.sbatch", ["configs/ntp.yaml", "x", "--set", "data.root.x=1"]),
        ("prepare_data.sbatch", ["--root", "/home/u"]),
        ("prepare_data.sbatch", ["--ro=/home/u"]),
        ("fit_scorer.sbatch", ["--root", "/home/u"]),
        ("fit_scorer.sbatch", ["--r", "/home/u"]),
        ("partition_diagnostics.sbatch", ["--root", "/home/u"]),
        ("partition_diagnostics.sbatch", ["--ro=/home/u"]),
        ("throughput.sbatch", ["--root", "/home/u"]),
        ("throughput.sbatch", ["--config", "c.yaml", "--out=/home/u/t.json"]),
        ("throughput.sbatch", ["--o", "/home/u/t.json"]),
        ("throughput.sbatch", ["--set", "data.root=/home/u"]),
    ],
)
def test_job_scripts_refuse_options_they_set(tmp_path, name, args):
    # argparse keeps the last value and accepts unique prefixes, so a passed-through --out,
    # --config, --root, or data.root would replace the scratch path the job script gives.
    repo, env = fake_della(tmp_path)
    result = run_bash([str(repo / "slurm" / name), *args], env, cwd=repo)
    assert result.returncode != 0
    assert "set by" in result.stderr
    assert "python scripts" not in result.stdout


GPU_JOBS = ["train.sbatch", "eval.sbatch", "smoke.sbatch", "throughput.sbatch"]


@pytest.mark.parametrize("name", GPU_JOBS)
def test_gpu_jobs_check_driver_cuda(tmp_path, name):
    repo, env = fake_della(tmp_path)
    args = {"train.sbatch": ["configs/ntp.yaml", "x"], "eval.sbatch": ["x", "test"]}
    env = {**env, "FAKE_DRIVER_CUDA": "12.2", "FAKE_TORCH_CUDA": "12.4"}
    result = run_bash([str(repo / "slurm" / name), *args.get(name, [])], env, cwd=repo)
    assert result.returncode != 0
    assert "12.4" in result.stderr and "12.2" in result.stderr
    assert "python scripts" not in result.stdout and "pytest" not in result.stdout

    env["FAKE_DRIVER_CUDA"] = "12.4"
    result = run_bash([str(repo / "slurm" / name), *args.get(name, [])], env, cwd=repo)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", GPU_JOBS)
def test_gpu_jobs_read_cuda_umd_version_header(tmp_path, name):
    # Driver 615.71.10 prints "CUDA UMD Version: 13.4" where older drivers print "CUDA Version:".
    repo, env = fake_della(tmp_path)
    args = {"train.sbatch": ["configs/ntp.yaml", "x"], "eval.sbatch": ["x", "test"]}
    env = {**env, "FAKE_SMI_UMD": "1", "FAKE_TORCH_CUDA": "13.2"}
    result = run_bash([str(repo / "slurm" / name), *args.get(name, [])], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert "torch CUDA 13.2, driver CUDA 13.4" in result.stdout

    env["FAKE_TORCH_CUDA"] = "13.5"
    result = run_bash([str(repo / "slurm" / name), *args.get(name, [])], env, cwd=repo)
    assert result.returncode != 0
    assert "13.5" in result.stderr and "13.4" in result.stderr
    assert "python scripts" not in result.stdout and "pytest" not in result.stdout


@pytest.mark.parametrize("name", ["train.sbatch", "smoke.sbatch", "throughput.sbatch"])
def test_gpu_jobs_fail_without_driver(tmp_path, name):
    repo, env = fake_della(tmp_path)
    args = {"train.sbatch": ["configs/ntp.yaml", "x"]}
    env = {**env, "FAKE_SMI_FAIL": "1"}
    result = run_bash([str(repo / "slurm" / name), *args.get(name, [])], env, cwd=repo)
    assert result.returncode != 0
    assert "python scripts" not in result.stdout and "pytest" not in result.stdout


def test_throughput_sbatch_arguments(tmp_path):
    repo, env = fake_della(tmp_path)
    root = repo.parent
    args = ["--config", "configs/ntp.yaml", "--microbatches", "8", "16"]
    result = run_bash([str(repo / "slurm/throughput.sbatch"), *args], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert (
        f"python scripts/throughput.py --root {root} --out {root}/reports/throughput-5.json "
        "--config configs/ntp.yaml --microbatches 8 16"
    ) in result.stdout
    assert (root / "tmp").is_dir() and (root / "logs").is_dir()


def test_setup_env_on_node_without_driver(tmp_path):
    # Della login nodes have nvidia-smi but no driver: setup_env.sh must not fail there.
    repo, env = fake_della(tmp_path)
    tools = Path(env["PATH"].split(":")[0])
    (tools / "uv").write_text('#!/bin/bash\necho "uv $*"\n')
    (tools / "uv").chmod(0o755)
    env = {"PATH": env["PATH"], "FAKE_SMI_FAIL": "1", "FAKE_TORCH_CUDA": "13.2"}
    result = run_bash([str(repo / "slurm" / "setup_env.sh")], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert "uv sync --locked" in result.stdout
    assert "environment ready" in result.stdout and "13.2" in result.stdout
    assert "pin" not in result.stderr

    env.pop("FAKE_SMI_FAIL")
    env["FAKE_SMI_UMD"] = "1"
    result = run_bash([str(repo / "slurm" / "setup_env.sh")], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert "torch CUDA 13.2, driver CUDA 13.4" in result.stdout


# The receipt rule of astral.sh/uv/install.sh 0.13.10: UV_UNMANAGED_INSTALL or
# UV_DISABLE_UPDATE=1 turns the receipt off; otherwise it goes to
# ${XDG_CONFIG_HOME:-$HOME/.config}/uv. The fake installs a uv that prints its arguments.
FAKE_UV_INSTALLER = r"""
updater=1
if [ "${UV_DISABLE_UPDATE:-0}" = 1 ] || [ -n "${UV_UNMANAGED_INSTALL:-}" ]; then updater=0; fi
dir=${UV_INSTALL_DIR:-${UV_UNMANAGED_INSTALL:-${XDG_BIN_HOME:-$HOME/.local/bin}}}
mkdir -p "$dir"
printf '#!/bin/sh\necho "uv $*"\n' > "$dir/uv"
chmod +x "$dir/uv"
if [ "$updater" = 1 ]; then
    mkdir -p "${XDG_CONFIG_HOME:-$HOME/.config}/uv"
    echo '{}' > "${XDG_CONFIG_HOME:-$HOME/.config}/uv/uv-receipt.json"
fi
"""


def test_setup_env_installs_uv_under_root_only(tmp_path):
    system = "/usr/bin:/bin"
    if shutil.which("uv", path=system) is not None:
        pytest.skip(f"uv is installed in {system}; setup_env.sh would not install it")
    repo, env = fake_della(tmp_path)
    root = repo.parent
    tools = Path(env["PATH"].split(":")[0])
    installer = tmp_path / "install.sh"
    installer.write_text(FAKE_UV_INSTALLER)
    (tools / "curl").write_text(f"#!/bin/bash\ncat {installer}\n")
    (tools / "curl").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    result = run_bash(
        [str(repo / "slurm" / "setup_env.sh")],
        {"PATH": f"{tools}:{system}", "HOME": str(home)},
        cwd=repo,
    )
    assert result.returncode == 0, result.stderr
    assert "uv sync --locked" in result.stdout
    assert (root / "bin" / "uv").is_file()
    assert (root / "logs").is_dir()  # the Slurm log folder of every job script
    assert list(home.rglob("*")) == []
    assert not list(root.rglob("uv-receipt.json"))


def test_train_sbatch_allows_other_data_keys(tmp_path):
    repo, env = fake_della(tmp_path)
    args = ["configs/ntp.yaml", "x", "--set", "data.bos_id=0", "--set=database=1"]
    result = run_bash([str(repo / "slurm/train.sbatch"), *args], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert "--set data.bos_id=0 --set=database=1" in result.stdout


COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_env_sh_reads_synced_commit(tmp_path):
    repo, _ = fake_della(tmp_path)
    command = ["-c", f"source {repo}/slurm/env.sh && env"]
    (repo / ".span_git_commit").write_text(COMMIT + "\n")
    result = run_bash(command, clean_env(SPAN_GIT_COMMIT="stale"))
    assert result.returncode == 0, result.stderr
    assert env_of(result)["SPAN_GIT_COMMIT"] == COMMIT
    # No file (never synced, or a sync in progress): a value from the calling shell is dropped.
    (repo / ".span_git_commit").unlink()
    result = run_bash(command, clean_env(SPAN_GIT_COMMIT=COMMIT))
    assert result.returncode == 0, result.stderr
    assert "SPAN_GIT_COMMIT" not in env_of(result)


# Fake ssh and rsync log their arguments and standard input; rsync also logs its file list.
FAKE_SSH = (
    'printf "ssh %s\\n" "$*" >> "$SYNC_LOG"; '
    'if [ "$1" != -n ]; then cat > "$SYNC_LOG.stdin"; fi'
)
FAKE_RSYNC = r"""
printf 'rsync %s\n' "$*" >> "$SYNC_LOG"
for arg in "$@"; do
    case $arg in --files-from=*) tr '\0' '\n' < "${arg#--files-from=}" > "$SYNC_LOG.files" ;; esac
done
"""


def fake_mac(tmp_path) -> tuple[Path, dict, Path]:
    """A git repository with slurm/sync.sh and one commit, and fake ssh and rsync."""
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    (repo / "slurm" / "sync.sh").write_text(text_of(SLURM / "sync.sh"))
    (repo / "a b.txt").write_text("x\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in [("ssh", FAKE_SSH), ("rsync", FAKE_RSYNC)]:
        (tools / name).write_text(f"#!/bin/bash\n{body}\n")
        (tools / name).chmod(0o755)
    log = tmp_path / "log"
    env = clean_env(SYNC_LOG=str(log), PATH=f"{tools}:{os.environ['PATH']}")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "c"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    return repo, env, log


def test_sync_copies_tracked_files_and_writes_commit(tmp_path):
    repo, env, log = fake_mac(tmp_path)
    (repo / "ignored").mkdir()  # a subdirectory: sync.sh copies from the top level
    result = run_bash([str(repo / "slurm/sync.sh")], env, cwd=repo / "ignored")
    assert result.returncode == 0, result.stderr
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    calls = log.read_text().splitlines()
    assert [c.split()[0] for c in calls] == ["ssh", "rsync", "ssh"]
    assert calls[0].startswith(f"ssh -n della mkdir -p -- {BASE}/span ")
    assert f"rm -f -- {BASE}/span/.span_git_commit" in calls[0]
    assert calls[1].endswith(f" ./ della:{BASE}/span/")
    assert "--delete" not in calls[1]
    assert (tmp_path / "log.files").read_text().splitlines() == [
        "a b.txt",
        "slurm/sync.sh",
    ]
    assert calls[2].startswith("ssh della ")
    assert f"{BASE}/span/.span_git_commit" in calls[2]
    assert (tmp_path / "log.stdin").read_text() == head + "\n"
    assert head in result.stdout


def test_sync_host_argument(tmp_path):
    repo, env, log = fake_mac(tmp_path)
    result = run_bash([str(repo / "slurm/sync.sh"), "della-gpu"], env, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert f" ./ della-gpu:{BASE}/span/" in log.read_text()


@pytest.mark.parametrize("change", ["modified", "staged", "untracked"])
def test_sync_refuses_dirty_tree(tmp_path, change):
    repo, env, log = fake_mac(tmp_path)
    if change == "untracked":
        (repo / "new.txt").write_text("y\n")
    else:
        (repo / "a b.txt").write_text("changed\n")
    if change == "staged":
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    result = run_bash([str(repo / "slurm/sync.sh")], env, cwd=repo)
    assert result.returncode != 0
    assert "commit" in result.stderr
    assert not log.exists()
