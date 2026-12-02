"""scripts/run_matrix.py: run tables, path guard, dry-run commands, ledger, and idempotency.

sbatch and squeue are fakes on PATH; no Slurm command runs. Training runs only in the
dry-run hash test, on CPU with a tiny config.
"""

import json
import os
import re
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import root_config_dict
from test_cli_e2e import load_script

from span.data.tokenizer import BOS_ID
from span.training.config import dump_resolved, load_config

REPO = Path(__file__).resolve().parents[1]
PHASE_LR = REPO / "configs/pilot/phase_lr.yaml"
PHASE_ARMS = REPO / "configs/pilot/phase_arms.yaml"
PHASE_NOISE = REPO / "configs/pilot/phase_noise.yaml"
PHASE_CORE = REPO / "configs/main/phase_core.yaml"
N_LR_RUNS = len(yaml.safe_load(PHASE_LR.read_text())["runs"])
LRS = {0.0003, 0.0006, 0.0012, 0.0024, 0.0048}
PILOT_TOKENS = 200000000


@pytest.fixture
def rm():
    return load_script("run_matrix")


@pytest.fixture
def base(tmp_path, rm, monkeypatch):
    """SPAN_BASE moved to tmp_path/base; runs root base/runs."""
    base = (tmp_path / "base").resolve()
    (base / "runs").mkdir(parents=True)
    monkeypatch.setattr(rm, "SPAN_BASE", base)
    return base


def scorer_hash(root) -> str:
    return json.loads((root / "scorer/score_cache/index.json").read_text())[
        "scorer_hash"
    ]


def arms_table(tmp_path, root, **changes) -> Path:
    """phase_arms.yaml with the scorer pin of the test root."""
    table = yaml.safe_load(PHASE_ARMS.read_text())
    table["scorer_identity"] = scorer_hash(root)
    table.update(changes)
    path = tmp_path / "phase_arms.yaml"
    path.write_text(yaml.safe_dump(table))
    return path


def write_decision(runs_root, ntp_lr, grouped_lr):
    path = runs_root / "pilot_lr" / "lr_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "shared" if ntp_lr == grouped_lr else "split"
    decision = {"mode": mode, "ntp_lr": ntp_lr, "grouped_lr": grouped_lr}
    path.write_text(json.dumps({"decision": decision}))
    return path


def set_value(run, key):
    values = [o.split("=", 1)[1] for o in run.overrides if o.split("=", 1)[0] == key]
    assert len(values) == 1, (run.name, key, run.overrides)
    return values[0]


def test_committed_tables_plan(rm, base, scored_root):
    runs = rm.plan(PHASE_LR, base / "runs", scored_root)
    assert [r.name for r in runs] == [
        f"{arm}-lr{lr}-s0"
        for arm in ("ntp", "tst")
        for lr in ("0.0003", "0.0006", "0.0012", "0.0024", "0.0048")
    ] + ["ntp-lr0.0006-s1"]
    assert {r.arm for r in runs} == {"ntp", "tst"}
    assert [(r.seed, r.peak_lr) for r in runs if r.seed != 0] == [(1, 0.0006)]
    assert runs[-1].arm == "ntp"
    assert {r.peak_lr for r in runs} == LRS
    for run in runs:
        assert set_value(run, "training.reference_source_tokens") == str(PILOT_TOKENS)
        assert set_value(run, "data.bos_id") == "0"
        assert run.out_dir == base / "runs" / "pilot_lr" / run.name
        config = run.sbatch_argv[run.sbatch_argv.index("slurm/train.sbatch") + 1]
        assert (REPO / config).is_file()
    for path in (PHASE_LR, PHASE_ARMS, PHASE_NOISE, PHASE_CORE):
        text = path.read_text()
        assert "data.root" not in text and "test" not in text
        table = yaml.safe_load(text)
        for run in table["runs"]:
            assert (REPO / run["config"]).is_file()


def test_phase_noise_repeats_chosen_lr_ntp_run_at_seed_1(rm, base, scored_root):
    reference = next(
        r
        for r in rm.plan(PHASE_LR, base / "runs", scored_root)
        if r.name == "ntp-lr0.0024-s0"
    )
    [run] = rm.plan(PHASE_NOISE, base / "runs", scored_root)
    assert (run.name, run.arm, run.seed) == ("ntp-lr0.0024-s1", "ntp", 1)
    assert run.out_dir == base / "runs" / "pilot_noise" / run.name
    assert run.peak_lr == reference.peak_lr == 0.0024
    assert sorted(o for o in run.overrides if not o.startswith("seed=")) == sorted(
        o for o in reference.overrides if not o.startswith("seed=")
    )


def test_phase_core_runs_core_arms_at_three_seeds(rm, base, scored_root, tmp_path):
    write_decision(base / "runs", 0.0006, 0.0012)
    table = yaml.safe_load(PHASE_CORE.read_text())
    table["scorer_identity"] = scorer_hash(scored_root)
    path = tmp_path / "phase_core.yaml"
    path.write_text(yaml.safe_dump(table))
    runs = rm.plan(path, base / "runs", scored_root)
    arms = {"ntp", "tst", "random_exact", "span_entropy", "span_shuffled"}
    assert sorted((r.arm, r.seed) for r in runs) == sorted(
        (arm, seed) for arm in arms for seed in (0, 1, 2)
    )
    for run in runs:
        assert run.name == f"{run.arm}-s{run.seed}"
        assert run.out_dir == base / "runs" / "main" / run.name
        assert run.peak_lr == (0.0006 if run.arm == "ntp" else 0.0012)
        assert set_value(run, "training.reference_source_tokens") == "1000000000"
        assert set_value(run, "training.ntp_blocks_per_microbatch") == "64"
        assert set_value(run, "data.bos_id") == "0"


def test_phase_arms_needs_decision(rm, base, scored_root, tmp_path):
    with pytest.raises(ValueError, match="lr_decision.json"):
        rm.plan(arms_table(tmp_path, scored_root), base / "runs", scored_root)


@pytest.mark.parametrize("ntp_lr, grouped_lr", [(0.0006, 0.0012), (0.0006, 0.0006)])
def test_phase_arms_fills_lr_split_and_shared(
    rm, base, scored_root, tmp_path, ntp_lr, grouped_lr
):
    write_decision(base / "runs", ntp_lr, grouped_lr)
    committed = rm.plan(arms_table(tmp_path, scored_root), base / "runs", scored_root)
    # The NTP noise-floor seed is in phase_lr.yaml, so phase_arms.yaml has no NTP run.
    assert {r.name for r in committed} == {
        "random_exact-s0",
        "span_entropy-s0",
        "span_shuffled-s0",
    }
    ntp = {"name": "ntp-s2", "config": "configs/ntp.yaml", "seed": 2}
    table = yaml.safe_load(PHASE_ARMS.read_text())
    runs_list = [*table["runs"], {**ntp, "peak_lr": "from_decision"}]
    runs = rm.plan(
        arms_table(tmp_path, scored_root, runs=runs_list), base / "runs", scored_root
    )
    by_name = {r.name: r for r in runs}
    assert by_name["ntp-s2"].peak_lr == ntp_lr and by_name["ntp-s2"].seed == 2
    for name in ("random_exact-s0", "span_entropy-s0", "span_shuffled-s0"):
        assert by_name[name].peak_lr == grouped_lr
        assert by_name[name].seed == 0
    for run in runs:
        assert float(set_value(run, "training.peak_lr")) == run.peak_lr


def test_dry_run_commands(rm, base, scored_root, tmp_path):
    write_decision(base / "runs", 0.0006, 0.0012)
    runs = rm.plan(PHASE_LR, base / "runs", scored_root) + rm.plan(
        arms_table(tmp_path, scored_root), base / "runs", scored_root
    )
    pin = scorer_hash(scored_root)
    for run in runs:
        argv = run.sbatch_argv
        i = argv.index("slurm/train.sbatch")
        phase = run.out_dir.parent.name
        assert argv[:3] == [
            "sbatch",
            "--parsable",
            f"--job-name=span-{phase}-{run.name}",
        ]
        assert argv[i + 2 : i + 5] == [
            f"{phase}/{run.name}",
            "--set",
            f"seed={run.seed}",
        ]
        assert argv[i + 1].startswith("configs/")
        sets = argv[i + 3 :]
        assert sets[0::2] == ["--set"] * (len(sets) // 2)
        assert sets[1::2] == run.overrides
        assert not any("data.root" in a for a in argv)
        assert not any("e-" in item for item in run.overrides)
        assert re.fullmatch(r"0\.\d+", set_value(run, "training.peak_lr"))
        has_pin = f"data.scorer_identity={pin}" in argv
        assert has_pin == (run.arm in ("span_entropy", "span_shuffled")), run.name
        assert f"data.root={scored_root}" in run.train_argv
    assert "training.peak_lr=0.0012" in runs[2].sbatch_argv


def tree(*roots) -> list:
    return sorted(
        (str(p), p.stat().st_mtime_ns) for root in roots for p in root.rglob("*")
    )


def test_dry_run_writes_nothing(rm, base, scored_root, tmp_path, capsys):
    runs_root = base / "runs"
    write_decision(runs_root, 0.0006, 0.0006)
    before = tree(runs_root, scored_root)
    for table in (PHASE_LR, arms_table(tmp_path, scored_root)):
        for extra in ([], ["--local"]):
            code = rm.main(
                [
                    str(table),
                    "--runs-root",
                    str(runs_root),
                    "--data-root",
                    str(scored_root),
                    "--dry-run",
                    *extra,
                ]
            )
            assert code == 0
    assert tree(runs_root, scored_root) == before
    out = capsys.readouterr().out
    assert "status=new" in out and "sbatch --parsable" in out
    assert "scripts/train.py" in out and "--allow-local" in out


def tiny_repo(tmp_path, root) -> Path:
    """A repository root with tiny ntp and span_entropy configs under configs/."""
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    for arm in ("ntp", "span_entropy"):
        content = root_config_dict(
            root, arm, training={"eval_compute_fractions": [0.5, 1.0]}
        )
        del content["data"]["root"]
        (repo / "configs" / f"{arm}.yaml").write_text(yaml.safe_dump(content))
    return repo


def test_dry_run_hash_matches_train(rm, base, scored_root, tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "REPO", tiny_repo(tmp_path, scored_root))
    table = tmp_path / "tiny.yaml"
    table.write_text(
        yaml.safe_dump(
            {
                "phase": "tiny",
                "bos_id": BOS_ID,
                "scorer_identity": scorer_hash(scored_root),
                "lr_decision": None,
                "set": {"training.reference_source_tokens": 320},
                "runs": [
                    {
                        "name": "ntp-s0",
                        "config": "configs/ntp.yaml",
                        "seed": 0,
                        "set": {"training.peak_lr": 0.003},
                    },
                    {
                        "name": "span_entropy-s1",
                        "config": "configs/span_entropy.yaml",
                        "seed": 1,
                        "set": {"training.peak_lr": 0.003},
                    },
                ],
            }
        )
    )
    runs = rm.plan(table, base / "runs", scored_root)
    again = rm.plan(table, base / "runs", scored_root)
    assert [r.config_hash for r in runs] == [r.config_hash for r in again]
    assert len({r.config_hash for r in runs}) == 2
    train = load_script("train")
    for run in runs:
        train.main([*run.train_argv, "--allow-local"])
        manifest = json.loads((run.out_dir / "run_manifest.json").read_text())
        assert manifest["status"] == "complete"
        assert manifest["config_hash"] == run.config_hash
        assert manifest["seed"] == run.seed
        assert manifest["resolved_config"]["training"]["peak_lr"] == 0.003
    # A complete run with the planned hash is skipped.
    statuses = rm.run_statuses(runs, squeue_ids=set())
    assert statuses == {r.name: "complete-skip" for r in runs}


@pytest.mark.parametrize("name", ["../x", "/abs", "a/b", "", ".hidden"])
def test_path_guard_names(rm, base, scored_root, tmp_path, name):
    table = yaml.safe_load(PHASE_LR.read_text())
    table["runs"][0]["name"] = name
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(table))
    before = tree(base)
    with pytest.raises(ValueError, match="name"):
        rm.plan(path, base / "runs", scored_root)
    assert tree(base) == before


def test_path_guard_roots(rm, base, scored_root, tmp_path):
    table = yaml.safe_load(PHASE_LR.read_text())
    table["phase"] = ".."
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(table))
    with pytest.raises(ValueError, match="phase"):
        rm.plan(path, base / "runs", scored_root)

    outside = tmp_path / "outside"
    outside.mkdir()
    for runs_root in (outside, base, base / ".." / "elsewhere"):
        with pytest.raises(ValueError, match="not below"):
            rm.plan(PHASE_LR, runs_root, scored_root)

    (base / "runs" / "pilot_lr").symlink_to(outside, target_is_directory=True)
    before = tree(base, outside)
    with pytest.raises(ValueError, match="not below"):
        rm.plan(PHASE_LR, base / "runs", scored_root)
    assert tree(base, outside) == before
    assert (
        rm.main(
            [
                str(PHASE_LR),
                "--runs-root",
                str(base / "runs"),
                "--data-root",
                str(scored_root),
                "--dry-run",
            ]
        )
        != 0
    )


def edited_table(tmp_path, change) -> Path:
    table = yaml.safe_load(PHASE_LR.read_text())
    change(table)
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(table))
    return path


@pytest.mark.parametrize(
    "change, key",
    [
        (lambda t: t["runs"].append(dict(t["runs"][0])), "duplicate"),
        (lambda t: t.update(extra=1), "extra"),
        (lambda t: t["runs"][0].update(colour="red"), "colour"),
        (lambda t: t["runs"][0].update(config="configs/missing.yaml"), "config"),
        (lambda t: t["set"].update({"data.root": "/x"}), "data.root"),
        (lambda t: t["runs"][0]["set"].update({"data.root": "/x"}), "data.root"),
        (lambda t: t["runs"][0]["set"].update({"data": {"root": "/x"}}), "data"),
        (lambda t: t["runs"][0].update(peak_lr="from_decision", set={}), "lr_decision"),
        (lambda t: t["runs"][0].pop("set"), "peak_lr"),
        (lambda t: t.pop("bos_id"), "bos_id"),
    ],
    ids=[
        "duplicate",
        "unknown-top",
        "unknown-run",
        "missing-config",
        "data-root-table",
        "data-root-run",
        "data-section",
        "decision-missing",
        "no-lr",
        "no-bos",
    ],
)
def test_table_validation(rm, base, scored_root, tmp_path, change, key):
    path = edited_table(tmp_path, change)
    with pytest.raises(ValueError, match=key):
        rm.plan(path, base / "runs", scored_root)


def test_format_decimal(rm):
    for value, text in [
        (0.0003, "0.0003"),
        (0.0006, "0.0006"),
        (0.0012, "0.0012"),
        (1e-5, "0.00001"),
    ]:
        assert rm.format_decimal(value) == text
        assert float(text) == value and "e" not in text
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rm.format_decimal(value)


FAKE_SBATCH = r"""#!/bin/bash
n=$(( $(cat "$FAKE_DIR/count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_DIR/count"
if [ "$n" = "${FAKE_SBATCH_FAIL_AT:-0}" ]; then echo "sbatch: error: down" >&2; exit 1; fi
printf '%s\t%s\n' "$PWD" "$*" >> "$FAKE_DIR/sbatch.log"
echo "$(( 1000 + n ));della"
"""
FAKE_SQUEUE = r"""#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_DIR/squeue.log"
if [ -n "${FAKE_SQUEUE_FAIL:-}" ]; then exit 1; fi
cat "$FAKE_DIR/queue" 2>/dev/null || true
"""


@pytest.fixture
def slurm(tmp_path, base, scored_root, monkeypatch):
    """Fake sbatch and squeue on PATH, SPAN_RUNS = base/runs, SPAN_DATA_ROOT = scored_root."""
    fake = tmp_path / "fake"
    tools = fake / "bin"
    tools.mkdir(parents=True)
    for name, body in [("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE)]:
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DIR", str(fake))
    monkeypatch.setenv("SPAN_RUNS", str(base / "runs"))
    monkeypatch.setenv("SPAN_DATA_ROOT", str(scored_root))
    return fake


def sbatch_calls(fake) -> list[tuple[str, list[str]]]:
    log = fake / "sbatch.log"
    if not log.exists():
        return []
    rows = [line.split("\t") for line in log.read_text().splitlines()]
    return [(cwd, args.split(" ")) for cwd, args in rows]


def ledger(base, phase="pilot_lr") -> list[dict]:
    return json.loads((base / "runs" / phase / "ledger.json").read_text())


def submit(rm, table=PHASE_LR, *extra) -> int:
    return rm.main([str(table), "--submit", *extra])


def test_submit_records_ledger(rm, base, slurm):
    assert submit(rm, PHASE_LR, "--after-ok", "11", "12") == 0
    calls = sbatch_calls(slurm)
    assert len(calls) == N_LR_RUNS
    assert {cwd for cwd, _ in calls} == {str(REPO)}
    entries = ledger(base)
    planned = rm.plan(PHASE_LR, base / "runs", os.environ["SPAN_DATA_ROOT"])
    assert [e["name"] for e in entries] == [r.name for r in planned]
    assert [e["job_id"] for e in entries] == [str(1001 + i) for i in range(N_LR_RUNS)]
    assert [e["config_hash"] for e in entries] == [r.config_hash for r in planned]
    for entry, (_, args), run in zip(entries, calls, planned):
        assert entry["dependency"] == "afterok:11:12"
        assert entry["argv"][1:] == args
        assert "--dependency=afterok:11:12" in args
        assert args[args.index("slurm/train.sbatch") :] == run.sbatch_argv[3:]
        assert entry["submitted"].endswith("+00:00")
    # Only the ledger is written under the runs root.
    assert [p.relative_to(base) for p in base.rglob("*")] == [
        Path("runs"),
        Path("runs/pilot_lr"),
        Path("runs/pilot_lr/ledger.json"),
    ]


def test_submit_idempotent(rm, base, slurm):
    assert submit(rm) == 0
    first = ledger(base)
    (slurm / "queue").write_text("".join(e["job_id"] + "\n" for e in first))
    assert submit(rm) == 0
    assert len(sbatch_calls(slurm)) == N_LR_RUNS and ledger(base) == first
    squeue_args = (slurm / "squeue.log").read_text().splitlines()
    assert squeue_args and all("--noheader --format=%i" in a for a in squeue_args)

    # Jobs gone, no manifests: every run is submitted again (train.py resumes or starts).
    (slurm / "queue").write_text("")
    assert submit(rm) == 0
    assert (
        len(sbatch_calls(slurm)) == 2 * N_LR_RUNS and len(ledger(base)) == 2 * N_LR_RUNS
    )

    # A complete run with the planned hash is skipped.
    planned = rm.plan(PHASE_LR, base / "runs", os.environ["SPAN_DATA_ROOT"])
    done = planned[0]
    done.out_dir.mkdir(parents=True)
    (done.out_dir / "run_manifest.json").write_text(
        json.dumps({"status": "complete", "config_hash": done.config_hash})
    )
    assert submit(rm) == 0
    calls = sbatch_calls(slurm)[2 * N_LR_RUNS :]
    assert len(calls) == N_LR_RUNS - 1
    assert not any(f"pilot_lr/{done.name}" in args for _, args in calls)


def test_submit_resume_incomplete(rm, base, slurm, capsys):
    planned = rm.plan(PHASE_LR, base / "runs", os.environ["SPAN_DATA_ROOT"])
    run = planned[1]
    run.out_dir.mkdir(parents=True)
    (run.out_dir / "checkpoint.pt").write_bytes(b"x")
    (run.out_dir / "run_manifest.json").write_text(
        json.dumps({"status": "incomplete", "config_hash": run.config_hash})
    )
    rm.main([str(PHASE_LR), "--dry-run"])
    out = capsys.readouterr().out
    assert f"{run.name} " in out and "status=resume" in out
    assert submit(rm) == 0
    assert len(sbatch_calls(slurm)) == N_LR_RUNS


@pytest.mark.parametrize("kind", ["manifest", "resolved"])
def test_submit_hash_conflict(rm, base, slurm, scored_root, kind, capsys):
    planned = rm.plan(PHASE_LR, base / "runs", scored_root)
    run = planned[3]
    run.out_dir.mkdir(parents=True)
    if kind == "manifest":
        (run.out_dir / "run_manifest.json").write_text(
            json.dumps({"status": "complete", "config_hash": "0" * 64})
        )
    else:
        # A resolved config of another seed than planned.
        cfg = load_config(
            REPO / "configs" / "tst_fixed.yaml",
            {"seed": 5, "data": {"root": str(scored_root), "bos_id": 0}},
        )
        dump_resolved(cfg, run.out_dir)
    assert submit(rm) != 0
    assert sbatch_calls(slurm) == []
    assert not (base / "runs" / "pilot_lr" / "ledger.json").exists()
    assert run.name in capsys.readouterr().err


def test_submit_partial_failure(rm, base, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SBATCH_FAIL_AT", "3")
    assert submit(rm) != 0
    entries = ledger(base)
    assert [e["job_id"] for e in entries] == ["1001", "1002"]
    monkeypatch.delenv("FAKE_SBATCH_FAIL_AT")
    (slurm / "queue").write_text("1001\n1002\n")
    assert submit(rm) == 0
    names = [e["name"] for e in ledger(base)]
    assert len(names) == N_LR_RUNS and len(set(names)) == N_LR_RUNS


def test_submit_fails_closed_without_squeue(rm, base, slurm, monkeypatch):
    assert submit(rm) == 0
    monkeypatch.setenv("FAKE_SQUEUE_FAIL", "1")
    assert submit(rm) != 0
    assert len(sbatch_calls(slurm)) == N_LR_RUNS


def test_submit_requires_span_runs(rm, base, slurm, monkeypatch, tmp_path):
    other = base / "other_runs"
    other.mkdir()
    assert submit(rm, PHASE_LR, "--runs-root", str(other)) != 0
    assert sbatch_calls(slurm) == []
    monkeypatch.delenv("SPAN_RUNS")
    with pytest.raises(SystemExit):
        submit(rm)
    assert sbatch_calls(slurm) == []


def test_submit_requires_span_data_root(
    rm, base, slurm, monkeypatch, scored_root, tmp_path, capsys
):
    other = tmp_path / "other_data"
    shutil.copytree(scored_root, other)
    assert submit(rm, PHASE_LR, "--data-root", str(other)) != 0
    assert "SPAN_DATA_ROOT" in capsys.readouterr().err
    assert sbatch_calls(slurm) == []
    monkeypatch.delenv("SPAN_DATA_ROOT")
    assert submit(rm, PHASE_LR, "--data-root", str(scored_root)) != 0
    assert sbatch_calls(slurm) == []
    assert not (base / "runs" / "pilot_lr" / "ledger.json").exists()
    # The same folder through another spelling is accepted.
    monkeypatch.setenv("SPAN_DATA_ROOT", str(scored_root))
    assert submit(rm, PHASE_LR, "--data-root", f"{scored_root}/.") == 0
    assert len(sbatch_calls(slurm)) == N_LR_RUNS


def test_local_needs_dry_run(rm, base, slurm):
    with pytest.raises(SystemExit):
        submit(rm, PHASE_LR, "--local")
    assert sbatch_calls(slurm) == []
