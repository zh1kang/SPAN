"""scripts/select_lr.py and the pilot LR rule (SPAN.md section 8) on synthetic run directories.

write_run builds run_manifest.json, config.resolved.json, and metrics.jsonl in the layout
scripts/train.py writes; test_reader_on_real_tiny_run checks the reader on a real tiny run.
"""

import dataclasses
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import root_config_dict
from test_cli_e2e import load_script

from span.analysis import pilot
from span.training.config import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = {
    "ntp": "ntp.yaml",
    "tst": "tst_fixed.yaml",
    "random_exact": "random_exact.yaml",
    "span_entropy": "span_entropy.yaml",
    "span_shuffled": "span_shuffled.yaml",
}
SCORER = "a" * 64
GPU = "NVIDIA A100 80GB PCIe"
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
STEPS = 20  # synthetic train steps; step i ends at compute fraction i / STEPS
DATA = {
    "prepare_config_hash": "p" * 64,
    "revision": "r",
    "dataset_files_digest": "d" * 64,
    "train_stream_file": "data/train_blocks.npy",
    "train_stream_sha256": "s" * 64,
    "tokenizer_hash": "t" * 64,
}


def write_run(
    out: Path,
    arm: str,
    seed: int,
    lr: float,
    nll: float,
    *,
    curve: tuple[float, ...] | None = None,
    status: str = "complete",
    compute_flops: int = 10**15,
    gpu: str = GPU,
    scorer: str = SCORER,
    data: dict | None = None,
    reference_tokens: int = 200000000,
    test_records: bool = False,
    counters: dict | None = None,
    loss: float = 3.0,
) -> Path:
    """A run directory like train.py's. curve gives the dev filtered nll at each eval target
    (default: nll + 0.3, 0.2, 0.1, 0 at 0.25, 0.5, 0.75, 1.0); nll is the final value."""
    curve = curve or tuple(nll + d for d in (0.3, 0.2, 0.1, 0.0))
    overrides = {
        "seed": seed,
        "training": {"peak_lr": lr, "reference_source_tokens": reference_tokens},
        "data": {"root": "/data/root", "bos_id": 0},
    }
    if arm in ("span_entropy", "span_shuffled"):
        overrides["data"]["scorer_identity"] = scorer
    cfg = load_config(REPO / "configs" / CONFIGS[arm], overrides)
    resolved = json.loads(json.dumps(dataclasses.asdict(cfg)))
    grouped = cfg.span.grouped_compute_fraction
    out.mkdir(parents=True)
    (out / "config.resolved.json").write_text(json.dumps(resolved, indent=2))

    lines = []
    steps = STEPS if status == "complete" else STEPS // 2
    grouped_steps = 0
    for step in range(1, steps + 1):
        phase = "grouped" if (step - 1) / STEPS < grouped else "singleton"
        grouped_steps += phase == "grouped"
        lines.append(
            {
                "kind": "train",
                "step": step,
                "phase": phase,
                "loss": loss,
                "grad_norm": 1.0,
                "compute_fraction": step / STEPS,
            }
        )
        for target, value in zip(FRACTIONS, curve):
            if (step - 1) / STEPS < target <= step / STEPS:
                stats = {"nll": value, "target_tokens": 1000}
                lines.append(
                    {
                        "kind": "eval",
                        "split": "dev",
                        "step": step,
                        "compute_fraction": step / STEPS,
                        "compute_flops": compute_flops * step // STEPS,
                        "filtered": stats,
                        "unfiltered": {"nll": value + 0.1, "target_tokens": 1200},
                    }
                )
                if test_records:
                    lines.append(
                        {**lines[-1], "split": "test", "filtered": {"nll": 0.1}}
                    )
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    if test_records:
        (out / "eval_test.json").write_text(
            json.dumps({"filtered": {"nll": 0.01}, "unfiltered": {"nll": 0.01}})
        )
    tokens = 4096 * steps
    manifest = {
        "status": status,
        "config_hash": hashlib.sha256(json.dumps(resolved).encode()).hexdigest(),
        "resolved_config": resolved,
        "seed": seed,
        "data": dict(data or DATA),
        "scorer": {"scorer_hash": scorer}
        if arm in ("span_entropy", "span_shuffled")
        else None,
        "counters": {
            "compute_flops": compute_flops
            if status == "complete"
            else compute_flops // 2,
            "source_tokens": tokens,
            "target_tokens": tokens,
            "padding_positions": 0,
            "grouped_optimizer_steps": grouped_steps,
            "singleton_optimizer_steps": steps - grouped_steps,
            **(counters or {}),
        },
        "hardware": {"device": "cuda:0", "gpu_name": gpu, "gpu_driver": "615.71.10"},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def lr_runs(root: Path, ntp: dict, tst: dict, **kwargs) -> Path:
    """pilot_lr directory with ntp and tst at seed 0 for each LR in the dicts {lr: nll}."""
    phase = root / "pilot_lr"
    for arm, values in (("ntp", ntp), ("tst", tst)):
        for lr, nll in values.items():
            write_run(phase / f"{arm}-lr{lr}-s0", arm, 0, lr, nll, **kwargs)
    return phase


def select(*dirs, out=None, force=False) -> int:
    argv = ["--runs", *map(str, dirs)]
    if out is not None:
        argv += ["--out", str(out)]
    if force:
        argv.append("--force-new-decision")
    return load_script("select_lr").main(argv)


def decision_of(phase: Path) -> dict:
    return json.loads((phase / "lr_decision.json").read_text())


def test_reader_on_real_tiny_run(scored_root, tmp_path):
    content = root_config_dict(
        scored_root, "tst", training={"eval_compute_fractions": [0.25, 0.5, 1.0]}
    )
    config = tmp_path / "tst.yaml"
    config.write_text(yaml.safe_dump(content))
    out = tmp_path / "pilot_lr" / "tst-run"
    load_script("train").main(
        ["--config", str(config), "--out", str(out), "--allow-local"]
    )
    run = pilot.load_run(out)
    records = [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]
    evals = [r for r in records if r["kind"] == "eval"]
    assert len(evals) == 3 and run.dev_evals == evals
    assert pilot.final_dev_nll(run) == evals[-1]["filtered"]["nll"]
    assert pilot.dev_nll_at(run, 0.5) == evals[1]["filtered"]["nll"]
    assert run.arm == "tst" and run.seed == 0 and run.status == "complete"
    assert run.peak_lr == content["training"]["peak_lr"]
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert run.config_hash == manifest["config_hash"]
    assert run.counters == manifest["counters"]
    assert run.train_records == [r for r in records if r["kind"] == "train"]
    with pytest.raises(ValueError, match="0.3"):
        pilot.dev_nll_at(run, 0.3)


def test_shared_same_best(tmp_path):
    phase = lr_runs(
        tmp_path,
        {0.0003: 3.10, 0.0006: 3.00, 0.0012: 3.05},
        {0.0003: 3.00, 0.0006: 2.90, 0.0012: 2.95},
    )
    assert select(phase) == 0
    result = decision_of(phase)
    assert result["decision"] == {
        "mode": "shared",
        "ntp_lr": 0.0006,
        "grouped_lr": 0.0006,
    }
    assert result["best"] == {"ntp": 0.0006, "tst": 0.0006}
    assert result["metric"] == "dev filtered nll, final periodic eval"
    assert len(result["inputs"]) == 6
    assert {i["peak_lr"] for i in result["inputs"]} == {0.0003, 0.0006, 0.0012}
    assert all(
        i["compute_fraction"] >= 1.0 and i["step"] == STEPS for i in result["inputs"]
    )


def test_split_unknown_floor(tmp_path):
    phase = lr_runs(
        tmp_path,
        {0.0003: 3.10, 0.0006: 3.00, 0.0012: 3.05, 0.0024: 3.10},
        {0.0003: 3.00, 0.0006: 2.95, 0.0012: 2.90, 0.0024: 2.95},
    )
    assert select(phase) == 0
    result = decision_of(phase)
    assert result["noise_floor"]["status"] == "noise floor unknown"
    assert result["noise_floor"]["value"] is None
    assert result["noise_floor"]["pairs"] == []
    assert result["decision"] == {
        "mode": "split",
        "ntp_lr": 0.0006,
        "grouped_lr": 0.0012,
    }
    assert result["candidates"] == []
    assert any("strict best" in line for line in result["rule_trace"])


def floor_runs(tmp_path, tst_gap: float) -> Path:
    """pilot_lr as in configs/pilot/phase_lr.yaml: the grid runs with the 2.4e-3 extension
    and NTP seed 1 at 6e-4."""
    phase = lr_runs(
        tmp_path,
        {0.0003: 3.10, 0.0006: 3.00, 0.0012: 3.05, 0.0024: 3.10},
        {0.0003: 3.00, 0.0006: 2.90 + tst_gap, 0.0012: 2.90, 0.0024: 3.00},
    )
    write_run(phase / "ntp-lr0.0006-s1", "ntp", 1, 0.0006, 3.02)
    return phase


def test_noise_floor_tie_shares(tmp_path):
    phase = floor_runs(tmp_path, 0.01)
    assert select(phase) == 0
    result = decision_of(phase)
    assert result["noise_floor"]["status"] == "measured"
    assert result["noise_floor"]["value"] == pytest.approx(0.02)
    (pair,) = result["noise_floor"]["pairs"]
    assert pair["peak_lr"] == 0.0006
    assert result["decision"] == {
        "mode": "shared",
        "ntp_lr": 0.0006,
        "grouped_lr": 0.0006,
    }
    assert [c["peak_lr"] for c in result["candidates"]] == [0.0006]


def test_noise_floor_too_small_splits(tmp_path):
    phase = floor_runs(tmp_path, 0.03)
    assert select(phase) == 0
    result = decision_of(phase)
    assert result["decision"] == {
        "mode": "split",
        "ntp_lr": 0.0006,
        "grouped_lr": 0.0012,
    }
    assert result["candidates"] == []


def test_candidate_tie_break(tmp_path):
    # NTP best 0.0006, TST best 0.0012; with delta 0.5 both 0.0006 and 0.0012 are
    # candidates, each with max gap 0.25 (exact in binary): the smaller LR wins.
    phase = lr_runs(
        tmp_path,
        {0.0003: 3.5, 0.0006: 3.0, 0.0012: 3.25, 0.0024: 3.75},
        {0.0003: 3.5, 0.0006: 2.75, 0.0012: 2.5, 0.0024: 3.0},
    )
    arms = tmp_path / "pilot_arms"
    write_run(arms / "ntp-s1", "ntp", 1, 0.0006, 3.5)
    assert select(phase, arms) == 0
    result = decision_of(phase)
    assert [c["peak_lr"] for c in result["candidates"]] == [0.0006, 0.0012]
    assert result["decision"] == {
        "mode": "shared",
        "ntp_lr": 0.0006,
        "grouped_lr": 0.0006,
    }


@pytest.mark.parametrize(
    "ntp, tst, nxt",
    [
        (
            {0.0003: 3.1, 0.0006: 3.0, 0.0012: 2.9},
            {0.0003: 3.0, 0.0006: 2.9, 0.0012: 2.95},
            0.0024,
        ),
        (
            {0.0003: 2.9, 0.0006: 3.0, 0.0012: 3.1},
            {0.0003: 3.0, 0.0006: 2.9, 0.0012: 2.95},
            0.00015,
        ),
        (
            {0.0003: 3.1, 0.0006: 3.0, 0.0012: 3.05},
            {0.0003: 3.0, 0.0006: 2.95, 0.0012: 2.9},
            0.0024,
        ),
    ],
)
def test_edge_best_needs_extension(tmp_path, capsys, ntp, tst, nxt):
    phase = lr_runs(tmp_path, ntp, tst)
    assert select(phase) != 0
    err = capsys.readouterr().err
    assert "grid edge" in err and f"[{nxt}]" in err
    assert not (phase / "lr_decision.json").exists()


def test_extension_joins_grid(tmp_path):
    # NTP best at the old top edge 0.0012 becomes interior with the 0.0024 runs.
    phase = lr_runs(
        tmp_path,
        {0.0003: 3.1, 0.0006: 3.0, 0.0012: 2.9, 0.0024: 2.95},
        {0.0003: 3.0, 0.0006: 2.9, 0.0012: 2.85, 0.0024: 2.95},
    )
    assert select(phase) == 0
    result = decision_of(phase)
    assert result["grid"] == [0.0003, 0.0006, 0.0012, 0.0024]
    assert len(result["inputs"]) == 8
    assert result["decision"] == {
        "mode": "shared",
        "ntp_lr": 0.0012,
        "grouped_lr": 0.0012,
    }


def test_two_extensions_select_at_edge(tmp_path, capsys):
    ntp = {0.0003: 3.4, 0.0006: 3.3, 0.0012: 3.2, 0.0024: 3.1}
    tst = {0.0003: 3.3, 0.0006: 3.2, 0.0012: 3.1, 0.0024: 3.0}
    phase = lr_runs(tmp_path, ntp, tst)
    assert select(phase) != 0
    assert "[0.0048]" in capsys.readouterr().err
    write_run(phase / "ntp-lr0.0048-s0", "ntp", 0, 0.0048, 3.0)
    write_run(phase / "tst-lr0.0048-s0", "tst", 0, 0.0048, 2.9)
    assert select(phase) == 0
    result = decision_of(phase)
    assert result["grid"] == [0.0003, 0.0006, 0.0012, 0.0024, 0.0048]
    assert result["decision"] == {
        "mode": "shared",
        "ntp_lr": 0.0048,
        "grouped_lr": 0.0048,
    }
    assert any("maximum 2 extensions" in line for line in result["rule_trace"])


@pytest.mark.parametrize(
    "extra, message",
    [
        ((0.001,), "not on the pilot LR grid"),
        ((0.0048,), "leaves out an extension step"),
        ((0.0024, 0.0048, 0.00015), "more than 2 edge extensions"),
    ],
)
def test_bad_lr_grid(tmp_path, capsys, extra, message):
    ntp = {0.0003: 3.1, 0.0006: 3.0, 0.0012: 3.05} | {lr: 3.2 for lr in extra}
    tst = {0.0003: 3.0, 0.0006: 2.9, 0.0012: 2.95} | {lr: 3.1 for lr in extra}
    phase = lr_runs(tmp_path, ntp, tst)
    assert select(phase) != 0
    assert message in capsys.readouterr().err
    assert not (phase / "lr_decision.json").exists()


SIX = (
    {0.0003: 3.1, 0.0006: 3.0, 0.0012: 3.05},
    {0.0003: 3.0, 0.0006: 2.9, 0.0012: 2.95},
)


@pytest.mark.parametrize("problem", ["missing", "incomplete", "no-manifest"])
def test_missing_run(tmp_path, capsys, problem):
    phase = tmp_path / "pilot_lr"
    ntp, tst = SIX
    for arm, values in (("ntp", ntp), ("tst", tst)):
        for lr, nll in values.items():
            name = f"{arm}-lr{lr}-s0"
            if name == "tst-lr0.0012-s0" and problem == "missing":
                continue
            status = "incomplete" if name == "tst-lr0.0012-s0" else "complete"
            write_run(phase / name, arm, 0, lr, nll, status=status)
    if problem == "no-manifest":
        (phase / "tst-lr0.0012-s0" / "run_manifest.json").unlink()
    assert select(phase) != 0
    err = capsys.readouterr().err
    assert ("tst-lr0.0012-s0" in err) or ("tst seed 0 peak_lr 0.0012" in err)
    assert not (phase / "lr_decision.json").exists()


def test_duplicate_run(tmp_path, capsys):
    phase = lr_runs(tmp_path, *SIX)
    write_run(phase / "ntp-lr0.0006-s0-again", "ntp", 0, 0.0006, 2.5)
    assert select(phase) != 0
    assert "ntp-lr0.0006-s0" in capsys.readouterr().err
    assert not (phase / "lr_decision.json").exists()


def test_dev_only(tmp_path):
    plain = lr_runs(tmp_path / "plain", *SIX)
    leaky = lr_runs(tmp_path / "leaky", *SIX, test_records=True)
    assert select(plain) == 0 and select(leaky) == 0
    one, two = decision_of(plain), decision_of(leaky)
    for result in (one, two):
        for item in result["inputs"]:
            item.pop("run")
    assert one == two

    # A run whose only eval records are test records has no dev evals: an error.
    only_test = tmp_path / "only" / "pilot_lr"
    lr_runs(tmp_path / "only", *SIX)
    metrics = only_test / "ntp-lr0.0006-s0" / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    rows = [{**r, "split": "test"} if r["kind"] == "eval" else r for r in rows]
    metrics.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert select(only_test) != 0
    assert not (only_test / "lr_decision.json").exists()


def test_output_deterministic(tmp_path):
    phase = floor_runs(tmp_path, 0.01)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert select(phase, out=first) == 0
    assert select(phase, out=second) == 0
    assert first.read_bytes() == second.read_bytes()
    assert not (phase / "lr_decision.json").exists()


def rewrite_run(phase: Path, arm: str, lr: float, nll: float) -> None:
    shutil.rmtree(phase / f"{arm}-lr{lr}-s0")
    write_run(phase / f"{arm}-lr{lr}-s0", arm, 0, lr, nll)


def archives(phase: Path) -> list[Path]:
    return sorted(phase.glob("lr_decision.*.json"))


def test_rerun_same_content_is_noop(tmp_path, capsys):
    phase = floor_runs(tmp_path, 0.01)
    assert select(phase) == 0
    path = phase / "lr_decision.json"
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert select(phase) == 0
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert "unchanged" in capsys.readouterr().out
    assert archives(phase) == []
    assert select(phase, force=True) == 0
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert archives(phase) == []


def test_refuses_changed_decision(tmp_path, capsys):
    phase = floor_runs(tmp_path, 0.01)
    assert select(phase) == 0
    path = phase / "lr_decision.json"
    old = path.read_bytes()
    assert json.loads(old)["decision"]["mode"] == "shared"
    rewrite_run(phase, "tst", 0.0006, 2.95)  # TST best is now 0.0012 outside the floor
    capsys.readouterr()
    assert select(phase) != 0
    assert "--force-new-decision" in capsys.readouterr().err
    assert path.read_bytes() == old
    assert archives(phase) == []


def test_force_new_decision_keeps_old_file(tmp_path):
    phase = floor_runs(tmp_path, 0.01)
    assert select(phase) == 0
    path = phase / "lr_decision.json"
    old = path.read_bytes()
    rewrite_run(phase, "tst", 0.0006, 2.95)
    assert select(phase, force=True) == 0
    (archive,) = archives(phase)
    assert re.fullmatch(r"lr_decision\.\d{8}T\d{6}Z\.json", archive.name)
    assert archive.read_bytes() == old
    assert json.loads(path.read_text())["decision"]["mode"] == "split"


def test_force_refuses_existing_archive(tmp_path, monkeypatch, capsys):
    phase = floor_runs(tmp_path, 0.01)
    assert select(phase) == 0
    path = phase / "lr_decision.json"
    old = path.read_bytes()
    rewrite_run(phase, "tst", 0.0006, 2.95)
    script = load_script("select_lr")
    monkeypatch.setattr(script, "_stamp", lambda: "20260101T000000Z")
    taken = phase / "lr_decision.20260101T000000Z.json"
    taken.write_text("{}")
    assert script.main(["--runs", str(phase), "--force-new-decision"]) != 0
    assert str(taken) in capsys.readouterr().err
    assert path.read_bytes() == old and taken.read_text() == "{}"


def test_out_below_span_base_on_della(tmp_path, monkeypatch, capsys):
    phase = floor_runs(tmp_path, 0.01)
    base = (tmp_path / "base").resolve()
    base.mkdir()
    monkeypatch.setattr(pilot, "SPAN_BASE", base)
    monkeypatch.setenv("SPAN_BASE", str(base))
    assert select(phase) != 0  # default out is below phase, outside base
    assert select(phase, out=tmp_path / "x.json") != 0
    assert str(base) in capsys.readouterr().err
    assert not (phase / "lr_decision.json").exists()
    assert not (tmp_path / "x.json").exists()
    assert select(phase, out=base / "lr_decision.json") == 0
    assert (base / "lr_decision.json").is_file()
