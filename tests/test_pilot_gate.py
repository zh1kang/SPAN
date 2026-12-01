"""scripts/pilot_gate.py: the H1 gate and pilot checks (SPAN.md section 9 run plan) on
synthetic run directories and a synthetic partition_diagnostics_train.json."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from test_cli_e2e import load_script
from test_select_lr import DATA, SCORER, write_run

from span.analysis import pilot

NTP_LR, GROUPED_LR = 0.0006, 0.0012
FLOOR_LR = 0.0006  # the LR of the NTP seed 1 run in configs/pilot/phase_lr.yaml
GAIN = 4.0
EPS = 1e-6


def partition_report(**changes) -> dict:
    entry = {
        "rule": "feedback",
        "gain": GAIN,
        "diagnostics": {
            "K": 256,
            "T": 1024,
            "smax": 8,
            "blocks": 262144,
            "first_half_group_fraction": 0.505,
            "forced_rate": 0.073,
        },
        "gate": {"pass": True},
    }
    budget = {**entry, "rule": "budget", "gain": None, "gate": {"pass": False}}
    report = {
        "split": "train",
        "num_blocks": 262144,
        "scorer_hash": SCORER,
        "runs": [budget, entry],
    }
    for key, value in changes.items():
        if key in entry["diagnostics"]:
            entry["diagnostics"][key] = value
        elif key in ("rule", "gain", "gate"):
            entry[key] = value
        else:
            report[key] = value
    return report


def make_gate_dirs(
    tmp_path, *, with_seed1=True, report=True, **overrides
) -> tuple[Path, Path]:
    """runs root with pilot_lr (7 runs and a split decision) and pilot_arms, and a data root.

    overrides maps a role to write_run keyword changes. Default final dev nll: NTP 3.00 (seed 1
    at 6e-4 3.02, so the noise floor is 0.02), TST 2.90; every grouped arm recovers at 0.5
    within 0.05 of NTP (NTP 3.20 at 0.5, grouped arms 3.24).
    """
    runs_root, data_root = tmp_path / "runs", tmp_path / "data"
    lr_dir, arms_dir = runs_root / "pilot_lr", runs_root / "pilot_arms"
    ntp_curve = (3.30, 3.20, 3.10, 3.00)

    def grouped_curve(final):
        return (3.50, 3.24, 3.10, final)

    roles = {
        "ntp_s0": (lr_dir / f"ntp-lr{NTP_LR}-s0", "ntp", 0, NTP_LR, 3.00, ntp_curve),
        "tst": (lr_dir / f"tst-lr{GROUPED_LR}-s0", "tst", 0, GROUPED_LR, 2.90, None),
        "ntp_s1": (lr_dir / f"ntp-lr{FLOOR_LR}-s1", "ntp", 1, FLOOR_LR, 3.02, None),
        "random_exact": (
            arms_dir / "random_exact-s0",
            "random_exact",
            0,
            GROUPED_LR,
            2.95,
            None,
        ),
        "span_entropy": (
            arms_dir / "span_entropy-s0",
            "span_entropy",
            0,
            GROUPED_LR,
            2.88,
            None,
        ),
        "span_shuffled": (
            arms_dir / "span_shuffled-s0",
            "span_shuffled",
            0,
            GROUPED_LR,
            2.93,
            None,
        ),
    }
    for role, (out, arm, seed, lr, nll, curve) in roles.items():
        if role == "ntp_s1" and not with_seed1:
            continue
        kwargs = {"curve": curve or (grouped_curve(nll) if arm != "ntp" else None)}
        kwargs.update(overrides.get(role, {}))
        write_run(out, arm, seed, lr, nll, **kwargs)
    # The other LR-grid runs of pilot_lr; the gate must pick the decision LRs.
    for arm, lr in [("ntp", 0.0003), ("ntp", 0.0012), ("tst", 0.0003), ("tst", 0.0006)]:
        write_run(lr_dir / f"{arm}-lr{lr}-s0", arm, 0, lr, 1.0)
    decision = {"mode": "split", "ntp_lr": NTP_LR, "grouped_lr": GROUPED_LR}
    (lr_dir / "lr_decision.json").write_text(json.dumps({"decision": decision}))
    if report:
        reports = data_root / "reports"
        reports.mkdir(parents=True)
        content = report if isinstance(report, dict) else partition_report()
        (reports / "partition_diagnostics_train.json").write_text(json.dumps(content))
    else:
        data_root.mkdir()
    return runs_root, data_root


def run_gate(runs_root, data_root, *extra, margin: str | None = "0.05") -> int:
    argv = ["--runs-root", str(runs_root), "--data-root", str(data_root)]
    if margin is not None:
        argv += ["--recovery-margin", margin]
    return load_script("pilot_gate").main([*argv, *extra])


def gate_json(runs_root) -> dict:
    return json.loads((runs_root / "pilot_gate.json").read_text())


def checks(runs_root) -> dict[str, bool]:
    return {k: v["pass"] for k, v in gate_json(runs_root)["checks"].items()}


ALL = ("h1", "finite", "recovery", "accounting", "partition_diagnostics")


def test_gate_pass(tmp_path):
    runs_root, data_root = make_gate_dirs(tmp_path)
    assert run_gate(runs_root, data_root) == 0
    result = gate_json(runs_root)
    assert checks(runs_root) == dict.fromkeys(ALL, True)
    assert result["pass"] is True
    assert result["recovery_margin"] == 0.05
    decision = runs_root / "pilot_lr" / "lr_decision.json"
    assert (
        result["decision_sha256"] == hashlib.sha256(decision.read_bytes()).hexdigest()
    )
    h1 = result["checks"]["h1"]
    assert h1["values"]["ntp_minus_tst"] == pytest.approx(0.10)
    assert h1["threshold"]["noise_floor"] == pytest.approx(0.02)
    assert h1["threshold"]["noise_floor_lr"] == FLOOR_LR
    roles = {i["role"]: Path(i["run"]).name for i in result["inputs"]}
    assert roles["ntp_s1"] == f"ntp-lr{FLOOR_LR}-s1"
    assert roles["ntp_s0_floor"] == roles["ntp_s0"] == f"ntp-lr{NTP_LR}-s0"
    names = {Path(i["run"]).name for i in result["inputs"]}
    assert names == {
        f"ntp-lr{NTP_LR}-s0",
        f"tst-lr{GROUPED_LR}-s0",
        f"ntp-lr{FLOOR_LR}-s1",
        "random_exact-s0",
        "span_entropy-s0",
        "span_shuffled-s0",
    }
    assert all(len(i["config_hash"]) == 64 for i in result["inputs"])
    partition = result["checks"]["partition_diagnostics"]["values"]
    assert partition["num_blocks"] == 262144 and len(partition["report_sha256"]) == 64


def test_h1_fail_within_floor(tmp_path):
    curve = (3.50, 3.24, 3.10, 2.99)
    runs_root, data_root = make_gate_dirs(tmp_path, tst={"curve": curve})
    assert run_gate(runs_root, data_root) == 0
    assert checks(runs_root) == {**dict.fromkeys(ALL, True), "h1": False}
    assert gate_json(runs_root)["pass"] is False


def test_h1_no_seed1(tmp_path):
    runs_root, data_root = make_gate_dirs(tmp_path, with_seed1=False)
    assert run_gate(runs_root, data_root) == 0
    h1 = gate_json(runs_root)["checks"]["h1"]
    assert h1["pass"] is False
    assert "noise floor unknown" in json.dumps(h1)


def test_nonfinite_loss(tmp_path):
    runs_root, data_root = make_gate_dirs(
        tmp_path / "a", random_exact={"loss": float("nan")}
    )
    assert run_gate(runs_root, data_root) == 0
    assert checks(runs_root)["finite"] is False
    assert "random_exact" in json.dumps(gate_json(runs_root)["checks"]["finite"])

    runs_root, data_root = make_gate_dirs(
        tmp_path / "b", span_entropy={"status": "incomplete"}
    )
    assert run_gate(runs_root, data_root) == 0
    result = checks(runs_root)
    assert result["finite"] is False and result["recovery"] is False
    assert gate_json(runs_root)["pass"] is False


@pytest.mark.parametrize("excess, ok", [(0.05 + EPS, False), (0.05 - EPS, True)])
def test_recovery_margin(tmp_path, excess, ok):
    curve = (3.50, 3.20 + excess, 3.10, 2.90)
    runs_root, data_root = make_gate_dirs(tmp_path, tst={"curve": curve})
    assert run_gate(runs_root, data_root) == 0
    recovery = gate_json(runs_root)["checks"]["recovery"]
    assert recovery["pass"] is ok
    tst = recovery["values"]["tst"]
    assert tst["target"] == 0.5 and tst["grouped_compute_fraction"] == 0.3
    assert tst["value"] == pytest.approx(excess)
    assert tst["nll_ntp_s0"] == 3.20
    assert recovery["values"]["span_entropy"]["pass"] is True


@pytest.mark.parametrize("excess, ok", [(1.015, False), (1.009, True)])
def test_accounting_compute_mismatch(tmp_path, excess, ok):
    flops = int(10**15 * excess)
    runs_root, data_root = make_gate_dirs(
        tmp_path, span_shuffled={"compute_flops": flops}
    )
    assert run_gate(runs_root, data_root) == 0
    accounting = gate_json(runs_root)["checks"]["accounting"]
    assert accounting["pass"] is ok
    ratio = accounting["values"]["compute_ratio_to_ntp_s0"]["span_shuffled"]
    assert ratio == pytest.approx(excess)


@pytest.mark.parametrize(
    "role, change, field",
    [
        (
            "tst",
            {"data": {**DATA, "train_stream_sha256": "x" * 64}},
            "train_stream_sha256",
        ),
        ("random_exact", {"gpu": "NVIDIA H100"}, "gpu_name"),
        ("span_shuffled", {"scorer": "b" * 64}, "scorer_hash"),
        ("ntp_s1", {"reference_tokens": 1000000000}, "reference_source_tokens"),
        ("span_entropy", {"counters": {"padding_positions": 3}}, "padding_positions"),
        ("tst", {"counters": {"target_tokens": 5}}, "target_tokens"),
        (
            "tst",
            {"counters": {"grouped_optimizer_steps": 0}},
            "grouped_optimizer_steps",
        ),
    ],
)
def test_accounting_identity(tmp_path, role, change, field):
    runs_root, data_root = make_gate_dirs(tmp_path, **{role: change})
    assert run_gate(runs_root, data_root) == 0
    accounting = gate_json(runs_root)["checks"]["accounting"]
    assert accounting["pass"] is False
    assert any(field in failure for failure in accounting["values"]["failures"])


@pytest.mark.parametrize(
    "report",
    [
        None,
        partition_report(scorer_hash="c" * 64),
        partition_report(gain=8.0),
        partition_report(K=128),
        partition_report(smax=16),
        partition_report(T=512),
        partition_report(gate={"pass": False}),
        partition_report(split="calibration"),
    ],
    ids=["missing", "scorer", "gain", "K", "smax", "T", "gate", "split"],
)
def test_partition_report_checks(tmp_path, report):
    runs_root, data_root = make_gate_dirs(tmp_path, report=report or False)
    assert run_gate(runs_root, data_root) == 0
    result = checks(runs_root)
    assert result["partition_diagnostics"] is False
    assert result["h1"] and result["accounting"]


def test_wrong_lr_run(tmp_path, capsys):
    runs_root, data_root = make_gate_dirs(tmp_path)
    write_run(
        runs_root / "pilot_arms" / "span_entropy-lr0.0006",
        "span_entropy",
        0,
        0.0006,
        2.8,
    )
    assert run_gate(runs_root, data_root) != 0
    assert "span_entropy-lr0.0006" in capsys.readouterr().err
    assert not (runs_root / "pilot_gate.json").exists()


def test_missing_gate_run(tmp_path, capsys):
    runs_root, data_root = make_gate_dirs(tmp_path)
    (runs_root / "pilot_arms" / "random_exact-s0" / "run_manifest.json").unlink()
    assert run_gate(runs_root, data_root) != 0
    assert "random_exact" in capsys.readouterr().err
    assert not (runs_root / "pilot_gate.json").exists()


def test_gate_dev_only(tmp_path):
    plain_root, plain_data = make_gate_dirs(tmp_path / "plain")
    leaky = {"test_records": True}
    roles = ("ntp_s0", "tst", "ntp_s1", "random_exact", "span_entropy", "span_shuffled")
    leaky_root, leaky_data = make_gate_dirs(
        tmp_path / "leaky", **dict.fromkeys(roles, leaky)
    )
    assert run_gate(plain_root, plain_data) == 0
    assert run_gate(leaky_root, leaky_data) == 0
    one, two = gate_json(plain_root), gate_json(leaky_root)
    for result in (one, two):
        result.pop("inputs")
    text_one = json.dumps(one, sort_keys=True).replace(str(tmp_path / "plain"), "R")
    text_two = json.dumps(two, sort_keys=True).replace(str(tmp_path / "leaky"), "R")
    assert text_one == text_two


def test_gate_output_deterministic(tmp_path):
    runs_root, data_root = make_gate_dirs(tmp_path)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert run_gate(runs_root, data_root, "--out", str(first)) == 0
    assert run_gate(runs_root, data_root, "--out", str(second)) == 0
    assert first.read_bytes() == second.read_bytes()


def test_recovery_margin_default(tmp_path):
    # 0.08 above NTP at the first eval after the grouped phase: within the default 0.10 nats,
    # outside a margin of 0.05.
    curve = (3.50, 3.28, 3.10, 2.90)
    runs_root, data_root = make_gate_dirs(tmp_path, tst={"curve": curve})
    assert run_gate(runs_root, data_root, margin=None) == 0
    result = gate_json(runs_root)
    assert result["recovery_margin"] == 0.10
    recovery = result["checks"]["recovery"]
    assert recovery["threshold"]["recovery_margin"] == 0.10
    assert recovery["pass"] is True
    assert run_gate(runs_root, data_root, margin="0.05") == 0
    result = gate_json(runs_root)
    assert result["recovery_margin"] == 0.05
    assert result["checks"]["recovery"]["pass"] is False


def test_recovery_margin_invalid(tmp_path):
    runs_root, data_root = make_gate_dirs(tmp_path)
    for bad in ("nan", "-0.1", "inf"):
        with pytest.raises(SystemExit) as error:
            run_gate(runs_root, data_root, margin=bad)
        assert error.value.code == 2
    assert not (runs_root / "pilot_gate.json").exists()


def test_noise_floor_at_reference_lr(tmp_path):
    # The decision gives NTP 1.2e-3; the noise floor still comes from the seed pair at 6e-4.
    runs_root, data_root = make_gate_dirs(tmp_path)
    decision = runs_root / "pilot_lr" / "lr_decision.json"
    shared = {"mode": "shared", "ntp_lr": GROUPED_LR, "grouped_lr": GROUPED_LR}
    decision.write_text(json.dumps({"decision": shared}))
    assert run_gate(runs_root, data_root) == 0
    result = gate_json(runs_root)
    h1 = result["checks"]["h1"]
    assert h1["threshold"]["noise_floor"] == pytest.approx(0.02)
    assert h1["threshold"]["noise_floor_lr"] == FLOOR_LR
    assert h1["values"]["nll_ntp_s0_floor"] == 3.00
    assert h1["values"]["nll_ntp_s0"] == 1.0
    roles = {i["role"]: Path(i["run"]).name for i in result["inputs"]}
    assert roles["ntp_s0"] == f"ntp-lr{GROUPED_LR}-s0"
    assert roles["ntp_s0_floor"] == f"ntp-lr{FLOOR_LR}-s0"


def test_seed1_in_pilot_arms_refused(tmp_path, capsys):
    runs_root, data_root = make_gate_dirs(tmp_path)
    write_run(runs_root / "pilot_arms" / "ntp-s1", "ntp", 1, NTP_LR, 3.02)
    assert run_gate(runs_root, data_root) != 0
    assert "ntp-s1" in capsys.readouterr().err
    assert not (runs_root / "pilot_gate.json").exists()


def test_seed1_without_seed0_pair(tmp_path, capsys):
    runs_root, data_root = make_gate_dirs(tmp_path)
    lr_dir = runs_root / "pilot_lr"
    write_run(lr_dir / "ntp-lr0.0024-s1", "ntp", 1, 0.0024, 3.02)
    shutil.rmtree(lr_dir / f"ntp-lr{FLOOR_LR}-s1")
    assert run_gate(runs_root, data_root) != 0
    assert "0.0024" in capsys.readouterr().err
    assert not (runs_root / "pilot_gate.json").exists()


def test_out_below_span_base_on_della(tmp_path, monkeypatch, capsys):
    runs_root, data_root = make_gate_dirs(tmp_path)
    base = (tmp_path / "base").resolve()
    base.mkdir()
    monkeypatch.setattr(pilot, "SPAN_BASE", base)
    monkeypatch.setenv("SPAN_BASE", str(base))
    assert run_gate(runs_root, data_root) != 0  # default out is below runs_root
    assert run_gate(runs_root, data_root, "--out", str(tmp_path / "g.json")) != 0
    assert str(base) in capsys.readouterr().err
    assert not (runs_root / "pilot_gate.json").exists()
    assert not (tmp_path / "g.json").exists()
    assert run_gate(runs_root, data_root, "--out", str(base / "g.json")) == 0
    assert (base / "g.json").is_file()
