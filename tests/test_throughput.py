"""scripts/throughput.py on CPU with tiny configs (smoke only; no number here is a GPU result)."""

import json
import math

import pytest
import torch
import yaml
from conftest import root_config_dict
from test_cli_e2e import load_script

from span.training.trainer import Trainer

ARMS = ("ntp", "tst", "span_entropy")


@pytest.fixture
def configs(scored_root, tmp_path):
    paths = []
    for arm in ARMS:
        content = root_config_dict(scored_root, arm)
        del content["data"]["root"]
        path = tmp_path / f"{arm}.yaml"
        path.write_text(yaml.safe_dump(content))
        paths.append(path)
    return paths


def run(configs, root, out, *extra) -> int:
    argv = []
    for path in configs:
        argv += ["--config", str(path)]
    argv += ["--root", str(root), "--out", str(out), *extra]
    return load_script("throughput").main(argv)


def test_throughput_cpu_smoke(configs, scored_root, tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    out = tmp_path / "reports" / "throughput.json"
    code = run(
        configs,
        scored_root,
        out,
        "--microbatches",
        "1",
        "2",
        "--warmup",
        "1",
        "--repeats",
        "2",
        "--allow-local",
    )
    assert code == 0
    result = json.loads(out.read_text())
    assert result["device"] == "cpu" and result["gpu_name"] is None
    assert result["warmup"] == 1 and result["repeats"] == 2
    rows = {(r["arm"], r["microbatch"]): r for r in result["results"]}
    assert set(rows) == {(arm, m) for arm in ARMS for m in (1, 2)}
    for (arm, _), row in rows.items():
        assert row["status"] == "ok"
        assert row["phase"] == ("singleton" if arm == "ntp" else "grouped")
        for key in ("source_tokens_per_s", "executed_positions_per_s"):
            assert math.isfinite(row[key]) and row[key] > 0
        assert len(row["step_seconds"]["times"]) == 2
        assert row["step_seconds"]["mean"] > 0
        assert row["peak_memory_allocated"] is None
        assert row["peak_memory_reserved"] is None
        mean = row["step_seconds"]["mean"]
        assert row["source_tokens_per_s"] == pytest.approx(
            row["update_source_tokens"] / mean
        )
        assert row["executed_positions_per_s"] == pytest.approx(
            row["update_executed_positions"] / mean
        )
    assert result["largest_fitting"] == dict.fromkeys(ARMS, 2)
    assert result["recommended_ntp_blocks_per_microbatch"] == 2
    assert result["blocks_per_update"] == dict.fromkeys(ARMS, 2)
    assert set(result["config_hashes"]) == set(ARMS)
    assert not any("estimate" in key for key in json.dumps(result).split('"'))
    # Trainer output goes to a temporary folder under TMPDIR, which is removed.
    assert list((tmp_path / "tmp").iterdir()) == []


def test_throughput_oom_recorded(configs, scored_root, tmp_path, monkeypatch):
    original = Trainer.step

    def step(self):
        if self.cfg.training.ntp_blocks_per_microbatch > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return original(self)

    monkeypatch.setattr(Trainer, "step", step)
    out = tmp_path / "t.json"
    code = run(
        configs[:2],
        scored_root,
        out,
        "--microbatches",
        "1",
        "2",
        "--warmup",
        "0",
        "--repeats",
        "1",
        "--allow-local",
    )
    assert code == 0
    result = json.loads(out.read_text())
    rows = {(r["arm"], r["microbatch"]): r for r in result["results"]}
    for arm in ("ntp", "tst"):
        assert rows[(arm, 1)]["status"] == "ok"
        assert rows[(arm, 2)]["status"] == "oom"
        assert rows[(arm, 2)]["source_tokens_per_s"] is None
    assert result["largest_fitting"] == {"ntp": 1, "tst": 1}
    assert result["recommended_ntp_blocks_per_microbatch"] == 1


def test_throughput_bad_microbatch(configs, scored_root, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        run(
            configs,
            scored_root,
            tmp_path / "t.json",
            "--microbatches",
            "3",
            "--allow-local",
        )
    assert error.value.code == 2
    assert "3" in capsys.readouterr().err
    assert not (tmp_path / "t.json").exists()


def test_throughput_refuses_data_root_set(configs, scored_root, tmp_path):
    with pytest.raises(SystemExit):
        run(
            configs,
            scored_root,
            tmp_path / "t.json",
            "--microbatches",
            "1",
            "--set",
            "data.root=/elsewhere",
            "--allow-local",
        )


def test_throughput_login_guard(configs, scored_root, tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURMD_NODENAME", raising=False)
    with pytest.raises(SystemExit) as error:
        run(configs, scored_root, tmp_path / "t.json", "--microbatches", "1")
    assert error.value.code == 2
    assert not (tmp_path / "t.json").exists()
