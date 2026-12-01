import csv
import json

import pytest

from span.analysis.aggregate import collect_runs, main, table


def manifest(arm, seed, status, flops, nll=None):
    return {
        "schema_version": 1,
        "status": status,
        "resolved_config": {"arm": arm, "seed": seed},
        "config_hash": f"hash-{arm}-{seed}",
        "seed": seed,
        "git": {"commit": "c0ffee", "dirty": False},
        "checkpoint": {
            "file": "checkpoint.pt",
            "sha256": f"ck-{arm}-{seed}",
            "step": 7,
        },
        "counters": {
            "compute_flops": flops,
            "source_tokens": 10 * flops,
            "unique_source_tokens": 9 * flops,
            "optimizer_steps": flops // 2,
            "wall_time_s": 1.5 * flops,
            "scorer_one_time_seconds": 0.25,
            "scorer_amortized_seconds": 0.125,
        },
    }


def eval_result(nll, checkpoint="ck-ntp-0", step=7):
    stats = {
        "nll": nll,
        "perplexity": 2.0 * nll,
        "bits_per_byte": nll / 2,
        "nll_ci": [nll - 0.1, nll + 0.1],
        "bits_per_byte_ci": [nll / 2 - 0.05, nll / 2 + 0.05],
    }
    return {
        "split": "test",
        "step": step,
        "checkpoint_sha256": checkpoint,
        "filtered": stats,
        "unfiltered": {**stats, "nll": nll + 1},
    }


def write_run(runs, name, data, evals=None):
    run = runs / name
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text(json.dumps(data))
    for split, result in (evals or {}).items():
        (run / f"eval_{split}.json").write_text(json.dumps(result))
    return run


def test_aggregate_table(tmp_path):
    runs = tmp_path / "runs"
    write_run(
        runs, "z-ntp", manifest("ntp", 0, "complete", 100), {"test": eval_result(3.0)}
    )
    write_run(runs, "a-entropy-1", manifest("span_entropy", 1, "incomplete", 40))
    write_run(
        runs,
        "nested/b-entropy-0",
        manifest("span_entropy", 0, "complete", 90),
        {
            "test": eval_result(2.5, "ck-span_entropy-0"),
            "dev": eval_result(2.6, "ck-span_entropy-0"),
        },
    )
    rows = table(collect_runs(runs))
    assert [(r["arm"], r["seed"], r["run"]) for r in rows] == [
        ("ntp", 0, "z-ntp"),
        ("span_entropy", 0, "nested/b-entropy-0"),
        ("span_entropy", 1, "a-entropy-1"),
    ]
    ntp, entropy0, entropy1 = rows
    assert entropy1["status"] == "incomplete"
    assert ntp["compute_flops"] == 100 and ntp["source_tokens"] == 1000
    assert ntp["unique_source_tokens"] == 900 and ntp["optimizer_steps"] == 50
    assert ntp["wall_time_s"] == 150.0 and ntp["git_commit"] == "c0ffee"
    assert ntp["scorer_one_time_seconds"] == 0.25
    assert ntp["scorer_amortized_seconds"] == 0.125
    assert ntp["test_filtered_nll"] == 3.0 and ntp["test_unfiltered_nll"] == 4.0
    assert ntp["test_filtered_nll_ci_low"] == pytest.approx(2.9)
    assert ntp["test_filtered_bits_per_byte_ci_high"] == pytest.approx(1.55)
    assert ntp["dev_filtered_nll"] is None
    assert entropy0["dev_unfiltered_perplexity"] == 5.2
    assert entropy1["test_filtered_bits_per_byte"] is None
    assert len({tuple(r) for r in rows}) == 1  # same columns in every row

    out = tmp_path / "summary"
    assert main([str(runs), "--out", str(out)]) == 0
    assert json.loads(out.with_suffix(".json").read_text()) == json.loads(
        json.dumps(rows)
    )
    with open(out.with_suffix(".tsv"), newline="") as handle:
        tsv = list(csv.DictReader(handle, delimiter="\t"))
    assert [r["run"] for r in tsv] == [r["run"] for r in rows]
    assert tsv[0]["test_filtered_nll"] == "3.0" and tsv[0]["dev_filtered_nll"] == ""


@pytest.mark.parametrize(
    "path", [("status",), ("counters", "compute_flops"), ("git", "commit")]
)
def test_aggregate_missing_field_raises(tmp_path, path):
    data = manifest("ntp", 0, "complete", 10)
    node = data
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    write_run(tmp_path / "runs", "broken", data)
    with pytest.raises(ValueError, match=f"broken.*{path[-1]}"):
        table(collect_runs(tmp_path / "runs"))


@pytest.mark.parametrize(
    "checkpoint, step", [("ck-ntp-0", 6), ("ck-older", 7), ("ck-older", 6)]
)
def test_aggregate_refuses_stale_eval(tmp_path, checkpoint, step):
    # An eval_<split>.json of an earlier checkpoint must not share a row with later counters.
    runs = tmp_path / "runs"
    write_run(
        runs,
        "resumed",
        manifest("ntp", 0, "complete", 10),
        {"test": eval_result(3.0, checkpoint, step)},
    )
    with pytest.raises(ValueError, match="resumed eval_test.json.*evaluate.py"):
        table(collect_runs(runs))
