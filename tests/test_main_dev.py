import copy
import csv
import json
import math
import shutil

import pytest

from span.analysis.main_dev import (
    ARMS,
    REPORT,
    RESULTS_DIR,
    SEEDS,
    T975_DF2,
    build,
    holm,
    load_inputs,
    main,
    paired_t_interval,
    run_records,
    sample_sd,
    sign_flip_p,
)


@pytest.fixture(scope="module")
def package():
    return load_inputs(RESULTS_DIR)


@pytest.fixture()
def copied(tmp_path):
    """A copy of the results package and report that a test may change."""
    results = tmp_path / "main_dev"
    shutil.copytree(RESULTS_DIR, results)
    report = tmp_path / "README.md"
    shutil.copy(REPORT, report)
    return results, report


def test_sign_flip_same_sign_gives_smallest_p():
    assert sign_flip_p([0.3, 0.1, 0.2]) == 0.25
    assert sign_flip_p([-0.3, -0.1, -0.2]) == 0.25


def test_sign_flip_counts_ties():
    assert sign_flip_p([1.0, -1.0, 0.0]) == 1.0
    # Flipping the zero leaves the vector unchanged, so |sum| = 2 occurs in 4 of 8 vectors.
    assert sign_flip_p([1.0, 1.0, 0.0]) == 0.5
    # Observed |sum| = 5; the signed sums +-1 +-2 +-4 reach |sum| >= 5 in 4 of 8 vectors.
    assert sign_flip_p([-1.0, 2.0, 4.0]) == 0.5


def test_holm_hand_example_and_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.25] * 8) == [1.0] * 8
    adjusted = holm([0.2, 0.01, 0.5, 0.02])
    ordered = [adjusted[i] for i in (1, 3, 0, 2)]
    assert ordered == sorted(ordered)


def test_t_quantile_and_interval():
    assert T975_DF2 == pytest.approx(4.303, abs=5e-4)
    assert sample_sd([1.0, 2.0, 3.0]) == 1.0
    low, high = paired_t_interval([1.0, 2.0, 3.0])
    half = T975_DF2 / math.sqrt(3)
    assert (low, high) == pytest.approx((2 - half, 2 + half))
    with pytest.raises(ValueError):
        paired_t_interval([1.0, 2.0])


def test_run_records_cover_all_arms_and_seeds(package):
    _, snapshot = package
    records = run_records(snapshot)
    assert len(records) == 15
    assert {(r["arm"], r["seed"]) for r in records} == {
        (a, s) for a in ARMS for s in SEEDS
    }
    assert all(len(r["evals"]) == 4 for r in records)
    assert all(r["standalone_eval_splits"] == [] for r in records)


@pytest.mark.parametrize("change", ["missing", "extra", "incomplete", "evals", "seed"])
def test_run_records_refuse_bad_snapshots(package, change):
    snapshot = copy.deepcopy(package[1])
    if change == "missing":
        del snapshot["tst-s1"]
    elif change == "extra":
        snapshot["tst-s3"] = snapshot["tst-s0"]
    elif change == "incomplete":
        snapshot["ntp-s2"]["status"] = "incomplete"
    elif change == "evals":
        snapshot["span_entropy-s0"]["evals"].pop()
    else:
        snapshot["random_exact-s1"]["seed"] = 0
    with pytest.raises(ValueError):
        run_records(snapshot)


def test_regenerated_values_match_independent_audit(package):
    tables = build(*package)
    means = {(r["arm"], r["stream"]): r["mean"] for r in tables["arms"]}
    # Filtered means and Span-entropy - TST-4 per-seed values as printed by the method audit.
    audit = {
        "ntp": 3.23545685,
        "tst": 3.19723670,
        "random_exact": 3.20381297,
        "span_entropy": 3.20970854,
        "span_shuffled": 3.21155884,
    }
    for arm, value in audit.items():
        assert means[arm, "filtered"] == pytest.approx(value, abs=5e-9)
    row = next(
        r
        for r in tables["paired"]
        if (r["arm"], r["comparator"], r["stream"])
        == ("span_entropy", "tst", "filtered")
    )
    assert [row[f"d_s{s}"] for s in SEEDS] == pytest.approx(
        [0.01525540, 0.01184367, 0.01031644], abs=5e-9
    )
    assert row["sd"] == pytest.approx(0.00252869, abs=5e-9)
    family = [r for r in tables["paired"] if r["role"] == "family"]
    assert len(family) == 8
    assert all(r["holm_p"] == 1.0 for r in family)
    assert all(
        r["sign_flip_p"] is None for r in tables["paired"] if r["role"] != "family"
    )
    total = tables["costs"][-1]
    assert round(total["job_gpu_hours"], 2) == 22.71
    assert round(total["train_step_gpu_hours"], 2) == 21.62
    assert all(c["passed"] == c["runs"] == 15 for c in tables["checks"])


def test_committed_outputs_are_current():
    assert main(["--check"]) == 0


def test_csv_rows_have_header_width():
    for name in ("runs", "evals", "arms", "paired", "costs"):
        with open(RESULTS_DIR / f"{name}.csv", newline="") as handle:
            rows = list(csv.reader(handle))
        assert len({len(row) for row in rows}) == 1, name
    with open(RESULTS_DIR / "runs.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 15


def test_check_detects_stale_file_and_write_restores_it(copied):
    results, report = copied
    args = ["--results-dir", str(results), "--report", str(report)]
    original = (results / "paired.csv").read_text()
    (results / "paired.csv").write_text(original.replace("0.25", "0.05", 1))
    assert main([*args, "--check"]) == 1
    assert main(args) == 0
    assert (results / "paired.csv").read_text() == original
    assert main([*args, "--check"]) == 0


def test_snapshot_hash_mismatch_is_refused(copied):
    results, report = copied
    snapshot = results / "source" / "verify_main.json"
    data = json.loads(snapshot.read_text())
    data["tst-s0"]["evals"][-1][2] += 0.01
    snapshot.write_text(json.dumps(data))
    assert (
        main(["--results-dir", str(results), "--report", str(report), "--check"]) == 1
    )
    with pytest.raises(ValueError, match="sha256"):
        load_inputs(results)
