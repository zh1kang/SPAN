"""Collect run manifests into one table: python -m span.analysis.aggregate RUNS_DIR --out PATH.

Writes PATH.tsv and PATH.json. Values are copied unchanged from run_manifest.json and
eval_<split>.json; a missing manifest field raises, and so does an eval_<split>.json of a
checkpoint other than the manifest's (the run trained on after it was evaluated). Evaluation
columns are empty for a split that evaluate.py has not run. scorer_one_time_seconds is the cost
of the one scorer fit that every score-arm run shares, so it repeats in each of their rows; do
not sum it across runs.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

MANIFEST_NAME = "run_manifest.json"
SPLITS = ("dev", "test")
STREAMS = ("filtered", "unfiltered")
COUNTERS = (
    "compute_flops",
    "source_tokens",
    "unique_source_tokens",
    "optimizer_steps",
    "wall_time_s",
    "scorer_one_time_seconds",
    "scorer_amortized_seconds",
)
METRICS = ("nll", "perplexity", "bits_per_byte")
INTERVALS = ("nll_ci", "bits_per_byte_ci")


def collect_runs(runs_dir) -> list[dict]:
    """Every run_manifest.json under runs_dir with its eval_<split>.json results."""
    runs_dir = Path(runs_dir)
    runs = []
    for path in sorted(runs_dir.rglob(MANIFEST_NAME)):
        run = path.parent
        runs.append(
            {
                "run": run.relative_to(runs_dir).as_posix(),
                "manifest": json.loads(path.read_text()),
                "evals": {
                    split: json.loads((run / f"eval_{split}.json").read_text())
                    for split in SPLITS
                    if (run / f"eval_{split}.json").exists()
                },
            }
        )
    return runs


def _field(data: dict, path: tuple[str, ...], where: str):
    node = data
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise ValueError(f"{where}: missing field {'.'.join(path)}")
        node = node[key]
    return node


def _row(run: dict) -> dict:
    name, manifest = run["run"], run["manifest"]

    def field(*path):
        return _field(manifest, path, f"run {name} {MANIFEST_NAME}")

    row = {
        "run": name,
        "arm": field("resolved_config", "arm"),
        "seed": field("seed"),
        "status": field("status"),
        "config_hash": field("config_hash"),
        "git_commit": field("git", "commit"),
    }
    row |= {counter: field("counters", counter) for counter in COUNTERS}
    checkpoint = (field("checkpoint", "sha256"), field("checkpoint", "step"))
    for split in SPLITS:
        result = run["evals"].get(split)
        where = f"run {name} eval_{split}.json"
        if result is not None:
            evaluated = (
                _field(result, ("checkpoint_sha256",), where),
                _field(result, ("step",), where),
            )
            if evaluated != checkpoint:
                raise ValueError(
                    f"{where}: evaluated checkpoint {evaluated[0]} at step {evaluated[1]}, "
                    f"but the manifest's checkpoint is {checkpoint[0]} at step "
                    f"{checkpoint[1]}; run evaluate.py again"
                )
        for stream in STREAMS:
            prefix = f"{split}_{stream}_"
            for metric in METRICS:
                row[prefix + metric] = (
                    None if result is None else _field(result, (stream, metric), where)
                )
            for interval in INTERVALS:
                low, high = (
                    (None, None)
                    if result is None
                    else _field(result, (stream, interval), where)
                )
                row[f"{prefix}{interval}_low"] = low
                row[f"{prefix}{interval}_high"] = high
    return row


def table(runs: list[dict]) -> list[dict]:
    """One row per run, sorted by (arm, seed, run)."""
    rows = [_row(run) for run in runs]
    return sorted(rows, key=lambda r: (r["arm"], r["seed"], r["run"]))


def write_table(rows: list[dict], out) -> tuple[Path, Path]:
    out = Path(out)
    tsv, js = out.with_suffix(".tsv"), out.with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(rows, indent=1) + "\n")
    columns = list(rows[0]) if rows else []
    with open(tsv, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row[c] is None else row[c] for c in columns])
    return tsv, js


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="output path; .tsv and .json are written",
    )
    args = parser.parse_args(argv)
    rows = table(collect_runs(args.runs_dir))
    for path in write_table(rows, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
