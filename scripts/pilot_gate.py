"""H1 gate of the pilot runs (SPAN.md section 9 run plan, step 2).

    pilot_gate.py --runs-root DIR --data-root DIR [--recovery-margin NATS] [--out PATH]

Reads RUNS_ROOT/pilot_lr/lr_decision.json, the gate runs (pilot_lr: ntp and tst seed 0 at the
decision LRs, and ntp seed 1 with ntp seed 0 at the same LR for the noise floor; pilot_arms:
random_exact, span_entropy, span_shuffled seed 0), and
DATA_ROOT/reports/partition_diagnostics_train.json. Only dev eval records are read. Writes PATH
(default RUNS_ROOT/pilot_gate.json) with PASS/FAIL per check: h1, finite, recovery, accounting,
partition_diagnostics. --recovery-margin is the largest dev nll excess over NTP seed 0 at the
first eval after the grouped phase; its default (SPAN.md section 9 run plan) was chosen before
any pilot data, and the value used is recorded. With SPAN_BASE set (Della), PATH must be below
SPAN_BASE. Exits 0 whether the gate passes or fails, and nonzero only for unreadable or
inconsistent inputs or a refused PATH, without writing PATH.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from span.analysis.pilot import check_out_path, gate, gate_runs, load_runs
from span.data.manifests import sha256_file
from span.training.manifest import write_json_atomic

REPORT = "reports/partition_diagnostics_train.json"
RECOVERY_MARGIN = 0.10  # nats; a stability check fixed before pilot data


def _margin(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--recovery-margin",
        type=_margin,
        default=RECOVERY_MARGIN,
        metavar="NATS",
        help=f"default {RECOVERY_MARGIN}",
    )
    parser.add_argument("--out", type=Path, help="default RUNS_ROOT/pilot_gate.json")
    args = parser.parse_args(argv)
    decision_path = args.runs_root / "pilot_lr" / "lr_decision.json"
    report_path = args.data_root / REPORT
    try:
        out = check_out_path(args.out or args.runs_root / "pilot_gate.json")
        if not decision_path.is_file():
            raise ValueError(
                f"{decision_path} does not exist; run scripts/select_lr.py"
            )
        decision = json.loads(decision_path.read_text())["decision"]
        runs = gate_runs(
            load_runs([args.runs_root / "pilot_lr"]),
            load_runs([args.runs_root / "pilot_arms"]),
            decision,
        )
        report = None
        report_sha = None
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            report_sha = sha256_file(report_path)
        result = gate(
            runs,
            decision,
            report,
            args.recovery_margin,
            partition_report_sha256=report_sha,
        )
    except (ValueError, KeyError) as error:
        print(f"pilot_gate: {error}", file=sys.stderr)
        return 1
    result["inputs"] = [
        {"role": role, "run": run.path, "config_hash": run.config_hash}
        for role, run in runs.items()
    ]
    result["decision_sha256"] = sha256_file(decision_path)
    write_json_atomic(out, result)
    for name, check in result["checks"].items():
        print(f"{name}: {'PASS' if check['pass'] else 'FAIL'}")
    print(f"gate: {'PASS' if result['pass'] else 'FAIL'}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
