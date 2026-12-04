"""Draw the README figures from the committed dev results tables.

Reads results/main_dev/runs.csv, evals.csv and paired.csv, which span.analysis.main_dev
generates from the per-run snapshot. Every value is a final or in-run dev NLL of the 15 core
main runs (five arms, seeds 0, 1, 2) on the filtered dev stream, in nats per target token.

Writes three PNGs into results/figures/:
- final_dev_nll.png: each run's final dev NLL by arm, with the arm mean.
- dev_nll_curves.png: mean dev NLL across seeds at the in-run evals after the grouped phase.
- paired_differences.png: Span-entropy minus each comparator within seed, with the paired t 95%
  interval from paired.csv.

Run: uv run --locked --group plots python scripts/plot_results.py
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "main_dev"
OUT = ROOT / "results" / "figures"

ARMS = ["ntp", "tst", "random_exact", "span_entropy", "span_shuffled"]
LABELS = {
    "ntp": "NTP",
    "tst": "TST-4",
    "random_exact": "Random-exact",
    "span_entropy": "Span-entropy",
    "span_shuffled": "Span-shuffled",
}
# Google GM2 600 tones (yellow 900 for contrast on white); NTP, the reference, is grey.
COLORS = {
    "ntp": "#80868B",
    "tst": "#1A73E8",
    "random_exact": "#1E8E3E",
    "span_entropy": "#D93025",
    "span_shuffled": "#E37400",
}
INK, TICK, GRID, AXIS = "#202124", "#3C4043", "#E8EAED", "#5F6368"
WIDTH_IN = 4.4  # 1,600 px at 364 dpi
DPI = 1600 / WIDTH_IN
# The first in-run eval (compute fraction 0.25) falls inside the grouped phase (the first 30%
# of compute), where grouped arms score 6.4 to 6.8 nats; the curves start after the switch.
FIRST_EVAL_SHOWN = 2


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "TeX Gyre Termes",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelsize": 8,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.4,
            "svg.hashsalt": "span",
        }
    )


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out / f"{stem}.png", dpi=DPI, facecolor="white", metadata={"Software": None}
    )
    plt.close(fig)


def final_dev_nll(out: Path) -> None:
    final = defaultdict(list)
    for row in read("runs.csv"):
        final[row["arm"]].append(float(row["final_filtered_nll"]))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.2))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.9, bottom=0.12)
    for i, arm in enumerate(ARMS):
        values = final[arm]
        mean = sum(values) / len(values)
        ax.scatter(
            [i] * len(values), values, s=16, color=COLORS[arm], alpha=0.55, linewidths=0
        )
        ax.hlines(mean, i - 0.22, i + 0.22, color=COLORS[arm], linewidth=1.6)
    ax.set_xticks(range(len(ARMS)), [LABELS[a] for a in ARMS])
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_ylim(3.19, 3.245)
    ax.set_yticks([3.19, 3.20, 3.21, 3.22, 3.23, 3.24])
    ax.set_title("Final dev NLL (nats/token)", loc="left", fontsize=8, pad=6)
    save(fig, out, "final_dev_nll")


def dev_nll_curves(out: Path) -> None:
    points = defaultdict(list)
    for row in read("evals.csv"):
        if int(row["eval"]) >= FIRST_EVAL_SHOWN:
            points[(row["arm"], int(row["eval"]))].append(
                (float(row["compute_fraction"]), float(row["filtered_nll"]))
            )
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.7))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.74, bottom=0.15)
    for arm in ARMS:
        evals = sorted(e for a, e in points if a == arm)
        xs = [
            sum(x for x, _ in points[(arm, e)]) / len(points[(arm, e)]) for e in evals
        ]
        ys = [
            sum(y for _, y in points[(arm, e)]) / len(points[(arm, e)]) for e in evals
        ]
        ax.plot(
            xs,
            ys,
            color=COLORS[arm],
            alpha=0.85,
            marker="o",
            markersize=2.8,
            label=LABELS[arm],
        )
    ax.set_xticks([0.5, 0.75, 1.0], ["0.50", "0.75", "1.00"])
    ax.set_xlim(0.47, 1.03)
    ax.set_xlabel("Fraction of the training compute budget")
    ax.set_ylim(3.18, 3.47)
    ax.set_yticks([3.2, 3.25, 3.3, 3.35, 3.4, 3.45])
    ax.set_title("Dev NLL (nats/token)", loc="left", fontsize=8, pad=6)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.09),
        ncol=3,
        handlelength=1.4,
        columnspacing=1.0,
        borderaxespad=0,
    )
    save(fig, out, "dev_nll_curves")


def paired_differences(out: Path) -> None:
    rows = [
        r
        for r in read("paired.csv")
        if r["role"] == "family" and r["stream"] == "filtered"
    ]
    rows.sort(key=lambda r: ARMS.index(r["comparator"]))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 1.85))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.97, bottom=0.21)
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        color = COLORS[row["comparator"]]
        seeds = [float(row[f"d_s{s}"]) for s in range(3)]
        ax.hlines(
            y, float(row["t95_low"]), float(row["t95_high"]), color=color, linewidth=1.2
        )
        ax.scatter(
            seeds, [y] * 3, s=16, color=color, alpha=0.55, linewidths=0, zorder=3
        )
        ax.vlines(
            float(row["mean"]), y - 0.18, y + 0.18, color=color, linewidth=1.6, zorder=4
        )
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.set_yticks(
        range(len(rows)), [f"vs {LABELS[r['comparator']]}" for r in reversed(rows)]
    )
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.03, 0.022)
    ax.set_xticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02])
    ax.set_xlabel("Span-entropy minus comparator, final dev NLL (nats/token)")
    ax.spines["bottom"].set_visible(False)
    save(fig, out, "paired_differences")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output folder")
    args = parser.parse_args()
    apply_style()
    final_dev_nll(args.out)
    dev_nll_curves(args.out)
    paired_differences(args.out)


if __name__ == "__main__":
    main()
