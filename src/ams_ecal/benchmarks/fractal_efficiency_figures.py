"""Figure for EXP-023 (exploratory): sample and compute efficiency of fractal features.

Reads ``exp023_result.json`` and draws one figure with three panels:
(a) class-balanced log-loss against training events per class on the full
population, (b) the same on the hard subset, (c) feature-extraction time per
event. Only the stored result file is read; nothing is recomputed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULT_DIR = Path("results/realistic_regime/exp023_efficiency")
RESULT_PATH = RESULT_DIR / "exp023_result.json"
FIGURE_PATH = RESULT_DIR / "exp023_fig_efficiency.png"

# (curve key, legend label, colour, marker)
ARMS = [
    ("F|hgb", "F (fractal)", "#d55e00", "o"),
    ("C|hgb", "C (conventional)", "#0072b2", "s"),
    ("C+F|hgb", "C+F", "#009e73", "^"),
    ("B0+|hgb", "B0+", "#cc79a7", "D"),
    ("CNN|cnn", "CNN", "#555555", "v"),
]
FOOTNOTE = "20 repeats; optimistic bootstrap intervals not shown"


def _plot_curves(ax, curves: dict, title: str) -> None:
    sizes_int = sorted(int(n) for n in curves[ARMS[0][0]])
    for key, label, colour, marker in ARMS:
        by_n = curves[key]
        sizes = sorted(by_n, key=int)
        ax.plot(
            [int(n) for n in sizes],
            [by_n[n]["log_loss"] for n in sizes],
            color=colour,
            marker=marker,
            markersize=5,
            linewidth=1.6,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xticks(sizes_int)
    ax.set_xticklabels([str(n) for n in sizes_int])
    ax.minorticks_off()
    ax.set_xlabel("Training events per class")
    ax.set_yscale("log")  # the CNN's small-n loss would otherwise flatten the tabular arms being compared
    ax.set_ylabel("Class-balanced log-loss (lower is better, log scale)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax.text(
        0.5,
        -0.24,
        FOOTNOTE,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        style="italic",
    )


def _plot_extraction(ax, seconds: dict) -> None:
    entries = [
        ("F", "F", "#d55e00"),
        ("C", "C", "#0072b2"),
        ("B0+", "B0+", "#cc79a7"),
        ("CNN_image_prep", "CNN\nimage prep", "#555555"),
    ]
    values = [seconds[key] * 1e3 for key, _, _ in entries]
    positions = range(len(entries))
    ax.bar(positions, values, color=[c for _, _, c in entries], width=0.6)
    ax.set_yscale("log")
    ax.set_xticks(list(positions))
    ax.set_xticklabels([label for _, label, _ in entries])
    for pos, value in zip(positions, values, strict=True):
        ax.text(
            pos, value * 1.25, f"{value:.3g}", ha="center", va="bottom", fontsize=8.5
        )
    ax.set_ylim(min(values) / 3, max(values) * 8)
    ax.set_xlabel("Feature set")
    ax.set_ylabel("Extraction time per event (ms, log scale)")
    ax.set_title("(c) Feature extraction cost", fontsize=11)
    ax.grid(True, axis="y", which="major", alpha=0.25)


def main() -> None:
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    _plot_curves(axes[0], result["full"]["curves"], "(a) Full population")
    _plot_curves(axes[1], result["hard"]["curves"], "(b) Hard subset")
    _plot_extraction(axes[2], result["extraction_seconds_per_event"])
    fig.suptitle(
        "EXP-023 (EXPLORATORY): fractal features alone are not more sample- or compute-efficient",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.25, wspace=0.28)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(FIGURE_PATH)


if __name__ == "__main__":
    main()
