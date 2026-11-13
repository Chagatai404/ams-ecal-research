"""Figures of EXP-020 (EM shower scale structure beyond the smooth envelope), drawn from the result JSON files only.

    python -m ams_ecal.multiscale_estimators.em_scaling_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ams_ecal.multiscale_estimators import em_scaling_surrogate as es

RESULT_DIR = es.RESULT_DIR
LATERAL = es.LATERAL_MM
MID = np.sqrt(LATERAL[:-1] * LATERAL[1:])  # interval mid-points for the local slopes
QI = {q: es.Q_VALUES.index(q) for q in es.Q_VALUES}


def _load(name: str) -> dict:
    return json.loads((RESULT_DIR / name).read_text(encoding="utf-8"))


def _band(ax, x, entry, row, label, color, marker="o"):
    m, lo, hi = (np.asarray(entry[k])[row] for k in ("mean", "low", "high"))
    ax.plot(x, m, marker=marker, color=color, label=label, lw=1.5, ms=4)
    ax.fill_between(x, lo, hi, color=color, alpha=0.2, lw=0)


def _panels(n: int):
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.2), sharey=True, squeeze=False)
    return fig, axes[0]


def fig_null_leakage(leak: dict, path: Path) -> None:
    """Amendment A5, the main EXP-020 figure: how much of Delta_2 the 3 mm shell-shuffle null produces by itself.

    Left: Delta_2 at the 9 mm box against ring width (real events). Right: Delta_2 against box side for real events and for an
    event with no azimuthal or branch structure (shuffled at 1.5 mm), both against the 3 mm surrogate.
    """
    rings = leak["rings_mm"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for (key, s), color in zip(leak["sets"].items(), ("C0", "C3"), strict=False):
        mean = [s[f"delta_ring{r:g}"]["q2_mean"][0] for r in rings]
        lo = [s[f"delta_ring{r:g}"]["q2_low"][0] for r in rings]
        hi = [s[f"delta_ring{r:g}"]["q2_high"][0] for r in rings]
        left.errorbar(rings, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)], marker="o", color=color, capsize=3, label=f"{key}, real")
        ref = s["delta_azimuth_free_vs_ring3"]["q2_mean"][0]
        left.plot([3.0], [ref], marker="x", ms=9, mew=2, color=color, ls="none", label=f"{key}, no-structure event vs 3 mm")
        if key == "electron_100GeV":
            for name, label, c, m in (
                ("delta_ring3", "real shower vs 3 mm surrogate", "C0", "o"),
                ("delta_azimuth_free_vs_ring3", "no-structure event vs 3 mm surrogate", "C1", "s"),
            ):
                e = s[name]
                _band(right, LATERAL, {"mean": [e["q2_mean"]], "low": [e["q2_low"]], "high": [e["q2_high"]]}, 0, label, c, marker=m)
    left.set_xlabel("ring width of the shell shuffle (mm)")
    left.set_ylabel(r"$\Delta_2$ at the 9 mm box")
    left.set_title("The null sets the size of the signal", fontsize=9, loc="left")
    left.legend(fontsize=6.5, frameon=False)
    right.axhline(0, color="k", lw=0.8)
    right.set_xscale("log")
    right.set_xlabel("lateral box side (mm)")
    right.set_title("100 GeV: about 80% of the signal appears without any structure", fontsize=9, loc="left")
    right.legend(fontsize=7, frameon=False)
    fig.suptitle("EXP-020 null leakage (Amendment A5, post hoc): structure beyond the envelope is NOT established", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_delta(sets: dict, path: Path, title: str) -> None:
    """Delta_2 = ln Z_2(real) - ln Z_2(3 mm shell-shuffle surrogate) against box side, per energy.

    About 80% of this is produced by the null itself (Amendment A5, ``fig_null_leakage``); it is not evidence of structure.
    """
    fig, axes = _panels(len(sets))
    for ax, (key, s) in zip(axes, sets.items(), strict=True):
        _band(ax, LATERAL, s["delta_primary"], QI[2.0], "real vs 3 mm surrogate (95% CI)", "C0")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvspan(LATERAL[es.TEST_SCALES[-1]], LATERAL[-1] * 1.1, color="0.9", lw=0)
        ax.set_xscale("log")
        ax.set_title(f"{key} (N={s['n_events']})", fontsize=9, loc="left")
        ax.set_xlabel("lateral box side (mm)")
    axes[0].set_ylabel(r"$\Delta_2=\ln Z_2^{\rm real}-\ln Z_2^{\rm surr}$")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_local_slopes(sets: dict, path: Path, calibration: dict | None) -> None:
    """Local D_2 between adjacent scales: real showers, the primary surrogate, and the exact-object calibration."""
    fig, axes = _panels(len(sets))
    for ax, (key, s) in zip(axes, sets.items(), strict=True):
        _band(ax, MID, s["local_dimension_real"], QI[2.0], "real shower", "C3")
        _band(ax, MID, s["local_dimension_surrogate"], QI[2.0], "same-envelope surrogate", "C0", marker="s")
        if calibration:
            ax.plot(MID, calibration["cylinder_r36mm_D3"]["mean_local_dimension_q2"], "k--", lw=1, label="exact D=3 cylinder r=36 mm")
        ax.set_xscale("log")
        ax.set_title(key, fontsize=9, loc="left")
        ax.set_xlabel("box side (mm)")
    axes[0].set_ylabel(r"local $D_2$")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_readout(sets: dict, path: Path) -> None:
    """Per-view readout geometry: real minus the projected surrogate."""
    side = 9.0 * np.array(es.READOUT_BOX_CELLS)
    fig, axes = _panels(len(sets))
    for ax, (key, s) in zip(axes, sets.items(), strict=True):
        for v, color in (("x", "C0"), ("y", "C1")):
            if f"view_{v}_real_minus_surr" in s:
                _band(ax, side, s[f"view_{v}_real_minus_surr"], QI[2.0], f"{v}-measuring view", color)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(key, fontsize=9, loc="left")
        ax.set_xlabel("box along measured coordinate (mm)")
    axes[0].set_ylabel(r"$\Delta_2$ at readout geometry")
    fig.suptitle("Projected all-material Delta_2 per view: inherits the same null leakage (Amendment A5); not a survival test", fontsize=9, x=0.01, ha="left")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_controls(rung1: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(LATERAL, rung1["c_smooth"]["mean_delta2_by_scale"], "k-o", ms=3, label="C-smooth (null)")
    for (k, c), color in zip(rung1["c_cluster"].items(), ("C0", "C1", "C2"), strict=False):
        ax.plot(LATERAL, c["mean_delta2_by_scale"], "-o", color=color, ms=3, label=f"C-cluster {k} (detected {c['detected_rate']:.2f})")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("lateral box side (mm)")
    ax.set_ylabel(r"mean $\Delta_2$")
    ax.set_title(
        f"controls: false-positive rate {rung1['c_smooth']['detected_rate']:.3f}; the planted clustering was barely realised "
        "(contrast 1.00-1.16), so the cluster rows are not a power test",
        fontsize=7,
        loc="left",
    )
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cal_path = RESULT_DIR / "exp020_rung0b_plateau_calibration.json"
    calibration = _load(cal_path.name)["plateau_calibration"] if cal_path.is_file() else None
    if (RESULT_DIR / "exp020_null_leakage.json").is_file():
        fig_null_leakage(_load("exp020_null_leakage.json"), RESULT_DIR / "exp020_fig_null_leakage.png")
    if (RESULT_DIR / "exp020_rung1.json").is_file():
        fig_controls(_load("exp020_rung1.json"), RESULT_DIR / "exp020_fig_controls.png")
    for rung in ("rung2", "rung3"):
        if not (RESULT_DIR / f"exp020_{rung}.json").is_file():
            continue
        sets = _load(f"exp020_{rung}.json")["sets"]
        fig_delta(sets, RESULT_DIR / f"exp020_fig_delta2_{rung}.png", "Delta_2 against the 3 mm shell shuffle: about 80% is null leakage (Amendment A5), not structure")
        fig_local_slopes(sets, RESULT_DIR / f"exp020_fig_local_slopes_{rung}.png", calibration)
        fig_readout(sets, RESULT_DIR / f"exp020_fig_readout_{rung}.png")
    print("figures in", RESULT_DIR)


if __name__ == "__main__":
    main()
