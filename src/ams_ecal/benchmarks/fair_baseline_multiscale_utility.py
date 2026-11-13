"""EXP-021: do multiscale readout features add information beyond per-layer lateral variables? (fair-baseline utility test)

Protocol: the EXP-021 draft, approved by the researcher on 2026-11-13 ("We should also address that, yes"), in reply to a review
finding that "B2 versus B0" (EXP-018/EXP-019) cannot show multiscale value, because the 24 conventional variables (B0) have no
per-layer lateral information: any per-layer feature adds something B0 lacks, whether or not it is "multiscale".

Feature sets, all on the fibre readout grid, with the x-measuring and y-measuring layers (and the front/back depth halves) kept
separate throughout:
- B0        the 24 EXP-018/EXP-019 conventional variables (unchanged, `incremental_multiscale_classifier.conventional_matrix`).
- B0+       B0, plus per (view, depth-half) energy-weighted layer RMS width and 3-cell core fraction (8 columns): the FAIR
            baseline, with per-layer lateral information but no multiscale structure.
- B1        B0+, plus per (view, depth-half) concentration C(s*) at ONE scale (4 columns). s* in {9, 18, 36, 72 mm} is chosen on
            a held-out calibration half of the hard subset (never the half used for the primary comparison), as the project
            already does for other thresholds (OPEN_DECISIONS.md: "choose the threshold on a separate calibration sample").
- B2        B0+, plus concentration C(s) at all four scales (16 columns): the multiscale set.
- B2-perm   B0+, plus the 16 B2 columns permuted across events (negative control).

Primary family (Holm via a widened 97.5% interval, 2 comparisons): B2 - B0+, B2 - B1. Secondary (descriptive): B0+ - B0.
Population: the SAME EXP-019 fresh powered hard subset (`powered_incremental_classifier`), split in half for calibration and
for the primary comparison (see above); this halves N relative to EXP-019 and is disclosed.

    PYTHONPATH=src python -m ams_ecal.benchmarks.fair_baseline_multiscale_utility --out results/realistic_regime/exp021_fair_baseline
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from ams_ecal.benchmarks import incremental_multiscale_classifier as imc
from ams_ecal.benchmarks import powered_incremental_classifier as pic
from ams_ecal.multiscale_estimators import realistic_regime_analysis as rra

EXPLORATORY_LABEL = "EXPLORATORY / DEVELOPMENT; the hard subset was already examined in EXP-018/EXP-019; not confirmatory"
DELTA_MIN = 0.010
PRIMARY_CONFIDENCE = 0.975  # Holm/Bonferroni for the 2-test primary family (B2-B0+, B2-B1), overall alpha = 0.05
LAYERS = 18
FRONT, BACK = slice(0, 9), slice(9, 18)
HALVES = (("front", FRONT), ("back", BACK))
SCALE_CELLS = {9: 1, 18: 2, 36: 4, 72: 8}  # cell pitch 9 mm; box side k cells
CALIBRATION_FOLDS = 5
B2_EXTRA_NAMES = [f"{v}_{h}_conc{s}" for s in SCALE_CELLS for v in ("x", "y") for h in ("front", "back")]
B0_PLUS_NAMES = [f"{v}_{h}_{t}" for v in ("x", "y") for h in ("front", "back") for t in ("width", "core")]


# --- per-layer features, computed once on the full 18 x 72 grid -------------------------------------------------------------


def per_layer_width_and_core(grids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(n, 18)`` RMS width (cells) and 3-cell core fraction, per layer.

    Same definitions as `multiscale_test.conventional_features`, kept per layer instead of aggregated over all 18.
    """
    grids = np.asarray(grids, dtype=float)
    n, layers, cells = grids.shape
    layer_e = grids.sum(axis=2)
    safe_layer = np.where(layer_e > 0, layer_e, 1.0)
    idx = np.arange(cells)[None, None, :]
    centre = (grids * idx).sum(axis=2) / safe_layer
    variance = (grids * (idx - centre[..., None]) ** 2).sum(axis=2) / safe_layer
    width = np.sqrt(np.maximum(variance, 0.0))
    centre_cell = np.clip(np.rint(centre).astype(int), 1, cells - 2)
    core = np.zeros((n, layers))
    for offset in (-1, 0, 1):
        core += np.take_along_axis(grids, (centre_cell + offset)[..., None], axis=2)[..., 0]
    return width, core / safe_layer


def concentration_by_layer(grids: np.ndarray, k: int) -> np.ndarray:
    """``(n, 18)`` C_l(s) = sum_b p_lb(s)^2 at box side ``k`` cells, offset-averaged over the ``k`` possible offsets."""
    grids = np.asarray(grids, dtype=float)
    n, layers, cells = grids.shape
    total = grids.sum(axis=2, keepdims=True)
    safe_total = np.where(total > 0, total, 1.0)
    acc = np.zeros((n, layers))
    for offset in range(k):
        pad_right = (-(cells + offset)) % k
        padded = np.pad(grids, ((0, 0), (0, 0), (offset, pad_right)))
        n_box = padded.shape[2] // k
        boxes = padded.reshape(n, layers, n_box, k).sum(axis=3)
        p = boxes / safe_total
        acc += (p**2).sum(axis=2)
    return acc / k


def _combine(values: np.ndarray, weight: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Energy-weighted mean of ``values`` over the layers in ``sel``; a layer with zero weight contributes zero."""
    w = weight[:, sel]
    wsum = w.sum(axis=1)
    safe = np.where(wsum > 0, wsum, 1.0)
    return (values[:, sel] * w).sum(axis=1) / safe


def view_half_columns(grids: np.ndarray, measures_x: np.ndarray) -> dict[str, np.ndarray]:
    """One column per (view, depth-half, feature): width, core, and concentration at each of the 4 scales."""
    width, core = per_layer_width_and_core(grids)
    conc = {s: concentration_by_layer(grids, k) for s, k in SCALE_CELLS.items()}
    layer_energy = np.asarray(grids, dtype=float).sum(axis=2)
    out: dict[str, np.ndarray] = {}
    for vname, vmask in (("x", measures_x), ("y", ~measures_x)):
        for hname, hs in HALVES:
            sel = np.zeros(LAYERS, dtype=bool)
            sel[hs] = True
            sel &= vmask
            out[f"{vname}_{hname}_width"] = _combine(width, layer_energy, sel)
            out[f"{vname}_{hname}_core"] = _combine(core, layer_energy, sel)
            for s in SCALE_CELLS:
                out[f"{vname}_{hname}_conc{s}"] = _combine(conc[s], layer_energy, sel)
    return out


# --- step 0: calibration split and scale selection ---------------------------------------------------------------------------


def calibration_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A 50/50 split by a fixed random permutation; returns (calibration_mask, main_mask), both over ``range(n)``."""
    order = np.random.default_rng(seed).permutation(n)
    half = n // 2
    calibration = np.zeros(n, dtype=bool)
    calibration[order[:half]] = True
    return calibration, ~calibration


def select_scale(b0_plus: np.ndarray, scale_blocks: dict[int, np.ndarray], y: np.ndarray, seed: int) -> dict[str, Any]:
    """The scale with the lowest mean cross-fitted log-loss of B0+ + that scale's 4 columns, on the calibration half only."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight

    losses: dict[int, list[float]] = {s: [] for s in scale_blocks}
    splitter = StratifiedKFold(n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=seed)
    for train, test in splitter.split(b0_plus, y):
        compute_sample_weight("balanced", y[train])  # kept for parity with fit_predict_fold; weighting happens inside it
        for s, block in scale_blocks.items():
            x = np.column_stack([b0_plus, block])
            p = imc.fit_predict_fold("hgb", x[train], y[train], x[test], seed)
            losses[s].append(imc.fold_log_loss(p, y[test]))
    mean_loss = {s: float(np.mean(v)) for s, v in losses.items()}
    best = min(mean_loss, key=mean_loss.get)
    return {"mean_log_loss_by_scale": mean_loss, "selected_scale_mm": best}


# --- the residual screen (step 1) --------------------------------------------------------------------------------------------


def _ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, p_values[idx] * (m - rank)))
        adjusted[idx] = running_max
    return adjusted.tolist()


def residual_screen(
    b0_plus: np.ndarray,
    b2_extra: np.ndarray,
    y: np.ndarray,
    seed: int,
    b_folds: int = 5,
    permutations: int = 10_000,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    """For each of the 16 B2 columns: out-of-fold residual of a linear fit on B0+ (both classes together), then a permutation KS
    test of electrons against protons on that residual, Holm-corrected across the 16 features.

    Labels are permuted jointly for all features, within ``strata`` when given, so the permutation keeps the stratum
    composition fixed.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    n_features = b2_extra.shape[1]
    residual = np.full_like(b2_extra, np.nan, dtype=float)
    splitter = KFold(n_splits=b_folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(b0_plus):
        model = LinearRegression().fit(b0_plus[train], b2_extra[train])
        residual[test] = b2_extra[test] - model.predict(b0_plus[test])
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(y))] if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
    observed = np.array([_ks_distance(residual[y == 1, j], residual[y == 0, j]) for j in range(n_features)])
    exceed = np.zeros(n_features)
    y_perm = np.asarray(y).copy()
    for _ in range(permutations):
        for g in groups:
            y_perm[g] = rng.permutation(y[g])
        exceed += np.array(
            [_ks_distance(residual[y_perm == 1, j], residual[y_perm == 0, j]) >= observed[j] for j in range(n_features)]
        )
    ks_stats = observed.tolist()
    p_values = ((exceed + 1) / (permutations + 1)).tolist()
    holm = _holm(p_values)
    return {
        "permutations": permutations,
        "stratified": strata is not None,
        "feature_names": B2_EXTRA_NAMES,
        "ks_distance": ks_stats,
        "p_value_raw": p_values,
        "p_value_holm": holm,
        "any_significant_holm_0_05": bool(min(holm) <= 0.05),
        "reading": "residual class information present" if min(holm) <= 0.05 else "none detected at this size",
    }


# --- step 2: the incremental classifier (EXP-019 machinery reused) -----------------------------------------------------------


def permute_rows(block: np.ndarray, repeat: int) -> np.ndarray:
    return block[np.random.default_rng([20261113, 21, repeat]).permutation(len(block))]


def run_family(sets: dict[str, np.ndarray], y: np.ndarray, n_jobs: int, seed_offset: int) -> tuple[dict[str, Any], list]:
    b0_plus_width = sets["B0_plus"].shape[1]
    sets_per_repeat = []
    for r in range(imc.N_REPEATS):
        s = dict(sets)
        s["B2_perm"] = np.column_stack([sets["B0_plus"], permute_rows(sets["B2"][:, b0_plus_width:], r)])
        sets_per_repeat.append(s)
    results = imc.cross_fit(sets_per_repeat, y, "hgb", n_jobs, fold_seed_offset=seed_offset)
    comparisons = {
        "B2_minus_B0plus": _reread(results, "B0_plus", "B2", PRIMARY_CONFIDENCE),
        "B2_minus_B1": _reread(results, "B1", "B2", PRIMARY_CONFIDENCE),
        "B0plus_minus_B0": _reread(results, "B0", "B0_plus", 0.95),
        "B2perm_minus_B0plus": _reread(results, "B0_plus", "B2_perm", 0.95),
    }
    return comparisons, results


def _reread(results: list[dict[str, Any]], base: str, other: str, confidence: float) -> dict[str, Any]:
    rows = [row for result in results for row in result["rows"]]
    deltas = np.array([row[f"logloss_{other}"] - row[f"logloss_{base}"] for row in rows])
    n_test = float(np.mean([row["n_test"] for row in rows]))
    n_train = float(np.mean([row["n_train"] for row in rows]))
    interval = imc.nadeau_bengio_interval(deltas, n_test, n_train, confidence=confidence)
    out = {
        "base": base,
        "other": other,
        "mean_logloss_base": float(np.mean([row[f"logloss_{base}"] for row in rows])),
        "mean_logloss_other": float(np.mean([row[f"logloss_{other}"] for row in rows])),
        "interval": interval,
        "confidence": confidence,
    }
    out["reading"] = pic.decide(interval["lower"], interval["upper"], DELTA_MIN)
    return out


# --- run --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EXP-021 fair-baseline multiscale utility test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--screen-only", action="store_true", help="rerun step 1 as registered (no classifier)")
    args = parser.parse_args(argv)
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    from ams_ecal.multiscale_estimators import em_scaling_surrogate as es

    measures_x = es.layer_measures_x()

    dirs = {name: args.data_root / f"geant4_realistic_regime_powered_{name}" for name in ("electron", "proton")}
    ev_e, ev_p = rra.load_class_events(dirs["electron"], "electron"), rra.load_class_events(dirs["proton"], "proton")
    pe, _ = pic.build_part(ev_e, np.ones(len(ev_e), bool), "electron", 1, pic.POWERED_KEY_OFFSET, "powered")
    pp, _ = pic.build_part(ev_p, ev_p.truth_occurred.astype(bool), "proton_interacting", 2, pic.POWERED_KEY_OFFSET, "powered")
    keep_e, keep_p = pic.frozen_hard_subset(pe.images.cells, pe.energy_mev, pp.images.cells, pp.energy_mev)
    idx_e, idx_p = np.flatnonzero(keep_e), np.flatnonzero(keep_p)

    grids = np.concatenate([pe.images.grids[idx_e], pp.images.grids[idx_p]])
    y = np.r_[np.ones(len(idx_e), int), np.zeros(len(idx_p), int)]

    cal_e, main_e = calibration_split(len(idx_e), seed=20261113)
    cal_p, main_p = calibration_split(len(idx_p), seed=20261114)
    cal_mask = np.r_[cal_e, cal_p]
    main_mask = np.r_[main_e, main_p]

    cols_all = view_half_columns(grids, measures_x)
    b0_all = imc.conventional_matrix(grids)
    b0_plus_extra_all = np.column_stack([cols_all[name] for name in B0_PLUS_NAMES])
    b0_plus_all = np.column_stack([b0_all, b0_plus_extra_all])
    scale_blocks_all = {
        s: np.column_stack([cols_all[f"{v}_{h}_conc{s}"] for v in ("x", "y") for h in ("front", "back")]) for s in SCALE_CELLS
    }

    calibration = select_scale(b0_plus_all[cal_mask], {s: b[cal_mask] for s, b in scale_blocks_all.items()}, y[cal_mask], seed=20261113)
    s_star = calibration["selected_scale_mm"]

    b2_extra_all = np.column_stack([scale_blocks_all[s] for s in SCALE_CELLS])
    sets_main = {
        "B0": b0_all[main_mask],
        "B0_plus": b0_plus_all[main_mask],
        "B1": np.column_stack([b0_plus_all[main_mask], scale_blocks_all[s_star][main_mask]]),
        "B2": np.column_stack([b0_plus_all[main_mask], b2_extra_all[main_mask]]),
    }
    y_main = y[main_mask]

    if args.screen_only:
        # Rerun of step 1 as registered (10,000 permutations, stratified by generation band), plus the disclosed alternative:
        # the bands are class-specific (only the 800 GeV band holds both classes), so band strata make the permutation
        # nearly degenerate; strata by quintiles of the pooled visible energy are shared by both classes.
        band = np.r_[pe.images.band_lower_gev[idx_e], pp.images.band_lower_gev[idx_p]][main_mask]
        energy = np.log(grids.sum(axis=(1, 2)))[main_mask]
        quintile = np.searchsorted(np.quantile(energy, [0.2, 0.4, 0.6, 0.8]), energy)
        out = {
            "experiment": "EXP-021 step 1 rerun",
            "label": EXPLORATORY_LABEL,
            "band_by_class_main_half": {
                f"{b:g}": {"electron": int(((band == b) & (y_main == 1)).sum()), "proton": int(((band == b) & (y_main == 0)).sum())}
                for b in np.unique(band)
            },
            "registered_band_strata": residual_screen(
                b0_plus_all[main_mask], b2_extra_all[main_mask], y_main, seed=20261115, strata=band
            ),
            "energy_quintile_strata": residual_screen(
                b0_plus_all[main_mask], b2_extra_all[main_mask], y_main, seed=20261115, strata=quintile
            ),
            "seconds": round(time.time() - t0, 1),
        }
        rra.write_json(args.out / "exp021_residual_screen_registered.json", out)
        for key in ("registered_band_strata", "energy_quintile_strata"):
            s = out[key]
            print(key, s["reading"], [f"{n}:{p:.3f}" for n, p in zip(s["feature_names"], s["p_value_holm"], strict=True) if p <= 0.05])
        return

    screen = residual_screen(b0_plus_all[main_mask], b2_extra_all[main_mask], y_main, seed=20261115)
    comparisons, _fold_results = run_family(sets_main, y_main, args.n_jobs, seed_offset=0)
    same_class = imc.same_class_null(sets_main["B0_plus"][y_main == 1], b2_extra_all[main_mask][y_main == 1])

    result: dict[str, Any] = {
        "experiment": "EXP-021",
        "label": EXPLORATORY_LABEL,
        "delta_min": DELTA_MIN,
        "primary_confidence": PRIMARY_CONFIDENCE,
        "feature_sets": {
            "B0": "the 24 EXP-018/EXP-019 conventional variables",
            "B0_plus": f"B0 + {B0_PLUS_NAMES}",
            "B1": f"B0_plus + concentration at the calibration-selected scale (mm): {s_star}",
            "B2": f"B0_plus + concentration at all scales: {list(SCALE_CELLS)}",
        },
        "hard_subset": {"electron": len(idx_e), "proton_interacting": len(idx_p)},
        "calibration_main_split": {
            "electron": {"calibration": int(cal_e.sum()), "main": int(main_e.sum())},
            "proton_interacting": {"calibration": int(cal_p.sum()), "main": int(main_p.sum())},
        },
        "scale_calibration": calibration,
        "residual_screen": screen,
        "comparisons": comparisons,
        "same_class_null": same_class,
        "seconds": round(time.time() - t0, 1),
    }
    rra.write_json(args.out / "exp021_result.json", result)
    print("selected scale (mm):", s_star)
    print("residual screen:", screen["reading"])
    for name, c in comparisons.items():
        print(name, c["reading"], round(c["interval"]["mean"], 5), (round(c["interval"]["lower"], 5), round(c["interval"]["upper"], 5)))
    print("same-class null passed:", same_class["passed"])
    print("total seconds:", result["seconds"])


if __name__ == "__main__":
    main()
