"""EXP-021 addendum (EXPLORATORY, post hoc): rerun B1 fixed at 72 mm instead of the calibration-selected 18 mm.

Motivation: the EXP-021 residual screen found the leftover class information at 36-72 mm, not at 18 mm (the scale the log-loss
calibration step picked). This addendum was decided AFTER seeing that result, so it is explicitly post hoc and descriptive; it
reuses the SAME main-half split and sets as the primary run, changing only which scale feeds B1.

    PYTHONPATH=src python -m ams_ecal.benchmarks.exp021_addendum_scale72 --out results/realistic_regime/exp021_fair_baseline
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ams_ecal.benchmarks import fair_baseline_multiscale_utility as fb
from ams_ecal.benchmarks import incremental_multiscale_classifier as imc
from ams_ecal.benchmarks import powered_incremental_classifier as pic
from ams_ecal.multiscale_estimators import realistic_regime_analysis as rra


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--scale-mm", type=int, default=72)
    args = parser.parse_args(argv)
    t0 = time.time()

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

    # identical split as the primary run (same seeds)
    _cal_e, main_e = fb.calibration_split(len(idx_e), seed=20261113)
    _cal_p, main_p = fb.calibration_split(len(idx_p), seed=20261114)
    main_mask = np.r_[main_e, main_p]

    cols_all = fb.view_half_columns(grids, measures_x)
    b0_all = imc.conventional_matrix(grids)
    b0_plus_extra_all = np.column_stack([cols_all[name] for name in fb.B0_PLUS_NAMES])
    b0_plus_all = np.column_stack([b0_all, b0_plus_extra_all])
    scale_blocks_all = {
        s: np.column_stack([cols_all[f"{v}_{h}_conc{s}"] for v in ("x", "y") for h in ("front", "back")]) for s in fb.SCALE_CELLS
    }
    b2_extra_all = np.column_stack([scale_blocks_all[s] for s in fb.SCALE_CELLS])

    sets_main = {
        "B0": b0_all[main_mask],
        "B0_plus": b0_plus_all[main_mask],
        "B1": np.column_stack([b0_plus_all[main_mask], scale_blocks_all[args.scale_mm][main_mask]]),
        "B2": np.column_stack([b0_plus_all[main_mask], b2_extra_all[main_mask]]),
    }
    y_main = y[main_mask]
    comparisons, _fold_results = fb.run_family(sets_main, y_main, args.n_jobs, seed_offset=100)

    result: dict[str, Any] = {
        "experiment": "EXP-021 addendum",
        "label": "EXPLORATORY; post hoc, decided after seeing the primary residual screen; descriptive only",
        "scale_mm_used_for_B1": args.scale_mm,
        "main_sample": {"electron": int(main_e.sum()), "proton_interacting": int(main_p.sum())},
        "comparisons": comparisons,
        "seconds": round(time.time() - t0, 1),
    }
    out_path = args.out / f"exp021_addendum_scale{args.scale_mm}.json"
    args.out.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("scale used:", args.scale_mm)
    for name, c in comparisons.items():
        print(name, c["reading"], round(c["interval"]["mean"], 5), (round(c["interval"]["lower"], 5), round(c["interval"]["upper"], 5)))
    print("seconds:", result["seconds"])


if __name__ == "__main__":
    main()
