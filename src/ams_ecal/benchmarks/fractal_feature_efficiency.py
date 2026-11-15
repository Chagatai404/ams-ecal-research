"""EXP-023: sample and compute efficiency of fractal (multiscale) features on their own, against conventional features.

Registered 2026-11-15 (`~/.research-os-backups/registrations/2026-11-15_EXP-023_fractal_feature_efficiency_REGISTERED.md`,
sha256 a23113612a91f866); approved by the researcher ("Okay, go on I approve the experiments"). It re-specifies the registered
efficiency endpoint P5 for the realistic regime. EXPLORATORY: every realistic-regime event has been examined before.

Arms (all features per view, x-measuring and y-measuring layers never mixed):
- F: per (view, depth half) generalized dimensions D0, D1, D2 (least-squares slopes of 1D box partitions along the measured
  coordinate, boxes 9-81 mm, every offset averaged) plus concentration C(s) at 9, 18, 36, 72 mm;
- C: the 24 EXP-018/019 conventional variables;
- C+F: both;
- B0+: C plus per (view, depth half) layer width and core fraction (the EXP-021 fair baseline);
- CNN: the harness network layers with the two views as separate input channels (each padded to 10 rows).

Primary: class-balanced log-loss against training size per class, paired across arms, 20 repeats with fresh role splits;
F - C at n = 100 (HistGradientBoosting), Holm over F - C and C+F - C. Secondary: feature-extraction time per event (counted
for every arm), model size, training and inference time, protons passing at 90% electron efficiency.

    python -m ams_ecal.benchmarks.fractal_feature_efficiency --out results/realistic_regime/exp023_efficiency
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
from ams_ecal.benchmarks import learning_curves as lc
from ams_ecal.benchmarks import powered_incremental_classifier as pic
from ams_ecal.multiscale_estimators import em_scaling_surrogate as es
from ams_ecal.multiscale_estimators import realistic_regime_analysis as rra

SEED = 20261115
REPEATS = 20
SIZES = {"full": (25, 50, 100, 200, 300), "hard": (25, 50, 100, 200)}  # the hard subset holds 448 electrons: 300 does not fit
PRIMARY_N = 100
FIT_BOXES = (0, 1, 2, 3, 4)  # es.READOUT_BOX_CELLS (1, 2, 3, 6, 9) cells = 9-81 mm
ARMS = ("F", "C", "C+F", "B0+")
MODELS = ("hgb", "logistic")


# --- features ----------------------------------------------------------------------------------------------------------------


def dimensions_from_measures(y: np.ndarray) -> np.ndarray:
    """D0, D1, D2 from ``view_log_measures`` output (rows q = 0, 0.5, 1, 2, 3; columns box sizes), least squares over 9-81 mm.

    ln Z_0 = ln N ~ -D0 ln eps; H ~ -D1 ln eps; ln Z_2 ~ D2 ln eps.
    """
    ln_eps = np.log(9.0 * np.array(es.READOUT_BOX_CELLS)[list(FIT_BOXES)])
    out = []
    for q in (0.0, 1.0, 2.0):
        row = y[es.q_index(q), list(FIT_BOXES)]
        if not np.all(np.isfinite(row)):
            out.append(np.nan)
            continue
        slope = np.polyfit(ln_eps, row, 1)[0]
        out.append(-slope if q in (0.0, 1.0) else slope / (q - 1.0))
    return np.array(out)


def fractal_features(grids: np.ndarray, measures_x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Arm F: per (view, depth half) D0, D1, D2 and concentration at 9, 18, 36, 72 mm."""
    names, columns = [], []
    conc = fb.view_half_columns(grids, measures_x)
    for vname, vmask in (("x", measures_x), ("y", ~measures_x)):
        for hname, hs in fb.HALVES:
            rows = np.zeros(fb.LAYERS, dtype=bool)
            rows[hs] = True
            rows &= vmask
            dims = np.array([dimensions_from_measures(es.view_log_measures(g, rows)) for g in grids])
            for k, d in enumerate(("D0", "D1", "D2")):
                names.append(f"{vname}_{hname}_{d}")
                columns.append(dims[:, k])
            for s in fb.SCALE_CELLS:
                names.append(f"{vname}_{hname}_conc{s}")
                columns.append(conc[f"{vname}_{hname}_conc{s}"])
    return np.column_stack(columns), names


def b0_plus(grids: np.ndarray, measures_x: np.ndarray) -> np.ndarray:
    cols = fb.view_half_columns(grids, measures_x)
    return np.column_stack([imc.conventional_matrix(grids), np.column_stack([cols[n] for n in fb.B0_PLUS_NAMES])])


def view_channels(grids: np.ndarray, measures_x: np.ndarray) -> np.ndarray:
    """``(n, 2, 10, 72)``: the x-measuring and y-measuring layers as two channels, each padded to 10 rows."""
    out = np.zeros((len(grids), 2, 10, grids.shape[2]), dtype=np.float32)
    for c, mask in enumerate((measures_x, ~measures_x)):
        rows = grids[:, mask, :]
        out[:, c, : rows.shape[1], :] = rows
    return out


def timed(fn, *args) -> tuple[Any, float]:
    t0 = time.perf_counter()
    value = fn(*args)
    return value, time.perf_counter() - t0


# --- models ------------------------------------------------------------------------------------------------------------------


def fit_predict(kind: str, x_train: np.ndarray, y_train: np.ndarray, x_list: list[np.ndarray]) -> tuple[list[np.ndarray], dict[str, float]]:
    """The harness tabular models at their fixed settings (never tuned); returns probabilities and cost: training seconds,
    inference seconds per event, parameter count (logistic: weights + bias; boosting: tree nodes)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from ams_ecal.validation.added_checks import CLASSIFIER_SETTINGS

    x_train = np.asarray(x_train, dtype=float)
    usable = ~np.isnan(x_train).all(axis=0)
    model = (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        if kind == "logistic"
        else HistGradientBoostingClassifier(**CLASSIFIER_SETTINGS)
    )
    t0 = time.perf_counter()
    model.fit(x_train[:, usable], y_train)
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    out = [model.predict_proba(np.asarray(x, dtype=float)[:, usable])[:, 1] for x in x_list]
    infer_s = (time.perf_counter() - t1) / max(sum(len(x) for x in x_list), 1)
    if kind == "logistic":
        params = int(usable.sum() + 1)
    else:
        params = int(sum(len(p.nodes) for stage in model._predictors for p in stage))
    return out, {"train_seconds": train_s, "inference_seconds_per_event": infer_s, "parameters": params}


def fit_predict_cnn2(images_train: np.ndarray, y_train: np.ndarray, images_list: list[np.ndarray], seed: int) -> tuple[list[np.ndarray], dict[str, float]]:
    """The harness CNN layers with two input channels (the views) on 10 x 72 images; same epochs, batch and learning rate."""
    import torch
    from torch import nn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    def prepare(images: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.log1p(np.asarray(images, dtype=np.float32) / lc.MIP_MEV))

    net = nn.Sequential(
        nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2), nn.Flatten(),
        nn.Linear(32 * 5 * 36, 64), nn.ReLU(), nn.Linear(64, 1),
    ).to(device)  # fmt: skip
    x = prepare(images_train).to(device)
    y = torch.from_numpy(np.asarray(y_train, dtype=np.float32))[:, None].to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=lc.LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    t0 = time.perf_counter()
    for _ in range(lc.EPOCHS):
        order = torch.randperm(len(x), generator=gen).to(device)
        for start in range(0, len(x), lc.BATCH):
            idx = order[start : start + lc.BATCH]
            optimiser.zero_grad()
            loss_fn(net(x[idx]), y[idx]).backward()
            optimiser.step()
    train_s = time.perf_counter() - t0
    net.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        out = [torch.sigmoid(net(prepare(im).to(device))).cpu().numpy()[:, 0] for im in images_list]
    return out, {
        "train_seconds": train_s,
        "inference_seconds_per_event": (time.perf_counter() - t1) / max(sum(len(im) for im in images_list), 1),
        "parameters": int(sum(p.numel() for p in net.parameters())),
    }


# --- roles and one learning-curve point ------------------------------------------------------------------------------------------


def roles(n_e: int, n_p: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Fresh split per repeat: electrons 55% training pool / 15% calibration / 30% evaluation; protons 50% / 50%."""
    pe, pp = rng.permutation(n_e), rng.permutation(n_p)
    a, b = int(0.55 * n_e), int(0.70 * n_e)
    return {"train_e": pe[:a], "cal_e": pe[a:b], "eval_e": pe[b:], "train_p": pp[: n_p // 2], "eval_p": pp[n_p // 2 :]}


def run_population(name: str, feats: dict[str, np.ndarray], images: np.ndarray, y: np.ndarray, sizes: tuple[int, ...]) -> list[dict[str, Any]]:
    ie, ip = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for r in range(REPEATS):
        rng = np.random.default_rng([SEED, r, len(sizes)])
        split = roles(len(ie), len(ip), rng)
        cal, ev_e, ev_p = ie[split["cal_e"]], ie[split["eval_e"]], ip[split["eval_p"]]
        for n in sizes:
            if n > min(len(split["train_e"]), len(split["train_p"])):
                continue
            tr = np.r_[ie[split["train_e"][:n]], ip[split["train_p"][:n]]]
            ytr = y[tr]
            row: dict[str, Any] = {"population": name, "repeat": r, "n": n}
            for arm in ARMS:
                for kind in MODELS:
                    x = feats[arm]
                    (pc, pe_, pp_), cost = fit_predict(kind, x[tr], ytr, [x[cal], x[ev_e], x[ev_p]])
                    row[f"{arm}|{kind}"] = {**lc.metrics(pc, pe_, pp_), **cost}
            (pc, pe_, pp_), cost = fit_predict_cnn2(images[tr], ytr, [images[cal], images[ev_e], images[ev_p]], SEED + r)
            row["CNN|cnn"] = {**lc.metrics(pc, pe_, pp_), **cost}
            rows.append(row)
        print(name, "repeat", r, "done", flush=True)
    return rows


# --- analysis ------------------------------------------------------------------------------------------------------------------


def paired(rows: list[dict[str, Any]], a: str, b: str, n: int, confidence: float, rng: np.random.Generator) -> dict[str, Any]:
    """logloss(a) - logloss(b) at training size n, paired by repeat; percentile bootstrap over repeats. The repeats share
    events, so this interval is optimistic (disclosed)."""
    d = np.array([row[a]["log_loss"] - row[b]["log_loss"] for row in rows if row["n"] == n])
    if len(d) == 0:
        return {"n": n, "mean": None}
    boot = d[rng.integers(0, len(d), size=(5000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [50 * (1 - confidence), 100 - 50 * (1 - confidence)])
    return {"n": n, "mean": float(d.mean()), "low": float(lo), "high": float(hi), "repeats": len(d)}


def summarise(rows: list[dict[str, Any]], sizes: tuple[int, ...], rng: np.random.Generator) -> dict[str, Any]:
    keys = [k for k in rows[0] if "|" in k]
    present = [n for n in sizes if any(row["n"] == n for row in rows)]
    metrics_kept = ("log_loss", "auc", "train_seconds", "inference_seconds_per_event", "parameters")
    curves = {k: {n: {m: float(np.mean([row[k][m] for row in rows if row["n"] == n])) for m in metrics_kept} for n in present} for k in keys}
    passing = {k: {n: float(np.mean([row[k]["efficiency_0.9"]["protons_passing"] for row in rows if row["n"] == n])) for n in present} for k in keys}
    out: dict[str, Any] = {"curves": curves, "protons_passing_at_90pct_mean": passing}
    primary = {label: {n: paired(rows, a, "C|hgb", n, 0.975, rng) for n in present} for label, a in (("F_minus_C", "F|hgb"), ("CF_minus_C", "C+F|hgb"))}
    out["primary_hgb_holm_97.5"] = primary
    fc = primary["F_minus_C"]
    d100 = fc.get(PRIMARY_N, {})
    negative = sum(1 for v in fc.values() if v.get("mean") is not None and v["mean"] < 0)
    positive = sum(1 for v in fc.values() if v.get("mean") is not None and v["mean"] > 0)
    if d100.get("high") is not None and d100["high"] < 0 and negative >= 3:
        reading = "F is more sample-efficient than C"
    elif d100.get("low") is not None and d100["low"] > 0 and positive >= 3:
        reading = "F is less sample-efficient than C"
    else:
        reading = "no difference shown"
    out["primary_reading"] = reading
    c_target = curves["C|hgb"][max(present)]["log_loss"]
    out["smallest_n_reaching_C_at_largest_n"] = {
        "target_log_loss": c_target,
        "n": {k: next((n for n in present if curves[k][n]["log_loss"] <= c_target), None) for k in keys},
    }
    out["secondary_logistic_F_minus_C"] = {n: paired(rows, "F|logistic", "C|logistic", n, 0.95, rng) for n in present}
    out["secondary_F_minus_B0plus_hgb"] = {n: paired(rows, "F|hgb", "B0+|hgb", n, 0.95, rng) for n in present}
    out["secondary_CNN_minus_C_hgb"] = {n: paired(rows, "CNN|cnn", "C|hgb", n, 0.95, rng) for n in present}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EXP-023 fractal-feature efficiency")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    measures_x = es.layer_measures_x()
    dirs = {name: args.data_root / f"geant4_realistic_regime_powered_{name}" for name in ("electron", "proton")}
    ev_e, ev_p = rra.load_class_events(dirs["electron"], "electron"), rra.load_class_events(dirs["proton"], "proton")
    pe, _ = pic.build_part(ev_e, np.ones(len(ev_e), bool), "electron", 1, pic.POWERED_KEY_OFFSET, "powered")
    pp, _ = pic.build_part(ev_p, ev_p.truth_occurred.astype(bool), "proton_interacting", 2, pic.POWERED_KEY_OFFSET, "powered")
    grids = np.concatenate([pe.images.grids, pp.images.grids])
    y = np.r_[np.ones(len(pe.images.grids), int), np.zeros(len(pp.images.grids), int)]
    keep_e, keep_p = pic.frozen_hard_subset(pe.images.cells, pe.energy_mev, pp.images.cells, pp.energy_mev)
    hard = np.r_[keep_e, keep_p]

    (f, f_names), t_f = timed(fractal_features, grids, measures_x)
    c, t_c = timed(imc.conventional_matrix, grids)
    bp, t_bp = timed(b0_plus, grids, measures_x)
    images, t_img = timed(view_channels, grids, measures_x)
    n = len(grids)
    extraction = {"F": t_f / n, "C": t_c / n, "B0+": t_bp / n, "C+F": (t_f + t_c) / n, "CNN_image_prep": t_img / n}
    feats = {"F": f, "C": c, "C+F": np.column_stack([c, f]), "B0+": bp}
    print("extraction seconds per event:", extraction, flush=True)

    result: dict[str, Any] = {
        "experiment": "EXP-023",
        "label": "EXPLORATORY; development data (all realistic events examined before); registered 2026-11-15 sha256 a23113612a91f866",
        "deviation": "CNN: two view channels padded to 10 rows (the protocol's 'views as separate channels'); otherwise harness layers and settings",
        "populations": {"full": {"electron": int((y == 1).sum()), "proton": int((y == 0).sum())}, "hard": {"electron": int(keep_e.sum()), "proton": int(keep_p.sum())}},
        "fractal_feature_names": f_names,
        "fractal_nonfinite_fraction": float(np.mean(~np.isfinite(f))),
        "extraction_seconds_per_event": extraction,
        "repeats": REPEATS,
    }
    rng = np.random.default_rng([SEED, 7])
    for name, mask in (("full", np.ones(n, bool)), ("hard", hard)):
        idx = np.flatnonzero(mask)
        rows = run_population(name, {k: v[idx] for k, v in feats.items()}, images[idx], y[idx], SIZES[name])
        result[name] = summarise(rows, SIZES[name], rng)
        (args.out / f"exp023_{name}_rows.json").write_text(json.dumps(rows, default=float), encoding="utf-8")
        print(name, "primary:", result[name]["primary_reading"], flush=True)
    result["seconds"] = round(time.time() - t0, 1)
    (args.out / "exp023_result.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print("total seconds", result["seconds"])


if __name__ == "__main__":
    main()
