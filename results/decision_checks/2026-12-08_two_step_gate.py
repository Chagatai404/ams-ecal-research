"""Step 2 gate (approved 2026-12-08, EXPLORATORY, existing events): how many TRAINING protons survive the first AMS step?

First step as in S. Li et al. (2024) p. 1616: a BDT on the 18 layer energy fractions r_i, all protons as background, cut at 99 % electron
efficiency; AMS keeps about 5 % of protons.

FIXED BEFORE THE FIRST RUN
- Only the pilot (training) sample is read. The powered (evaluation) sample is not opened here.
- Fiducial cut: AMS definition (Vagelli pp. 88-89), researcher's decision 2026-12-08. All protons, not only interacting ones.
- Response: fibre saturation 260 MeV, cells at or below 0.5 MeV set to zero (the step 1 threshold was 0.501 MeV).
- Energy: E_rec = k V / (1 - alpha f_last), constants fitted on the fiducial training electrons of all energies.
- PRIMARY count: events with 400 < E_rec < 2000 GeV, the range that both samples cover. Reported beside it: all energies (the plan as written).
- Model: HistGradientBoosting with the project's fixed settings, balanced weights. Scores are out of fold (5 folds, 20 repeats); the cut is
  the 1 % quantile of the out-of-fold electron scores in each repeat; the survivor count is the median over repeats.
- GATE (approved plan): fewer than 100 surviving training protons in the PRIMARY count means step 3 cannot be trained on them alone.
  The all-energy number does not rescue the gate.
- Truth check, reported only: first-interaction depth and neutral-pion energy share of survivors against all interacting protons.

Run: python 2026-12-08_two_step_gate.py C:/Users/ASUS/ams-ecal-qml/data
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ams_ecal.benchmarks import ams_shower_variables as asv  # noqa: E402
from ams_ecal.benchmarks import incremental_multiscale_classifier as imc  # noqa: E402
from ams_ecal.multiscale_estimators.realistic_regime_analysis import projected_axis  # noqa: E402

spec = importlib.util.spec_from_file_location("step1", Path(__file__).with_name("2026-12-08_crespo_cuts_on_our_events.py"))
step1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step1)

SEED, FOLDS, REPEATS, EFFICIENCY, GATE, WINDOW, T_MEV = 20261208, 5, 20, 0.99, 100, (400.0, 2000.0), 0.5
TRUTH = ("primary_energy_gev", "primary_theta_rad", "primary_phi_rad", "entry_x_mm", "entry_y_mm", "truth_occurred", "truth_z_mm", "truth_pi0_gamma_energy_mev")


def ams_fiducial(x, y, theta, phi) -> np.ndarray:
    top, bottom = (np.max(np.abs(np.stack(projected_axis(x, y, theta, phi, z))), axis=0) for z in (0.0, 166.5))
    return (top <= 324) & (bottom <= 324) & ~((top > 315) & (bottom > 315))


def sample(directory: Path) -> dict:
    parts: dict = {k: [] for k in (*TRUTH, "grid")}
    for path in sorted(directory.rglob("events.npz")):
        arrays = np.load(path)
        for k in TRUTH:
            parts[k].append(arrays[k])
        parts["grid"].append(step1.threshold(step1.load(path)["sat"], T_MEV))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    keep = ams_fiducial(*(out[k] for k in ("entry_x_mm", "entry_y_mm", "primary_theta_rad", "primary_phi_rad")))
    return {k: v[keep] for k, v in out.items()}


def last_fraction(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = g.sum((1, 2))
    return total / 1e3, np.divide(g[:, -1].sum(1), total, out=np.zeros_like(total), where=total > 0)


def out_of_fold(x: np.ndarray, y: np.ndarray, repeat: int) -> np.ndarray:
    score = np.empty(len(y))
    with threadpool_limits(limits=1):
        for fold, (a, b) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + repeat).split(x, y)):
            score[b] = imc.fit_predict_fold("hgb", x[a], y[a], x[b], SEED + FOLDS * repeat + fold)
    return score


def survivors(electrons: np.ndarray, protons: np.ndarray) -> np.ndarray:
    x = asv.layer_fractions(np.concatenate([electrons, protons]))
    y = np.r_[np.ones(len(electrons), int), np.zeros(len(protons), int)]
    scores = Parallel(n_jobs=10)(delayed(out_of_fold)(x, y, r) for r in range(REPEATS))
    return np.array([s[y == 0] >= np.quantile(s[y == 1], 1 - EFFICIENCY) for s in scores])


def main() -> None:
    data = Path(sys.argv[1])
    e, p = (sample(data / f"geant4_realistic_regime_pilot_{c}") for c in ("electron", "proton"))
    v, f = last_fraction(e["grid"])
    slope, intercept = np.polyfit(f, v / e["primary_energy_gev"], 1)
    k, alpha = 1 / intercept, -slope / intercept
    energy = {}
    for name, s in (("e", e), ("p", p)):
        v, f = last_fraction(s["grid"])
        energy[name] = k * v / np.clip(1 - alpha * f, 0.05, None)
    result: dict = {"label": "EXPLORATORY; training sample only", "k_alpha": [k, alpha]}
    for label, (low, high) in (("primary_400_2000", WINDOW), ("all_energies_as_in_plan", (-1.0, np.inf))):
        me, mp = ((energy[n] > low) & (energy[n] < high) for n in ("e", "p"))
        passed = survivors(e["grid"][me], p["grid"][mp])
        counts = passed.sum(1)
        often = passed.mean(0) > 0.5
        interacted = p["truth_occurred"][mp].astype(bool)
        share = p["truth_pi0_gamma_energy_mev"][mp] / 1e3 / p["primary_energy_gev"][mp]
        depth = p["truth_z_mm"][mp]
        result[label] = {
            "electrons": int(me.sum()),
            "protons": int(mp.sum()),
            "protons_interacting": int(interacted.sum()),
            "survivors_median": float(np.median(counts)),
            "survivors_range_over_repeats": [int(counts.min()), int(counts.max())],
            "survivor_fraction": float(np.median(counts) / mp.sum()),
            "survivors_in_most_repeats": int(often.sum()),
            "truth_median": {
                group: {"first_interaction_depth_mm": float(np.median(depth[m])), "pi0_energy_share": float(np.median(share[m]))}
                for group, m in (("survivors", often & interacted), ("all_interacting", interacted))
                if m.any()
            },
        }
    result["gate"] = {"threshold": GATE, "survivors": result["primary_400_2000"]["survivors_median"], "passed": bool(result["primary_400_2000"]["survivors_median"] >= GATE)}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
