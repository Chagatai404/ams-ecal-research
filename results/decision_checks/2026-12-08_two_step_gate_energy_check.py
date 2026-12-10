"""POST HOC check of the step 2 gate: does the survivor count depend on the faulty pooled energy calibration?

The gate used one (k, alpha) for all energies; with fibre saturation that gave alpha = 5.1 (AMS: 13.4 % / 3.9 % = 3.4, Crespo p. 85).
Here k may change with the visible energy, E = V (k0 + k1 ln V) / (1 - alpha f), alpha free or fixed to 3.44, fitted on the same training
electrons by relative residual. Everything else as in 2026-12-08_two_step_gate.py. Training sample only. The original JSON is not changed.

Run: python 2026-12-08_two_step_gate_energy_check.py C:/Users/ASUS/ams-ecal-qml/data
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

spec = importlib.util.spec_from_file_location("gate", Path(__file__).with_name("2026-12-08_two_step_gate.py"))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def main() -> None:
    data = Path(sys.argv[1])
    e, p = (gate.sample(data / f"geant4_realistic_regime_pilot_{c}") for c in ("electron", "proton"))
    (ve, fe), (vp, fp), truth = gate.last_fraction(e["grid"]), gate.last_fraction(p["grid"]), e["primary_energy_gev"]

    def energy(q, v, f, alpha):
        v = np.maximum(v, 1e-6)
        return v * (q[0] + q[1] * np.log(v)) / np.clip(1 - alpha * f, 0.05, None)

    out: dict = {"label": "POST HOC; training sample only"}
    for label, fixed in (("alpha_free", None), ("alpha_ams_3.44", 0.134 / 0.039)):
        fit = least_squares(lambda q: energy(q, ve, fe, q[2] if fixed is None else fixed) / truth - 1, (15.0, 0.1, 3.5), loss="soft_l1", f_scale=0.05).x
        alpha = fit[2] if fixed is None else fixed
        ee, ep = energy(fit, ve, fe, alpha), energy(fit, vp, fp, alpha)
        low, high = gate.WINDOW
        me, mp = (ee > low) & (ee < high), (ep > low) & (ep < high)
        counts = gate.survivors(e["grid"][me], p["grid"][mp]).sum(1)
        ratio = {f"{a}-{b}": np.percentile((ee / truth)[(truth >= a) & (truth < b)], [16, 50, 84]).round(3).tolist() for a, b in ((50, 200), (200, 800), (800, 2000))}
        out[label] = {"k0_k1_alpha": [float(fit[0]), float(fit[1]), float(alpha)], "E_rec_over_E_16_50_84": ratio, "electrons": int(me.sum()), "protons": int(mp.sum()), "survivors_median": float(np.median(counts)), "survivors_range": [int(counts.min()), int(counts.max())]}
        print(label, json.dumps(out[label]))
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
