"""POST HOC diagnosis of the failed step 1 check (2026-12-08_crespo_cuts_on_our_events.py). ELECTRONS ONLY; no proton is read.

The registered-in-writing result of step 1 stays: 0 % of 200 GeV electrons pass, stop rule fired. Everything here was chosen after seeing it,
so it explains the failure; it does not turn the check into a pass. One change at a time, each with its source:
- window 3 cm instead of 2 cm: Crespo Fig. 5.19a shows 250 GeV electrons at about 0.965-0.97 without hit threshold; Vagelli Fig. 4.17 has
  about 0.967 inside 3 cm. No definition of Energy3C[0] could be read, so 3 cm is inferred from the numbers.
- leakage slope 3.44 = 13.4 % / 3.9 % (Crespo p. 85) with k fitted per beam energy, instead of one fit over 200, 400 and 800 GeV, which mixes
  the energy dependence of fibre saturation into the slope.
- no fibre saturation. - reconstructed instead of deposited energy in Energy/Hit.
Depth: mean profile fitted with a gamma shape, layers numbered from 0 and the fit started at layer 2, as in Di Falco (2010) Fig. 18
(ECAL alone, 2007 beam test: t_max = 3.909 + 1.073 ln E, measured 6-250 GeV). Crespo Fig. 5.48a: 8.851 cm at 250 GeV, inside the full AMS.

READING REVISED 2026-12-11 (researcher): the 0 % is a definition difference in my versions of the AMS variables, not a simulation failure;
see research/COMPLETED_WORK.md section 4.10. The hit threshold does not explain the 2 cm gap (0.947 at the 39 MeV equivalent).

Run: python 2026-12-08_crespo_failure_diagnosis.py C:/Users/ASUS/ams-ecal-qml/data
"""

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

spec = importlib.util.spec_from_file_location("step1", Path(__file__).with_name("2026-12-08_crespo_cuts_on_our_events.py"))
s1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s1)
asv, ALPHA_AMS, T = s1.asv, 0.134 / 0.039, 0.5011279275848086


def variables(g, energy, pooled, window_mm, ams_leakage, reconstructed_hits) -> dict:
    total, f = g.sum((1, 2)) / 1e3, g[:, -1].sum(1) / g.sum((1, 2))
    k, alpha = pooled
    if ams_leakage:
        alpha = ALPHA_AMS
        k = energy / np.median(total / (1 - alpha * f))
    leak = alpha * f
    deposited = k * total
    e = deposited / (1 - leak)
    axis = asv.fit_shower_axis(g, s1.MX)
    return {"E": e, "ShowerMax": asv.maximum_depth_cm(g), "RearLeak": leak, "Energy/Hit": (e if reconstructed_hits else deposited) / (g > 0).sum((1, 2)), "Moliere": asv.fraction_within_distance(g, axis, window_mm)}


def gamma_maximum(g: np.ndarray) -> float:
    layer, mean = np.arange(asv.LAYERS, dtype=float), g.sum(2).mean(0)

    def shape(t, peak, tmax, beta):
        return peak * np.exp(beta * tmax * np.log(t / tmax) - beta * (t - tmax))

    return float(curve_fit(shape, layer[2:], mean[2:], p0=(mean.max(), 10.0, 0.4))[0][1])


def main() -> None:
    data = Path(sys.argv[1])
    raw = {e: s1.load(data / f"geant4_highenergy_pilot_electron/pilot/E{e}GeV/events.npz") for e in (200, 400, 800)}
    out: dict = {"label": "POST HOC diagnosis, electrons only", "depth": [], "variants": []}
    for response, e in itertools.product(("plain", "sat"), raw):
        g = s1.threshold(raw[e][response], T)
        row = {"response": response, "energy": e, "gamma_tmax_layers_from_0": gamma_maximum(g), "beam_test_ecal_alone": 3.909 + 1.073 * np.log(e), "mean_layer_of_maximum_from_0": float(g.sum(2).argmax(1).mean()), "mean_depth_cm": float(asv.maximum_depth_cm(g).mean())}
        out["depth"].append(row)
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
    print("Crespo data 250 GeV, full AMS: 8.851 cm = layer", round(8.851 / 0.925 - 0.5, 2), "from 0 if the value is the layer centre")
    print("\nvariant (3cm, AMS leakage, no saturation, E_rec per hit) -> each cut alone | cumulative, %, at 200 GeV; cumulative at 400 GeV")
    for window, leakage, plain, hits in itertools.product((False, True), repeat=4):
        grids = {e: s1.threshold(r["plain" if plain else "sat"], T) for e, r in raw.items()}
        pooled = s1.calibrate(list(grids.items()))
        row = {"window_3cm": window, "ams_leakage": leakage, "no_saturation": plain, "reconstructed_hits": hits}
        for e in (200, 400):
            v = variables(grids[e], e, pooled, 30.0 if window else 20.0, leakage, hits)
            row[e] = s1.summary(s1.passes(v, s1.SETS["p90_footnote9"]))
            row[f"mean_{e}"] = {k: float(x.mean()) for k, x in v.items()}
        out["variants"].append(row)
        mark = "".join("X" if x else "." for x in (window, leakage, plain, hits))
        print(mark, " / ".join(f"{100 * x:5.1f}" for x in row[200]["each_first"]), " | ", " / ".join(f"{100 * x:5.1f}" for x in row[200]["cumulative"]), " || ", " / ".join(f"{100 * x:5.1f}" for x in row[400]["cumulative"]))
    print("published 180 GeV cumulative 96.3 / 94.8 / 93.6 / 86.5 (Feb), 95.6 / 94.3 / 92.1 / 80.0 (Aug)")
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
