"""DEVELOPMENT check (not registered, no classifier): the 3-cell core fraction E_center/E_tot of our Geant4 electrons against AMS flight
electrons (X.-Q. Wang et al., Radiat. Detect. Technol. Methods 3, 34 (2019), Fig. 5a), and our early protons against S.-W. Zhang et al. (2018).

Fixed before the first run:
- E_center = cell the shower axis passes through plus its two neighbours, summed over the 18 layers (Wang et al. p.4). Axis: the true line
  (entry point and direction); the per-layer centroid is NOT used for the headline because it biases the fraction upward.
- Sample: realistic-regime electrons (theta <= 25 deg, pilot + powered), fiducial, mean per energy bin with its standard error.
- Responses: none; fibre saturation e_s = 260 MeV (EXP-017, calibrated on the hottest cell, NOT on this quantity); cell thresholds 0 and 0.5 MeV.
- AMS values: Fig. 5a. CHANGED AFTER THE FIRST RUN: the first run used by-eye values at wrong energies for the two highest bins. They are now
  extracted by pixel (ticks at 0.002 spacing, 25.45 px; x from the 100 and 1000 GeV ticks) and interpolated in log energy at our mean energy.
  Points overlapped by the simulation markers are used where found. Reading error about 0.0003. The criterion was not changed.
- Reading: "agrees" if |ours - flight| <= 0.005, the size of the AMS simulation-flight difference below 300 GeV before tuning.
- Protons: Zhang et al. p.2 say a shower starting in the first two layers deposits about 1/3 of the proton energy. Ours: 500 GeV, normal
  incidence, first inelastic interaction in layers 1-2, electron-equivalent scale with the leakage line fitted on electrons.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ams_ecal.detector.geometry import load_geometry
from ams_ecal.detector.transport_geometry import FibreLayout
from ams_ecal.geant4_simulation.geant4_backend import GEOMETRY_CONFIG
from ams_ecal.multiscale_estimators.realistic_regime_analysis import fiducial_mask

DATA = Path(sys.argv[1])
def _curve(points):  # pixel (x, y) -> (energy, value); 0.90 at y = 58.5, 0.002 per 25.45 px; 100 GeV at x = 698, 1000 GeV at x = 1191
    x, y = np.array(points, float).T
    return 10 ** (2 + (x - 698) / 493), 0.90 - 0.002 * (y - 58.5) / 25.45
FLIGHT = _curve([(474, 264), (522, 268), (621, 268), (670, 268), (720, 266), (770, 266), (819, 264), (868, 274), (918, 277), (967, 303), (1067, 366), (1116, 408), (1164, 452), (1213, 502)])
MC0 = _curve([(474, 210), (522, 209), (572, 208), (621, 205), (670, 204), (720, 196), (770, 190), (819, 180), (868, 170), (918, 160), (968, 148), (1016, 132), (1066, 116), (1116, 104), (1164, 99), (1213, 112)])
AMS = {"flight": [v.tolist() for v in FLIGHT], "ams_mc_before_tuning": [v.tolist() for v in MC0]}
EDGES = [50, 70, 100, 140, 200, 280, 400, 600, 1000]
LAYERS, CELLS, PITCH, HALF = 18, 72, 9.0, 324.0
geometry = load_geometry(GEOMETRY_CONFIG)
fl, fc = FibreLayout(geometry).readout_lookup(geometry.number_of_superlayers)
Z = (np.arange(LAYERS) + 0.5) * 166.5 / LAYERS

def views(grid, x0, y0):
    """True where a layer measures x, decided from which entry coordinate its energy centroid follows."""
    c = (grid * np.arange(CELLS)).sum(2) / np.maximum(grid.sum(2), 1e-9)
    return np.array([abs(np.corrcoef(c[:, l], x0)[0, 1]) > abs(np.corrcoef(c[:, l], y0)[0, 1]) for l in range(LAYERS)])

def core(grid, ax):
    n = np.arange(len(grid))[:, None]; l = np.arange(LAYERS)[None, :]; s = 0.0
    for d in (-1, 0, 1): s = s + grid[n, l, np.clip(ax + d, 0, CELLS - 1)]
    return s.sum(1) / grid.sum((1, 2))

rows = {k: [] for k in ("E", "plain", "sat", "thr", "sat_thr", "centroid")}; mx = None; gate = 0.0
for f in sorted(DATA.glob("geant4_realistic_regime_pilot_electron/pilot/E*/events.npz")) + sorted(DATA.glob("geant4_realistic_regime_powered_electron/*/E*/events.npz")):
    b = np.load(f); x0, y0, th, ph = (b[k] for k in ("entry_x_mm", "entry_y_mm", "primary_theta_rad", "primary_phi_rad"))
    g = b["readout_grid_mev"].astype(float)
    if mx is None: mx = views(g, x0, y0); print("layers measuring x:", np.where(mx)[0] + 1)
    keep = fiducial_mask(x0, y0, th, ph); off, ids, dep = b["fibre_offsets"], b["fibre_ids"], b["fibre_edep_mev"]
    sat = np.zeros_like(g)
    for i in np.where(keep)[0]:
        j = ids[off[i]:off[i + 1]]; e = dep[off[i]:off[i + 1]].astype(float); m = (fl[j] >= 0) & (fc[j] >= 0) & (fl[j] < LAYERS)
        flat = fl[j][m] * CELLS + fc[j][m]
        gate = max(gate, np.abs(np.bincount(flat, e[m], LAYERS * CELLS).reshape(LAYERS, CELLS) - g[i]).max() / g[i].max())
        sat[i] = np.bincount(flat, e[m] / (1 + e[m] / 260.0), LAYERS * CELLS).reshape(LAYERS, CELLS)
    x = x0[:, None] + Z * (np.tan(th) * np.cos(ph))[:, None]; y = y0[:, None] + Z * (np.tan(th) * np.sin(ph))[:, None]
    ax = np.floor((np.where(mx, x, y) + HALF) / PITCH).astype(int)
    cen = np.rint((g * np.arange(CELLS)).sum(2) / np.maximum(g.sum(2), 1e-9)).astype(int)
    k = keep; rows["E"].append(b["primary_energy_gev"][k])
    for name, gr, a in (("plain", g, ax), ("sat", sat, ax), ("thr", np.where(g >= .5, g, 0), ax), ("sat_thr", np.where(sat >= .5, sat, 0), ax), ("centroid", g, cen)):
        rows[name].append(core(gr[k], a[k]))
rows = {k: np.concatenate(v) for k, v in rows.items()}
out = {"fibre_resum_max_relative_difference": float(gate), "ams_digitised_energy_value": AMS, "ours": []}
print(f"{'bin GeV':>10} {'n':>5} {'flight':>7} {'AMS MC0':>8} | {'plain':>7} {'sat':>7} {'thr':>7} {'sat+thr':>7} {'centroid':>8} {'se':>7}")
for lo, hi in zip(EDGES[:-1], EDGES[1:]):
    m = (rows["E"] >= lo) & (rows["E"] < hi); em = np.log(rows["E"][m].mean()); fd, mc = (float(np.interp(em, np.log(c[0]), c[1])) for c in (FLIGHT, MC0)); r = {k: float(rows[k][m].mean()) for k in ("plain", "sat", "thr", "sat_thr", "centroid")}
    se = float(rows["sat"][m].std(ddof=1) / np.sqrt(m.sum())); out["ours"].append(dict(lo=lo, hi=hi, n=int(m.sum()), mean_energy=float(rows["E"][m].mean()), flight=fd, ams_mc0=mc, se=se, **r))
    print(f"{lo:>5}-{hi:<4} {m.sum():>5} {fd:7.4f} {mc:8.4f} | {r['plain']:7.4f} {r['sat']:7.4f} {r['thr']:7.4f} {r['sat_thr']:7.4f} {r['centroid']:8.4f} {se:7.4f}")

# Wang et al. p.1 blame the simulation's energy threshold below 300 GeV: same quantity for our lower production cut (normal incidence)
out["production_cut_normal_incidence"] = {}
gen, gen2 = DATA.parents[1] / "ams-ecal-qml-gen/data", DATA.parents[1] / "ams-ecal-qml-gen2/data"
for label, d in (("cut 0.7 mm", gen / "geant4_electron_train/train"), ("cut 0.1 mm", gen / "geant4_electron_syst_cut0p1mm/cut0p1mm"), ("EMZ physics", gen2 / "geant4_electron_syst_emz/emz")):
    for e in (20, 100):
        b = np.load(d / f"E{e}GeV/events.npz"); g = b["readout_grid_mev"].astype(float)[:2000]
        ax = np.floor((np.where(mx, b["entry_x_mm"][:2000, None], b["entry_y_mm"][:2000, None]) + HALF) / PITCH).astype(int); c = core(g, ax)
        out["production_cut_normal_incidence"][f"{label}, {e} GeV"] = dict(mean=float(c.mean()), se=float(c.std(ddof=1) / np.sqrt(len(c))), n=len(c))
        print(f"{label:12} {e:>4} GeV  core {c.mean():.4f} +- {c.std(ddof=1) / np.sqrt(len(c)):.4f}  n={len(c)}")

# protons starting in the first two layers, electron-equivalent scale
X, Y = [], []
for e in (200, 400, 800):
    g = np.load(DATA / f"geant4_highenergy_pilot_electron/pilot/E{e}GeV/events.npz")["readout_grid_mev"].astype(float) / 1e3
    v = g.sum((1, 2)); X.append(g[:, 16:].sum((1, 2)) / v); Y.append(e / v)
bb, aa = np.polyfit(np.concatenate(X), np.concatenate(Y), 1); out["protons"] = {}
for e in (500, 1000, 2000):
    b = np.load(DATA / f"geant4_highenergy_pilot_proton/pilot/E{e}GeV/events.npz"); g = b["readout_grid_mev"].astype(float) / 1e3
    v = g.sum((1, 2)); r = v * (aa + bb * g[:, 16:].sum((1, 2)) / np.maximum(v, 1e-9)) / e
    s = b["truth_occurred"] & (b["truth_z_mm"] - 0 < 18.5) & (b["truth_z_mm"] >= 0)
    out["protons"][e] = dict(n=int(s.sum()), mean=float(r[s].mean()), se=float(r[s].std(ddof=1) / np.sqrt(s.sum())), median=float(np.median(r[s])), zmin=float(np.nanmin(b["truth_z_mm"])))
    print("protons starting in layers 1-2,", e, "GeV:", out["protons"][e])
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
