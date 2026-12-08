"""EXP-022 gate (synthetic only): can a two-point test at 3 mm voxels tell fractal clustering from finite-range structure?

Protocol: EXP-022 draft (2026-11-13), section 4. Nothing here reads shower data.

KNOWN FAULTS (review 2026-11-23, results/decision_checks/2026-11-23_exp022_gate_review_check.py). Kept as registered;
fixing them is a new registration.

- ``landy_szalay`` normalises DR with same-position pairs kept but DD and RR without self-pairs. Under the null this
  gives xi = 2 * sum(p_i^2) in every bin.
- ``hierarchical`` does not show its nominal slope 3 - D over the fit window, even in an empty box.
- ``random_catalogue`` draws from the bare envelope, not from the control's own density. This drives xi negative at
  about 10-30 mm.

Do not read the gate's failure as a resolution limit.

The null is a RANDOM CATALOGUE drawn at continuous positions from a smooth shower envelope and voxelized exactly like the data,
so the envelope's shape and edges cancel in the Landy-Szalay ratio. It never rearranges an event, so it cannot leak the
within-ring radial gradient that sank the EXP-020 shell shuffle (Amendment A5).

Controls, all generated from continuous models and voxelized on the 3 x 3 x 4.625 mm mesh with heavy-tailed deposit energies:
- S0: structureless, fixed envelope (truth: xi = 0);
- S1: structureless, envelope width and depth fluctuating per event (truth: xi = 0; tests the envelope-fluctuation bias);
- F1: finite-range "tracks": energy laid along straight segments with exponential lengths (truth: finite correlation length);
- H(D): Soneira-Peebles hierarchical clustering inside the envelope, correlation dimension D (truth: xi ~ r^-(3-D)).

    python -m ams_ecal.multiscale_estimators.fractal_gate --replicates 20 --events 40
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ams_ecal.electron_model.em_production import PROJECT_ROOT

VOXEL_MM = np.array([3.0, 3.0, 4.625])
MESH = np.array([216, 216, 36])
HALF_WIDTH_MM = 324.0
DEPTH_MM = 166.5
X0_MM = DEPTH_MM / 17.0
AXIS_MM = (0.7, 1.1)  # fixed off-lattice axis shared by all synthetic events (and their random catalogue)
R_EDGES_MM = np.geomspace(3.2, 64.0, 11)  # pair-distance bins; 3.2 mm excludes self-pairs (voxel pitch 3 mm)
R_MID_MM = np.sqrt(R_EDGES_MM[:-1] * R_EDGES_MM[1:])
RESULT_DIR = PROJECT_ROOT / "results" / "em_scaling"
SEED = 20261114


@dataclass(frozen=True)
class Envelope:
    """Smooth shower envelope: gamma longitudinal profile x two-component (core + halo) radial law, as used for EM showers."""

    gamma_a: float = 4.5  # shape; t_max = (a - 1) / b in radiation lengths
    gamma_b: float = 0.5
    r_core_mm: float = 3.0
    r_tail_mm: float = 15.0
    core_fraction: float = 0.8

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(n, 3)`` continuous positions (x, y, z in mm) drawn from the envelope around ``AXIS_MM``."""
        t = rng.gamma(self.gamma_a, 1.0 / self.gamma_b, n)
        z = np.minimum(t * X0_MM, DEPTH_MM - 1e-6)
        radius = np.where(rng.random(n) < self.core_fraction, self.r_core_mm, self.r_tail_mm)
        u = rng.random(n)
        r = radius * np.sqrt(u / (1.0 - u))  # inverse CDF of 2 r R^2 / (r^2 + R^2)^2
        phi = rng.random(n) * 2 * np.pi
        return np.column_stack([AXIS_MM[0] + r * np.cos(phi), AXIS_MM[1] + r * np.sin(phi), z])

    def scaled(self, width: float, depth: float) -> Envelope:
        return Envelope(self.gamma_a, self.gamma_b / depth, self.r_core_mm * width, self.r_tail_mm * width, self.core_fraction)


def deposit_energies(n: int, rng: np.random.Generator, sigma: float = 1.0) -> np.ndarray:
    """Heavy-tailed quantum energies (lognormal), so voxel-level fluctuations are not mistaken for clustering."""
    return rng.lognormal(0.0, sigma, n)


def voxelize(points: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum energy per voxel of the 3 x 3 x 4.625 mm mesh; returns voxel-centre positions (mm) and voxel energies."""
    idx = np.floor((points + np.array([HALF_WIDTH_MM, HALF_WIDTH_MM, 0.0])) / VOXEL_MM).astype(np.int64)
    inside = np.all((idx >= 0) & (idx < MESH), axis=1)
    idx, energy = idx[inside], energy[inside]
    flat = (idx[:, 2] * MESH[1] + idx[:, 1]) * MESH[0] + idx[:, 0]
    keys, inverse = np.unique(flat, return_inverse=True)
    summed = np.bincount(inverse, weights=energy)
    ix, rest = keys % MESH[0], keys // MESH[0]
    iy, iz = rest % MESH[1], rest // MESH[1]
    centres = (np.column_stack([ix, iy, iz]) + 0.5) * VOXEL_MM - np.array([HALF_WIDTH_MM, HALF_WIDTH_MM, 0.0])
    return centres, summed


# --- generators -----------------------------------------------------------------------------------------------------------------


def structureless(env: Envelope, n_quanta: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return voxelize(env.sample(n_quanta, rng), deposit_energies(n_quanta, rng))


def tracks(env: Envelope, n_quanta: int, rng: np.random.Generator, mean_length_mm: float = X0_MM, per_track: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Finite-range control: quanta laid uniformly along straight segments (isotropic directions, exponential lengths)."""
    n_tracks = max(1, n_quanta // per_track)
    start = env.sample(n_tracks, rng)
    direction = rng.normal(size=(n_tracks, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    length = rng.exponential(mean_length_mm, n_tracks)
    s = rng.random((n_tracks, per_track)) * length[:, None]
    points = (start[:, None, :] + s[..., None] * direction[:, None, :]).reshape(-1, 3)
    return voxelize(points, deposit_energies(len(points), rng))


def hierarchical(env: Envelope, n_quanta: int, rng: np.random.Generator, dimension: float, top_radius_mm: float = 30.0, branching: int = 4, levels: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Soneira-Peebles clustering: each level places ``branching`` children uniformly in a sphere ``lambda`` times smaller,
    lambda = branching ** (1 / D), so the point set has correlation dimension D between top_radius / lambda**levels and
    top_radius. Top-level centres follow the envelope."""
    lam = branching ** (1.0 / dimension)
    per_top = branching**levels
    n_top = max(1, n_quanta // per_top)
    points = env.sample(n_top, rng)
    radius = top_radius_mm
    for _ in range(levels):
        radius /= lam
        offsets = rng.normal(size=(len(points), branching, 3))
        offsets *= (radius * rng.random((len(points), branching, 1)) ** (1 / 3)) / np.linalg.norm(offsets, axis=2, keepdims=True)
        points = (points[:, None, :] + offsets).reshape(-1, 3)
    return voxelize(points, deposit_energies(len(points), rng))


# --- the estimator: energy-weighted Landy-Szalay against the random catalogue --------------------------------------------------


@dataclass(frozen=True)
class Catalogue:
    tree: cKDTree
    weights: np.ndarray
    rr: np.ndarray  # normalised random-random pair weights per bin


def _pair_counts(t1: cKDTree, t2: cKDTree, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    cumulative = t1.count_neighbors(t2, R_EDGES_MM, weights=(w1, w2), cumulative=True)
    return np.diff(np.asarray(cumulative, dtype=float))


def random_catalogue(env: Envelope, n_quanta: int, rng: np.random.Generator) -> Catalogue:
    pos, w = voxelize(env.sample(n_quanta, rng), np.ones(n_quanta))
    tree = cKDTree(pos)
    rr = _pair_counts(tree, tree, w, w)
    return Catalogue(tree, w, rr / (w.sum() ** 2 - np.sum(w**2)))


def landy_szalay(pos: np.ndarray, energy: np.ndarray, cat: Catalogue) -> np.ndarray:
    """xi(r) per distance bin for one event: (DD - 2 DR + RR) / RR with weight-normalised pair counts."""
    tree = cKDTree(pos)
    w = np.asarray(energy, dtype=float)
    dd = _pair_counts(tree, tree, w, w) / (w.sum() ** 2 - np.sum(w**2))
    dr = _pair_counts(tree, cat.tree, w, cat.weights) / (w.sum() * cat.weights.sum())
    return (dd - 2 * dr + cat.rr) / cat.rr


# --- the decision rule ------------------------------------------------------------------------------------------------------------

DELTA_CHI2 = 9.0  # frozen in the protocol before any real shower: the preferred model must win by this much
EXCESS_Z = 3.0


def fit_models(xi_events: np.ndarray, rng: np.random.Generator, draws: int = 300, r_fit_max_mm: float | None = None) -> dict[str, Any]:
    """Fit a power law A r^-g and an exponential B exp(-r/l), each plus a constant c (integral constraint), to the mean xi
    with bootstrap variances; return the chi2 of each and the excess at the smallest scale.

    ``r_fit_max_mm`` (window revision): fit only the bins with R_MID_MM <= r_fit_max_mm; the excess test stays at the smallest bin.
    ``None`` keeps the original full-range behaviour."""
    from scipy.optimize import curve_fit

    keep = np.ones(len(R_MID_MM), dtype=bool) if r_fit_max_mm is None else R_MID_MM <= r_fit_max_mm
    r_fit = R_MID_MM[keep]

    xi = np.nanmean(xi_events, axis=0)
    idx = rng.integers(0, len(xi_events), size=(draws, len(xi_events)))
    sigma = np.maximum(np.nanstd(np.nanmean(xi_events[idx], axis=1), axis=0, ddof=1), 1e-9)
    models = {
        "power": (lambda r, a, g, c: a * r ** (-g) + c, (xi[0] * R_MID_MM[0], 1.0, 0.0)),
        # a scale-free law cut off at a finite size, as any fractal inside a finite shower must be
        "power_cutoff": (lambda r, a, g, rc, c: a * r ** (-g) * np.exp(-r / rc) + c, (xi[0] * R_MID_MM[0], 1.0, 30.0, 0.0)),
        "exponential": (lambda r, b, lam, c: b * np.exp(-r / lam) + c, (xi[0] * 2.0, 10.0, 0.0)),
    }
    out: dict[str, Any] = {"xi": xi.tolist(), "sigma": sigma.tolist(), "r_fit_bins": int(keep.sum()), "excess_z_at_rmin": float(xi[0] / sigma[0])}
    for name, (f, p0) in models.items():
        try:
            p, _ = curve_fit(f, r_fit, xi[keep], p0=p0, sigma=sigma[keep], maxfev=20000)
            out[name] = {"params": p.tolist(), "chi2": float(np.sum(((xi[keep] - f(r_fit, *p)) / sigma[keep]) ** 2))}
        except (RuntimeError, ValueError):
            out[name] = {"params": None, "chi2": float("inf")}
    return out


def decide(fit: dict[str, Any]) -> str:
    """FOR if a scale-free form (pure or cut-off power law, with exponent > 0) beats the finite-range exponential by DELTA_CHI2;
    "finite range" if the exponential beats both; otherwise undecided. No excess at r_min means nothing to classify."""
    if fit["excess_z_at_rmin"] < EXCESS_Z:
        return "no excess"
    scale_free = min(
        fit[m]["chi2"] for m in ("power", "power_cutoff") if fit[m]["params"] is not None and fit[m]["params"][1] > 0
    ) if any(fit[m]["params"] is not None and fit[m]["params"][1] > 0 for m in ("power", "power_cutoff")) else float("inf")
    de = fit["exponential"]["chi2"]
    if scale_free + DELTA_CHI2 < de:
        return "FOR (scale-free)"
    if de + DELTA_CHI2 < scale_free:
        return "finite range"
    return "undecided"


TARGET_OCCUPANCY = 16_500  # median occupied voxels of real 100 GeV electrons (EXP-020 rung 2)


def calibrate_quanta(name: str, rng: np.random.Generator, target: int = TARGET_OCCUPANCY, start: int = 40_000) -> int:
    """Number of quanta per event that gives about ``target`` occupied voxels for this control (occupancy is sublinear)."""
    q = start
    for _ in range(6):
        occ = np.median([len(CONTROLS[name](q, rng)[1]) for _ in range(3)])
        q = int(q * (target / occ) ** 1.4)
        q = int(np.clip(q, 5_000, 5_000_000))
    return q


# --- the gate ---------------------------------------------------------------------------------------------------------------------

BASE = Envelope()
CONTROLS: dict[str, Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]] = {
    "S0_structureless": lambda n, rng: structureless(BASE, n, rng),
    "S1_fluctuating_envelope": lambda n, rng: structureless(
        BASE.scaled(1 + 0.15 * rng.standard_normal(), 1 + 0.15 * rng.standard_normal()), n, rng
    ),
    "F1_tracks": lambda n, rng: tracks(BASE, n, rng),
    "H_D1.5": lambda n, rng: hierarchical(BASE, n, rng, 1.5),
    "H_D2.0": lambda n, rng: hierarchical(BASE, n, rng, 2.0),
    "H_D2.5": lambda n, rng: hierarchical(BASE, n, rng, 2.5),
}


def _replicate(args: tuple[str, int, int, int]) -> dict[str, Any]:
    name, n_events, n_quanta, seed = args
    rng = np.random.default_rng([SEED, seed])
    cat = random_catalogue(BASE, 4 * n_quanta, rng)
    xi_events, occupancy = [], []
    for _ in range(n_events):
        pos, e = CONTROLS[name](n_quanta, rng)
        occupancy.append(len(e))
        xi_events.append(landy_szalay(pos, e, cat))
    fit = fit_models(np.array(xi_events), rng)
    return {"control": name, "decision": decide(fit), "median_occupancy": float(np.median(occupancy)), "fit": fit}


def run_gate(replicates: int, n_events: int, n_quanta: int, workers: int) -> Path:
    t0 = time.perf_counter()
    cal_rng = np.random.default_rng([SEED, 99])
    quanta = {name: calibrate_quanta(name, cal_rng) for name in CONTROLS} if n_quanta <= 0 else dict.fromkeys(CONTROLS, n_quanta)
    print("quanta per event:", quanta, flush=True)
    tasks = [(name, n_events, quanta[name], 1000 * i + r) for i, name in enumerate(CONTROLS) for r in range(replicates)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_replicate, tasks))
    summary: dict[str, Any] = {}
    for name in CONTROLS:
        rows = [r for r in results if r["control"] == name]
        decisions = [r["decision"] for r in rows]
        exponents = [r["fit"]["power"]["params"][1] for r in rows if r["fit"]["power"]["params"]]
        summary[name] = {
            "decision_rates": {d: decisions.count(d) / len(decisions) for d in sorted(set(decisions))},
            "median_occupancy": float(np.median([r["median_occupancy"] for r in rows])),
            "mean_xi": np.mean([r["fit"]["xi"] for r in rows], axis=0).tolist(),
            "mean_power_exponent": float(np.mean(exponents)) if exponents else None,
        }
    out = {
        "experiment": "EXP-022 gate (synthetic only)",
        "r_mid_mm": R_MID_MM.tolist(),
        "replicates": replicates,
        "events_per_replicate": n_events,
        "quanta_per_event": quanta,
        "target_occupancy": TARGET_OCCUPANCY,
        "rule": {"excess_z": EXCESS_Z, "delta_chi2": DELTA_CHI2},
        "summary": summary,
        "seconds": time.perf_counter() - t0,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "exp022_gate.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return path


# --- revisions of the first gate (window; per-event envelope) --------------------------------------------------------------------

R_FIT_MAX_MM = 25.0
_BASE_MOMENTS: tuple[float, float] | None = None


def envelope_moments(pos: np.ndarray, energy: np.ndarray) -> tuple[float, float]:
    """Energy-weighted RMS transverse radius about AXIS_MM and energy-weighted mean depth (mm) of a voxelized event."""
    w = np.asarray(energy, dtype=float)
    r2 = (pos[:, 0] - AXIS_MM[0]) ** 2 + (pos[:, 1] - AXIS_MM[1]) ** 2
    return float(np.sqrt(np.sum(w * r2) / w.sum())), float(np.sum(w * pos[:, 2]) / w.sum())


def base_moments(n_quanta: int = 2_000_000) -> tuple[float, float]:
    """(rms, mean depth) of the BASE envelope measured once with the same estimator (voxelized, heavy-tailed weights)."""
    global _BASE_MOMENTS
    if _BASE_MOMENTS is None:
        rng = np.random.default_rng([SEED, 7])
        _BASE_MOMENTS = envelope_moments(*structureless(BASE, n_quanta, rng))
    return _BASE_MOMENTS


def per_event_catalogue(pos: np.ndarray, energy: np.ndarray, n_quanta: int, rng: np.random.Generator) -> Catalogue:
    """Random catalogue from BASE moment-matched to this event (width and depth from its RMS radius and mean depth)."""
    base_rms, base_depth = base_moments()
    rms, depth = envelope_moments(pos, energy)
    return random_catalogue(BASE.scaled(rms / base_rms, depth / base_depth), 2 * n_quanta, rng)


VARIANTS: dict[str, tuple[bool, float | None]] = {  # name -> (per-event envelope, r_fit_max_mm)
    "window": (False, R_FIT_MAX_MM),
    "per_event": (True, None),
    "window+per_event": (True, R_FIT_MAX_MM),
}


def _replicate_variant(args: tuple[str, str, int, int, int]) -> dict[str, Any]:
    variant, name, n_events, n_quanta, seed = args
    per_event, r_fit_max = VARIANTS[variant]
    rng = np.random.default_rng([SEED, seed])
    cat = None if per_event else random_catalogue(BASE, 4 * n_quanta, rng)
    xi_events, occupancy = [], []
    for _ in range(n_events):
        pos, e = CONTROLS[name](n_quanta, rng)
        occupancy.append(len(e))
        xi_events.append(landy_szalay(pos, e, per_event_catalogue(pos, e, n_quanta, rng) if per_event else cat))
    fit = fit_models(np.array(xi_events), rng, r_fit_max_mm=r_fit_max)
    return {"variant": variant, "control": name, "decision": decide(fit), "median_occupancy": float(np.median(occupancy)), "fit": fit}


def run_gate_revisions(replicates: int, n_events: int, workers: int) -> Path:
    """Run the window, per-event-envelope and combined revisions on all controls; write exp022_gate_revisions.json."""
    t0 = time.perf_counter()
    cal_rng = np.random.default_rng([SEED, 99])
    quanta = {name: calibrate_quanta(name, cal_rng) for name in CONTROLS}
    print("quanta per event:", quanta, flush=True)
    base_moments()
    tasks = [
        (variant, name, n_events, quanta[name], 1000 * i + r)
        for variant in VARIANTS
        for i, name in enumerate(CONTROLS)
        for r in range(replicates)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_replicate_variant, tasks, chunksize=1))
    summary: dict[str, Any] = {}
    for variant in VARIANTS:
        summary[variant] = {}
        for name in CONTROLS:
            rows = [r for r in results if r["variant"] == variant and r["control"] == name]
            decisions = [r["decision"] for r in rows]
            exponents = [r["fit"]["power"]["params"][1] for r in rows if r["fit"]["power"]["params"]]
            summary[variant][name] = {
                "decision_rates": {d: decisions.count(d) / len(decisions) for d in sorted(set(decisions))},
                "median_occupancy": float(np.median([r["median_occupancy"] for r in rows])),
                "mean_xi": np.mean([r["fit"]["xi"] for r in rows], axis=0).tolist(),
                "mean_power_exponent": float(np.mean(exponents)) if exponents else None,
            }
    out = {
        "experiment": "EXP-022 gate revisions (synthetic only)",
        "r_mid_mm": R_MID_MM.tolist(),
        "replicates": replicates,
        "events_per_replicate": n_events,
        "quanta_per_event": quanta,
        "target_occupancy": TARGET_OCCUPANCY,
        "variants": {k: {"per_event_envelope": v[0], "r_fit_max_mm": v[1]} for k, v in VARIANTS.items()},
        "base_moments_rms_depth_mm": list(base_moments()),
        "rule": {"excess_z": EXCESS_Z, "delta_chi2": DELTA_CHI2},
        "summary": summary,
        "seconds": time.perf_counter() - t0,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "exp022_gate_revisions.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EXP-022 synthetic gate")
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--events", type=int, default=40)
    parser.add_argument("--quanta", type=int, default=0, help="0 = calibrate each control to the real occupancy")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--revisions", action="store_true", help="run the window / per-event-envelope revisions instead")
    args = parser.parse_args(argv)
    if args.revisions:
        print(run_gate_revisions(args.replicates, args.events, args.workers))
        return
    print(run_gate(args.replicates, args.events, args.quanta, args.workers))


if __name__ == "__main__":
    main()
