"""EXP-020: scale structure of electromagnetic showers beyond their smooth envelope, and its survival at AMS readout geometry.

Protocol: the EXP-020 draft, approved by the researcher on 2026-11-13 ("We should do the further tests required to test this
experiment's hypothesis"). Every result is EXPLORATORY: Geant4 11.4.1 simulation only, never AMS data.

What is measured. For each event:
- the generalized partition functions Z_q(eps) = sum_b p_b^q of the all-material fine-voxel energy (the entropy H at q = 1);
- on the near-cubic boxes from 9 to 162 mm;
- averaged over the EXP-016 grid offsets.

The null is a per-event SHELL-SHUFFLE SURROGATE. Every deposit is moved, with its energy, to a voxel drawn without replacement
from the same shell: the same depth layer and the same radial ring around the shower axis.
- It keeps: the occupancy, the multiset of deposit energies, the longitudinal profile, the radial profile at ring resolution and
  the coupling between deposit size and radius.
- It destroys: azimuthal clustering and the layer-to-layer coherence of branches.

The statistic is Delta_q(eps) = y_q(real) - mean of y_q over the surrogates, with y_q = ln Z_q (q != 1) or H (q = 1).

KNOWN BIAS (Amendment A5, found after rung 3 by the adversarial review, 2026-11-13): Delta_2 > 0 does NOT by itself mean branch
structure. Inside each ring the surrogate places deposits uniformly, which flattens the steep radial gradient of the shower core
within the ring width. Any shower with a steep core, including a structureless one, therefore gives Delta_2 > 0, growing steeply
with ring width (rung ``null_leakage``). An event with no azimuthal structure at all gives most of the real Delta_2 against the
3 mm surrogate. The C-smooth control could not see this: it was built from already-shuffled events, so it tests the
exchangeability of the machinery, not the fairness of the null. The "structure detected" reading of rungs 2 and 3 is retracted;
a null free of within-ring gradient is still to be built.

These are finite-scale descriptors of simulated deposits. A null result never means "no fractal structure".

    python -m ams_ecal.multiscale_estimators.em_scaling_surrogate null_leakage --workers 12
    python -m ams_ecal.multiscale_estimators.em_scaling_surrogate rung0
    python -m ams_ecal.multiscale_estimators.em_scaling_surrogate rung1 --workers 12
    python -m ams_ecal.multiscale_estimators.em_scaling_surrogate rung2 --workers 12
    python -m ams_ecal.multiscale_estimators.em_scaling_surrogate rung3 --workers 12
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ams_ecal.electron_model.em_production import PROJECT_ROOT
from ams_ecal.multiscale_estimators import multiscale_3d as m3
from ams_ecal.multiscale_estimators import multiscale_3d_real_controls as rc
from ams_ecal.validation import sample_definitions as sd

# --- protocol constants (frozen before any real-against-surrogate number) ---------------------------------------------------

SEED = 20261113
SCALE_INDICES = (2, 3, 4, 5, 6, 7, 8)  # m3.SCALES (3,2)...(54,36): lateral 9, 12, 18, 27, 54, 81, 162 mm (near-cubic only)
TEST_SCALES = (0, 1, 2, 3, 4, 5)  # positions in SCALE_INDICES used for decisions: 9-81 mm (162 mm is a finite-size point)
SIDE_MM = m3.EFFECTIVE_SIDE_MM[list(SCALE_INDICES)]
LATERAL_MM = np.array([3.0 * m3.SCALES[s][0] for s in SCALE_INDICES])
Q_VALUES = (0.0, 0.5, 1.0, 2.0, 3.0)  # q = 0 is an occupancy diagnostic only
Q_PRIMARY = 2.0
K_PRIMARY = 10  # surrogate realisations per event, primary surrogate
K_SECONDARY = 4  # per secondary surrogate
RING_MM_PRIMARY = 3.0
RING_MM_SECONDARY = 9.0
BOOTSTRAP = 2000
ALPHA = 0.05
MIN_ADJACENT = 2  # "structure detected": interval excludes 0, same sign, at >= 2 adjacent test scales
WORKERS = 12
RESULT_DIR = PROJECT_ROOT / "results" / "em_scaling"

MESH_X, MESH_Y, MESH_Z = m3.MESH
VOXEL_XY_MM = m3.VOXEL_MM[0]
_CENTRE = (np.arange(MESH_X) + 0.5) * VOXEL_XY_MM - MESH_X * VOXEL_XY_MM / 2  # voxel centres in mm, beam axis at 0
_XC = np.tile(_CENTRE, MESH_Y)  # flat xy cell index iy * MESH_X + ix
_YC = np.repeat(_CENTRE, MESH_X)

# readout geometry: 36 voxel layers -> 18 readout layers (2 each); 9 mm cells = 3 voxels; superlayers alternate fibre axes
READOUT_LAYERS = 18
VOXELS_PER_CELL = 3
CELLS = MESH_X // VOXELS_PER_CELL
READOUT_BOX_CELLS = (1, 2, 3, 6, 9, 18)  # 9, 18, 27, 54, 81, 162 mm along the measured coordinate
READOUT_TEST_SCALES = (0, 1, 2, 3, 4)  # 9-81 mm


def layer_measures_x() -> np.ndarray:
    """True for readout layers that measure x (fibres along y). Taken from the project geometry, not hard-coded."""
    from ams_ecal.detector.geometry import load_geometry
    from ams_ecal.detector.projection import layer_measures_x as lmx

    return lmx(load_geometry(PROJECT_ROOT / "configs" / "geometry.yaml"), READOUT_LAYERS)


# --- the measure -------------------------------------------------------------------------------------------------------------


def _measures_of_shares(p: np.ndarray) -> np.ndarray:
    values = np.empty(len(Q_VALUES))
    for k, q in enumerate(Q_VALUES):
        if q == 1.0:
            values[k] = float(-np.sum(p * np.log(p)))
        elif q == 0.0:
            values[k] = float(np.log(len(p)))
        else:
            values[k] = float(np.log(np.sum(p**q)))
    return values


def log_measures(
    ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, energy: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """``(len(Q_VALUES), len(SCALE_INDICES))``: offset-averaged ln Z_q (q != 1) and entropy H (q = 1) at each scale."""
    energy = np.asarray(energy, dtype=float)
    keep = energy > 0
    ix, iy, iz = (np.asarray(a)[keep].astype(np.int64) for a in (ix, iy, iz))
    energy = energy[keep]
    out = np.zeros((len(Q_VALUES), len(SCALE_INDICES)))
    for offset in offsets:
        for j, s in enumerate(SCALE_INDICES):
            kx, kz = m3.SCALES[s]
            out[:, j] += _measures_of_shares(rc.occupied_box_shares(ix, iy, iz, energy, offset, kx, kz))
    return out / len(offsets)


def local_dimensions(y: np.ndarray, side_mm: np.ndarray = SIDE_MM) -> np.ndarray:
    """``(..., nq, nscale - 1)``: D_q between adjacent scales.

    For q != 1 it is d ln Z_q / ((q - 1) d ln eps); for q = 1 it is -dH / d ln eps.
    """
    y = np.asarray(y, dtype=float)
    dy = np.diff(y, axis=-1) / np.diff(np.log(side_mm))
    out = np.empty_like(dy)
    for k, q in enumerate(Q_VALUES):
        out[..., k, :] = -dy[..., k, :] if q == 1.0 else dy[..., k, :] / (q - 1.0)
    return out


# --- the shell-shuffle surrogate -----------------------------------------------------------------------------------------------


def shower_axis(ix: np.ndarray, iy: np.ndarray, energy: np.ndarray) -> tuple[float, float]:
    """Energy-weighted transverse centroid in mm (normal incidence: the axis is parallel to z)."""
    w = np.asarray(energy, dtype=float)
    return float(np.dot(w, _CENTRE[ix]) / w.sum()), float(np.dot(w, _CENTRE[iy]) / w.sum())


def azimuthal_cascade(rng: np.random.Generator, weight: float, levels: int = 6) -> Callable[[np.ndarray], np.ndarray]:
    """A random binomial multiplicative cascade on the azimuth.

    It has 2**levels bins, weights (w, 1 - w) in random order and a random phase; ``weight = 0.5`` is uniform. Returns g(phi) > 0.
    Used only to PLANT clustering in the positive control.
    """
    g = np.ones(1)
    for _ in range(levels):
        left = np.where(rng.random(len(g)) < 0.5, weight, 1.0 - weight)
        g = np.column_stack([g * left, g * (1.0 - left)]).ravel()
    phase = rng.random() * 2 * np.pi
    bins = len(g)

    def density(phi: np.ndarray) -> np.ndarray:
        k = np.floor(((phi + phase) % (2 * np.pi)) / (2 * np.pi) * bins).astype(np.int64)
        return g[np.clip(k, 0, bins - 1)] * bins

    return density


def shell_shuffle(
    ix: np.ndarray,
    iy: np.ndarray,
    iz: np.ndarray,
    energy: np.ndarray,
    rng: np.random.Generator,
    ring_mm: float = RING_MM_PRIMARY,
    per_layer_axis: bool = False,
    azimuth_density: Callable[[np.ndarray], np.ndarray] | None = None,
    axis: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Move every deposit, with its energy, to a voxel drawn without replacement from its (depth layer, radial ring) shell.

    ``axis`` is the shower axis in mm. Amendment A3: the primary uses the stored beam entry point, which is the true axis at
    normal incidence. An axis estimated from the deposits makes even a perfectly smooth event look structured: the rung 1
    null failed with size 1.0. If ``axis`` is None, the energy centroid is used (kept for tests only).
    ``per_layer_axis`` centres the rings on each layer's own energy centroid; this secondary is descriptive only.
    ``azimuth_density`` is for the positive control only: it biases the drawn positions by g(phi) around the axis, planting
    azimuthal clustering that is coherent in depth.
    """
    ix, iy, iz = (np.asarray(a, dtype=np.int64) for a in (ix, iy, iz))
    energy = np.asarray(energy, dtype=float)
    new_ix, new_iy, new_e = np.empty_like(ix), np.empty_like(iy), np.empty_like(energy)
    axis = shower_axis(ix, iy, energy) if axis is None else (float(axis[0]), float(axis[1]))
    cache: dict[tuple[float, float], tuple[np.ndarray, ...]] = {}
    for layer in np.unique(iz):
        members = np.flatnonzero(iz == layer)
        ax = shower_axis(ix[members], iy[members], energy[members]) if per_layer_axis else axis
        if ax not in cache:
            dx, dy = _XC - ax[0], _YC - ax[1]
            ring_xy = np.floor(np.hypot(dx, dy) / ring_mm).astype(np.int64)
            order = np.argsort(ring_xy, kind="stable")
            counts = np.bincount(ring_xy)
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            cache[ax] = (ring_xy, order, counts, starts, np.arctan2(dy, dx))
        ring_xy, order, counts, starts, phi_xy = cache[ax]
        rings = ring_xy[iy[members] * MESH_X + ix[members]]
        for ring in np.unique(rings):
            sel = members[rings == ring]
            candidates = order[starts[ring] : starts[ring] + counts[ring]]
            if azimuth_density is None:
                pick = rng.choice(len(candidates), size=len(sel), replace=False)
            else:
                w = azimuth_density(phi_xy[candidates])
                pick = rng.choice(len(candidates), size=len(sel), replace=False, p=w / w.sum())
            chosen = candidates[pick]
            new_ix[sel] = chosen % MESH_X
            new_iy[sel] = chosen // MESH_X
            new_e[sel] = rng.permutation(energy[sel])
    return new_ix, new_iy, iz.copy(), new_e


# --- readout geometry (per view) ---------------------------------------------------------------------------------------------


def project_to_readout(
    ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, energy: np.ndarray, measures_x: np.ndarray
) -> np.ndarray:
    """``(18, 72)`` all-material energy in the readout geometry: layer = iz // 2; cell = (ix or iy) // 3, by the layer's view."""
    layer = np.asarray(iz) // (MESH_Z // READOUT_LAYERS)
    coord = np.where(measures_x[layer], ix, iy) // VOXELS_PER_CELL
    grid = np.zeros(READOUT_LAYERS * CELLS)
    np.add.at(grid, layer * CELLS + coord, energy)
    return grid.reshape(READOUT_LAYERS, CELLS)


def view_log_measures(grid: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``(len(Q_VALUES), len(READOUT_BOX_CELLS))`` for one view: 1D boxes of k cells within each layer, every offset averaged."""
    image = np.clip(np.asarray(grid, dtype=float)[rows], 0.0, None)
    total = image.sum()
    out = np.full((len(Q_VALUES), len(READOUT_BOX_CELLS)), np.nan)
    if total <= 0:
        return out
    n_rows = image.shape[0]
    for j, k in enumerate(READOUT_BOX_CELLS):
        acc = np.zeros(len(Q_VALUES))
        for offset in range(k):
            padded = np.concatenate([np.zeros((n_rows, offset)), image, np.zeros((n_rows, k))], axis=1)
            n_box = padded.shape[1] // k
            boxes = padded[:, : n_box * k].reshape(n_rows, n_box, k).sum(axis=2).ravel()
            acc += _measures_of_shares(boxes[boxes > 0] / total)
        out[:, j] = acc / k
    return out


# --- one event -------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EventInput:
    ix: np.ndarray
    iy: np.ndarray
    iz: np.ndarray
    energy: np.ndarray
    seed: int
    fibre_grid: np.ndarray | None = None  # (18, 72) real fibre readout; real events only
    axis: tuple[float, float] | None = None  # beam entry point (mm); the shower axis at normal incidence (amendment A3)


SURROGATES = {
    "primary": (RING_MM_PRIMARY, False, K_PRIMARY),
    "ring9": (RING_MM_SECONDARY, False, K_SECONDARY),
    "layer_axis": (RING_MM_PRIMARY, True, K_SECONDARY),
}


def event_record(event: EventInput, offsets: np.ndarray, measures_x: np.ndarray, readout: bool = False) -> dict[str, np.ndarray]:
    """The real and surrogate measures of one event: the primary surrogate K_PRIMARY times, each secondary K_SECONDARY times."""
    rng = np.random.default_rng([int(event.seed), SEED, 1])
    real = (event.ix, event.iy, event.iz, event.energy)
    centroid = shower_axis(np.asarray(event.ix), np.asarray(event.iy), np.asarray(event.energy))
    rec: dict[str, np.ndarray] = {
        "n_occupied": np.array(int(np.count_nonzero(np.asarray(event.energy) > 0))),
        "y_real": log_measures(*real, offsets),
        "centroid_offset_mm": np.array(
            np.hypot(centroid[0] - event.axis[0], centroid[1] - event.axis[1]) if event.axis is not None else np.nan
        ),
    }
    view_rows = {"x": measures_x, "y": ~measures_x}
    if readout:
        grid_real = project_to_readout(*real, measures_x)
        for v, rows in view_rows.items():
            rec[f"view_{v}_real"] = view_log_measures(grid_real, rows)
            if event.fibre_grid is not None:
                rec[f"view_{v}_fibre"] = view_log_measures(event.fibre_grid, rows)
    for name, (ring_mm, per_layer, k) in SURROGATES.items():
        ys: list[np.ndarray] = []
        views: dict[str, list[np.ndarray]] = {v: [] for v in view_rows}
        for _ in range(k):
            s = shell_shuffle(*real, rng, ring_mm=ring_mm, per_layer_axis=per_layer, axis=event.axis)
            ys.append(log_measures(*s, offsets))
            if readout and name == "primary":
                grid_s = project_to_readout(*s, measures_x)
                for v, rows in view_rows.items():
                    views[v].append(view_log_measures(grid_s, rows))
        rec[f"y_surr_{name}"] = np.mean(ys, axis=0)
        if name == "primary":
            rec["y_surr_primary_sd"] = np.std(ys, axis=0, ddof=1)
            if readout:
                for v in view_rows:
                    rec[f"view_{v}_surr"] = np.mean(views[v], axis=0)
    return rec


# --- ensemble statistics ---------------------------------------------------------------------------------------------------


def bootstrap_mean(
    values: np.ndarray, rng: np.random.Generator, draws: int = BOOTSTRAP
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean over events (axis 0) and its percentile event-bootstrap interval.

    Whole events are resampled together, carrying all their q values and scales.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    idx = rng.integers(0, n, size=(draws, n))
    means = np.nanmean(values[idx], axis=1)
    lo, hi = np.nanpercentile(means, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=0)
    return np.nanmean(values, axis=0), lo, hi


def structure_detected(lo: np.ndarray, hi: np.ndarray, scales: Sequence[int] = TEST_SCALES) -> tuple[bool, int]:
    """Whether the interval excludes 0 with the same sign at >= MIN_ADJACENT adjacent test scales. Returns (detected, sign)."""
    for sign in (1, -1):
        excluded = (np.asarray(lo) > 0) if sign == 1 else (np.asarray(hi) < 0)
        run = 0
        for s in scales:
            run = run + 1 if excluded[s] else 0
            if run >= MIN_ADJACENT:
                return True, sign
    return False, 0


def q_index(q: float) -> int:
    return Q_VALUES.index(q)


def plateau_test(local_d: np.ndarray, rng: np.random.Generator, intervals: Sequence[int]) -> dict[str, float]:
    """Wald test that the mean local slopes over ``intervals`` are equal, using the event-bootstrap covariance of the means."""
    from scipy.stats import chi2

    x = np.asarray(local_d, dtype=float)[:, list(intervals)]
    x = x[np.all(np.isfinite(x), axis=1)]
    n = len(x)
    boot = x[rng.integers(0, n, size=(BOOTSTRAP, n))].mean(axis=1)
    mean = x.mean(axis=0)
    contrast = np.diff(np.eye(len(mean)), axis=0)  # successive differences
    d = contrast @ mean
    v = contrast @ np.cov(boot, rowvar=False) @ contrast.T
    stat = float(d @ np.linalg.solve(v, d))
    return {
        "wald": stat,
        "dof": float(len(d)),
        "p_value": float(chi2.sf(stat, len(d))),
        "range": float(mean.max() - mean.min()),
        "mean_slope": float(np.mean(mean)),
    }


# --- data access -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    key: str
    directory: Path
    energy_gev: float
    n_events: int | None  # None = all


def source_directory(sample: str, energy_gev: float) -> Path:
    """The directory of a registered, non-sealed sample at one energy, found through ``sample_definitions.locate``."""
    if sd.SAMPLES[sample].held_out is sd.HeldOutPolicy.SEALED:
        raise sd.SampleError(f"{sample} is sealed")
    return sd.locate(sample) / f"E{energy_gev:g}GeV"


def sources(rung: str) -> list[Source]:
    hep = PROJECT_ROOT / "data" / "geant4_highenergy_pilot_electron" / "pilot"
    primary = [Source(f"electron_{e}GeV", hep / f"E{e}GeV", float(e), None) for e in (200, 400, 800)]
    primary.append(Source("electron_100GeV", source_directory("electron_development_large", 100.0), 100.0, 2000))
    if rung == "rung2":
        return primary
    if rung == "rung3":
        scan = [
            Source(f"electron_{e}GeV", source_directory("electron_development_large", float(e)), float(e), 2000)
            for e in (10, 20, 50)
        ]
        variants = [
            Source(f"{name}_{e}GeV", source_directory(name, float(e)), float(e), 2000)
            for name in ("electron_cut_0p1mm", "electron_emz", "electron_emv")
            for e in (20, 100)
        ]
        return scan + variants
    raise ValueError(rung)


def load_events(source: Source, with_fibre: bool) -> list[EventInput]:
    """The first ``n_events`` events by ``event_index``: fine voxels, plus the fibre readout grid if asked."""
    if "sealed" in str(source.directory).lower():
        raise sd.SampleError("EXP-020 never reads a sealed set")
    keys = ["event_index", "seed", "entry_x_mm", "entry_y_mm", "fine_offsets", "fine_index", "fine_edep_mev"]
    if with_fibre:
        keys.append("readout_grid_mev")
    with np.load(source.directory / "events.npz") as data:
        arrays = {k: data[k] for k in keys}
    order = np.argsort(arrays["event_index"], kind="stable")
    if source.n_events is not None:
        order = order[: source.n_events]
    out = []
    for row in order:
        start, stop = arrays["fine_offsets"][row : row + 2]
        ix, iy, iz = m3.unravel(arrays["fine_index"][start:stop].astype(np.int64))
        out.append(
            EventInput(
                ix=ix,
                iy=iy,
                iz=iz,
                energy=arrays["fine_edep_mev"][start:stop].astype(np.float64),
                seed=int(arrays["seed"][row]),
                fibre_grid=arrays["readout_grid_mev"][row].astype(np.float64) if with_fibre else None,
                axis=(float(arrays["entry_x_mm"][row]), float(arrays["entry_y_mm"][row])),
            )
        )
    return out


# --- parallel driver -------------------------------------------------------------------------------------------------------


def _record_chunk(args: tuple[list[EventInput], bool, str, float]) -> list[dict[str, np.ndarray]]:
    events, readout, mode, weight = args
    offsets = rc.grid_offsets()
    measures_x = layer_measures_x()
    out = []
    for ev in events:
        if mode == "real":
            target = ev
        else:  # controls: rebuild the event as its own smooth (or clustered) version, then treat it as "real"
            rng = np.random.default_rng([ev.seed, SEED, 2, round(weight * 1000)])
            density = None if mode == "smooth" else azimuthal_cascade(rng, weight)
            s = shell_shuffle(ev.ix, ev.iy, ev.iz, ev.energy, rng, azimuth_density=density, axis=ev.axis)
            target = EventInput(*s, seed=ev.seed + 7919, axis=ev.axis)
        out.append(event_record(target, offsets, measures_x, readout=readout))
    return out


def run_records(
    events: list[EventInput], workers: int, readout: bool = False, mode: str = "real", weight: float = 0.5
) -> dict[str, np.ndarray]:
    tasks = [(events[i : i + 10], readout, mode, weight) for i in range(0, len(events), 10)]
    if workers <= 1:
        results = [_record_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_record_chunk, tasks))
    flat = [r for chunk in results for r in chunk]
    return {k: np.stack([r[k] for r in flat]) for k in flat[0]}


# --- summaries -------------------------------------------------------------------------------------------------------------


def summarise(records: dict[str, np.ndarray], rng: np.random.Generator, readout: bool = False) -> dict[str, Any]:
    """The summary of one event set:
    - Delta_q per scale (mean and interval) for each surrogate;
    - the local slopes of the real events and of the primary surrogate;
    - the Q1 reading.
    """
    out: dict[str, Any] = {
        "n_events": len(records["y_real"]),
        "median_occupied_voxels": float(np.median(records["n_occupied"])),
        "centroid_offset_mm_percentiles_50_90": np.nanpercentile(records["centroid_offset_mm"], [50, 90]).tolist(),
    }
    qi = q_index(Q_PRIMARY)
    for name in SURROGATES:
        mean, lo, hi = bootstrap_mean(records["y_real"] - records[f"y_surr_{name}"], rng)
        detected, sign = structure_detected(lo[qi], hi[qi])
        out[f"delta_{name}"] = {
            "mean": mean.tolist(),
            "low": lo.tolist(),
            "high": hi.tolist(),
            "q2_structure_detected": detected,
            "q2_sign": sign,
        }
    for label, key in (("real", "y_real"), ("surrogate", "y_surr_primary")):
        d = local_dimensions(records[key])
        mean, lo, hi = bootstrap_mean(d, rng)
        out[f"local_dimension_{label}"] = {"mean": mean.tolist(), "low": lo.tolist(), "high": hi.tolist()}
        out[f"plateau_{label}"] = {
            f"q{q:g}": plateau_test(d[:, q_index(q), :], rng, intervals=range(len(TEST_SCALES) - 1))
            for q in (0.5, 1.0, 2.0)
        }
    if readout:
        for v in ("x", "y"):
            for other in ("surr", "fibre"):
                key = f"view_{v}_{other}"
                if key not in records:
                    continue
                mean, lo, hi = bootstrap_mean(records[f"view_{v}_real"] - records[key], rng)
                det, sign = structure_detected(lo[qi], hi[qi], READOUT_TEST_SCALES)
                out[f"view_{v}_real_minus_{other}"] = {
                    "mean": mean.tolist(),
                    "low": lo.tolist(),
                    "high": hi.tolist(),
                    "q2_structure_detected": det,
                    "q2_sign": sign,
                }
    return out


# --- rung 0: 100 GeV admissibility (EXP-016 rule) and estimator recovery ---------------------------------------------------------


def _admissibility_chunk(events: list[EventInput]) -> list[tuple[bool, float]]:
    offsets = rc.grid_offsets()
    out = []
    for ev in events:
        profile = rc.offset_averaged_profile(ev.ix, ev.iy, ev.iz, ev.energy, offsets)
        fit = rc.fit_saturation(profile.mean_occupied_boxes, profile.n_occupied_voxels)
        out.append((fit.accepted, fit.saturation_side_mm))
    return out


def admissibility(events: list[EventInput], workers: int) -> dict[str, Any]:
    chunks = [events[i : i + 20] for i in range(0, len(events), 20)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = [r for chunk in pool.map(_admissibility_chunk, chunks) for r in chunk]
    accepted = np.array([a for a, _ in results])
    eps_star = np.array([e for _, e in results])
    window = tuple(SCALE_INDICES[s] for s in TEST_SCALES)
    k = m3.WINDOWS.index(window)
    out: dict[str, Any] = {
        "window_scale_indices": list(window),
        "window_lateral_mm": [float(LATERAL_MM[s]) for s in TEST_SCALES],
    }
    for delta in (rc.DELTA_PRIMARY, rc.DELTA_SENSITIVITY):
        out[f"delta_{delta}_admissible_fraction"] = float(rc.admissible_windows(eps_star, accepted, delta)[:, k].mean())
    out["fit_accepted_fraction"] = float(accepted.mean())
    out["median_saturation_side_mm"] = float(np.median(eps_star[np.isfinite(eps_star)]))
    out["rule_90_percent"] = bool(out[f"delta_{rc.DELTA_PRIMARY}_admissible_fraction"] >= 0.90)
    return out


def known_measures(rng: np.random.Generator, n_hits: int) -> dict[str, tuple[np.ndarray, ...]]:
    """Equal-quanta hits of three measures of known structure:
    - a uniform cube (D = 3);
    - a uniform plane (D = 2);
    - the EXP-010 multiplicative cascade.
    """
    c0, half = MESH_X // 2, 27  # 162 mm wide, centred on the axis, full depth
    cube = (
        rng.integers(c0 - half, c0 + half, n_hits),
        rng.integers(c0 - half, c0 + half, n_hits),
        rng.integers(0, MESH_Z, n_hits),
    )
    plane = (rng.integers(c0 - half, c0 + half, n_hits), np.full(n_hits, c0), rng.integers(0, MESH_Z, n_hits))
    return {
        "uniform_cube_D3": m3._event_from_hits(*cube),
        "uniform_plane_D2": m3._event_from_hits(*plane),
        "cascade_exp010": m3._event_from_hits(*m3.sample_cascade(n_hits, rng)),
        **shower_sized_measures(rng, n_hits),
    }


SHOWER_SIZED_RADIUS_MM = 36.0  # about two Moliere radii of this calorimeter (R_M about 18-20 mm)


def shower_sized_measures(rng: np.random.Generator, n_hits: int) -> dict[str, tuple[np.ndarray, ...]]:
    """Exact-dimension objects of shower-like transverse size (amendment A2 calibration):
    - a uniform cylinder of radius 36 mm along z (D = 3);
    - a uniform disc of radius 36 mm in a single voxel layer (D = 2).
    """
    r = SHOWER_SIZED_RADIUS_MM * np.sqrt(rng.random(n_hits))
    phi = rng.random(n_hits) * 2 * np.pi
    ix = np.clip(np.floor((r * np.cos(phi) + MESH_X * VOXEL_XY_MM / 2) / VOXEL_XY_MM), 0, MESH_X - 1).astype(np.int64)
    iy = np.clip(np.floor((r * np.sin(phi) + MESH_Y * VOXEL_XY_MM / 2) / VOXEL_XY_MM), 0, MESH_Y - 1).astype(np.int64)
    return {
        "cylinder_r36mm_D3": m3._event_from_hits(ix, iy, rng.integers(0, MESH_Z, n_hits)),
        "disc_r36mm_D2": m3._event_from_hits(ix, iy, np.full(n_hits, MESH_Z // 2)),
    }


def plateau_calibration(rng: np.random.Generator, n_events: int = 300, n_hits: int = 30_000) -> dict[str, Any]:
    """Amendment A2: does the plateau test accept a constant slope for exact-dimension objects of shower-like size?

    ``n_events`` independent realisations per object at a hit number giving a realistic occupancy; the Wald test of equal mean
    local slopes is applied over the same intervals as for showers (9-81 mm). If it rejects for these exact objects, a rejection
    for showers cannot be read as "no power law", and Q2 is reported as range-limited.
    """
    offsets = rc.grid_offsets()
    out: dict[str, Any] = {}
    for name in ("cylinder_r36mm_D3", "disc_r36mm_D2"):
        d = np.stack([local_dimensions(log_measures(*shower_sized_measures(rng, n_hits)[name], offsets)) for _ in range(n_events)])
        out[name] = {
            "mean_local_dimension_q2": d[:, q_index(2.0), :].mean(axis=0).tolist(),
            "mean_local_dimension_q0": d[:, q_index(0.0), :].mean(axis=0).tolist(),
            "plateau_q2_9_81mm": plateau_test(d[:, q_index(2.0), :], rng, intervals=range(len(TEST_SCALES) - 1)),
            "plateau_q2_9_27mm": plateau_test(d[:, q_index(2.0), :], rng, intervals=range(3)),
        }
    return out


def estimator_recovery(rng: np.random.Generator, replicates: int = 20) -> dict[str, Any]:
    offsets = rc.grid_offsets()
    out: dict[str, Any] = {}
    for n_hits in (20_000, 60_000):
        rows: dict[str, list[np.ndarray]] = {}
        for _ in range(replicates):
            for name, ev in known_measures(rng, n_hits).items():
                rows.setdefault(name, []).append(local_dimensions(log_measures(*ev, offsets)))
        out[f"hits_{n_hits}"] = {name: np.mean(v, axis=0).tolist() for name, v in rows.items()}
    return out


# --- rung drivers ---------------------------------------------------------------------------------------------------------


def git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("git", "rev-parse", "HEAD"), "dirty_src": run("git", "status", "--porcelain", "--", "src").splitlines()}


def _write(name: str, payload: dict[str, Any]) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / name
    header = {
        "experiment": "EXP-020",
        "status": "EXPLORATORY (Geant4 simulation only)",
        "git": git_state(),
        "constants": {
            "seed": SEED,
            "lateral_mm": LATERAL_MM.tolist(),
            "effective_side_mm": SIDE_MM.tolist(),
            "test_scales_lateral_mm": [float(LATERAL_MM[s]) for s in TEST_SCALES],
            "q_values": list(Q_VALUES),
            "surrogates": {k: {"ring_mm": v[0], "per_layer_axis": v[1], "realisations": v[2]} for k, v in SURROGATES.items()},
            "bootstrap": BOOTSTRAP,
            "readout_box_cells": list(READOUT_BOX_CELLS),
        },
    }
    path.write_text(json.dumps({**header, **payload}, indent=1), encoding="utf-8")
    return path


def rung0(workers: int) -> Path:
    t0 = time.perf_counter()
    events = load_events(sources("rung2")[-1], with_fibre=False)
    result: dict[str, Any] = {"rung": 0, "admissibility_100GeV": admissibility(events, workers)}
    result["estimator_recovery"] = estimator_recovery(np.random.default_rng([SEED, 0]))
    result["seconds"] = time.perf_counter() - t0
    return _write("exp020_rung0.json", result)


def rung0b(workers: int) -> Path:
    """Amendment A2 calibration (written after rung 0, before rung 1 and before any real-against-surrogate number)."""
    del workers
    t0 = time.perf_counter()
    result: dict[str, Any] = {"rung": "0b", "plateau_calibration": plateau_calibration(np.random.default_rng([SEED, 10]))}
    result["seconds"] = time.perf_counter() - t0
    return _write("exp020_rung0b_plateau_calibration.json", result)


CONTROL_POOL = 2000
CONTROL_REPLICATES = 200
CONTROL_N = 300
CLUSTER_WEIGHTS = (0.55, 0.65, 0.75)


def replicate_rates(records: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, Any]:
    """The share of subsampled replicates in which Q1 reads "structure detected".

    Each replicate is N = CONTROL_N events drawn without replacement from the pool.
    """
    qi = q_index(Q_PRIMARY)
    delta = records["y_real"][:, qi] - records["y_surr_primary"][:, qi]
    n = len(delta)
    detected, positive = 0, 0
    for _ in range(CONTROL_REPLICATES):
        _, lo, hi = bootstrap_mean(delta[rng.choice(n, CONTROL_N, replace=False)], rng, draws=500)
        det, sign = structure_detected(lo, hi)
        detected += det
        positive += sign == 1
    mean_by_scale = np.mean(delta, axis=0)
    return {
        "detected_rate": detected / CONTROL_REPLICATES,
        "positive_sign_rate": positive / CONTROL_REPLICATES,
        "mean_delta2_by_scale": mean_by_scale.tolist(),
        "max_mean_delta2_test_scales": float(np.max(mean_by_scale[list(TEST_SCALES)])),
    }


def rung1(workers: int) -> Path:
    t0 = time.perf_counter()
    pool_events = load_events(sources("rung2")[-1], with_fibre=False)[:CONTROL_POOL]
    rng = np.random.default_rng([SEED, 1])
    result: dict[str, Any] = {"rung": 1, "pool": "electron_development_large 100 GeV, first 2000 events, rebuilt as controls"}
    smooth = run_records(pool_events, workers, mode="smooth")
    result["c_smooth"] = replicate_rates(smooth, rng)
    result["c_smooth_summary"] = summarise(smooth, rng)
    cluster = {}
    for w in CLUSTER_WEIGHTS:
        cluster[f"w{w:g}"] = replicate_rates(run_records(pool_events, workers, mode="cluster", weight=w), rng)
        print(f"cluster w={w}", cluster[f"w{w:g}"]["detected_rate"], flush=True)
    result["c_cluster"] = cluster
    size = result["c_smooth"]["detected_rate"]
    detectable = [w for w in CLUSTER_WEIGHTS if cluster[f"w{w:g}"]["detected_rate"] >= 0.80]
    w_min = min(detectable) if detectable else None
    result["frozen_thresholds"] = {
        "size": size,
        "size_ok": bool(size <= 0.05),
        "smallest_detectable_weight": w_min,
        "equivalence_margin_m": None if w_min is None else 0.5 * cluster[f"w{w_min:g}"]["max_mean_delta2_test_scales"],
        "plateau": "Wald test of equal mean local slopes (event-bootstrap covariance); p > 0.05 = consistent with a constant slope",
    }
    result["seconds"] = time.perf_counter() - t0
    return _write("exp020_rung1.json", result)


def _rung_real(rung: str, workers: int) -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    rng = np.random.default_rng([SEED, 2 if rung == "rung2" else 3])
    for source in sources(rung):
        t = time.perf_counter()
        records = run_records(load_events(source, with_fibre=True), workers, readout=True)
        summary = summarise(records, rng, readout=True)
        summary["seconds"] = time.perf_counter() - t
        summary["directory"] = str(source.directory)
        out[source.key] = summary
        np.savez_compressed(RESULT_DIR / f"exp020_{rung}_{source.key}_records.npz", **records)
        print(source.key, summary["n_events"], f"{summary['seconds']:.0f}s", flush=True)
    return out


def rung2(workers: int) -> Path:
    t0 = time.perf_counter()
    result: dict[str, Any] = {"rung": 2, "sets": _rung_real("rung2", workers)}
    result["seconds"] = time.perf_counter() - t0
    return _write("exp020_rung2.json", result)


def rung3(workers: int) -> Path:
    t0 = time.perf_counter()
    result: dict[str, Any] = {"rung": 3, "sets": _rung_real("rung3", workers)}
    result["seconds"] = time.perf_counter() - t0
    return _write("exp020_rung3.json", result)


LEAKAGE_RINGS_MM = (1.5, 3.0, 6.0, 9.0)
LEAKAGE_EVENTS = 200
LEAKAGE_K = 3


def _leakage_chunk(events: list[EventInput]) -> list[dict[str, np.ndarray]]:
    """Per event: Delta (all q, all scales) against shell shuffles of each ring width, and the azimuth-free reference.

    The azimuth-free reference is the event shuffled at 1.5 mm rings (azimuthal and branch structure removed, the radial profile
    kept at 1.5 mm), then compared against the 3 mm surrogate exactly as a real event is. Whatever Delta it shows is produced by
    the 3 mm null itself, not by any structure in the event.
    """
    offsets = rc.grid_offsets()
    out = []
    for ev in events:
        rng = np.random.default_rng([int(ev.seed), SEED, 5])
        real = (ev.ix, ev.iy, ev.iz, ev.energy)
        y_real = log_measures(*real, offsets)
        rec: dict[str, np.ndarray] = {}
        for ring in LEAKAGE_RINGS_MM:
            ys = [log_measures(*shell_shuffle(*real, rng, ring_mm=ring, axis=ev.axis), offsets) for _ in range(LEAKAGE_K)]
            rec[f"delta_ring{ring:g}"] = y_real - np.mean(ys, axis=0)
        smooth = shell_shuffle(*real, rng, ring_mm=1.5, axis=ev.axis)
        y_smooth = log_measures(*smooth, offsets)
        ys = [log_measures(*shell_shuffle(*smooth, rng, ring_mm=RING_MM_PRIMARY, axis=ev.axis), offsets) for _ in range(LEAKAGE_K)]
        rec["delta_azimuth_free_vs_ring3"] = y_smooth - np.mean(ys, axis=0)
        out.append(rec)
    return out


def null_leakage(workers: int) -> Path:
    """Amendment A5 diagnostic: how much of Delta_2 against the 3 mm shell shuffle the null itself produces."""
    t0 = time.perf_counter()
    rng = np.random.default_rng([SEED, 50])
    hep = PROJECT_ROOT / "data" / "geant4_highenergy_pilot_electron" / "pilot"
    chosen = [
        Source("electron_100GeV", source_directory("electron_development_large", 100.0), 100.0, LEAKAGE_EVENTS),
        Source("electron_400GeV", hep / "E400GeV", 400.0, LEAKAGE_EVENTS),
    ]
    result: dict[str, Any] = {
        "rung": "null_leakage (Amendment A5, post hoc)",
        "rings_mm": list(LEAKAGE_RINGS_MM),
        "realisations": LEAKAGE_K,
        "sets": {},
    }
    for source in chosen:
        events = load_events(source, with_fibre=False)
        chunks = [events[i : i + 10] for i in range(0, len(events), 10)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            flat = [r for chunk in pool.map(_leakage_chunk, chunks) for r in chunk]
        summary: dict[str, Any] = {"n_events": len(flat)}
        for key in flat[0]:
            mean, lo, hi = bootstrap_mean(np.stack([r[key] for r in flat]), rng)
            qi = q_index(Q_PRIMARY)
            summary[key] = {"q2_mean": mean[qi].tolist(), "q2_low": lo[qi].tolist(), "q2_high": hi[qi].tolist()}
        result["sets"][source.key] = summary
        print(source.key, {k: round(v["q2_mean"][0], 4) for k, v in summary.items() if k != "n_events"}, flush=True)
    result["seconds"] = time.perf_counter() - t0
    return _write("exp020_null_leakage.json", result)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EXP-020 EM shower scale structure")
    parser.add_argument("rung", choices=("rung0", "rung0b", "rung1", "rung2", "rung3", "null_leakage"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args(argv)
    rungs = {"rung0": rung0, "rung0b": rung0b, "rung1": rung1, "rung2": rung2, "rung3": rung3, "null_leakage": null_leakage}
    print(rungs[args.rung](args.workers))


if __name__ == "__main__":
    main()
