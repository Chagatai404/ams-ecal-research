"""Shower variables as defined in published AMS electron/proton work, computed on ``(events, 18, 72)`` readout grids.

Sources
- S. Li et al., Radiat. Detect. Technol. Methods 8 (2024) 1614, pp. 1615-1616: r_i, sigma_i, r3_i, sigma_shower.
- D. Crespo Roces, PhD thesis, PDF pp. 72-75 and 84: shower maximum, rear leakage, energy per hit, energy within 2 cm.

Project choices the sources do not fix
- The shower axis is a straight line per view, fitted to the layer centroids with the layer energies as weights. Each centroid uses
  the hottest cell of the layer and its two neighbours on each side. The x and y views are never mixed.
- Lateral distances are in units of cells (9 mm), longitudinal ones in layers.

Coordinates: cell ``c`` covers ``[c, c + 1)``, so its centre is at ``c + 0.5``. Layer ``i`` is centred at depth ``(i + 0.5) * 9.25 mm``.
"""

from __future__ import annotations

import numpy as np

LAYERS, CELLS = 18, 72
CELL_PITCH_MM = 9.0
LAYER_THICKNESS_MM = 9.25
CENTROID_HALF_WIDTH = 2


def _centroid_near_maximum(grids: np.ndarray) -> np.ndarray:
    """Energy centroid per layer, in cell coordinates, from the hottest cell and its neighbours (0 where the layer is empty)."""

    hottest = grids.argmax(axis=2)[..., None]
    cell = np.arange(CELLS)
    local = np.where(np.abs(cell - hottest) <= CENTROID_HALF_WIDTH, grids, 0.0)
    total = local.sum(axis=2)
    return np.divide((local * (cell + 0.5)).sum(axis=2), total, out=np.zeros_like(total), where=total > 0)


def fit_shower_axis(grids: np.ndarray, measures_x: np.ndarray) -> np.ndarray:
    """``(events, 18)`` position of the fitted axis in the measured coordinate of each layer, in cell coordinates.

    With fewer than two hit layers in a view the slope is zero; with none, the axis is at the centre of the face."""

    grids = np.asarray(grids, dtype=float)
    centroid = _centroid_near_maximum(grids)
    weight_all = grids.sum(axis=2)
    depth = np.arange(LAYERS, dtype=float)
    axis = np.full((len(grids), LAYERS), CELLS / 2)
    for view in (np.asarray(measures_x, bool), ~np.asarray(measures_x, bool)):
        w, c, z = weight_all[:, view], centroid[:, view], depth[view]
        total = w.sum(axis=1)
        hit = total > 0
        safe = np.where(hit, total, 1.0)
        mean_z, mean_c = (w * z).sum(axis=1) / safe, (w * c).sum(axis=1) / safe
        dz = z - mean_z[:, None]
        variance = (w * dz**2).sum(axis=1) / safe
        covariance = (w * dz * (c - mean_c[:, None])).sum(axis=1) / safe
        slope = np.divide(covariance, variance, out=np.zeros_like(variance), where=variance > 1e-9)
        line = mean_c[:, None] + slope[:, None] * dz
        axis[:, view] = np.where(hit[:, None], line, CELLS / 2)
    return axis


def layer_fractions(grids: np.ndarray) -> np.ndarray:
    """r_i = E_layer / E_total (Li et al. p. 1615); zero for an event without energy."""

    layer = np.asarray(grids, dtype=float).sum(axis=2)
    total = layer.sum(axis=1, keepdims=True)
    return np.divide(layer, total, out=np.zeros_like(layer), where=total > 0)


def fraction_within_cells(grids: np.ndarray, axis: np.ndarray, width: int) -> np.ndarray:
    """Energy fraction per layer in the ``width`` (odd) cells centred on the cell the axis passes through; width 3 is r3_i.

    NaN where the layer has no energy."""

    if width < 1 or width % 2 == 0:
        raise ValueError("width must be a positive odd number of cells")
    grids = np.asarray(grids, dtype=float)
    centre = np.floor(axis).astype(int)[..., None]
    inside = np.where(np.abs(np.arange(CELLS) - centre) <= width // 2, grids, 0.0).sum(axis=2)
    layer = grids.sum(axis=2)
    return np.divide(inside, layer, out=np.full_like(layer, np.nan), where=layer > 0)


def layer_widths(grids: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """sigma_i = sqrt(sum_n D_n^2 E_n / E_layer), D_n from cell centre to axis, in cells; NaN where the layer has no energy."""

    grids = np.asarray(grids, dtype=float)
    distance = np.arange(CELLS) + 0.5 - axis[..., None]
    layer = grids.sum(axis=2)
    return np.sqrt(np.divide((distance**2 * grids).sum(axis=2), layer, out=np.full_like(layer, np.nan), where=layer > 0))


def shower_spread(grids: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """sigma_shower = sqrt(|sigma_c sigma_l - sigma_cl^2|) (Li et al. pp. 1615-1616)."""

    r = layer_fractions(grids)
    sigma = np.nan_to_num(layer_widths(grids, axis))
    i = np.arange(1, LAYERS + 1)
    offset = i - (i * r).sum(axis=1, keepdims=True)
    sigma_c = np.sqrt((sigma**2 * r).sum(axis=1))
    sigma_l = np.sqrt((offset**2 * r).sum(axis=1))
    sigma_cl_squared = np.abs((sigma * offset * r).sum(axis=1))
    return np.sqrt(np.abs(sigma_c * sigma_l - sigma_cl_squared))


def fraction_within_distance(grids: np.ndarray, axis: np.ndarray, distance_mm: float, partial_cells: bool = False) -> np.ndarray:
    """Share of the event energy within ``distance_mm`` of the axis, measured in each layer's own view and summed over layers.

    Default: a cell counts if its centre is inside. ``partial_cells`` counts the covered part of each cell instead."""

    grids = np.asarray(grids, dtype=float)
    half = distance_mm / CELL_PITCH_MM
    low = np.arange(CELLS) - axis[..., None]
    if partial_cells:
        weight = np.clip(np.minimum(low + 1, half) - np.maximum(low, -half), 0.0, 1.0)
    else:
        weight = np.abs(low + 0.5) <= half
    total = grids.sum(axis=(1, 2))
    return np.divide((grids * weight).sum(axis=(1, 2)), total, out=np.zeros_like(total), where=total > 0)


def maximum_depth_cm(grids: np.ndarray) -> np.ndarray:
    """Depth in cm of the centre of the layer with the most energy."""

    return (np.asarray(grids).sum(axis=2).argmax(axis=1) + 0.5) * LAYER_THICKNESS_MM / 10
