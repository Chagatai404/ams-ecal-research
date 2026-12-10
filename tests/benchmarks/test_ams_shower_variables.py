"""Controlled cases with known answers for the published AMS shower variables."""

import numpy as np
import pytest

from ams_ecal.benchmarks import ams_shower_variables as v
from ams_ecal.multiscale_estimators.em_scaling_surrogate import layer_measures_x

MX = layer_measures_x()


def inclined_shower(x0: float, sx: float, y0: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    """One narrow shower whose energy is shared between two cells so that each layer centroid lies exactly on the line."""

    depth = np.arange(v.LAYERS)
    line = np.where(MX, x0 + sx * depth, y0 + sy * depth)
    grid = np.zeros((1, v.LAYERS, v.CELLS))
    for layer, position in enumerate(line):
        low = int(np.floor(position - 0.5))
        share = position - 0.5 - low
        grid[0, layer, low] += (1 - share) * (layer + 1)
        grid[0, layer, low + 1] += share * (layer + 1)
    return grid, line


def test_views_alternate_and_both_exist() -> None:
    assert MX.shape == (v.LAYERS,) and 0 < MX.sum() < v.LAYERS


def test_axis_recovers_different_lines_in_the_two_views() -> None:
    grid, line = inclined_shower(30.2, 0.21, 50.7, -0.33)
    np.testing.assert_allclose(v.fit_shower_axis(grid, MX)[0], line, atol=1e-9)


def test_axis_ignores_a_far_low_energy_cell() -> None:
    """The far cell adds the same energy to every layer, so it may change the layer weights but not a straight line."""

    grid, line = inclined_shower(30.2, 0.0, 50.7, 0.0)
    grid[0, :, 5] = 0.1
    np.testing.assert_allclose(v.fit_shower_axis(grid, MX)[0], line, atol=1e-9)


def test_empty_and_single_layer_events_are_finite() -> None:
    grids = np.zeros((2, v.LAYERS, v.CELLS))
    grids[1, 4, 10] = 3.0
    axis = v.fit_shower_axis(grids, MX)
    assert np.isfinite(axis).all()
    np.testing.assert_allclose(axis[1, MX == MX[4]], 10.5)
    assert np.isfinite(v.shower_spread(grids, axis)).all()
    assert v.layer_fractions(grids)[0].sum() == 0


def test_fractions_within_cells_and_widths_by_hand() -> None:
    grid = np.zeros((1, v.LAYERS, v.CELLS))
    grid[0, 0, [20, 21, 22, 24]] = [1.0, 6.0, 1.0, 2.0]
    axis = np.full((1, v.LAYERS), 21.5)
    assert v.fraction_within_cells(grid, axis, 1)[0, 0] == pytest.approx(0.6)
    assert v.fraction_within_cells(grid, axis, 3)[0, 0] == pytest.approx(0.8)
    assert v.fraction_within_cells(grid, axis, 17)[0, 0] == pytest.approx(1.0)
    assert np.isnan(v.fraction_within_cells(grid, axis, 3)[0, 1])
    assert v.layer_widths(grid, axis)[0, 0] == pytest.approx(np.sqrt((1 + 1 + 2 * 9) / 10))
    with pytest.raises(ValueError):
        v.fraction_within_cells(grid, axis, 4)


def test_shower_spread_by_hand() -> None:
    """Two layers with equal energy and widths a, b: sigma_l = 1/2, sigma_c^2 = (a^2 + b^2)/2, sigma_cl^2 = |b - a|/4."""

    grid = np.zeros((1, v.LAYERS, v.CELLS))
    grid[0, 0, [20, 22]] = 0.5  # width 1
    grid[0, 1, [18, 24]] = 0.5  # width 3
    axis = np.full((1, v.LAYERS), 21.5)
    expected = np.sqrt(abs(np.sqrt(5.0) * 0.5 - 0.5))
    assert v.shower_spread(grid, axis)[0] == pytest.approx(expected)


def test_fraction_within_two_centimetres() -> None:
    grid = np.zeros((1, v.LAYERS, v.CELLS))
    grid[0, 0, 18:25] = 1.0  # seven equal cells, axis at the centre of the middle one
    axis = np.full((1, v.LAYERS), 21.5)
    assert v.fraction_within_distance(grid, axis, 20.0)[0] == pytest.approx(5 / 7)
    assert v.fraction_within_distance(grid, axis, 20.0, partial_cells=True)[0] == pytest.approx(40 / 9 / 7)


def test_depth_of_maximum() -> None:
    grid = np.zeros((1, v.LAYERS, v.CELLS))
    grid[0, 9, 3] = 1.0
    assert v.maximum_depth_cm(grid)[0] == pytest.approx(9.5 * 0.925)
