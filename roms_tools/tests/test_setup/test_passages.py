"""Tests of the `passages` option on made-up straits."""

import json
import re

import numpy as np
import pytest
import xarray as xr

from roms_tools.constants import R_EARTH
from roms_tools.setup.passages import (
    COULD_NOT_EVALUATE,
    WINDOW_CELLS,
    _decode_steps,
    check_passages,
    check_passages_unchanged,
    deepen_passages,
    trace_passages,
)
from roms_tools.setup.topography import _compute_rfactor, _smooth_topography_locally
from roms_tools.setup.utils import deserialize_source_dict

RMAX = 0.2
HMIN = 5.0
SPACING = 0.1  # degrees
WIDTH = R_EARTH * np.radians(SPACING)  # meters, at the equator
DIMS = ("eta_rho", "xi_rho")


def _ds(wet, lon_west=20.0, width=WIDTH):
    """Grid dataset with rho-points every 0.1 degrees from ``lon_west`` and lat 0."""
    n_eta, n_xi = wet.shape
    lon, lat = np.meshgrid(
        lon_west + SPACING * np.arange(n_xi), SPACING * np.arange(n_eta)
    )
    return xr.Dataset(
        {
            "mask_rho": (DIMS, wet.astype(np.int32)),
            "pm": (DIMS, np.full(wet.shape, 1 / width)),
            "pn": (DIMS, np.full(wet.shape, 1 / width)),
        },
        coords={"lon_rho": (DIMS, lon), "lat_rho": (DIMS, lat)},
    )


def _point(eta, xi, lon_west=20.0):
    """The [longitude, latitude] pair of a cell of `_ds`."""
    return [lon_west + SPACING * xi, SPACING * eta]


def _passage(cells, least_depth, name="Strait"):
    return {
        "name": name,
        "points": [_point(*cell) for cell in cells],
        "least_depth": least_depth,
    }


def _deepen(ds, h, *passages):
    """Apply the passages; return the new and the added depth, and the record."""
    checked = check_passages(passages, HMIN)
    depth = xr.DataArray(h, dims=DIMS)
    chains = trace_passages(ds, checked)
    after, added, record = deepen_passages(depth, ds, checked, chains, RMAX)
    return after.values, added.values, json.loads(record)


def _chain(entry):
    return _decode_steps(entry["first_cell"], entry["steps"])


def _largest_slope(h):
    r_eta, r_xi = _compute_rfactor(xr.DataArray(h, dims=DIMS))
    return max(float(r_eta.max()), float(r_xi.max()))


def _strait(rows, n_eta=21, n_xi=40, columns=slice(15, 25)):
    """Two seas joined by a strait along the given rows, xi_rho 15 to 24."""
    wet = np.ones((n_eta, n_xi), dtype=bool)
    wet[:, columns] = False
    wet[rows, columns] = True
    return wet


def _ridge(shape, xi=20, depth=20.0, deepest=100.0):
    """Depth that rises by a factor of 1.4 per cell (slope 1/6) from a ridge."""
    distance = np.abs(np.arange(shape[1]) - xi)
    return np.broadcast_to(np.minimum(depth * 1.4**distance, deepest), shape).copy()


def test_values_worked_out_by_hand():
    """A strait three cells wide, with a ridge of 20 m across it."""
    wet = _strait(slice(9, 12))
    h = _ridge(wet.shape)
    after, added, (entry,) = _deepen(
        _ds(wet), h, _passage([(10, 5), (10, 34)], least_depth=50)
    )

    # the chain is the straight line through the middle of the strait
    np.testing.assert_array_equal(
        _chain(entry), [(10, xi) for xi in range(5, 35)], strict=True
    )
    # own depths along it: 54.9, 39.2, 28, 20, 28, 39.2, 54.9
    expected = h.copy()
    expected[10, 18:23] = 50
    # A cell beside one of 50 m is at least 50 * 0.8 / 1.2 = 33.3 m deep: more than the
    # own 20 and 28 m, less than 39.2 m
    expected[[9, 11], 19:22] = 50 / 1.5
    # the next ones 22.2 m: more than the own 20 m only on the ridge, where there is land
    expected[[8, 12], 20] = 50 / 1.5**2
    np.testing.assert_allclose(after, expected, rtol=1e-10)
    np.testing.assert_array_equal(added, after - h)

    assert entry["name"] == "Strait"
    assert entry["least_depth"] == 50
    assert entry["sill_before_m"] == 20
    assert entry["sill_after_m"] == 50
    assert entry["cells_across"] == 3
    assert entry["cross_section_before_km2"] == pytest.approx(3 * 20 * WIDTH / 1e6)
    assert entry["cross_section_after_km2"] == pytest.approx(
        (50 + 2 * 50 / 1.5) * WIDTH / 1e6
    )
    assert entry["cell_size_at_narrowest_km"] == pytest.approx(WIDTH / 1e3)
    assert entry["width_at_narrowest_km"] == pytest.approx(3 * WIDTH / 1e3)
    assert entry["water_cells_deepened"] == 5 + 6
    assert entry["largest_deepening_m"] == 30
    assert entry["deepened_lon"] == pytest.approx([21.8, 22.2])
    assert entry["deepened_lat"] == pytest.approx([0.9, 1.1])


def test_cell_size_at_the_narrowest_place():
    """It is the mean of the cells there, not of the chain or of the grid."""
    wet = _strait(slice(8, 13))
    wet[[8, 12], 20] = False
    ds = _ds(wet)
    # cells of 1, 4 and 16 widths along eta_rho, 1 width along xi_rho
    ds["pn"][9:12] = np.array([[1], [1 / 4], [1 / 16]]) / WIDTH
    passage = _passage([(10, 5), (10, 34)], least_depth=50)
    _, _, (entry,) = _deepen(ds, _ridge(wet.shape), passage)

    assert entry["cells_across"] == 3
    size = (1 + 2 + 4) / 3 * WIDTH / 1e3
    assert entry["cell_size_at_narrowest_km"] == pytest.approx(size)
    assert entry["width_at_narrowest_km"] == pytest.approx(3 * size)


def test_narrowest_place_is_not_the_ring_round_an_end():
    """The ring of nine cells round an end at the coast has as many as the strait."""
    wet = np.ones((40, 60), dtype=bool)
    wet[:8] = False
    wet[17:, 25:36] = False
    ds = _ds(wet)
    ds["pn"][:, 17:44] /= 4  # twice the width in and beside the strait, not at the ends
    passage = _passage([(8, 10), (8, 50)], least_depth=50)
    (entry,) = _deepen(ds, np.full(wet.shape, 60.0), passage)[2]

    assert entry["cells_across"] == 9
    assert entry["cell_size_at_narrowest_km"] == pytest.approx(2 * WIDTH / 1e3)


def test_strait_that_bends():
    """The strait leads along eta_rho 5 and 6, then up along xi_rho 20 and 21."""
    wet = np.zeros((40, 40), dtype=bool)
    wet[:20, :8] = True
    wet[5:7, 8:22] = True
    wet[5:30, 20:22] = True
    wet[30:, :] = True
    h = np.full(wet.shape, 30.0)
    h[:12, :12] = 60
    h[24:, :] = 60
    h = _smooth_topography_locally(xr.DataArray(h, dims=DIMS), HMIN, RMAX).values
    cells = [(6, 3), (6, 20), (35, 20)]

    after, _, (entry,) = _deepen(_ds(wet), h, _passage(cells, least_depth=50))

    chain = _chain(entry)
    assert wet[tuple(chain.T)].all()
    np.testing.assert_array_equal(np.abs(np.diff(chain, axis=0)).sum(axis=1), 1)
    assert [tuple(chain[0]), tuple(chain[-1])] == [cells[0], cells[-1]]
    assert (after[tuple(chain.T)] >= 50).all()
    assert entry["sill_before_m"] == pytest.approx(30, rel=0.02)
    assert entry["sill_after_m"] == 50
    assert entry["cells_across"] == 2
    assert _largest_slope(after) <= RMAX

    # without the point in the bend, the way is too far from the line
    with pytest.raises(ValueError, match=r"'Strait'.*no path over water.*Add points"):
        _deepen(_ds(wet), h, _passage([cells[0], cells[-1]], least_depth=50))


@pytest.mark.parametrize("reverse", [False, True])
def test_one_cell_beside_an_end(reverse):
    """The only cell that leads away from an end is the smallest cut."""
    channel = np.zeros((21, 40), dtype=bool)
    channel[10, 5:] = True
    channel[:, 25:] = True
    bay = _strait(10)
    bay[:, :11] = False
    bay[9:12, 11:15] = True
    for wet, xi_start in ((channel, 5), (bay, 12)):
        cells = [(10, xi_start), (10, 34)]
        h = np.full(wet.shape, 60.0)
        passage = _passage(cells[::-1] if reverse else cells, least_depth=50)
        (entry,) = _deepen(_ds(wet), h, passage)[2]
        assert entry["cells_across"] == 1
        assert entry["width_at_narrowest_km"] == pytest.approx(WIDTH / 1e3)
        for name in ("before", "after"):
            area = entry[f"cross_section_{name}_km2"]
            assert area == pytest.approx(60 * WIDTH / 1e6)


def test_slope_at_the_limit_is_not_rounded_above_it():
    """Next to the chain, the slope is the limit itself."""
    wet = _strait(slice(9, 12))
    h = _ridge(wet.shape)
    for least_depth in np.linspace(40, 99, 60):
        passage = _passage([(10, 5), (10, 34)], least_depth)
        after = _deepen(_ds(wet), h, passage)[0]
        assert 0.2 - 1e-9 < _largest_slope(after) <= RMAX


def test_strait_one_cell_wide():
    wet = _strait(10)
    after, _, (entry,) = _deepen(
        _ds(wet), _ridge(wet.shape), _passage([(10, 5), (10, 34)], least_depth=50)
    )
    assert entry["cells_across"] == 1
    assert entry["cross_section_before_km2"] == pytest.approx(20 * WIDTH / 1e6)
    assert entry["cross_section_after_km2"] == pytest.approx(50 * WIDTH / 1e6)
    assert entry["water_cells_deepened"] == 5
    assert _largest_slope(after) <= RMAX


def test_island_in_the_strait():
    """The chain goes round the island, and the water on both sides of it counts."""
    wet = _strait(slice(8, 13))
    wet[10, 19:22] = False
    h = _ridge(wet.shape)
    _, _, (entry,) = _deepen(_ds(wet), h, _passage([(10, 5), (10, 34)], least_depth=30))

    chain = _chain(entry)
    assert wet[tuple(chain.T)].all()
    beside_island = chain[(chain[:, 1] >= 19) & (chain[:, 1] <= 21)]
    assert set(beside_island[:, 0]) in ({9}, {11})
    assert entry["sill_before_m"] == 20
    assert entry["sill_after_m"] == 30
    assert entry["cells_across"] == 4
    assert entry["cross_section_before_km2"] == pytest.approx(4 * 20 * WIDTH / 1e6)
    # On the ridge: 30 m in the chain, 20 m beside it, and 20 m twice behind the island
    assert entry["cross_section_after_km2"] == pytest.approx(
        (30 + 3 * 20) * WIDTH / 1e6
    )


@pytest.mark.parametrize("seed", range(5))
def test_slopes_and_depths_on_rough_topography(seed):
    """Nothing gets shallower, slopes keep the limit, and far cells stay as they are."""
    rng = np.random.default_rng(seed)
    wet = rng.random((60, 80)) > 0.1
    rough = np.exp(rng.uniform(np.log(2), np.log(4000), wet.shape))
    h = _smooth_topography_locally(xr.DataArray(rough, dims=DIMS), HMIN, RMAX).values
    # pairs of deep water cells to join
    cells = np.argwhere(wet & (h >= np.quantile(h, 0.7)))
    passages = []
    while len(passages) < 3:
        ends = [tuple(cells[i]) for i in rng.choice(len(cells), 2, replace=False)]
        passage = _passage(
            ends, float(min(h[cell] for cell in ends)), str(len(passages))
        )
        try:
            _deepen(_ds(wet), h, passage)
        except ValueError:
            continue
        passages.append(passage)

    before = h.copy()
    after, added, record = _deepen(_ds(wet), h, *passages)

    np.testing.assert_array_equal(h, before)
    assert _largest_slope(before) < RMAX
    assert _largest_slope(after) <= RMAX
    assert (after >= before).all()
    np.testing.assert_array_equal(added > 0, after > before)
    untouched = np.ones(wet.shape, dtype=bool)
    eta, xi = np.indices(wet.shape)
    for entry, passage in zip(record, passages, strict=True):
        reach = np.log(passage["least_depth"] / before.min()) / np.log(1.5)
        for cell in _chain(entry):
            assert after[tuple(cell)] >= passage["least_depth"]
            untouched &= np.abs(eta - cell[0]) + np.abs(xi - cell[1]) > reach
        assert entry["sill_before_m"] <= entry["sill_after_m"]
        assert entry["sill_after_m"] >= passage["least_depth"]
    assert untouched.any()
    np.testing.assert_array_equal(after[untouched], before[untouched])


def test_overlapping_passages_in_both_orders():
    wet = _strait(slice(8, 13))
    h = _ridge(wet.shape)
    ds = _ds(wet)
    along = _passage([(10, 5), (10, 34)], least_depth=60, name="along")
    across = _passage([(8, 8), (12, 32)], least_depth=40, name="across")

    after, added, record = _deepen(ds, h, along, across)
    other_after, other_added, other_record = _deepen(ds, h, across, along)

    np.testing.assert_array_equal(after, other_after)
    np.testing.assert_array_equal(added, other_added)
    assert record == other_record[::-1]
    assert _largest_slope(after) <= RMAX

    # each count is of what the passage deepens alone; together they are less
    counts = [_deepen(ds, h, p)[2][0]["water_cells_deepened"] for p in (along, across)]
    assert [entry["water_cells_deepened"] for entry in record] == counts
    assert ((added > 0) & wet).sum() < sum(counts)


def test_mask_is_not_changed():
    wet = _strait(slice(9, 12))
    ds = _ds(wet)
    before = ds.copy(deep=True)
    _deepen(ds, _ridge(wet.shape), _passage([(10, 5), (10, 34)], least_depth=50))
    xr.testing.assert_identical(ds, before)


@pytest.mark.parametrize("lon_west, shift", [(20.0, 360), (178.0, -360), (-2.0, 360)])
def test_longitudes_in_either_convention(lon_west, shift):
    """Also across the dateline and the prime meridian."""
    wet = _strait(slice(9, 12))
    h = _ridge(wet.shape)
    passage = _passage([(10, 5), (10, 34)], least_depth=50)
    passage["points"] = [_point(10, 5, lon_west), _point(10, 34, lon_west)]
    expected, _, (entry,) = _deepen(_ds(wet, lon_west), h, passage)
    assert len(_chain(entry)) == 30

    ds = _ds(wet, lon_west)
    ds["lon_rho"] = ds.lon_rho % 360
    for point in passage["points"]:
        if -180 <= point[0] + shift <= 360:
            point[0] += shift
    after, _, (other,) = _deepen(ds, h, passage)
    np.testing.assert_array_equal(after, expected)
    assert other["steps"] == entry["steps"]

    # the range of longitudes is that of the option, without a jump at a seam
    assert entry["deepened_lon"] == pytest.approx(
        [lon_west + 18 * SPACING, lon_west + 22 * SPACING]
    )
    moved = passage["points"][0][0] - _point(10, 5, lon_west)[0]
    assert other["deepened_lon"] == pytest.approx(
        [lon + moved for lon in entry["deepened_lon"]]
    )


def test_chain_in_open_water_follows_the_line():
    """Not only any shortest path, such as along eta_rho and then along xi_rho."""
    ds = _ds(np.ones((30, 60), dtype=bool))
    passage = _passage([(5, 5), (25, 50)], least_depth=50)
    (chain,) = trace_passages(ds, check_passages([passage], HMIN))

    eta, xi = (chain - chain[0]).T
    assert len(chain) == 1 + 20 + 45
    distance = np.abs(45 * eta - 20 * xi) / np.hypot(45, 20)
    assert distance.max() < 0.75


def test_long_line_on_a_fine_grid():
    """30 degrees between two points, on cells of 0.02 degrees."""
    wet = np.ones((21, 1510), dtype=bool)
    ds = _ds(wet, width=WIDTH / 5)
    ds = ds.assign_coords(lon_rho=ds.lon_rho / 5, lat_rho=(ds.lat_rho - 1) / 5)
    passage = {"name": "Long", "points": [[4.0, 0.0], [34.0, 0.0]], "least_depth": 50}

    (chain,) = trace_passages(ds, check_passages([passage], HMIN))

    np.testing.assert_array_equal(chain, [(10, xi) for xi in range(1501)])


def test_deep_wide_passage():
    """The cross-section in m2 is beyond the 32-bit integers of the solver."""
    wet = _strait(slice(6, 14))
    h = np.full(wet.shape, 5000.0)
    h[:, 20] = 4500
    ds = _ds(wet, width=1e5)
    # keep the distances in grid spacings: the cells are 100 km wide
    ds = ds.assign_coords(
        lon_rho=ds.lon_rho * 1e5 / WIDTH, lat_rho=ds.lat_rho * 1e5 / WIDTH
    )
    passage = _passage([(10, 5), (10, 34)], least_depth=4000)
    passage["points"] = [
        [value * 1e5 / WIDTH for value in point] for point in passage["points"]
    ]
    _, added, (entry,) = _deepen(ds, h, passage)

    assert not added.any()
    assert entry["water_cells_deepened"] == 0
    assert entry["largest_deepening_m"] == 0
    assert entry["deepened_lon"] is entry["deepened_lat"] is None
    assert entry["cells_across"] == 8
    assert entry["cross_section_after_km2"] == pytest.approx(8 * 4.5 * 100)


def test_passage_much_deeper_than_its_ends():
    """One cell in the middle has a larger section than all cells round an end."""
    wet = _strait(10, n_xi=80, columns=slice(20, 60))
    from_mouth = np.minimum(np.arange(80) - 19, 60 - np.arange(80)).clip(min=0)
    h = np.broadcast_to(np.minimum(60 * 1.4**from_mouth, 5000), wet.shape)
    passage = _passage([(10, 8), (10, 71)], least_depth=60)
    (entry,) = _deepen(_ds(wet), h, passage)[2]

    assert entry["cells_across"] == 1
    # the only cell beside the mouth of the strait is shallower than the strait
    assert entry["cross_section_after_km2"] == pytest.approx(60 * WIDTH / 1e6)


class TestCouldNotEvaluate:
    CUTS = (
        "cells_across",
        "cell_size_at_narrowest_km",
        "width_at_narrowest_km",
        "cross_section_before_km2",
        "cross_section_after_km2",
    )

    @staticmethod
    def _entry(wet, cells, h=None):
        h = np.full(wet.shape, 100.0) if h is None else h
        return _deepen(_ds(wet), h, _passage(cells, least_depth=50))[2][0]

    def test_chain_of_one_cell(self):
        entry = self._entry(_strait(slice(9, 12)), [(10, 20), (10, 20)])
        assert entry["steps"] == ""
        for key in ("sill_before_m", "sill_after_m", *self.CUTS):
            assert entry[key] == COULD_NOT_EVALUATE

    @pytest.mark.parametrize("n_steps", [1, 6, 7, 13, 14])
    def test_short_chain(self, n_steps):
        """Ends of up to six steps need a cell between them."""
        entry = self._entry(_strait(slice(9, 12)), [(10, 12), (10, 12 + n_steps)])
        assert len(entry["steps"]) == n_steps
        assert entry["sill_after_m"] == 100
        for key in self.CUTS:
            assert (entry[key] == COULD_NOT_EVALUATE) == (n_steps < 14)

    @pytest.mark.parametrize("coast", [0, 5])
    def test_passage_wider_than_its_ends(self, coast):
        """The ring of cells round an end is no measure of the width."""
        wet = np.ones((60, 60), dtype=bool)
        wet[:coast] = False
        entry = self._entry(wet, [(coast + 6, 15), (coast + 6, 45)])
        assert entry["sill_after_m"] == 100
        for key in self.CUTS:
            assert entry[key] == COULD_NOT_EVALUATE

    @pytest.mark.parametrize(
        "n_land_rows, land, row",
        [
            (0, [(26, 14), (29, 19), (30, 20), (31, 11)], 30),
            (8, [(9, 19), (13, 15)], 8),
        ],
    )
    def test_islands_beside_an_end(self, n_land_rows, land, row):
        """Ends of 3 and 4 steps give the same number here, 16 and 9, by chance."""
        wet = np.ones((60, 60), dtype=bool)
        wet[:n_land_rows] = False
        wet[tuple(np.transpose(land))] = False
        entry = self._entry(wet, [(row, 15), (row, 45)])
        for key in self.CUTS:
            assert entry[key] == COULD_NOT_EVALUATE

    def test_shallow_passage_wider_than_the_window(self):
        """The smallest cross-section lies across the shallow passage, of which the
        window holds only a part. The ends lie in deep water, so they do not limit it.
        """
        n_side = WINDOW_CELLS + 3
        wet = _strait(
            slice(5, 6 + 2 * n_side), n_eta=60, n_xi=80, columns=slice(30, 50)
        )
        h = _ridge(wet.shape, xi=40, depth=6, deepest=2000)
        middle = 5 + n_side
        passage = _passage([(middle, 5), (middle, 74)], least_depth=6)
        (entry,) = _deepen(_ds(wet), h, passage)[2]
        for key in self.CUTS:
            assert entry[key] == COULD_NOT_EVALUATE

        # in a strait that the window holds, the same section is measured
        wet[: middle - WINDOW_CELLS, 30:50] = False
        wet[middle + WINDOW_CELLS + 1 :, 30:50] = False
        (entry,) = _deepen(_ds(wet), h, passage)[2]
        assert entry["cells_across"] == COULD_NOT_EVALUATE
        area = (2 * WINDOW_CELLS + 1) * 6 * WIDTH / 1e6
        assert entry["cross_section_after_km2"] == pytest.approx(area)

    def test_second_channel_only_partly_in_the_window(self):
        """Behind an island, the window ends in the middle of a second channel."""
        wet = _strait(slice(9, 12), n_eta=60)
        entry = self._entry(wet, [(10, 5), (10, 34)])
        assert entry["cells_across"] == 3
        wet[10 + WINDOW_CELLS - 1 : 10 + WINDOW_CELLS + 5] = True
        entry = self._entry(wet, [(10, 5), (10, 34)])
        for key in self.CUTS:
            assert entry[key] == COULD_NOT_EVALUATE

    @pytest.mark.parametrize("xi_end", [20, 22, 24, 25, 34])
    def test_end_beside_the_narrows(self, xi_end):
        """The end covers the narrows, three cells wide at xi_rho 20, and more."""
        wet = _strait(slice(6, 15))
        wet[:, 20] = False
        wet[9:12, 20] = True
        entry = self._entry(wet, [(10, 5), (10, xi_end)])
        assert entry["cells_across"] == (COULD_NOT_EVALUATE if xi_end < 25 else 3)


def test_water_far_from_the_chain_does_not_count():
    """A second, deeper strait beyond the window joins the seas, but is another one."""
    wet = _strait(slice(9, 12), n_eta=60)
    h = _ridge(wet.shape)
    passage = _passage([(10, 5), (10, 34)], least_depth=50)
    _, _, (alone,) = _deepen(_ds(wet), h, passage)

    far, near = wet.copy(), wet.copy()
    far[10 + WINDOW_CELLS + 1, :] = True
    near[10 + WINDOW_CELLS - 1, :] = True

    assert _deepen(_ds(far), h, passage)[2] == [alone]
    assert _deepen(_ds(near), h, passage)[2][0]["cells_across"] == 4


GOOD = {"name": "Strait", "points": [[20.5, 1.0], [23.4, 1.0]], "least_depth": 50}


@pytest.mark.parametrize(
    "passages, message",
    [
        (GOOD, "`passages` must be a list of passages, each a mapping"),
        (["Strait"], r"passages\[0\] must be a mapping"),
        ([{**GOOD, "width": 3}], r"\('Strait'\) has unknown keys: width"),
        ([{"name": "Strait", "points": GOOD["points"]}], "lacks least_depth"),
        ([{**GOOD, "name": " "}], "`name` must be non-empty text"),
        ([GOOD, GOOD], r"passages\[1\] \('Strait'\): another passage has the same"),
        ([{**GOOD, "points": [[20.5, 1.0]]}], "'Strait'.*at least two"),
        ([{**GOOD, "points": None}], "'Strait'.*at least two"),
        ([{**GOOD, "points": [20.5, 1.0]}], r"'Strait'.*`points\[0\]` must be a"),
        ([{**GOOD, "points": [[20.5, 1], [23, None]]}], r"'Strait'.*`points\[1\]`"),
        ([{**GOOD, "points": [[1.0, 99.0], [1.0, 23]]}], "in that order"),
        ([{**GOOD, "points": [[np.nan, 1], [23, 1]]}], r"'Strait'.*`points\[0\]`"),
        ([{**GOOD, "least_depth": np.nan}], "'Strait'.*finite number"),
        ([{**GOOD, "least_depth": np.inf}], "'Strait'.*finite number"),
        ([{**GOOD, "least_depth": "50"}], "'Strait'.*finite number"),
        ([{**GOOD, "least_depth": True}], "'Strait'.*finite number"),
        ([{**GOOD, "least_depth": 4.9}], "'Strait'.*less than the minimum depth"),
    ],
)
def test_malformed_option(passages, message):
    with pytest.raises(ValueError, match=message):
        check_passages(passages, HMIN)


def test_checked_option_has_plain_types():
    checked = check_passages(
        [
            {
                "name": "Strait",
                "points": ((np.float32(20.5), 1), [23, 1]),
                "least_depth": np.int64(50),
            }
        ],
        HMIN,
    )
    assert checked == [
        {"name": "Strait", "points": [[20.5, 1.0], [23.0, 1.0]], "least_depth": 50.0}
    ]
    assert type(checked[0]["least_depth"]) is float
    assert type(checked[0]["points"][0][0]) is float
    assert check_passages(None, HMIN) == check_passages([], HMIN) == []


def test_errors_on_the_grid():
    wet = _strait(slice(9, 12))
    ds = _ds(wet)
    h = _ridge(wet.shape)

    # the middle of the land beside the strait is 5 cells from the water
    ok = _passage([(10, 5), (13, 20), (10, 34)], least_depth=50)
    _deepen(ds, h, ok)
    far = _passage([(10, 5), (15, 20), (10, 34)], least_depth=50)
    with pytest.raises(
        ValueError, match=r"'Strait': the point at longitude 22, latitude 1.5 lies 4.0 "
    ):
        _deepen(ds, h, far)
    outside = _passage([(10, 5), (10, 80)], least_depth=50)
    with pytest.raises(ValueError, match=r"'Strait'.*lies 41.0 grid spacings"):
        _deepen(ds, h, outside)

    # the seas are joined, but not near the line
    with pytest.raises(ValueError, match=r"'Strait': no path over water cells"):
        _deepen(ds, h, _passage([(20, 5), (20, 34)], least_depth=50))
    # the seas are not joined
    with pytest.raises(ValueError, match=r"'Strait': no path over water cells"):
        _deepen(_ds(_strait([])), h, _passage([(10, 5), (10, 34)], least_depth=50))

    # the grid is 54.9 m deep at (10, 17) and (10, 23), 39.2 m at the next cells
    _deepen(ds, h, _passage([(10, 17), (10, 23)], least_depth=50))
    for cells in ([(10, 18), (10, 23)], [(10, 17), (10, 22)]):
        with pytest.raises(ValueError, match=r"'Strait': the grid is only 39.2 m deep"):
            _deepen(ds, h, _passage(cells, least_depth=50))


def test_grid_without_water():
    ds = _ds(np.zeros((21, 40), dtype=bool))
    with pytest.raises(ValueError, match="'Strait'.*from the nearest water cell"):
        trace_passages(ds, check_passages([GOOD], HMIN))


def test_check_passages_unchanged():
    wet = _strait(slice(9, 12), n_eta=60)
    before = _ds(wet)
    h = _ridge(wet.shape)
    checked = check_passages([GOOD], HMIN)
    chains = trace_passages(before, checked)
    before["h"], before["h_added"], before.attrs["passages"] = deepen_passages(
        xr.DataArray(h, dims=DIMS), before, checked, chains, RMAX
    )
    edge = 10 + WINDOW_CELLS

    for name in ("h", "mask_rho"):
        after = before.copy(deep=True)
        after[name][edge + 2 :] += 1
        check_passages_unchanged(before, after, "This", "Do that.")
        # water beside the window decides what can be measured in it
        after[name][edge + 1, 20] += 1
        with pytest.raises(ValueError, match=r"This changes .*'Strait'.* Do that\."):
            check_passages_unchanged(before, after, "This", "Do that.")

    # a cell that was deepened beyond the window
    before["h_added"][edge + 3, 20] = 1
    after = before.copy(deep=True)
    after["h"][edge + 3, 20] += 1
    with pytest.raises(ValueError, match="'Strait'"):
        check_passages_unchanged(before, after, "This", "Do that.")

    # without passages, anything may change
    before.attrs.clear()
    check_passages_unchanged(before, after, "This", "Do that.")


def test_names_are_not_paths():
    """A name with a slash stays text when a source with a grid is read from YAML."""
    source = {
        "name": "ROMS",
        "path": "a/b.nc",
        "grid": {"passages": [{**GOOD, "name": "West/East"}]},
    }
    passages = deserialize_source_dict(source)["grid"]["passages"]
    assert passages == [{**GOOD, "name": "West/East"}]
    assert re.fullmatch(r"\w+/\w+", passages[0]["name"])
