"""The ``passages`` option of a grid: a least depth along named passages.

Smoothing makes a narrow strait much shallower than it is. Along a passage, a chain of
water cells is deepened after the smoothing, and its neighbors just enough to keep the
slope limit. Nothing becomes shallower, and the land mask stays as it is.
"""

import json
import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np
import xarray as xr
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow

from roms_tools.constants import R_EARTH
from roms_tools.setup.utils import check_named_mappings, latlon_to_xyz

_PASSAGE_KEYS = ("name", "points", "least_depth")

# Global attribute of a grid dataset that records what `passages` did, as JSON text,
# because a netCDF attribute cannot hold a list of mappings
PASSAGES_ATTR = "passages"

# Variable of a grid dataset with the depth that `passages` added. It is not in the
# attribute, because HDF5 limits an attribute to 64 KB.
ADDED_DEPTH_VAR = "h_added"

# In the record, in place of a number that the chain does not allow to measure
COULD_NOT_EVALUATE = "could not evaluate"

# A point of a passage may lie at most this many grid spacings from the nearest water
# cell: the coast of the grid can be off by about a cell, but not by more
MAX_POINT_DISTANCE = 2

# The chain may lie at most this many grid spacings from the line between two points, so
# that it follows the passage and does not go round an island or a continent
MAX_LINE_DISTANCE = 5

# The passage is measured in the water at most this many cells from its chain, along
# eta_rho and along xi_rho
WINDOW_CELLS = 15

# An end of a passage is the water at most this many steps from the end cell of its
# chain. The end cell alone could be cut off by its four neighbors, however wide the
# passage is.
END_STEPS = 3

# What separates the ends is recorded only if ends of up to this many steps give the same.
# Otherwise it lies beside an end, and the end and not the passage sets the number.
LARGEST_END_STEPS = 6

# What is measured along a passage, in the order of the record
_MEASURED_KEYS = (
    "sill_before_m",
    "sill_after_m",
    "cells_across",
    "cell_size_at_narrowest_km",
    "width_at_narrowest_km",
    "cross_section_before_km2",
    "cross_section_after_km2",
)

# Steps between neighboring cells of a chain, (eta_rho, xi_rho), and their letters in
# the record
_STEPS = {"U": (1, 0), "D": (-1, 0), "R": (0, 1), "L": (0, -1)}


def check_passages(
    passages: Sequence[Mapping[str, Any]] | None, hmin: float
) -> list[dict[str, Any]]:
    """Check the ``passages`` option and return it in plain YAML types.

    Parameters
    ----------
    passages : list of dict or None
        The option as described in :class:`Grid`.
    hmin : float
        The minimum depth of the grid.

    Returns
    -------
    list of dict
        A copy with text names and float numbers; empty if there are no passages.

    Raises
    ------
    ValueError
        If the option is malformed. The message names the passage.
    """
    checked: list[dict[str, Any]] = []
    for where, passage in check_named_mappings(
        passages, "passages", "passage", _PASSAGE_KEYS
    ):
        points = passage["points"]
        if not isinstance(points, list | tuple) or len(points) < 2:
            raise ValueError(
                f"{where}: `points` must be a list of at least two [longitude, "
                f"latitude] pairs; got {points!r}."
            )
        least_depth = passage["least_depth"]
        if not _is_finite_number(least_depth):
            raise ValueError(
                f"{where}: `least_depth` must be a finite number of meters; got "
                f"{least_depth!r}."
            )
        if least_depth < hmin:
            raise ValueError(
                f"{where}: `least_depth` ({least_depth:g} m) is less than the minimum "
                f"depth of the grid, `hmin` ({hmin:g} m), so it would change nothing."
            )
        checked.append(
            {
                "name": passage["name"],
                "points": [
                    _check_point(point, f"{where}: `points[{i}]`")
                    for i, point in enumerate(points)
                ],
                "least_depth": float(least_depth),
            }
        )
    return checked


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def _check_point(point: Any, where: str) -> list[float]:
    """Return a [longitude, latitude] pair as floats, or raise a ValueError."""
    if (
        not isinstance(point, list | tuple)
        or len(point) != 2
        or not all(_is_finite_number(value) for value in point)
    ):
        raise ValueError(
            f"{where} must be a [longitude, latitude] pair of numbers; got {point!r}."
        )
    lon, lat = (float(value) for value in point)
    if not (-180 <= lon <= 360 and -90 <= lat <= 90):
        raise ValueError(
            f"{where} must have a longitude within [-180, 360] and a latitude within "
            f"[-90, 90], in that order; got {point!r}."
        )
    return [lon, lat]


def get_passages(ds: xr.Dataset) -> list[dict[str, Any]] | None:
    """Return the ``passages`` option that the depth of a grid dataset was made with.

    Parameters
    ----------
    ds : xarray.Dataset
        Grid dataset, as :func:`add_topography` returns it or as read from a grid file.

    Returns
    -------
    list of dict or None
        The passages in plain YAML types, or None if there are none.
    """
    return [{key: p[key] for key in _PASSAGE_KEYS} for p in _read_record(ds)] or None


def _read_record(ds: xr.Dataset) -> list[dict[str, Any]]:
    return json.loads(ds.attrs.get(PASSAGES_ATTR, "[]"))


def trace_passages(ds: xr.Dataset, passages: list[dict[str, Any]]) -> list[np.ndarray]:
    """Find the chain of water cells that follows each passage.

    A chain runs from the water cell nearest to the first point to the one nearest to
    the last, through the water cell nearest to each point between. Between two points it
    is the path over water cells, joined by their sides, that stays closest to the line
    between them (a great circle): the one with the smallest sum of the squared
    distances of its cells from the line.

    Parameters
    ----------
    ds : xarray.Dataset
        Grid dataset with ``lon_rho``, ``lat_rho``, ``pm``, ``pn`` and ``mask_rho``.
    passages : list of dict
        Checked passages.

    Returns
    -------
    list of np.ndarray
        For each passage, the eta_rho and xi_rho indices of its cells in order, as an
        array with two columns.

    Raises
    ------
    ValueError
        If a point lies too far from the water, or if no path near the line joins two
        points.
    """
    if not passages:
        return []
    wet = ds["mask_rho"].values > 0
    # positions and grid spacing on the unit sphere, which has no seam
    xyz = latlon_to_xyz(
        ds["lat_rho"].values.ravel(), ds["lon_rho"].values.ravel()
    ).reshape(*wet.shape, 3)
    spacing = _cell_width(ds) / R_EARTH

    chains = []
    for passage in passages:
        where = f"passage {passage['name']!r}"
        points = [
            latlon_to_xyz(np.array([lat]), np.array([lon]))[0]
            for lon, lat in passage["points"]
        ]
        cells = []
        for point, (lon, lat) in zip(points, passage["points"], strict=True):
            distance = np.where(wet, np.linalg.norm(xyz - point, axis=-1), np.inf)
            cell = np.unravel_index(distance.argmin(), wet.shape)
            in_cells = distance[cell] / spacing[cell]
            if in_cells > MAX_POINT_DISTANCE:
                raise ValueError(
                    f"{where}: the point at longitude {lon:g}, latitude {lat:g} lies "
                    f"{in_cells:.1f} grid spacings from the nearest water cell of the "
                    f"grid; at most {MAX_POINT_DISTANCE} are allowed."
                )
            cells.append((int(cell[0]), int(cell[1])))

        chain = [cells[0]]
        for i in range(len(points) - 1):
            path = _path_along_line(
                xyz, spacing, wet, points[i], points[i + 1], cells[i], cells[i + 1]
            )
            if path is None:
                raise ValueError(
                    f"{where}: no path over water cells within {MAX_LINE_DISTANCE} grid "
                    f"spacings of the line joins the points {passage['points'][i]} and "
                    f"{passage['points'][i + 1]}. Add points between them that follow "
                    "the water."
                )
            chain += path[1:]
        chains.append(np.array(chain))
    return chains


def _cell_width(ds: xr.Dataset) -> np.ndarray:
    """Return the width of the cells in meters: the root of their area."""
    return np.sqrt(1 / (ds["pm"].values * ds["pn"].values))


def _path_along_line(
    xyz: np.ndarray,
    spacing: np.ndarray,
    wet: np.ndarray,
    first: np.ndarray,
    last: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """Return the water cells from ``start`` to ``goal`` that stay closest to a line.

    Parameters
    ----------
    xyz : np.ndarray
        Positions of the cells on the unit sphere.
    spacing : np.ndarray
        Grid spacing on the unit sphere.
    wet : np.ndarray
        Boolean array of the water cells.
    first, last : np.ndarray
        Positions of the ends of the line on the unit sphere.
    start, goal : tuple of int
        The cells to join.

    Returns
    -------
    list of tuple of int, or None
        The cells, or None if no path stays within ``MAX_LINE_DISTANCE``.
    """
    # Look only at the part of the grid that can hold such a path
    middle = first + last
    middle = middle / np.linalg.norm(middle)
    reach = np.linalg.norm(first - middle) + MAX_LINE_DISTANCE * spacing.max()
    rows, columns = np.nonzero(np.linalg.norm(xyz - middle, axis=-1) <= reach)
    corner = (rows.min(), columns.min())
    part = np.s_[corner[0] : rows.max() + 1, corner[1] : columns.max() + 1]
    xyz = xyz[part]

    # The distance from the great circle for cells beside the line, from the nearer end
    # for the others
    normal = np.cross(first, last)
    normal /= np.linalg.norm(normal) or 1.0
    off_circle = xyz @ normal
    beside = xyz @ middle >= first @ middle * np.sqrt(1 - off_circle**2)
    from_ends = [np.linalg.norm(xyz - end, axis=-1) for end in (first, last)]
    distance = np.where(beside, np.abs(off_circle), np.minimum(*from_ends))
    distance /= spacing[part]

    allowed = wet[part] & (distance <= MAX_LINE_DISTANCE)
    cells = np.argwhere(allowed)
    number = _number_cells(allowed)
    here, there = _neighbors(number)
    # The cost of entering a cell. The small part per step decides for the shorter one of
    # two paths that are equally close to the line.
    cost = distance[allowed] ** 2 + 1e-3
    graph = csr_matrix((cost[there], (here, there)), shape=(len(cells), len(cells)))
    begin = number[start[0] - corner[0], start[1] - corner[1]]
    node = number[goal[0] - corner[0], goal[1] - corner[1]]
    _, previous = dijkstra(graph, indices=begin, return_predecessors=True)

    path = [node]
    while node != begin:
        node = previous[node]
        if node < 0:
            return None
        path.append(node)
    return [(int(eta), int(xi)) for eta, xi in cells[path[::-1]] + corner]


def _number_cells(selected: np.ndarray) -> np.ndarray:
    """Number the selected cells from 0 in the order of ``np.argwhere``; others are -1."""
    number = np.full(selected.shape, -1)
    number[selected] = np.arange(np.count_nonzero(selected))
    return number


def _neighbors(number: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the numbers of all pairs of numbered cells that share a side, both ways."""
    pairs = [
        np.stack([one.ravel(), other.ravel()])
        for one, other in (
            (number[:, :-1], number[:, 1:]),
            (number[:-1], number[1:]),
        )
    ]
    one, other = np.concatenate(pairs, axis=1)
    both = (one >= 0) & (other >= 0)
    one, other = one[both], other[both]
    return np.concatenate([one, other]), np.concatenate([other, one])


def deepen_passages(
    h: xr.DataArray,
    ds: xr.Dataset,
    passages: list[dict[str, Any]],
    chains: list[np.ndarray],
    rmax: float,
) -> tuple[xr.DataArray, xr.DataArray, str]:
    """Give the chain of each passage its least depth, and keep the slope limit.

    Each chain cell becomes the larger of its depth and ``least_depth``. Then every cell
    beside one of depth ``d`` becomes at least ``d * (1 - rmax) / (1 + rmax)`` deep, land
    cells too, as in the smoothing. That is the depth at which their slope is ``rmax``.

    Parameters
    ----------
    h : xarray.DataArray
        The smoothed depth, with slopes of at most ``rmax``. It is not changed.
    ds : xarray.Dataset
        Grid dataset with ``lon_rho``, ``lat_rho``, ``pm``, ``pn`` and ``mask_rho``.
    passages : list of dict
        Checked passages.
    chains : list of np.ndarray
        Their chains, as :func:`trace_passages` returns them.
    rmax : float
        The slope limit.

    Returns
    -------
    xarray.DataArray
        The new depth, nowhere smaller than ``h``.
    xarray.DataArray
        The depth added in every cell.
    str
        The record for the attribute ``PASSAGES_ATTR``, described in
        :func:`add_topography`.

    Raises
    ------
    ValueError
        If ``h`` at an end of a chain is less than its ``least_depth``.
    """
    before = h.values
    after = before.copy()
    wet = ds["mask_rho"].values > 0
    # The tiny factor keeps rounding from putting a slope above the limit
    ratio = (1 - rmax) / (1 + rmax) * (1 + 1e-12)

    deepened = []
    for passage, chain in zip(passages, chains, strict=True):
        least_depth = passage["least_depth"]
        for cell, point in (
            (chain[0], passage["points"][0]),
            (chain[-1], passage["points"][-1]),
        ):
            if before[tuple(cell)] < least_depth:
                raise ValueError(
                    f"passage {passage['name']!r}: the grid is only "
                    f"{before[tuple(cell)]:.1f} m deep at the end of the passage at "
                    f"longitude {point[0]:g}, latitude {point[1]:g}, less than its "
                    f"`least_depth` of {least_depth:g} m. Add points that lead on to "
                    "deeper water, or lower `least_depth`."
                )
        # The limit is a floor that rises from the least depth with the number of steps
        # from the chain. Taking the larger depth of all floors gives the same as raising
        # all chains first, in any order.
        steps_to_shallowest = math.ceil(
            math.log(least_depth / before.min()) / -math.log(ratio)
        )
        window, off_chain = _window(chain, max(steps_to_shallowest, 0), before.shape)
        steps = ndimage.distance_transform_cdt(off_chain, metric="taxicab")
        floor = least_depth * ratio**steps
        deepened.append(
            _describe_deepening(
                np.where(wet[window], floor - before[window], 0),
                ds["lon_rho"].values[window],
                ds["lat_rho"].values[window],
                passage["points"][0][0],
            )
        )
        after[window] = np.maximum(after[window], floor)

    record = [
        {
            **passage,
            "first_cell": chain[0].tolist(),
            "steps": _encode_steps(chain),
            **_measure(chain, before, after, wet, _cell_width(ds)),
            **deepening,
        }
        for passage, chain, deepening in zip(passages, chains, deepened, strict=True)
    ]
    return h.copy(data=after), h.copy(data=after - before), json.dumps(record)


def _describe_deepening(
    added: np.ndarray, lon: np.ndarray, lat: np.ndarray, near_lon: float
) -> dict[str, Any]:
    """Describe the water cells that a passage deepens.

    Parameters
    ----------
    added : np.ndarray
        The depth that the passage adds to the water cells, where it is positive.
    lon, lat : np.ndarray
        Position of the cells in degrees.
    near_lon : float
        A longitude near the cells. Theirs are given without a jump between them and it.

    Returns
    -------
    dict
        The number of cells, the most that one gains, and the ranges of their positions,
        None if there are no cells.
    """
    cells = added > 0
    lon = near_lon + (lon - near_lon + 180) % 360 - 180

    def limits(position: np.ndarray) -> list[float] | None:
        if not cells.any():
            return None
        inside = position[cells]
        return [round(float(value), 5) for value in (inside.min(), inside.max())]

    return {
        "water_cells_deepened": int(cells.sum()),
        "largest_deepening_m": float(added.max(initial=0)),
        "deepened_lon": limits(lon),
        "deepened_lat": limits(lat),
    }


def _window(
    chain: np.ndarray, margin: int, shape: tuple[int, ...]
) -> tuple[tuple[slice, slice], np.ndarray]:
    """Return the box of cells round a chain, and where in it the chain is not.

    Parameters
    ----------
    chain : np.ndarray
        The cells of the chain.
    margin : int
        How many cells the box reaches beyond the chain, unless the grid ends sooner.
    shape : tuple of int
        Shape of the grid.

    Returns
    -------
    tuple of slice
        The box in the grid.
    np.ndarray
        Boolean array with the shape of the box, False in the cells of the chain.
    """
    first = np.maximum(chain.min(axis=0) - margin, 0)
    last = np.minimum(chain.max(axis=0) + margin + 1, shape)
    off_chain = np.ones(last - first, dtype=bool)
    off_chain[tuple((chain - first).T)] = False
    return (slice(first[0], last[0]), slice(first[1], last[1])), off_chain


def _measuring_window(
    chain: np.ndarray, shape: tuple[int, ...]
) -> tuple[tuple[slice, slice], np.ndarray]:
    """Return a box round a chain, and the cells in it where the passage is measured.

    The box is one cell larger than these cells, so that it shows what lies beside them.
    """
    window, off_chain = _window(chain, WINDOW_CELLS + 1, shape)
    off_window = ndimage.minimum_filter(
        off_chain, 2 * WINDOW_CELLS + 1, mode="constant", cval=True
    )
    return window, ~off_window


def _encode_steps(chain: np.ndarray) -> str:
    """Write the steps of a chain as one letter each.

    A list of cells could exceed what an attribute may hold.
    """
    letters = {step: letter for letter, step in _STEPS.items()}
    return "".join(letters[int(eta), int(xi)] for eta, xi in np.diff(chain, axis=0))


def _decode_steps(first_cell: list[int], steps: str) -> np.ndarray:
    """Return the chain that starts at a cell and follows the letters."""
    return np.cumsum([first_cell, *(_STEPS[letter] for letter in steps)], axis=0)


def _measure(
    chain: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    wet: np.ndarray,
    width: np.ndarray,
) -> dict[str, Any]:
    """Measure a passage, in the water at most ``WINDOW_CELLS`` from its chain.

    Parameters
    ----------
    chain : np.ndarray
        The cells of the chain.
    before, after : np.ndarray
        The depth before and after the passages were deepened.
    wet : np.ndarray
        Boolean array of the water cells.
    width : np.ndarray
        Width of the cells in meters.

    Returns
    -------
    dict
        The sill depths, the narrowest place and the cross-sections. A number is
        ``COULD_NOT_EVALUATE`` if the chain has no two separate ends for it, or if the
        cells that separate them have more water beside them, which is not looked at.
    """
    window, near = _measuring_window(chain, wet.shape)
    water = wet[window] & near
    beside_more_water = ndimage.binary_dilation(wet[window] & ~near)
    corner = [part.start for part in window]
    start, end = (tuple(int(i) for i in cell - corner) for cell in chain[[0, -1]])
    width = width[window]

    numbers = {
        "sill_before_m": _sill(before[window], water, start, end),
        "sill_after_m": _sill(after[window], water, start, end),
    }
    narrowest = _smallest_cut(water, np.ones(water.shape), start, end)
    if narrowest is not None and not (narrowest & beside_more_water).any():
        cells_across = int(narrowest.sum())
        cell_size = float(width[narrowest].mean()) / 1e3
        numbers["cells_across"] = cells_across
        numbers["cell_size_at_narrowest_km"] = cell_size
        numbers["width_at_narrowest_km"] = cells_across * cell_size
    for name, h in (("before", before), ("after", after)):
        area = h[window] * width / 1e6
        smallest = _smallest_cut(water, area, start, end)
        if smallest is not None and not (smallest & beside_more_water).any():
            numbers[f"cross_section_{name}_km2"] = float(area[smallest].sum())
    return {key: numbers.get(key, COULD_NOT_EVALUATE) for key in _MEASURED_KEYS}


def _sill(
    h: np.ndarray, water: np.ndarray, start: tuple[int, ...], end: tuple[int, ...]
) -> float | str:
    """Return the greatest depth such that water at least that deep joins two cells."""
    if start == end:
        return COULD_NOT_EVALUATE
    levels = np.unique(h[water & (h <= min(h[start], h[end]))])
    # Water of the first level joins the cells, because the chain does
    low, high = 0, levels.size - 1
    while low < high:
        middle = (low + high + 1) // 2
        bodies, _ = ndimage.label(water & (h >= levels[middle]))
        if bodies[start] == bodies[end]:
            low = middle
        else:
            high = middle - 1
    return float(levels[low])


def _smallest_cut(
    water: np.ndarray,
    weight: np.ndarray,
    start: tuple[int, ...],
    end: tuple[int, ...],
) -> np.ndarray | None:
    """Return the water cells of the smallest total weight that separate two ends.

    An end is the water at most ``END_STEPS`` from its cell. In a passage wider than the
    ring of cells round such an end, that ring is the smallest cut, whatever the width.
    So the result is None unless larger ends are separated by the same weight. If they
    are, it is the cut between the larger ends, which lies farther from the end cells. It
    is None too if no cell lies between the larger ends.
    """
    cut, farther_cut = (
        _cut_between_ends(water, weight, start, end, steps)
        for steps in (END_STEPS, LARGEST_END_STEPS)
    )
    if (
        cut is None
        or farther_cut is None
        or not math.isclose(weight[cut].sum(), weight[farther_cut].sum(), rel_tol=1e-6)
    ):
        return None
    return farther_cut


def _cut_between_ends(
    water: np.ndarray,
    weight: np.ndarray,
    start: tuple[int, ...],
    end: tuple[int, ...],
    steps: int,
) -> np.ndarray | None:
    """Return the lightest cells that separate the water within some steps of two cells.

    By the max-flow min-cut theorem, their weight is the greatest flow from one end to
    the other if each cell lets through its weight, and they are the cells that this flow
    fills and that still can be reached from the first end.

    Parameters
    ----------
    water : np.ndarray
        Boolean array of the water cells to look at. They join the two cells.
    weight : np.ndarray
        Weight of each cell.
    start, end : tuple of int
        The two cells.
    steps : int
        How many steps through water the ends reach from their cells.

    Returns
    -------
    np.ndarray or None
        Boolean array of the cells, or None if no cell lies between the two ends. Of
        several sets of the same weight, the one nearest to the first end.
    """
    ends = []
    for cell in (start, end):
        seed = np.zeros(water.shape, dtype=bool)
        seed[cell] = True
        ends.append(ndimage.binary_dilation(seed, iterations=steps, mask=water))
    beside = [ndimage.binary_dilation(area) for area in ends]
    if (beside[0] & ends[1]).any():
        return None

    between = water & ~ends[0] & ~ends[1]
    number = _number_cells(between)
    first, last = (number[between & area] for area in beside)
    n = np.count_nonzero(between)
    # The solver takes 32-bit integers. The cells beside an end separate it, so no flow
    # is greater than their weight. What is no cell must let through more than any flow,
    # or the cut could lie there.
    greatest = 2**30
    unlimited = 2**31 - 1
    unit = weight[between].ravel()[first].sum() / greatest
    capacity = np.minimum(np.rint(weight[between] / unit), greatest)

    # Each cell is an edge from its node i to its node n + i
    here, there = _neighbors(number)
    source, sink = 2 * n, 2 * n + 1
    edges = [
        (np.arange(n), np.arange(n) + n, capacity),
        (here + n, there, np.full(here.size, unlimited)),
        (np.full(first.size, source), first, np.full(first.size, unlimited)),
        (last + n, np.full(last.size, sink), np.full(last.size, unlimited)),
    ]
    tails, heads, capacities = (np.concatenate(column) for column in zip(*edges))
    graph = csr_matrix(
        (capacities.astype(np.int32), (tails, heads)), shape=(2 * n + 2, 2 * n + 2)
    )
    remaining = graph - maximum_flow(graph, source, sink).flow
    remaining.eliminate_zeros()
    reached = np.zeros(2 * n + 2, dtype=bool)
    reached[breadth_first_order(remaining, source, return_predecessors=False)] = True

    cut = np.zeros(water.shape, dtype=bool)
    cut[between] = reached[:n] & ~reached[n : 2 * n]
    return cut


def check_passages_unchanged(
    before: xr.Dataset, after: xr.Dataset, action: str, advice: str
) -> None:
    """Raise if a new mask or depth makes the record of the passages untrue.

    Parameters
    ----------
    before : xarray.Dataset
        Grid dataset with the record.
    after : xarray.Dataset
        The same grid with a new ``mask_rho`` or ``h``.
    action, advice : str
        What changed them, and what to do instead, for the message.

    Raises
    ------
    ValueError
        If the mask or the depth differ where a passage was measured or deepened.
    """
    record = _read_record(before)
    if not record:
        return
    changed = np.zeros(before["h"].shape, dtype=bool)
    for name in ("mask_rho", "h"):
        changed |= before[name].values != after[name].values

    affected = []
    for passage in record:
        chain = _decode_steps(passage["first_cell"], passage["steps"])
        window, near = _measuring_window(chain, changed.shape)
        # and the cells beside these, whose water decides what can be measured
        if (changed[window] & ndimage.binary_dilation(near)).any():
            affected.append(passage["name"])
    if not affected and (changed & (before[ADDED_DEPTH_VAR].values > 0)).any():
        affected = [passage["name"] for passage in record]
    if affected:
        raise ValueError(
            f"{action} changes the land mask or the depth near these `passages`: "
            f"{', '.join(map(repr, affected))}. The grid keeps a record of their depth "
            f"and width, which would no longer be true. {advice}"
        )
