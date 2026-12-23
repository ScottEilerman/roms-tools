"""The ``spread_shares_below`` option of river forcing.

A river that is spread over several cells may share a cell with small rivers. This module
mixes the tracers of the rivers in such a cell and holds the record of all cells of the
spread rivers; :class:`RiverForcing` picks the cells and moves the water.
"""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from roms_tools.setup.utils import gc_dist

# Dimension of the record in the forcing file: one element for each cell of a spread
# river and each small river in it
SPREAD_DIM = "nspread"


class SpreadCell(NamedTuple):
    """One cell of a spread river, before the river is mixed with those in the cell."""

    river: str
    """The spread river."""
    cell: tuple[int, int]
    """The cell, as ``(eta_rho, xi_rho)``."""
    share: float
    """Fraction of the discharge of the spread river that enters here."""
    entry: str | None
    """Entry of the forcing that holds the cell otherwise: a river, or the ``overlap_*``
    river of several. ``None`` if the cell is not shared."""
    small_rivers: dict[str, float]
    """The small rivers in the cell, each with the fraction of its discharge that enters
    here, in order of name."""


class SharedEntry(NamedTuple):
    """The merged river that enters through one shared cell."""

    members: list[str]
    """The spread river, and then the small rivers in the cell in order of name."""
    cell: tuple[int, int]
    """The cell, as ``(eta_rho, xi_rho)``."""
    discharge: np.ndarray
    """Summed discharge, ``(river_time,)``."""
    tracers: np.ndarray
    """Mixed tracers, ``(river_time, ntracers)``; NaN where no member has a value."""


def mix_by_discharge(
    values: np.ndarray, discharge: np.ndarray, share: np.ndarray
) -> np.ndarray:
    """Mean of the tracers of several rivers, weighted by discharge.

    A river without a value of a tracer does not count for that tracer: the mean is over
    the discharge of the others. It is weighted by ``share`` at times when none of them
    has discharge, so that a dry spell does not move the concentration.

    Parameters
    ----------
    values : np.ndarray
        Tracers of each river, ``(river, time, tracer)``; NaN where missing.
    discharge : np.ndarray
        Discharge of each river, ``(river, time)``. A river without any discharge at all
        does not count, unless that is so for all of them.
    share : np.ndarray
        Positive weight of each river without discharge, ``(river,)``.

    Returns
    -------
    np.ndarray
        The mean, ``(time, tracer)``; NaN where no river has a value.
    """
    flows = (discharge > 0).any(axis=1)
    counts = flows if flows.any() else np.ones_like(flows)
    present = np.isfinite(values) & counts[:, np.newaxis, np.newaxis]

    weight = discharge[:, :, np.newaxis] * present
    weight = np.where(
        weight.sum(axis=0) > 0, weight, share[:, np.newaxis, np.newaxis] * present
    )
    total = weight.sum(axis=0)
    weighted = (weight * np.where(present, values, 0.0)).sum(axis=0)
    return np.divide(
        weighted, total, out=np.full_like(weighted, np.nan), where=total > 0
    )


def spread_cells_record(
    flows: Iterable[tuple[SpreadCell, float, dict[str, float]]],
    lon: np.ndarray,
    lat: np.ndarray,
    positions: Mapping[str, tuple[float, float]],
) -> xr.Dataset:
    """Record of the cells of the spread rivers, for the forcing file.

    Parameters
    ----------
    flows : iterable of tuple
        Each cell of the spread rivers with the mean discharge into it, in m3/s: that of
        the spread river, and that of each small river.
    lon, lat : np.ndarray
        Position of every grid cell, ``(eta_rho, xi_rho)``, in degrees.
    positions : mapping of str to tuple of float
        Longitude and latitude of each spread river in the source, in degrees.

    Returns
    -------
    xr.Dataset
        The variables ``spread_*``, with one element for each cell and each small river
        in it, in the order given.
    """
    rows = [
        (cell, discharge, small_river, small_discharge)
        for cell, discharge, small_rivers in flows
        for small_river, small_discharge in (small_rivers or {"": np.nan}).items()
    ]
    cells = [row[0] for row in rows]
    eta = np.array([cell.cell[0] for cell in cells], dtype=np.int32)
    xi = np.array([cell.cell[1] for cell in cells], dtype=np.int32)
    lon, lat = lon[eta, xi].astype(np.float64), lat[eta, xi].astype(np.float64)
    source_lon, source_lat = np.array([positions[cell.river] for cell in cells]).T

    record = xr.Dataset()
    for name, values, attrs in [
        (
            "spread_river",
            np.array([cell.river for cell in cells]),
            {"long_name": "River that is spread over several cells"},
        ),
        ("spread_eta_rho", eta, {"long_name": "eta_rho of the cell, first is 0"}),
        ("spread_xi_rho", xi, {"long_name": "xi_rho of the cell, first is 0"}),
        (
            "spread_lon",
            lon,
            {"long_name": "Longitude of the cell", "units": "degrees"},
        ),
        (
            "spread_lat",
            lat,
            {"long_name": "Latitude of the cell", "units": "degrees"},
        ),
        (
            "spread_distance",
            gc_dist(source_lon, source_lat, lon, lat) / 1000,
            {
                "long_name": "Distance of the cell from the position of the river in "
                "the source",
                "units": "km",
            },
        ),
        (
            "spread_share",
            np.array([cell.share for cell in cells]),
            {"long_name": "Share of the river that enters the cell", "units": "1"},
        ),
        (
            "spread_discharge",
            np.array([row[1] for row in rows]),
            {
                "long_name": "Mean discharge of the river into the cell, over the "
                "records of this file; repeated for each small river in the cell",
                "units": "m^3/s",
            },
        ),
        (
            "spread_small_river",
            np.array([row[2] for row in rows]),
            {"long_name": "Small river that shares the cell, empty if none"},
        ),
        (
            "spread_small_river_discharge",
            np.array([row[3] for row in rows]),
            {
                "long_name": "Mean discharge of the small river into the cell, over the "
                "records of this file; missing if none",
                "units": "m^3/s",
            },
        ),
    ]:
        record[name] = (SPREAD_DIM, values, attrs)
    return record


def spread_river_cells_table(ds: xr.Dataset) -> pd.DataFrame:
    """Table of the cells of the spread rivers in a river forcing dataset.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset of a :class:`RiverForcing`, or an opened forcing file.

    Returns
    -------
    pd.DataFrame
        As described in :meth:`RiverForcing.spread_river_cells`.
    """
    columns: dict[str, Any] = {
        name: ds[f"spread_{name}"].values if SPREAD_DIM in ds.dims else []
        for name in (
            "river",
            "eta_rho",
            "xi_rho",
            "lon",
            "lat",
            "distance",
            "share",
            "discharge",
            "small_river",
            "small_river_discharge",
        )
    }
    return pd.DataFrame(columns)
