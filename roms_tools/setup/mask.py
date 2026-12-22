import json
import logging
import math
import time
import warnings
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import regionmask
import xarray as xr
from scipy.ndimage import distance_transform_edt, label, maximum_position

from roms_tools.setup.utils import handle_boundaries
from roms_tools.utils import interpolate_from_rho_to_u, interpolate_from_rho_to_v

_CLOSED_AREA_KEYS = ("name", "lon", "lat")

# Global attributes of a grid dataset that record what `closed_areas` did, as JSON
# text, because a netCDF attribute cannot hold a list of mappings
CLOSED_AREAS_ATTR = "closed_areas"
CLOSED_AREAS_FILLED_BASINS_ATTR = "closed_areas_filled_basins"


def add_mask(
    ds: xr.Dataset,
    shapefile: str | Path | None = None,
    close_narrow_channels: bool = False,
    verbose: bool = False,
    closed_areas: Sequence[Mapping[str, Any]] | None = None,
) -> xr.Dataset:
    """Adds a land/water mask to the dataset at rho-points.

    These are the steps:
    1. Infer mask from coastlines
    2. Close the named areas if any
    3. Close narrow channels if requested
    4. Fill enclosed basins

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset containing latitude and longitude coordinates at rho-points.

    shapefile: str or Path | None
        Path to a coastal shapefile to determine the land mask. If None, NaturalEarth 10m is used.

    close_narrow_channels : bool, optional
        Whether to close narrow water channels in the mask after it is generated.
        The default is False.

    verbose: bool, optional
        Indicates whether to print mask generation steps with timing. Defaults to False.

    closed_areas : list of dict, optional
        Named areas whose water becomes land, as described in :class:`Grid`. The
        default is None, which closes nothing.

    Returns
    -------
    xarray.Dataset
        The original dataset with an added 'mask_rho' variable, representing land/water mask.
        With ``closed_areas``, two global attributes hold the result as JSON text:

        - "closed_areas": the areas in the order given, each with its ``name``, ``lon``,
          ``lat`` and ``cells_closed``, the number of cells it turned from water to land.
          A cell in two areas counts for the first.
        - "closed_areas_filled_basins": the water bodies that the closures cut off from
          the ocean and step 4 then filled, largest first, each with its number of
          ``cells`` and the ``lon`` and ``lat`` of one of its cells, far from its edges.
          Water that step 4 fills without the closures too, such as lakes, is not listed.

    Raises
    ------
    ValueError
        If ``closed_areas`` is malformed, if one of its areas holds no water, or if they
        leave nothing of the ocean that the grid has without them. ``ds`` is then
        unchanged.
    """
    areas = _check_closed_areas(closed_areas)

    # Infer mask from coastlines
    if verbose:
        start_time = time.time()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="No gridpoint belongs to any region.*"
        )

        if shapefile:
            coast = gpd.read_file(shapefile)

            try:
                # 3D method: returns a boolean array for each region, then take any along the region dimension
                # Pros: more memory-efficient for high-res grids if number of regions isn't extreme
                mask = ~regionmask.mask_3D_geopandas(
                    coast, ds["lon_rho"], ds["lat_rho"]
                ).any(dim="region")

            except MemoryError:
                logging.info(
                    "MemoryError encountered with 3D mask; falling back to 2D method."
                )
                # 2D method: returns a single array with integer codes for each region, using np.nan for points not in any region
                # Pros: works well for small/medium grids
                # Cons: can use a large float64 array internally for very high-resolution grids
                mask_2d = regionmask.mask_geopandas(coast, ds["lon_rho"], ds["lat_rho"])
                mask = mask_2d.isnull()

        else:
            # Use Natural Earth 10m land polygons if no shapefile is provided
            land = regionmask.defined_regions.natural_earth_v5_0_0.land_10
            land_mask = land.mask(ds["lon_rho"], ds["lat_rho"])
            mask = land_mask.isnull()

    if verbose:
        logging.info(
            f"Inferring the mask from coastlines: {time.time() - start_time:.3f} seconds"
        )

    mask = mask.astype(int)  # convert from bool to int

    # Close the named areas
    if areas:
        if verbose:
            start_time = time.time()
        mask_without_closures = mask.copy()
        closed, cells_closed = _close_areas(mask.values, ds, areas)
        if verbose:
            logging.info(
                f"Closing the named areas: {time.time() - start_time:.3f} seconds"
            )

    # Close narrow channels if requested
    if close_narrow_channels:
        if verbose:
            start_time = time.time()
        _close_narrow_channels(
            mask,
            max_iterations=10,
        )
        if verbose:
            logging.info(
                f"Closing narrow channels: {time.time() - start_time:.3f} seconds"
            )

    # fill enclosed basins with land
    if verbose:
        start_time = time.time()
    if areas:
        mask_before_fill = mask.values.copy()
    mask = _fill_enclosed_basins(mask.values)
    if verbose:
        logging.info(
            f"Filling enclosed basins with land: {time.time() - start_time:.3f} seconds"
        )

    # Describe the basins cut off before the edges change
    if areas:
        if close_narrow_channels:
            _close_narrow_channels(mask_without_closures, max_iterations=10)
        ocean_without_closures = _fill_enclosed_basins(mask_without_closures.values) > 0
        basins = _describe_cut_off_basins(
            mask_before_fill > mask, ocean_without_closures, ds
        )

    # adjust mask boundaries by copying values from adjacent cells
    mask = handle_boundaries(mask)
    if areas:
        # the copy can reopen a closed cell on the outermost row or column
        mask[closed] = 0
        _check_remaining_water(mask > 0, ocean_without_closures, areas)

    ds = _add_coastlines_metadata(ds, shapefile)
    ds.attrs["close_narrow_channels"] = str(close_narrow_channels)

    # Record what the closures did
    ds.attrs.pop(CLOSED_AREAS_ATTR, None)
    ds.attrs.pop(CLOSED_AREAS_FILLED_BASINS_ATTR, None)
    if areas:
        ds.attrs[CLOSED_AREAS_ATTR] = json.dumps(
            [
                {**area, "cells_closed": cells}
                for area, cells in zip(areas, cells_closed, strict=True)
            ]
        )
        ds.attrs[CLOSED_AREAS_FILLED_BASINS_ATTR] = json.dumps(basins)

    ds["mask_rho"] = xr.DataArray(mask.astype(np.int32), dims=("eta_rho", "xi_rho"))
    ds["mask_rho"].attrs = {
        "long_name": "Mask at rho-points",
        "units": "land/water (0/1)",
    }

    return ds


def _add_coastlines_metadata(
    ds: xr.Dataset,
    shapefile: str | Path | None = None,
) -> xr.Dataset:
    """
    Add coastline metadata to a dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to be updated.
    shapefile : str or pathlib.Path or None, optional
        Path to the shapefile used for land/ocean masking.

    Returns
    -------
    xarray.Dataset
        Dataset with updated coastline-related metadata.
    """
    if shapefile is not None:
        ds.attrs["mask_shapefile"] = str(shapefile)

    return ds


def _check_closed_areas(
    closed_areas: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Check the ``closed_areas`` option and return it in plain YAML types.

    Parameters
    ----------
    closed_areas : list of dict or None
        The option as described in :class:`Grid`.

    Returns
    -------
    list of dict
        A copy with text names and float ranges; empty if there is nothing to close.

    Raises
    ------
    ValueError
        If the option is malformed. The message names the area.
    """
    if closed_areas is None:
        return []
    if not isinstance(closed_areas, list | tuple):
        raise ValueError(
            "`closed_areas` must be a list of areas, each a mapping with the keys "
            f"{', '.join(_CLOSED_AREA_KEYS)}; got {closed_areas!r}."
        )

    areas: list[dict[str, Any]] = []
    for i, area in enumerate(closed_areas):
        where = f"closed_areas[{i}]"
        if not isinstance(area, Mapping):
            raise ValueError(
                f"{where} must be a mapping with the keys "
                f"{', '.join(_CLOSED_AREA_KEYS)}; got {area!r}."
            )
        name = area.get("name")
        if name is not None:
            where += f" ({name!r})"

        missing = [key for key in _CLOSED_AREA_KEYS if key not in area]
        if missing:
            raise ValueError(f"{where} lacks {', '.join(missing)}.")
        extra = [str(key) for key in area if key not in _CLOSED_AREA_KEYS]
        if extra:
            raise ValueError(
                f"{where} has unknown keys: {', '.join(extra)}. The keys are "
                f"{', '.join(_CLOSED_AREA_KEYS)}."
            )

        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}: `name` must be non-empty text.")
        if name in (other["name"] for other in areas):
            raise ValueError(f"{where}: another area has the same name.")

        south, north = _check_range(area["lat"], -90.0, 90.0, f"{where}: `lat`")
        if south >= north:
            raise ValueError(
                f"{where}: `lat` must run from south to north; got [{south}, {north}]."
            )

        west, east = _check_range(area["lon"], -180.0, 360.0, f"{where}: `lon`")
        if min(west, east) < 0 and max(west, east) > 180:
            raise ValueError(
                f"{where}: `lon` must lie within [-180, 180] or within [0, 360]; got "
                f"[{west}, {east}]."
            )
        width = _eastward_width(west, east)
        # A range that is reversed by less than the rounding is 360 wide too
        if not (0 < width <= 180 or (width == 360 and west < east)):
            raise ValueError(
                f"{where}: `lon` must run eastward over at most 180 degrees, or over all "
                f"360; got [{west}, {east}], which is {width:g} degrees wide. An area "
                "that crosses the dateline or the prime meridian is written like "
                "[170, -170] or [350, 10]. Split a wider one in two."
            )

        areas.append({"name": name, "lon": [west, east], "lat": [south, north]})

    return areas


def _check_range(
    value: Any, lower: float, upper: float, where: str
) -> tuple[float, float]:
    """Return the two finite numbers of a range as floats, or raise a ValueError."""
    if (
        not isinstance(value, list | tuple)
        or len(value) != 2
        or not all(isinstance(v, Real) and not isinstance(v, bool) for v in value)
    ):
        raise ValueError(f"{where} must be a list of two numbers; got {value!r}.")
    first, last = (float(v) for v in value)
    if not all(math.isfinite(v) and lower <= v <= upper for v in (first, last)):
        raise ValueError(
            f"{where} must lie within [{lower:g}, {upper:g}]; got [{first}, {last}]."
        )
    return first, last


def _eastward_width(west: float, east: float) -> float:
    """Return the degrees of longitude from ``west`` eastward to ``east``.

    Values in increasing order are taken as written, so [-180, 180] is the full circle.
    Rounding to 1e-9 degrees (0.1 mm) removes what the subtraction adds.
    """
    return float(np.round(east - west if east > west else (east - west) % 360, 9))


def in_closed_areas(
    ds: xr.Dataset, closed_areas: Sequence[Mapping[str, Any]]
) -> np.ndarray:
    """Return where the rho-points of a grid lie inside any of the closed areas.

    Parameters
    ----------
    ds : xarray.Dataset
        Grid dataset with ``lon_rho`` and ``lat_rho``, in any longitude convention.
    closed_areas : list of dict
        Checked areas, as :func:`get_closed_areas` returns them.

    Returns
    -------
    np.ndarray
        Boolean array with the shape of ``lon_rho``. The edges of an area belong to it.
    """
    lon, lat = ds["lon_rho"].values, ds["lat_rho"].values
    inside = np.zeros(lon.shape, dtype=bool)
    for area in closed_areas:
        west, east = area["lon"]
        south, north = area["lat"]
        # Rounded like the width, a point on the edge of the area lies inside it
        # whichever longitude convention the area and the grid use
        offset = np.round((lon - west) % 360, 9) % 360
        inside |= (
            (offset <= _eastward_width(west, east)) & (lat >= south) & (lat <= north)
        )
    return inside


def get_closed_areas(ds: xr.Dataset) -> list[dict[str, Any]] | None:
    """Return the ``closed_areas`` option that a grid dataset was made with.

    Parameters
    ----------
    ds : xarray.Dataset
        Grid dataset, as :func:`add_mask` returns it or as read from a grid file.

    Returns
    -------
    list of dict or None
        The areas in plain YAML types, or None if none were closed.
    """
    record = json.loads(ds.attrs.get(CLOSED_AREAS_ATTR, "[]"))
    return [{key: area[key] for key in _CLOSED_AREA_KEYS} for area in record] or None


def _close_areas(
    mask: np.ndarray, ds: xr.Dataset, areas: list[dict[str, Any]]
) -> tuple[np.ndarray, list[int]]:
    """Turn the water in the named areas to land, in place.

    Parameters
    ----------
    mask : np.ndarray
        The mask inferred from the coastlines (1 = water, 0 = land).
    ds : xarray.Dataset
        Grid dataset with ``lon_rho`` and ``lat_rho``.
    areas : list of dict
        Checked areas.

    Returns
    -------
    np.ndarray
        Boolean array of the cells that lie in an area.
    list of int
        The number of cells each area closed. A cell in two areas counts for the first,
        so the numbers add up to the number of cells closed, and an area inside an
        earlier one closes 0.

    Raises
    ------
    ValueError
        If the coastlines leave no water in an area, whether or not it overlaps
        another. The mask is then unchanged.
    """
    wet = mask > 0
    closed = np.zeros(mask.shape, dtype=bool)
    cells_closed = []
    without_water = []
    for area in areas:
        inside = in_closed_areas(ds, [area])
        if not (inside & wet).any():
            without_water.append(
                f"{area['name']!r} (lon {area['lon']}, lat {area['lat']}): "
                + (
                    f"its {inside.sum()} grid points are all land"
                    if inside.any()
                    else "no grid point lies in it"
                )
            )
        cells_closed.append(int((inside & wet & ~closed).sum()))
        closed |= inside

    if without_water:
        raise ValueError(
            "These `closed_areas` hold no water to close: "
            f"{'; '.join(without_water)}. Correct or remove them."
        )

    mask[closed] = 0
    return closed, cells_closed


def _describe_cut_off_basins(
    filled: np.ndarray, ocean_without_closures: np.ndarray, ds: xr.Dataset
) -> list[dict[str, Any]]:
    """Describe the filled water bodies that are ocean if no area is closed.

    Parameters
    ----------
    filled : np.ndarray
        Boolean array of the cells that filling the enclosed basins turned to land.
    ocean_without_closures : np.ndarray
        Boolean array of the ocean in the mask made without the closures.
    ds : xarray.Dataset
        Grid dataset with ``lon_rho`` and ``lat_rho``.

    Returns
    -------
    list of dict
        For each body, largest first: ``cells``, and ``lon`` and ``lat`` of its cell
        farthest from its edges.
    """
    bodies, _ = label(filled)
    cut_off = np.unique(bodies[filled & ocean_without_closures])
    if cut_off.size == 0:
        return []
    cells = np.bincount(bodies.ravel())[cut_off]
    # the padding makes the edges of the grid count as edges of the body
    distance = distance_transform_edt(np.pad(filled, 1))[1:-1, 1:-1]
    centers = maximum_position(distance, bodies, cut_off)
    lon, lat = ds["lon_rho"].values, ds["lat_rho"].values
    return [
        {
            "cells": int(cells[i]),
            "lon": round(float(lon[centers[i]]), 5),
            "lat": round(float(lat[centers[i]]), 5),
        }
        for i in np.argsort(-cells, kind="stable")
    ]


def _check_remaining_water(
    water: np.ndarray, ocean_without_closures: np.ndarray, areas: list[dict[str, Any]]
) -> None:
    """Check the final mask against the ocean in the mask made without the closures.

    Parameters
    ----------
    water : np.ndarray
        Boolean array of the water in the final mask.
    ocean_without_closures : np.ndarray
        Boolean array of the ocean in the mask made without the closures, before its
        edges are adjusted.
    areas : list of dict
        Checked areas.

    Raises
    ------
    ValueError
        If nothing of that ocean is left.

    Warns
    -----
    If the closures split it into bodies that are all still water. That happens where
    the outermost cells joined the bodies when enclosed basins were filled, and adjusting
    the edges then cut that link.
    """
    if not (water & ocean_without_closures).any():
        raise ValueError(
            "The `closed_areas` leave nothing of the ocean that the grid has without "
            f"them: {', '.join(repr(area['name']) for area in areas)}. Make them smaller."
        )

    _, n_bodies = label(water)
    bodies_without_closures, _ = label(handle_boundaries(ocean_without_closures.copy()))
    if n_bodies > np.unique(bodies_without_closures[water]).size:
        logging.warning(
            "The `closed_areas` cut off water that stays in the mask, because the "
            "outermost cells of the grid still joined it to the ocean when enclosed "
            "basins were filled. Let the areas reach beyond the edge of the grid."
        )


def _fill_enclosed_basins(mask: np.ndarray) -> np.ndarray:
    """Fills enclosed basins in the mask with land (value = 0).

    This function identifies the largest connected region in the mask, which is assumed to represent
    the ocean, and sets all other water regions to land.

    Parameters
    ----------
    mask : np.ndarray
        A binary array representing the land/water mask (1 = ocean/water, 0 = land).

    Returns
    -------
    np.ndarray
        The modified mask with enclosed basins (small lakes) filled with land (0).
    """
    # Label connected regions in the mask
    reg, nreg = label(mask)
    if nreg == 0:
        return mask
    # Find the largest region
    lint = 0
    lreg = 0
    # scipy.ndimage.label uses 0 for background and 1..nreg for components
    for ireg in range(1, nreg + 1):
        int_ = np.sum(reg == ireg)
        if int_ > lint and mask[reg == ireg].sum() > 0:
            lreg = ireg
            lint = int_

    # Remove regions other than the largest one
    for ireg in range(1, nreg + 1):
        if ireg != lreg:
            mask[reg == ireg] = 0

    return mask


def add_velocity_masks(ds: xr.Dataset) -> xr.Dataset:
    """Adds velocity masks for u- and v-points based on the rho-point mask.

    This function generates masks for u- and v-points by interpolating the rho-point land/water mask.
    The interpolation method used is "multiplicative", which scales the rho-point mask to the respective
    u- and v-points.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset containing the land/water mask at rho-points (`mask_rho`).

    Returns
    -------
    xarray.Dataset
        The input dataset with added velocity masks (`mask_u` and `mask_v`) for u- and v-points.
    """
    # add u- and v-masks
    ds["mask_u"] = interpolate_from_rho_to_u(
        ds["mask_rho"], method="multiplicative"
    ).astype(np.int32)
    ds["mask_v"] = interpolate_from_rho_to_v(
        ds["mask_rho"], method="multiplicative"
    ).astype(np.int32)

    ds["mask_u"].attrs = {"long_name": "Mask at u-points", "units": "land/water (0/1)"}
    ds["mask_v"].attrs = {"long_name": "Mask at v-points", "units": "land/water (0/1)"}

    return ds


def _close_narrow_channels(
    mask: xr.DataArray,
    max_iterations: int = 10,
) -> xr.DataArray:
    """Close narrow channels in a ROMS mask (internal function).

    This function closes narrow 1-pixel wide channels of water (ocean) by converting
    them to land.

    Parameters
    ----------
    mask : xarray.DataArray
        Input mask.
    max_iterations : int, optional
        Maximum number of iterations for closing narrow channels. Default is 10.

    Returns
    -------
    xarray.DataArray
        The modified mask.

    Notes
    -----
    The function iteratively closes 1-pixel wide water channels in both
    north-south and east-west directions by converting them to land (1 -> 0).
    """
    # Close narrow channels
    for it in range(max_iterations):
        # Fill 1-pixel passages in north-south direction
        fill = mask.copy()
        fill[1:, :] = fill[1:, :] + mask[:-1, :]
        fill[:-1, :] = fill[:-1, :] + mask[1:, :]
        fill.values[mask.values < 1] = 0

        nf = np.sum(fill == 1)
        if nf > 0:
            mask.values[fill.values == 1] = 0
        else:
            break

        # Fill 1-pixel passages in east-west direction
        fill = mask.copy()
        fill[:, 1:] = fill[:, 1:] + mask[:, :-1]
        fill[:, :-1] = fill[:, :-1] + mask[:, 1:]
        fill.values[mask.values < 1] = 0

        nf = np.sum(fill == 1)
        if nf > 0:
            mask.values[fill.values == 1] = 0
        else:
            break

    return mask
