import logging
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from roms_tools import Grid
from roms_tools.constants import (
    MAX_DISTINCT_COLORS,
    Convention,
    validate_convention,
)
from roms_tools.datasets.lat_lon_datasets import (
    ERA5Dataset,
    resolve_era5_source,
)
from roms_tools.datasets.river_datasets import (
    DaiRiverDataset,
    GloFASRiverDataset,
    RiverBGCDataset,
    RiverDataset,
    RiverTracerDefaultsDataset,
    Rivr2oRiverBGCDataset,
    Rivr2oTotalDischargeBGCDataset,
    fill_river_bgc_concentrations,
)
from roms_tools.plot import (
    assign_category_colors,
    get_projection,
    plot_2d_horizontal_field,
    plot_location,
)
from roms_tools.setup.bgc_model import (
    BGCMarbl,
    BGCModel,
    bgc_model_from_name,
    bgc_model_to_name,
    validate_bgc_model,
)
from roms_tools.setup.shared_cells import (
    SharedEntry,
    SpreadCell,
    mix_by_discharge,
    spread_cells_record,
    spread_river_cells_table,
)
from roms_tools.setup.station_adjustments import (
    CARBON_TRACERS,
    STATION_DIM,
    adjusted_stations_table,
    check_station_adjustments,
    find_adjusted_stations,
)
from roms_tools.setup.utils import (
    RawDataSource,
    add_time_info_to_ds,
    add_tracer_metadata_to_ds,
    count_wet_faces,
    expand_monthly_climatology_time_axis,
    find_coastal_cells,
    from_yaml,
    get_target_coords,
    get_variable_metadata,
    interpolate_dynamic_bgc_by_calendar_year,
    is_finite_number,
    serialize_paths,
    set_myroms_time,
    substitute_nans_by_fillvalue,
    to_dict,
    validate_names,
    write_to_yaml,
)
from roms_tools.utils import DEFAULT_NETCDF_FORMAT, NetCDFFormat, save_datasets

INCLUDE_ALL_RIVER_NAMES = "all"
MAX_RIVERS_TO_PLOT = 20  # must be <= MAX_DISTINCT_COLORS
DISCHARGE_CLIMATOLOGY_ATTR = "discharge_climatology"
VALID_CONVERT_TO_CLIMATOLOGY = ("never", "if_any_missing", "always")
AIR_TEMP_COVERAGE_TOLERANCE_DAYS = 1.0
# Name prefix of the synthetic rivers that merge rivers sharing a grid cell.
OVERLAP_RIVER_PREFIX = "overlap_"
# Discharge of the adjusted stations before the factor, while the forcing is built
UNSCALED_VOLUME = "unscaled_volume"

TRiverIndex: TypeAlias = dict[tuple[int, int], list[str]]
# river name -> grid cell -> source river name -> fraction of that source's volume
TSourceVolumeFraction: TypeAlias = dict[str, dict[tuple[int, ...], dict[str, float]]]


class FillSource(BaseModel):
    """Secondary BGC source supplying tracers missing from the primary result."""

    model_config = ConfigDict(extra="forbid")
    name: Literal["CONSTANTS"] = "CONSTANTS"


class BgcSourceModel(BaseModel, ABC):
    """Base for validated BGC source configurations.

    Each subclass is one valid BGC source: it declares its discriminator
    ``name`` and knows how to build its dataset via ``build_dataset``. Adding a
    source means adding a subclass and listing it in ``BgcSource`` — no changes
    to ``RiverForcing`` dispatch logic.
    """

    model_config = ConfigDict(extra="forbid")
    name: str
    fill: FillSource = Field(default_factory=FillSource)

    @abstractmethod
    def build_dataset(
        self, *, start_time: datetime, end_time: datetime, bgc_model: type[BGCModel]
    ) -> RiverBGCDataset:
        """Instantiate the BGC dataset this source describes."""
        ...

    def resolve_discharge_pairing(self, discharge_source_name: str | None) -> None:
        """Resolve/validate this source's pairing with the discharge source.

        Called once by ``RiverForcing`` during input checks. Default: no-op.
        """


class ConstantsBgcSource(BgcSourceModel):
    """Constant default MARBL river tracer concentrations."""

    name: Literal["CONSTANTS"] = "CONSTANTS"

    def build_dataset(
        self, *, start_time: datetime, end_time: datetime, bgc_model: type[BGCModel]
    ) -> RiverBGCDataset:
        return RiverTracerDefaultsDataset(bgc_model=bgc_model)


class Rivr2oBgcSource(BgcSourceModel):
    """River BGC export from the RIVR2O product.

    ``discharge_accounting`` selects ``"per_river"`` (samples RIVR2O's
    yearly files by lon/lat, requires ``path``) or ``"total_discharge"``
    (reads concentrations precomputed per GloFAS station, already on the
    GloFAS discharge file; ``path`` unused). Left unset, it auto-selects
    based on the paired discharge ``source`` -- see
    ``resolve_discharge_pairing``.
    """

    name: Literal["RIVR2O"] = "RIVR2O"
    path: str | Path | list[str | Path] | None = None
    discharge_accounting: Literal["per_river", "total_discharge"] | None = None

    def resolve_discharge_pairing(self, discharge_source_name: str | None) -> None:
        """Auto-select ``discharge_accounting`` ("total_discharge" for GloFAS,
        "per_river" otherwise) and validate the pairing.
        """
        if self.discharge_accounting is None:
            self.discharge_accounting = (
                "total_discharge" if discharge_source_name == "GLOFAS" else "per_river"
            )

        if (
            self.discharge_accounting == "total_discharge"
            and discharge_source_name != "GLOFAS"
        ):
            raise ValueError(
                "bgc_source={'name': 'RIVR2O', 'discharge_accounting': "
                "'total_discharge', ...} requires source={'name': 'GLOFAS', "
                f"...}}; got source name {discharge_source_name!r}. "
                "'total_discharge' mode needs concentrations precomputed from "
                "GloFAS's full station catalog and is not available for other "
                "discharge sources."
            )

        if self.discharge_accounting == "per_river" and self.path is None:
            raise ValueError(
                "bgc_source={'name': 'RIVR2O', ...} in 'per_river' mode "
                "requires 'path' (pointing to RIVR2O yearly export files)."
            )

    def build_dataset(
        self, *, start_time: datetime, end_time: datetime, bgc_model: type[BGCModel]
    ) -> RiverBGCDataset:
        # The RIVR2O file->tracer mapping (DOC/DON/DOP stoichiometry, ALK=DIC)
        # is intrinsically MARBL-targeted.
        if not issubclass(bgc_model, BGCMarbl):
            raise ValueError(
                "bgc_source={'name': 'RIVR2O', ...} supplies MARBL tracers and "
                f"requires bgc_model=BGCMarbl; got {bgc_model.__name__}."
            )
        if self.discharge_accounting is None:
            raise RuntimeError(
                "resolve_discharge_pairing() must run before build_dataset()."
            )
        if self.discharge_accounting == "total_discharge":
            return Rivr2oTotalDischargeBGCDataset()
        assert self.path is not None  # enforced by resolve_discharge_pairing()
        return Rivr2oRiverBGCDataset(
            filename=self.path,
            start_time=start_time,
            end_time=end_time,
        )


# Discriminated on ``name``: these variant classes are the registry of valid
# BGC sources. Users pass a plain dict; the adapter validates and coerces it,
# rejecting unknown names, missing RIVR2O paths, and unexpected keys.
BgcSource: TypeAlias = Annotated[
    ConstantsBgcSource | Rivr2oBgcSource, Field(discriminator="name")
]
_BGC_SOURCE_ADAPTER: TypeAdapter[ConstantsBgcSource | Rivr2oBgcSource] = TypeAdapter(
    BgcSource
)

_FILL_DATASET_MAP: dict[str, type[RiverTracerDefaultsDataset]] = {
    "CONSTANTS": RiverTracerDefaultsDataset,
}


def _tracer_index(tracer_names_arr: np.ndarray, tracer_name: str) -> int:
    """Positional index of ``tracer_name`` along the ``ntracers`` axis."""
    return tracer_names_arr.tolist().index(str(tracer_name))


def _mask_invalid_dynamic_bgc_concentrations(
    dynamic: dict[str, xr.DataArray],
    *,
    fill_value: float | None = None,
) -> dict[str, xr.DataArray]:
    """Replace fill values, negative values, and non-finite values with NaN."""
    masked: dict[str, xr.DataArray] = {}
    for tracer_name, values in dynamic.items():
        valid = np.isfinite(values) & (values >= 0)
        if fill_value is not None:
            valid = valid & (values != fill_value)
        masked[tracer_name] = values.where(valid)
    return masked


def _climatological_river_temp(
    tair: xr.DataArray,
    time_dim: str,
    river_time_coord: xr.DataArray,
) -> xr.DataArray:
    """Reduce a real, multi-year air-temperature record to river's
    climatological time axis.

    Computes a multi-year mean at each day of year before sampling onto the
    river's climatology days.

    Parameters
    ----------
    tair : xr.DataArray
        Air temperature with a real, multi-year datetime64 time dimension
        named ``time_dim``.
    time_dim : str
        Name of the time dimension in ``tair``.
    river_time_coord : xr.DataArray
        River climatology's target time coordinate: ``datetime64`` dates
        (on a placeholder year), as produced by ``add_time_info_to_ds``.

    Returns
    -------
    xr.DataArray
        The multi-year day-of-year mean of ``tair``, sampled at
        ``river_time_coord``, with time dimension still named ``time_dim``
        and coordinate set to ``river_time_coord``.
    """
    doy_mean = tair.groupby(f"{time_dim}.dayofyear").mean(time_dim)

    target_doy = river_time_coord.dt.dayofyear.values.astype(float)
    period = float(doy_mean.sizes["dayofyear"])
    doy_values = doy_mean["dayofyear"].values.astype(float)
    diff = np.abs(doy_values[None, :] - target_doy[:, None])
    nearest = np.minimum(diff, period - diff).argmin(axis=1)

    result = doy_mean.isel(dayofyear=nearest).rename({"dayofyear": time_dim})
    return result.assign_coords({time_dim: river_time_coord.values})


def _smooth_and_floor_air_temp(
    tair: xr.DataArray,
    time_dim: str,
    window_days: float,
) -> xr.DataArray:
    """Smooth air temperature in time and floor it at 0 degC.

    A simple, zero-calibration stand-in for river water temperature: air
    temperature is averaged over a rolling window (default one month) to
    approximate the thermal inertia that damps a river's response to
    day-to-day air temperature swings, then floored at 0 degC since flowing
    water does not track air temperature below freezing.

    The window is a physically motivated choice, not fit to any observed
    river temperature data, so this is a placeholder for a more physically
    complete method (e.g. an equilibrium-temperature energy budget) rather
    than a calibrated model in its own right.

    Parameters
    ----------
    tair : xr.DataArray
        Air temperature, degC, with a datetime64 time dimension named
        ``time_dim``.
    time_dim : str
        Name of the time dimension in ``tair``.
    window_days : float
        Length of the rolling-mean window, in days.

    Returns
    -------
    xr.DataArray
        Smoothed, floored air temperature, degC, same shape as ``tair``.
    """
    if tair.sizes[time_dim] < 2:
        # A single time step has nothing to smooth over (and `np.diff` on it
        # is empty, making `dt_days` NaN below) -- just floor it.
        return tair.clip(min=0.0)

    dt_days = np.median(np.diff(tair[time_dim].values)) / np.timedelta64(1, "D")
    window_size = max(round(window_days / dt_days), 1)
    # Clamp to the available record length: a window wider than the data
    # (e.g. the default 30-day window against a short forcing period) would
    # otherwise make dask's rolling `map_overlap` raise an opaque
    # "overlapping depth ... larger than your array" error instead of just
    # smoothing over what's available.
    window_size = min(window_size, tair.sizes[time_dim])

    if tair.chunks is not None:
        # Rolling reductions need the rolled dimension in a single chunk.
        tair = tair.chunk({time_dim: -1})

    smoothed = tair.rolling({time_dim: window_size}, center=True, min_periods=1).mean()

    return smoothed.clip(min=0.0)


def _sample_tair_at_river_mouths(
    tair: xr.DataArray,
    lat_name: str,
    lon_name: str,
    river_lons: np.ndarray,
    river_lats: np.ndarray,
    straddle: bool,
) -> xr.DataArray:
    """Nearest-neighbor sample Tair at each river's mouth coordinate.

    Builds a KDTree over ``tair``'s native lat/lon grid and looks up the
    single nearest source cell for each river in one vectorized query --
    samples once per river, not once per grid cell, which is what made this
    fast before.

    Parameters
    ----------
    tair : xr.DataArray
        Raw (unregridded) air temperature, with native latitude/longitude
        dimensions named ``lat_name``/``lon_name``.
    lat_name, lon_name : str
        Names of ``tair``'s latitude/longitude dimensions.
    river_lons, river_lats : np.ndarray
        Each river's mean discharge-point longitude/latitude, in river order,
        already in ``tair``'s native longitude convention.
    straddle : bool
        Whether the ROMS grid straddles the dateline (``self.grid.straddle``).

    Returns
    -------
    xr.DataArray
        Per-river Tair, dims ``(time, nriver)``, with a plain 0-based
        ``nriver`` index already in ``river_lons``/``river_lats`` order.
    """
    from roms_tools.setup.utils import build_kdtree_from_latlon, query_kdtree_nearest

    grid_lat = tair[lat_name].values
    grid_lon = tair[lon_name].values
    grid_lon = np.where(grid_lon < 0, grid_lon + 360, grid_lon)  # ERA5 is always 0-360

    lon2d, lat2d = np.meshgrid(grid_lon, grid_lat)
    row2d, col2d = np.meshgrid(
        np.arange(grid_lat.size), np.arange(grid_lon.size), indexing="ij"
    )

    tree = build_kdtree_from_latlon(lat2d.ravel(), lon2d.ravel())
    nearest_row, nearest_col, _ = query_kdtree_nearest(
        tree,
        river_lats,
        river_lons,
        row2d.ravel(),
        col2d.ravel(),
    )

    if tair.chunks is not None:
        return _sample_points_chunkwise(
            tair, lat_name, lon_name, nearest_row, nearest_col
        )

    return tair.isel(
        {
            lat_name: xr.DataArray(nearest_row, dims="nriver"),
            lon_name: xr.DataArray(nearest_col, dims="nriver"),
        }
    )


def _sample_points_chunkwise(
    tair: xr.DataArray,
    lat_name: str,
    lon_name: str,
    nearest_row: np.ndarray,
    nearest_col: np.ndarray,
) -> xr.DataArray:
    """Point-samples air temperature at river mouths, streaming one Dask chunk at a time.

    Assumes ``tair`` is chunked only along dims other than ``lat_name``/``lon_name``
    (e.g. one chunk per time step, each holding the full lat/lon slab) — sampling
    each chunk as it arrives then bounds memory to a handful of in-flight chunks,
    regardless of the time range requested.

    Uses ``map_blocks`` instead of the usual ``apply_ufunc(dask="parallelized")``
    because ``apply_ufunc`` needs single-chunked core dims, which isn't guaranteed
    here (``ensure_dimension_is_ascending`` can fragment chunking when it reverses
    a descending-latitude source like ERA5).

    Parameters
    ----------
    tair : xr.DataArray
        Dask-backed source array with ``lat_name``/``lon_name`` dims.
    lat_name, lon_name : str
        Names of ``tair``'s latitude/longitude dimensions.
    nearest_row, nearest_col : np.ndarray
        Per-river nearest-neighbor grid indices into ``tair``'s native
        (raveled) lat/lon grid, as returned by ``query_kdtree_nearest``.

    Returns
    -------
    xr.DataArray
        Per-river ``tair``, dims ``(*other_dims, "nriver")``. A coordinate
        depending on ``lat_name``/``lon_name`` without being one of them
        (e.g. a 2-D auxiliary coordinate) isn't carried over and will raise.
    """
    # Output dims may get reordered (``nriver`` moves last) —
    # callers must pass ``(time, latitude, longitude)``
    if tair.dims[-2:] != (lat_name, lon_name):
        raise ValueError(
            f"_sample_points_chunkwise assumes {lat_name!r}/{lon_name!r} are already "
            f"the trailing dims of `tair`; got dims={tair.dims!r}"
        )

    other_dims = [d for d in tair.dims if d not in (lat_name, lon_name)]
    tair = tair.transpose(*other_dims, lat_name, lon_name)
    darr = tair.data
    n_lead = darr.ndim - 2

    def _sample_block(block: np.ndarray) -> np.ndarray:
        return block[..., nearest_row, nearest_col]

    # Explicit `meta` skips dask's own probe call (running `_sample_block`
    # on a synthetic zero-sized array to infer dtype), which otherwise warns
    # about indexing an empty array.
    meta = np.empty((0,) * (n_lead + 1), dtype=darr.dtype)
    sampled = darr.map_blocks(
        _sample_block,
        dtype=darr.dtype,
        chunks=(*darr.chunks[:n_lead], (len(nearest_row),)),
        drop_axis=[n_lead, n_lead + 1],
        new_axis=[n_lead],
        meta=meta,
    )
    out_coords = {k: v for k, v in tair.coords.items() if k not in (lat_name, lon_name)}
    return xr.DataArray(
        sampled, dims=(*other_dims, "nriver"), coords=out_coords, name=tair.name
    )


def _spread_over_nearest_cells(
    faces: np.ndarray,
    origin: tuple[int, int],
    n: int,
    taken: set[tuple[int, int]],
    name: str,
) -> dict[tuple[int, int], float]:
    """Pick the ``n`` free land cells with wet faces that are nearest to ``origin``.

    Parameters
    ----------
    faces : np.ndarray
        Number of wet faces of each cell (``count_wet_faces``).
    origin : tuple[int, int]
        ``(eta_rho, xi_rho)`` cell from which distance is counted, in grid cells.
    n : int
        Number of cells to pick.
    taken : set[tuple[int, int]]
        Cells that must not be picked. Cells on the outermost rows and columns are
        never picked either.
    name : str
        River name, for the error message.

    Returns
    -------
    dict[tuple[int, int], float]
        Picked cells mapped to their share of the river, proportional to their
        number of wet faces. Ties in distance go to the smaller ``(eta, xi)``.

    Raises
    ------
    ValueError
        If there are fewer than ``n`` free cells.
    """
    free = np.zeros_like(faces)
    free[1:-1, 1:-1] = faces[1:-1, 1:-1]
    for cell in taken:
        free[cell] = 0

    cells = np.argwhere(free > 0)  # sorted by (eta, xi)
    if len(cells) < n:
        raise ValueError(
            f"Cannot spread river `{name}`: found {len(cells)} free coastal cells, "
            f"but `spread_cells` asks for {n}."
        )
    distance = ((cells - origin) ** 2).sum(axis=1)
    picked = cells[np.argsort(distance, kind="stable")[:n]]

    total = free[picked[:, 0], picked[:, 1]].sum()
    return {(int(eta), int(xi)): float(free[eta, xi] / total) for eta, xi in picked}


@dataclass(kw_only=True)
class RiverForcing:
    """Represents river forcing input data for ROMS.

    Parameters
    ----------
    grid : Grid
        Object representing the grid information.
    start_time : datetime
        Start time of the desired river forcing data.
    end_time : datetime
        End time of the desired river forcing data.
    source : RawDataSource, optional
        Dictionary specifying the source of the river forcing data. Keys include:

          - "name" (str): Name of the data source (e.g., "DAI").
          - "path" (Union[str, Path, List[Union[str, Path]]]): The path to the raw data file(s). This can be:

            - A single string (with or without wildcards).
            - A single Path object.
            - A list of strings or Path objects containing multiple files.

          - "climatology" (bool): Indicates if the data is climatology data. Defaults to False.

        The default is the Dai and Trenberth global river dataset (updated in May 2019), which does not require a path.

        Rivers whose final mean discharge is below the source's
        minimum-discharge default get zero discharge; see ``min_discharge_m3s``.

    convert_to_climatology : str, optional
        Determines when to compute climatology for river forcing. Options are:
          - "if_any_missing" (default): Compute climatology for all rivers if any river has missing values.
          - "never": Do not compute climatology.
          - "always": Compute climatology for all rivers, regardless of missing data.

    include_bgc : bool, optional
        Whether to include BGC tracers. Defaults to `False`.
    bgc_source : dict, optional
        Primary river BGC dataset configuration. Only used when
        ``include_bgc=True``. Keys include:

          - ``name`` (str): Registered dataset identifier.
          - ``path`` (str, Path, or list): File path(s), when required by the
            dataset.
          - ``fill`` (dict, optional): Secondary dataset with the same key
            structure. Supplies tracers missing from the primary result, or
            replaces non-finite primary values.

        If omitted when ``include_bgc=True``, only constant default
        concentrations are used.

        Concentrations come from the primary dataset's
        ``forcing_concentrations()``, then are merged with fill via
        ``fill_river_bgc_concentrations``.

        For ``{"name": "RIVR2O"}``, an additional ``discharge_accounting`` key
        selects ``"per_river"`` (samples RIVR2O's yearly export files via
        ``path``) or ``"total_discharge"`` (reads concentrations already
        precomputed per GloFAS station, no ``path`` needed). Left unset,
        this auto-selects based on ``source["name"]``.
    bgc_model : type[BGCModel], optional
        The BGC model class defining the ordered tracer axis and tracer
        metadata of the output when ``include_bgc=True``. Defaults to
        :class:`BGCMarbl`. Ignored when ``include_bgc=False`` (the axis is
        then just ``temp`` / ``salt``).
    model_reference_date : datetime, optional
        Reference date for the ROMS simulation. Default is January 1, 2000.
    surface_forcing_source : dict, optional
        ERA5 source dict (e.g. ``{"name": "ERA5", "path": ...}``) specifying
        where to sample air temperature from at each river's injection
        point(s), used to derive river temperature. When not provided,
        river temperature keeps its flat default from ``BGCMarbl.river_defaults()``.

        Always samples real (non-climatological) ERA5 air temperature --
        like every other river tracer, river temperature is written onto
        the single ``river_time`` axis shared by the whole ``river_tracer``
        array, so it has no independent climatology setting of its own.
        Whether the stored result ends up climatological is decided by the
        discharge data / ``convert_to_climatology`` when ``include_bgc`` is
        ``False``, or by the BGC dataset's own time axis requirements
        (``requires_calendar_discharge_time``) when BGC is included, since
        that can force a climatological discharge record onto a real
        calendar-year axis. Not by this parameter.
    river_temp_smoothing_window_days : float, optional
        Length (days) of the rolling-mean window applied to air temperature
        before using it as a river temperature estimate. Defaults to 30 (one month). The
        result is also floored at 0 degC, since flowing water doesn't track
        air temperature below freezing. This is a deliberately simple,
        zero-calibration placeholder, not a physically complete model.
    indices : dict[str, list[tuple[int, int]]], optional
        A dictionary specifying the river indices for each river to be included in the river forcing. This parameter is optional. If not provided,
        the river indices will be automatically determined based on the grid and the source dataset. If provided, it allows for explicit specification
        of river locations. The dictionary structure consists of river names as keys, and each value is a list of tuples. Each tuple represents
        a pair of indices corresponding to the `eta_rho` and `xi_rho` grid coordinates of the river.

        Example:
            indices = {
                'Hvita(Olfusa)': [(8, 6), (7, 6)],
                'Thjorsa': [(8, 6)],
                'JkulsFjll': [(11, 12)],
                'Lagarfljot': [(9, 13), (8, 13), (10, 13)],
                'Bruara': [(8, 6)],
                'Svarta': [(12, 9)]
            }

        In the example, the dictionary provides the river names as keys, and the values are lists of tuples, where each tuple represents the
        `(eta_rho, xi_rho)` indices for a river location.

        Only the rivers named in ``indices`` are included: it replaces the
        automatic discovery. To change one river, read the automatic result
        from the ``indices`` attribute of a ``RiverForcing`` created without
        this argument, edit that dictionary, and pass it back.

        A river's discharge is split evenly over its listed cells
        (``river_fraction = 1 / len(cells)``), and rivers that share a cell are
        merged into one ``overlap_*`` river. A river named in ``spread_cells``
        is the exception: its one listed cell is where the spreading starts.
        Each cell must be a coastal land cell: a land cell with at least one wet
        neighbor, as UCLA-ROMS requires.

        Without ``indices``, each river's whole discharge enters the single
        coastline cell nearest its mouth, unless the river is in
        ``spread_cells``. At high resolution this can be too much water for one
        cell. For example, a discharge of 3,850 m3/s into
        one cell of a 2 km grid is about 83 m/day through that cell, which can
        drive salinity negative in a shallow cell and make the run fail days
        later, so a short test run does not reveal it. On an 8 km grid the
        same discharge is about 5 m/day. Before a long run, divide each
        river's discharge by the area of its river cell, and spread large
        rivers over several coastline cells, with ``spread_cells`` or by hand
        with ``indices``.
    spread_cells : dict[str, int], optional
        River names mapped to a number of land cells ``N``. The discharge of
        each named river is spread over the ``N`` coastal land cells nearest to
        its own cell (from ``indices`` or the automatic placement, which must be
        a single cell), with ``river_fraction`` proportional to each cell's
        number of wet faces, so that every wet face of the ``N`` cells carries
        the same flux. The river's total discharge, temperature, salinity and
        tracers do not change. Defaults to ``None``, which spreads no river.

        Example:
            spread_cells = {'Lagarfljot': 4}

        The ``indices`` attribute keeps the river's own cell, not the cells it
        is spread over. Distance is counted in grid cells, not km, and cells on
        the outermost rows and columns are not used. There is no distance limit
        and no connectivity check, so a cell far away, across a narrow peninsula
        or on an island can be picked. Several of the cells can also face the
        same ocean cell. Look at the result with ``plot_locations``. A cell used
        by another river is skipped, unless ``spread_shares_below`` allows to share
        it: in a dataset with many small stations, such as GloFAS, nearly every cell
        of a delta can be in use, and the river then ends up far from its mouth.
        Rivers in ``spread_cells`` are placed last, in order of name, so a river that
        shares its own cell with an unspread river, or with a spread river that comes
        first, does not get that cell.
    spread_shares_below : float, optional
        Lets the rivers in ``spread_cells`` share cells with small rivers. A cell is
        free for them if its other rivers together bring less than this mean
        discharge, in m3/s, into it. Defaults to ``None``, which shares no cell and
        changes nothing. Needs ``spread_cells``. A cell of another river in
        ``spread_cells`` is never shared, whatever its size.

        Example:
            spread_cells = {'Lagarfljot': 4}, spread_shares_below = 50.0

        What counts is the long-term mean discharge that the dataset gives for each
        river (``vol_stn``, times the ratio of mouth to station), after any
        ``discharge_factor`` of ``station_adjustments``, so that the cells do not
        depend on ``start_time`` and ``end_time``. A river for which it is missing
        keeps its cells to itself, and a dataset that gives something else, such as a
        drainage area, raises an error if its units say so.

        A shared cell becomes one ``overlap_*`` river with the summed discharge. Its
        tracers are the mean over its rivers, weighted by discharge, of the values
        that each of them has without the sharing, including those of
        ``station_adjustments`` and ``surface_forcing_source``. A river does not count
        for a tracer that the BGC source does not give for it; only if no river in the
        cell has a value, the fill value is used. (In a cell that rivers share without
        this option, a value missing in one of them counts as zero.) In records
        without discharge the rivers are weighted by the share of their discharge that
        they put there. A small river that is zero for ``min_discharge_m3s`` stays
        zero, and does not count for the tracers.

        The forcing file lists every cell of the spread rivers, with its distance from
        the position of the river in the dataset and the small rivers in it, in
        variables named ``spread_*``; see :meth:`spread_river_cells`.
    station_adjustments : list[dict], optional
        Corrections to the river stations near given positions, for rivers whose
        discharge or carbon in the source is known to be wrong. Defaults to ``None``,
        which adjusts nothing. Each entry is a mapping with the keys:

        - ``name`` (str): A label for messages and the record, different from the
          others.
        - ``lat``, ``lon`` (float): A position, in degrees. Longitudes within
          [-180, 180] and within [0, 360] both work for any source.
        - ``within_km`` (float): The entry adjusts every station of the source at
          most this far from the position. What counts is the position of the station
          in the source, not that of its river cell.
        - ``discharge_factor`` (float, optional): Multiplies the discharge of these
          stations at all times.
        - ``alk``, ``dic`` (float or list of 12 floats, optional): Alkalinity
          (meq/m3) and DIC (mmol/m3) of these stations, as one number or as one for
          each calendar month, January first. Give both or neither; they need
          ``include_bgc=True``.

        Example:
            station_adjustments = [
                {'name': 'big river', 'lat': 10.0, 'lon': 50.0, 'within_km': 50,
                 'discharge_factor': 0.5, 'alk': 1500.0, 'dic': 1550.0},
            ]

        The factor applies before anything else uses the discharge: the minimum
        discharge, the merging of rivers that share a cell, and the spreading. River
        IDs and cells do not change. With RIVR2O in ``"per_river"`` mode, which divides
        a yearly export by the discharge, the export stays and the concentrations
        change: they rise for a factor below 1, also in other rivers on the same RIVR2O
        cell.

        ``alk`` and ``dic`` are the whole of what enters: no organic carbon is added.
        ``ALK_ALT_CO2`` and ``DIC_ALT_CO2`` take the same values, and all other
        tracers stay as they are. Each record takes the values of the calendar month
        it lies in, without interpolation; ROMS interpolates between records, so with
        monthly records the change from one month to the next is gradual. In a river
        merged from stations that share a cell, the values are mixed with those of the
        other stations by discharge.

        An entry without a station, and a station in two entries, raise an error. The
        forcing file lists the adjusted stations in variables named ``adjusted_*``; see
        :meth:`adjusted_stations`.
    coast_snap_buffer_km : float, optional
        Maximum distance (in km) between a river mouth and the nearest
        coastal grid cell. River stations farther than this threshold are
        excluded in mapping. Defaults to ``None``, which uses the dataset's
        own default (50 km for GloFAS, 200 km for Dai). Can be overridden
        for domains where the default is inappropriate.
    domain_edge_buffer : int, optional
        Number of grid cells to include beyond the domain boundary when
        searching for relevant rivers. Defaults to 20. For small
        high-resolution domains, a smaller value (e.g. 5) may be more
        appropriate.
    min_discharge_m3s : float, optional
        Minimum time-mean discharge (m3/s); rivers below it are kept with
        zero discharge. Defaults to ``None``, which uses the source dataset's
        ``MIN_DISCHARGE_M3S`` (1.0 m3/s for GloFAS, disabled for Dai). Set to
        0 to disable. Rivers that share a cell are judged by their combined
        discharge, also when one of them is in ``spread_cells``. If all but one of
        them are, that one counts with its discharge into all of its cells, except
        those it shares with another river that is not in ``spread_cells``.
        ``spread_shares_below`` changes nothing in this.
    convention : {"ucla", "myroms"}, optional
        ROMS version the river forcing is written for. ``"myroms"`` writes the point
        sources read by myroms (https://www.myroms.org), following ``frc_rivers.cdl``;
        how they enter is set by ``myroms_point_source``. Rivers are only placed next to
        interior ocean cells, since myroms sources cannot be on the outermost rows and
        columns. ``river_Vshape`` is uniform and can be replaced in ``ds`` before
        saving. Needs the grid's ``N``; BGC and ``plot`` are not supported. Defaults to
        ``"ucla"``.
    myroms_point_source : {"LwSrc", "LuvSrc"}, optional
        How the rivers enter myroms, for ``convention="myroms"`` only:

        - ``"LwSrc"`` (the default): no momentum, as a source in the ocean cell next to
          each face (``river_direction`` 2), with positive ``river_transport``.
          Sources in the same ocean cell are combined, with their transport summed
          and their temperature and salinity weighted by transport.
        - ``"LuvSrc"``: with momentum, as a source on each u-face
          (``river_direction`` 0) or v-face (1), with ``river_transport`` negative
          for flow in the negative xi or eta direction.

        The same option must be set in myroms (``LwSrc`` or ``LuvSrc`` in
        ``ocean.in``).
    """

    grid: Grid
    """Object representing the grid information."""
    start_time: datetime
    """Start time of the desired river forcing data."""
    end_time: datetime
    """End time of the desired river forcing data."""
    source: RawDataSource | None = None
    """Dictionary specifying the source of the river forcing data."""
    convert_to_climatology: str = "if_any_missing"
    """Determines when to compute climatology for river forcing."""
    include_bgc: bool = False
    """Whether to include BGC tracers."""
    bgc_source: dict | BgcSource | None = None
    """Primary and fill BGC dataset configuration.

    Accepts a plain dict on input; normalized to a validated ``BgcSource`` model
    (or ``None`` when ``include_bgc`` is False) during initialization.
    """
    bgc_model: type[BGCModel] = BGCMarbl
    """The BGCModel subclass defining the ordered ``ntracers`` axis and tracer
    metadata when ``include_bgc=True``. Inert when ``include_bgc=False`` (the
    axis is then just temp/salt). Unlike ``BoundaryForcing`` /
    ``InitialConditions`` this is non-Optional: rivers always have a working
    default (constant fill values), so there is no "BGC requested but no
    model" error state for ``None`` to represent."""
    model_reference_date: datetime = datetime(2000, 1, 1)
    """Reference date for the ROMS simulation."""

    surface_forcing_source: RawDataSource | None = None
    """ERA5 source dict used to sample air temperature at each river's
    cell(s) in ``indices`` and derive river temperature. See class docstring for
    climatology behavior. When ``None``, river temperature keeps its flat
    default."""

    river_temp_smoothing_window_days: float = 30.0
    """Length of the rolling-mean window (days) used to smooth air temperature
    before it's used as a river temperature estimate. Approximates a river's thermal inertia
    without fitting to any observed river-temperature data."""

    indices: dict[str, list[tuple[int, int]]] | None = None
    """A dictionary of river indices.

    If not provided during initialization, it will be automatically determined based on
    the grid and the source dataset.
    """
    spread_cells: dict[str, int] | None = None
    """River names mapped to the number of coastal land cells near the river's
    cell in ``indices`` to spread its discharge over, with equal flux through
    every wet face. ``None`` spreads no river."""
    spread_shares_below: float | None = None
    """Mean discharge (m3/s) below which the rivers of a cell do not keep a river in
    ``spread_cells`` out of it. ``None`` shares no cell."""
    station_adjustments: list[dict[str, Any]] | None = None
    """Corrections to the discharge, or the alkalinity and DIC, of the river stations
    near given positions. ``None`` adjusts nothing."""

    ds: xr.Dataset = field(init=False, repr=False)
    """An xarray Dataset containing post-processed variables ready for input into
    ROMS."""

    climatology: bool = field(init=False, repr=False)
    """Indicates whether the final river forcing is climatological."""

    coast_snap_buffer_km: float | None = None
    """Maximum distance (in km) between a river mouth and the nearest coastal
    grid cell. River stations farther than this threshold are excluded in mapping.
    ``None`` will use the dataset's default (50km for GloFAS, 200km for Dai) or it
    can be overridden by the user for domains where the default is inappropriate."""

    domain_edge_buffer: int = 20
    """Number of grid cells to include beyond the domain boundary when
    searching for relevant rivers. Defaults to 20. For small high-resolution
    domains, a smaller value (e.g. 5) may be more appropriate."""

    min_discharge_m3s: float | None = None
    """Minimum time-mean discharge (m3/s); rivers below it are kept with zero
    discharge. ``None`` uses the source dataset's ``MIN_DISCHARGE_M3S``; 0
    disables it. See ``_resolve_min_discharge``."""

    convention: Convention = "ucla"
    """ROMS version the river forcing is written for."""

    myroms_point_source: Literal["LwSrc", "LuvSrc"] | None = None
    """How the rivers enter myroms; ``"LwSrc"`` when ``None`` and
    ``convention="myroms"``."""

    _bgc_dataset: RiverBGCDataset | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Build ``self.ds`` from ``source`` (and ``bgc_source``, if BGC is enabled).

        Resolves river locations (auto-discovered or user-provided), builds
        volume/tracer forcing, resolves overlapping grid cells, orders rivers
        largest first by ``vol_stn`` (see ``_sort_rivers``), and reassigns
        sequential 1-based ``nriver`` IDs in that order. The reassignment step
        guarantees that the auto-discovery path (``indices=None``) and the YAML
        round-trip path (``indices`` provided) produce the same ``river_index``
        values for the same physical rivers, even though they reach this point
        by different routes.
        """
        self._input_checks()
        data = self._get_data()
        self._river_name_prefix = data.name_prefix

        if self.indices is None:
            logging.info(
                "No river indices provided. Identifying all rivers within the ROMS domain "
                "and assigning each to the nearest coastal point."
            )
            target_coords = get_target_coords(self.grid)
            target_coords["mask"] = self.grid.ds.mask_rho
            # maximum dx in grid
            dx = (
                np.sqrt((1 / self.grid.ds.pm) ** 2 + (1 / self.grid.ds.pn) ** 2) / 2
            ).max()

            if self.coast_snap_buffer_km is not None:
                data.extract_relevant_rivers(
                    target_coords,
                    dx,
                    coast_snap_buffer_km=self.coast_snap_buffer_km,
                    domain_edge_buffer=self.domain_edge_buffer,
                )
            else:
                data.extract_relevant_rivers(
                    target_coords,
                    dx,
                    domain_edge_buffer=self.domain_edge_buffer,
                )
            updated_indices = self._move_rivers_to_closest_coast(target_coords, data)
            self.indices = updated_indices

        else:
            logging.info("Use provided river indices.")
            # Strip synthetic overlap rivers — they are recreated by
            # _handle_overlapping_rivers and don't exist in the source dataset.
            source_indices = {
                k: v
                for k, v in self.indices.items()
                if not k.startswith(OVERLAP_RIVER_PREFIX)
            }
            self.indices = source_indices
            check_river_locations_are_along_coast(
                self.grid.ds.mask_rho,
                source_indices,
                interior_only=self.convention == "myroms",
            )
            data.extract_named_rivers(source_indices)

        # fail before building the forcing if `spread_cells` or `station_adjustments`
        # cannot be applied
        adjusted = self._find_adjusted_stations(data)
        self._shareable_cells = self._find_shareable_cells(data, adjusted)
        # the `overlap_*` river of each cell that a river in `spread_cells` shares, once
        # they are mixed
        self._shared_cells: dict[tuple[int, int], str] = {}
        self._placement()
        size = data.static_river_size()
        ds = self._create_river_forcing(data, adjusted)
        if adjusted is not None:
            ds, adjusted = self._record_discharge(ds, adjusted)
        station_volume = ds["river_volume"]
        ds = self._handle_overlapping_rivers(ds)
        volume_means = ds["river_volume"].mean(dim="river_time")
        ds, sorted_nriver = self._sort_rivers(ds, size)

        # Per-river means are unchanged by the nriver reorder -- reuse them
        # instead of recomputing the reduction over river_time.
        mean_discharge = volume_means.values[sorted_nriver]
        ds = self._zero_rivers_below_min_discharge(ds, data, mean_discharge)

        supplied = None
        if self.include_bgc and self.bgc_source is not None:
            ds, supplied = self._apply_bgc_tracers(ds)
        # A river in `spread_cells` is an entry of its own up to here, also in a cell
        # that it shares, so that nothing above and below depends on the sharing.
        shares = self.spread_shares_below is not None
        if shares:
            spread_cells = self._cells_of_spread_rivers()
            own_tracers = self._own_tracers(ds, spread_cells, supplied)
        if supplied is not None and adjusted is not None:
            ds = self._apply_adjusted_carbon(ds, adjusted, station_volume)

        if self.surface_forcing_source is not None:
            ds = self._apply_river_temperature(ds)

        if shares:
            ds, spread_record = self._share_cells(
                ds, spread_cells, own_tracers, station_volume, adjusted, data
            )
            ds, _ = self._sort_rivers(ds, size)

        ds = self._write_indices_into_dataset(ds)
        self._validate(ds)

        for var_name in ds.data_vars:
            ds[var_name] = substitute_nans_by_fillvalue(ds[var_name], fill_value=0.0)

        if self.convention == "myroms":
            ds = self._to_myroms(ds)

        if adjusted is not None:
            ds = ds.assign(adjusted.data_vars)
        if shares:
            ds = ds.assign(spread_record.data_vars)

        ds.attrs["model_reference_date"] = str(self.model_reference_date)

        self.ds = ds

    def _input_checks(self):
        if self.convert_to_climatology not in VALID_CONVERT_TO_CLIMATOLOGY:
            raise ValueError(
                f'Invalid convert_to_climatology "{self.convert_to_climatology}". '
                f"Valid options: {', '.join(VALID_CONVERT_TO_CLIMATOLOGY)}."
            )
        validate_convention(self.convention)
        if self.convention == "myroms":
            if self.include_bgc:
                raise ValueError("convention='myroms' does not support BGC tracers.")
            if self.grid.N is None:
                raise ValueError(
                    "convention='myroms' needs the number of vertical levels; "
                    "provide N (and the other vertical coordinate parameters) for the grid."
                )
            if self.myroms_point_source is None:
                self.myroms_point_source = "LwSrc"
            if self.myroms_point_source not in ["LwSrc", "LuvSrc"]:
                raise ValueError("`myroms_point_source` must be 'LwSrc' or 'LuvSrc'.")
        elif self.myroms_point_source is not None:
            raise ValueError(
                "`myroms_point_source` only applies to convention='myroms'."
            )
        self.bgc_model = validate_bgc_model(self.bgc_model)
        self.source = self._normalized_source()
        self.bgc_source = self._normalized_bgc_source()
        if self.bgc_source is not None:
            self.bgc_source.resolve_discharge_pairing(
                self.source["name"] if self.source is not None else None
            )
        self._validate_indices()
        self._validate_spread_cells()
        self._validate_spread_shares_below()
        self.station_adjustments = check_station_adjustments(
            self.station_adjustments,
            self.bgc_model.TRACER_NAMES if self.include_bgc else (),
        )
        self.surface_forcing_source = self._normalized_surface_forcing_source()

    def _normalized_source(self) -> RawDataSource:
        """Apply defaults to ``source`` and validate its required keys.

        Returns
        -------
        RawDataSource
            ``source`` with a ``"climatology"`` key always present, defaulting
            to ``False`` if not provided.

        Raises
        ------
        ValueError
            If ``source`` has no ``"name"``, an unrecognized ``"name"``
            (must be ``"DAI"`` or ``"GLOFAS"``), or is missing ``"path"``
            for a source other than ``"DAI"``.
        """
        source: RawDataSource = (
            self.source if self.source is not None else {"name": "DAI"}
        )

        if "name" not in source:
            raise ValueError("`source` must include a 'name'.")
        if source["name"] not in ("DAI", "GLOFAS"):
            raise ValueError("`source` 'name' must be 'DAI' or 'GLOFAS'.")
        if "path" not in source and source["name"] != "DAI":
            raise ValueError(
                "`source` must include a 'path' for all sources except 'DAI'."
            )

        # Set 'climatology' to False if not provided in 'source'
        return {**source, "climatology": source.get("climatology", False)}

    def _normalized_surface_forcing_source(self) -> RawDataSource | None:
        """Validate ``surface_forcing_source``.

        Returns ``None`` when not provided. Otherwise checks that
        ``"name"`` is ``"ERA5"`` -- currently the only source supported for
        sampling river temperature. The ARCO default path is applied later,
        by ``resolve_era5_source``, so ``"path"`` is left as-is here.

        Raises
        ------
        ValueError
            If ``surface_forcing_source`` has no ``"name"``, or if
            ``"name"`` is not ``"ERA5"``.
        """
        if self.surface_forcing_source is None:
            return None

        source = self.surface_forcing_source
        if "name" not in source:
            raise ValueError("`surface_forcing_source` must include a 'name'.")
        if source["name"] != "ERA5":
            raise ValueError(
                "`surface_forcing_source['name']` must be 'ERA5'; it is "
                "currently the only source supported for sampling river "
                "temperature."
            )

        return dict(source)

    def _normalized_bgc_source(self) -> BgcSource | None:
        """Validate ``bgc_source`` into a typed model when BGC is enabled.

        Returns ``None`` when BGC is disabled. Otherwise the input dict is
        validated into the discriminated ``BgcSource`` union, which applies the
        ``CONSTANTS`` default and rejects unknown names, missing RIVR2O paths,
        and unexpected keys.
        """
        if not self.include_bgc:
            if self.bgc_source is not None:
                logging.warning(
                    "`bgc_source` is ignored because `include_bgc` is False."
                )
            return None

        raw: Any = (
            self.bgc_source if self.bgc_source is not None else {"name": "CONSTANTS"}
        )
        if isinstance(raw, dict) and "path" in raw:
            # Normalize Path -> str so the stored config round-trips through YAML.
            raw = {**raw, "path": serialize_paths(raw["path"])}
        return _BGC_SOURCE_ADAPTER.validate_python(raw)

    def _validate_indices(self) -> None:
        """Validate the format of a provided ``indices`` mapping, if any."""
        if self.indices is None:
            return
        if not isinstance(self.indices, dict):
            raise ValueError("`indices` must be a dictionary.")

        # Ensure the dictionary contains at least one river
        if len(self.indices) == 0:
            raise ValueError(
                "The provided 'indices' dictionary must contain at least one river."
            )

        for river_name, river_data in self.indices.items():
            self._validate_river_index_entry(river_name, river_data)

    def _validate_river_index_entry(self, river_name, river_data) -> None:
        """Validate one ``indices`` entry: a river name and its list of locations."""
        if not isinstance(river_name, str):
            raise ValueError(f"River name `{river_name}` must be a string.")

        if not isinstance(river_data, list):
            raise ValueError(f"Data for river `{river_name}` must be a list of tuples.")
        if not river_data:
            raise ValueError(f"River `{river_name}` must have at least one location.")

        seen_tuples = set()
        # Ensure each element in the list is a tuple of length 2
        for idx_pair in river_data:
            if not isinstance(idx_pair, tuple) or len(idx_pair) != 2:
                raise ValueError(
                    f"Each item for river `{river_name}` must be a tuple of length 2 representing (eta_rho, xi_rho)."
                )

            eta_rho, xi_rho = idx_pair

            # Ensure both eta_rho and xi_rho are integers
            if not isinstance(eta_rho, int):
                raise ValueError(
                    f"First element of tuple for river `{river_name}` must be an integer (eta_rho), but got {type(eta_rho)}."
                )
            if not isinstance(xi_rho, int):
                raise ValueError(
                    f"Second element of tuple for river `{river_name}` must be an integer (xi_rho), but got {type(xi_rho)}."
                )

            # Check that eta_rho and xi_rho are within the valid range
            if not (0 <= eta_rho < len(self.grid.ds.eta_rho)):
                raise ValueError(
                    f"Value of eta_rho for river `{river_name}` ({eta_rho}) is out of valid range [0, {len(self.grid.ds.eta_rho) - 1}]."
                )
            if not (0 <= xi_rho < len(self.grid.ds.xi_rho)):
                raise ValueError(
                    f"Value of xi_rho for river `{river_name}` ({xi_rho}) is out of valid range [0, {len(self.grid.ds.xi_rho) - 1}]."
                )

            # Check for duplicate tuples for a single river
            if idx_pair in seen_tuples:
                raise ValueError(
                    f"Duplicate location {idx_pair} found for river `{river_name}`."
                )
            seen_tuples.add(idx_pair)

    def _validate_spread_cells(self) -> None:
        """Validate the types in a provided ``spread_cells`` mapping, if any."""
        if self.spread_cells is None:
            return
        if not isinstance(self.spread_cells, dict):
            raise ValueError("`spread_cells` must be a dictionary.")

        for river_name, n in self.spread_cells.items():
            if not isinstance(river_name, str):
                raise ValueError(f"River name `{river_name}` must be a string.")
            if type(n) is not int or n < 1:
                raise ValueError(
                    f"`spread_cells` for river `{river_name}` must be an int of "
                    f"at least 1, but got {n!r}."
                )

    def _validate_spread_shares_below(self) -> None:
        """Validate ``spread_shares_below``, if given, and make it a plain float."""
        limit = self.spread_shares_below
        if limit is None:
            return
        if not is_finite_number(limit) or limit <= 0:
            raise ValueError(
                "`spread_shares_below` must be a positive, finite number of m3/s; got "
                f"{limit!r}."
            )
        if not self.spread_cells:
            raise ValueError(
                "`spread_shares_below` only applies to the rivers in `spread_cells`, "
                "which names none."
            )
        self.spread_shares_below = float(limit)

    def _get_data(self) -> RiverDataset:
        """Instantiate the discharge dataset for the configured ``source``.

        Returns
        -------
        RiverDataset
            A :class:`DaiRiverDataset` or :class:`GloFASRiverDataset`,
            depending on ``self.source["name"]``.

        Raises
        ------
        ValueError
            If ``self.source`` is ``None``.
        ValueError
            If ``self.source["name"]`` is not ``"DAI"`` or ``"GLOFAS"``.
        ValueError
            If ``self.source["name"]`` is ``"GLOFAS"`` and ``"path"`` is not
            provided in ``self.source``.
        """
        if self.source is None:
            raise ValueError("No source provided.")

        data: DaiRiverDataset | GloFASRiverDataset

        if self.source["name"] == "DAI":
            if "path" in self.source:
                data = DaiRiverDataset(
                    start_time=self.start_time,
                    end_time=self.end_time,
                    climatology=bool(self.source["climatology"]),
                    filename=str(self.source["path"]),
                )
            else:
                data = DaiRiverDataset(
                    start_time=self.start_time,
                    end_time=self.end_time,
                    climatology=bool(self.source["climatology"]),
                )
        elif self.source["name"] == "GLOFAS":
            if "path" not in self.source:
                raise ValueError('GloFAS source requires a "path" to be specified.')
            data = GloFASRiverDataset(
                start_time=self.start_time,
                end_time=self.end_time,
                climatology=bool(self.source["climatology"]),
                filename=str(self.source["path"]),
            )
        else:
            raise ValueError(
                'Only "DAI" and GLOFAS are valid options for source["name"].'
            )

        return data

    def _get_bgc_dataset(self) -> RiverBGCDataset:
        """Instantiate the BGC dataset for the configured ``bgc_source``.

        ``bgc_source`` is a validated ``BgcSourceModel`` (see ``_input_checks``),
        which knows how to build its own dataset.
        """
        if self._bgc_dataset is not None:
            return self._bgc_dataset

        bgc_source = self.bgc_source
        if not isinstance(bgc_source, BgcSourceModel):
            raise RuntimeError("bgc_source must be a validated BgcSource model.")
        self._bgc_dataset = bgc_source.build_dataset(
            start_time=self.start_time,
            end_time=self.end_time,
            bgc_model=self.bgc_model,
        )
        return self._bgc_dataset

    def _get_fill_defaults(self) -> dict[str, float]:
        """Load scalar fill concentrations for missing or non-finite BGC tracers."""
        bgc_source = self.bgc_source
        if not isinstance(bgc_source, BgcSourceModel):
            raise RuntimeError("bgc_source must be a validated BgcSource model.")
        return _FILL_DATASET_MAP[bgc_source.fill.name](
            bgc_model=self.bgc_model
        ).defaults

    def _get_river_sample_coords(
        self, river_names: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return mean lat/lon of each river's cell(s) in ``self.indices``, which
        for a river in ``spread_cells`` is its own cell, not the ones it is spread
        over.
        """
        if self.indices is None:
            raise RuntimeError("River indices are not set.")
        indices = self.indices
        lons = []
        lats = []
        for river_name in river_names:
            cell_lons = []
            cell_lats = []
            for eta_rho, xi_rho in indices[river_name]:
                cell_lons.append(float(self.grid.ds.lon_rho[eta_rho, xi_rho]))
                cell_lats.append(float(self.grid.ds.lat_rho[eta_rho, xi_rho]))
            lons.append(np.mean(cell_lons))
            lats.append(np.mean(cell_lats))
        lons_arr = np.asarray(lons)
        # Match ERA5 convention: ERA5 uses 0-360, so convert negative longitudes
        lons_arr = np.where(lons_arr < 0, lons_arr + 360, lons_arr)
        return lons_arr, np.asarray(lats)

    def _check_surface_forcing_source_coverage(self, tair: xr.DataArray) -> None:
        """Raise if the air-temperature source's real time range doesn't
        cover the requested ``start_time``/``end_time`` (within a small
        tolerance).

        In practice this should always pass, since ``_get_river_surface_temp``
        requests exactly ``self.start_time``/``self.end_time`` from the
        source -- this is a defensive check against an unexpectedly narrow
        result, not a check on user-supplied bounds.
        """
        surface_start = tair["time"].min().values
        surface_end = tair["time"].max().values
        requested_start = np.datetime64(self.start_time)
        requested_end = np.datetime64(self.end_time)
        tolerance = np.timedelta64(int(AIR_TEMP_COVERAGE_TOLERANCE_DAYS * 24), "h")
        if (
            surface_start - tolerance > requested_start
            or surface_end + tolerance < requested_end
        ):
            raise ValueError(
                f"The air-temperature source only covers {surface_start} to "
                f"{surface_end}, which does not fully cover this river "
                f"forcing's requested time range ({requested_start} to "
                f"{requested_end})."
            )

    def _get_river_surface_temp(
        self,
        ds: xr.Dataset,
        river_names: list[str],
        smooth_window_days: float | None = None,
    ) -> xr.DataArray:
        """Sample air temperature at each river's mouth coordinate.

        Builds a dataset for ``surface_forcing_source`` (see
        ``_resolve_surface_forcing_source``), then nearest-neighbor samples
        the raw source grid once per river via a KDTree
        (``_sample_tair_at_river_mouths``) -- not once per grid cell, since
        that scales both the sampling and the downstream ``.compute()`` with
        the number of grid cells a river occupies rather than the number of
        rivers, which is much slower for domains with multi-cell rivers.

        If the river forcing is climatological, the multi-year Tair record
        is first reduced to its own day-of-year climatology
        (``_climatological_river_temp``) before sampling onto the river's
        climatology days. Otherwise, Tair is aligned onto ``river_time`` via
        real-calendar nearest-time selection.

        Parameters
        ----------
        ds : xr.Dataset
            The in-progress river forcing dataset. Must already have
            ``river_time``/``abs_time`` coordinates assigned (i.e. called
            after ``_create_river_forcing``).
        river_names : list[str]
            River names in ``ds``'s ``nriver`` order (matches
            ``_get_river_sample_coords``' output order).
        smooth_window_days : float, optional
            If given, smooth ``Tair`` in time with ``_smooth_and_floor_air_temp``
            (rolling mean + 0 degC floor) after sampling. If None, returns
            the raw sampled ``Tair`` unmodified.

        Returns
        -------
        xr.DataArray
            ``Tair``-derived river temperature, dims ``(river_time, nriver)``, degC.
        """
        if self.surface_forcing_source is None:
            raise RuntimeError("`surface_forcing_source` is not set.")

        river_lons, river_lats = self._get_river_sample_coords(river_names)

        dataset_cls, resolved_path, river_lons, raw_tair_name, is_arco = (
            self._resolve_surface_forcing_source(river_lons)
        )
        # river_lons is only converted to 0-360 when `is_arco` -- a local
        # file's native convention isn't guessed.
        logging.info("Opening ERA5 source for river temperatures...")

        # No initial_slice_bounds: ARCO's chunks are one full lat/lon slab
        # per time step, so cropping shrinks the logical shape but not what
        # gets fetched. `_sample_points_chunkwise` bounds memory by
        # streaming chunks, not by pre-cropping the source.
        data = dataset_cls(
            filename=resolved_path,
            start_time=self.start_time,
            end_time=self.end_time,
            climatology=False,
            use_dask=True,
            var_names={"Tair": raw_tair_name},
            needs_lateral_fill=False,
            apply_post_processing=False,
        )

        tair = data.ds[data.var_names["Tair"]] - 273.15
        tair.attrs["units"] = "degrees C"

        river_tair = _sample_tair_at_river_mouths(
            tair,
            data.dim_names["latitude"],
            data.dim_names["longitude"],
            river_lons,
            river_lats,
            self.grid.straddle,
        )

        if smooth_window_days is not None:
            river_tair = _smooth_and_floor_air_temp(
                river_tair, "time", smooth_window_days
            )

        logging.info("Loading surface air temperature...")
        with ProgressBar():
            river_tair = river_tair.compute()

        if river_tair.isnull().any():
            nan_rivers = [
                river_names[i]
                for i in np.where(river_tair.isnull().any(dim="time").values)[0]
            ]
            raise ValueError(
                "Sampled air temperature contains NaN for river(s): "
                f"{nan_rivers}. Please check source data."
            )

        discharge_climatology = (
            str(ds.attrs.get(DISCHARGE_CLIMATOLOGY_ATTR, "")).lower() == "true"
        )

        discharge_climatology = (
            str(ds.attrs.get(DISCHARGE_CLIMATOLOGY_ATTR, "")).lower() == "true"
        )
        effective_climatology = self.climatology and not discharge_climatology

        if not effective_climatology:
            self._check_surface_forcing_source_coverage(river_tair)

        if effective_climatology:
            river_tair = _climatological_river_temp(river_tair, "time", ds["abs_time"])
        else:
            # Both sides are datetime64.
            river_tair = river_tair.sel(time=ds["abs_time"], method="nearest")

        if "time" in river_tair.dims:
            river_tair = river_tair.rename({"time": "river_time"})
        river_tair = river_tair.assign_coords(
            river_time=ds["river_time"], nriver=ds["nriver"]
        )
        if "time" in river_tair.coords:
            river_tair = river_tair.drop_vars("time")
        return river_tair

    def _resolve_surface_forcing_source(
        self, cell_lon: np.ndarray
    ) -> tuple[type[ERA5Dataset], str, np.ndarray, str, bool]:
        """Resolve ``surface_forcing_source`` to a dataset class, path, and
        raw ``Tair`` variable name.

        A thin, explicit dispatch on ``surface_forcing_source["name"]`` --
        mirrors the dispatch in ``_get_data`` (river source) and
        ``SurfaceForcing._get_data`` (``source["name"]``). ERA5 is currently
        the only supported source (as it is for ``SurfaceForcing``'s
        ``type="physics"``); adding another source means adding a branch
        here, not restructuring the caller.

        Also converts ``cell_lon`` to the source's native longitude
        convention, since this varies by source (ERA5 uses 0-360).

        Parameters
        ----------
        cell_lon : np.ndarray
            River grid-cell longitudes, in the ROMS grid's own convention.

        Returns
        -------
        dataset_cls : type[ERA5Dataset]
            The ``LatLonDataset`` subclass to instantiate.
        resolved_path : str
            The path to use, with the source's own default applied.
        cell_lon : np.ndarray
            ``cell_lon`` converted to the source's native longitude convention.
        raw_tair_name : str
            The dataset class's own raw name for ``Tair`` (e.g. ``"t2m"`` for
            local ERA5, ``"2m_temperature"`` for the ARCO archive), read off
            its ``var_names`` default rather than hardcoded, so the dataset
            can be told to load only ``Tair``.
        is_arco : bool
            Whether ``resolved_path`` points at the ARCO cloud archive.
        """
        surface_forcing_source = self.surface_forcing_source
        if surface_forcing_source is None:
            raise RuntimeError("`surface_forcing_source` is not set.")

        name = surface_forcing_source["name"]
        if name == "ERA5":
            path_value = cast("str | Path | None", surface_forcing_source.get("path"))
            resolved_path, is_arco, dataset_cls = resolve_era5_source(path_value)
            if is_arco:
                # ARCO's convention is known to be 0-360; a local extract's
                # isn't known in advance (may already be -180-180), so only
                # convert for ARCO.
                cell_lon = np.where(cell_lon < 0, cell_lon + 360, cell_lon)

            default_factory = next(
                f.default_factory for f in fields(dataset_cls) if f.name == "var_names"
            )
            if not callable(default_factory):
                raise RuntimeError(
                    f"{dataset_cls.__name__}.var_names has no default_factory."
                )
            raw_tair_name = default_factory()["Tair"]
            return dataset_cls, resolved_path, cell_lon, raw_tair_name, is_arco

        raise ValueError(
            f"`surface_forcing_source['name']` must be 'ERA5'; got {name!r}. "
            "ERA5 is currently the only source supported for sampling river "
            "temperature."
        )

    def _set_river_tracer_values(
        self, ds: xr.Dataset, tracer_name: str, values: xr.DataArray
    ) -> None:
        ntracer = int(np.where(ds.tracer_name.values == tracer_name)[0][0])
        ds["river_tracer"].loc[{"ntracers": ntracer}] = values

    def _apply_river_temperature(self, ds: xr.Dataset) -> xr.Dataset:
        """Overwrite the flat default river temperature with an air-temperature-
        based estimate.

        Only runs when ``surface_forcing_source`` is set. Otherwise the
        ``temp`` slice of ``river_tracer`` keeps the flat default written in
        ``_create_river_forcing`` (from ``BGCMarbl.river_defaults()``, or NaN
        pending BGC fill when ``include_bgc=True``).

        Parameters
        ----------
        ds : xr.Dataset
            The in-progress river forcing dataset, with ``river_tracer`` and
            final (post-sort) ``nriver``/``river_name`` coordinates already
            set.

        Returns
        -------
        xr.Dataset
            ``ds`` with the ``temp`` tracer overwritten in place.
        """
        river_names = [str(name) for name in ds.river_name.values]
        river_temp = self._get_river_surface_temp(
            ds, river_names, smooth_window_days=self.river_temp_smoothing_window_days
        )

        logging.info("Computing river temperature from surface air temperature...")
        with ProgressBar():
            river_temp = river_temp.compute()

        self._set_river_tracer_values(ds, "temp", river_temp.astype(np.float32))
        return ds

    def _apply_bgc_tracers(
        self, ds: xr.Dataset
    ) -> tuple[xr.Dataset, dict[str, xr.DataArray]]:
        """Apply BGC tracer concentrations from the primary source, with fill.

        Returns
        -------
        tuple[xr.Dataset, dict[str, xr.DataArray]]
            ``ds`` with its tracers, and the concentrations of the primary source alone,
            by tracer, with NaN where it has none and the fill stands in ``ds``.
        """
        bgc_source = self.bgc_source
        if not isinstance(bgc_source, BgcSourceModel):
            raise RuntimeError("bgc_source must be a validated BgcSource model.")
        bgc_data = self._get_bgc_dataset()
        if isinstance(bgc_data, RiverTracerDefaultsDataset) and (
            bgc_source.fill.name == "CONSTANTS"
        ):
            fill_defaults = bgc_data.defaults
        else:
            fill_defaults = self._get_fill_defaults()

        if bgc_data.precomputed_concentrations:
            dynamic = self._extract_attached_concentrations(ds, bgc_data)
        else:
            dynamic = self._sample_dynamic_concentrations(ds, bgc_data)
        dynamic = _mask_invalid_dynamic_bgc_concentrations(
            dynamic,
            fill_value=bgc_data.fill_value,
        )
        if bgc_data.temporal_interpolation == "calendar_year":
            dynamic = interpolate_dynamic_bgc_by_calendar_year(dynamic, ds["abs_time"])
        merged = fill_river_bgc_concentrations(
            dynamic,
            fill_defaults,
            ds.tracer_name.values,
            ds["river_volume"],
        )
        # Build full tracer array at once instead of assigning slice by slice
        tracer_arrays = []
        for idx, tracer_name in enumerate(ds.tracer_name.values):
            if str(tracer_name) in merged:
                tracer_arrays.append(merged[str(tracer_name)])
            else:
                tracer_arrays.append(ds["river_tracer"].isel(ntracers=idx))

        ds["river_tracer"] = (
            xr.concat(tracer_arrays, dim="ntracers")
            .assign_coords(ntracers=ds["river_tracer"].ntracers)
            .astype(np.float32)
            .transpose("river_time", "ntracers", "nriver")
        )
        return ds, dynamic

    def _extract_attached_concentrations(
        self, ds: xr.Dataset, bgc_data: RiverBGCDataset
    ) -> dict[str, xr.DataArray]:
        """Read a precomputed source's tracer values back out of
        ``ds["river_tracer"]``.

        They were attached per station by
        ``_attach_precomputed_station_concentrations`` and merged by
        ``_handle_overlapping_rivers``. Any tracer never actually attached is
        still NaN here, which the fill logic in ``_apply_bgc_tracers``
        correctly treats as "use fill defaults".
        """
        tracer_names_arr = ds.tracer_name.values
        return {
            tracer_name: ds["river_tracer"]
            .isel(ntracers=_tracer_index(tracer_names_arr, tracer_name))
            .drop_vars(["tracer_name", "tracer_unit", "tracer_long_name"])
            for tracer_name in bgc_data.provided_tracers
            if tracer_name in tracer_names_arr
        }

    def _sample_dynamic_concentrations(
        self, ds: xr.Dataset, bgc_data: RiverBGCDataset
    ) -> dict[str, xr.DataArray]:
        """Sample the BGC source at each river's cell(s) in ``self.indices``."""
        river_names = [str(name) for name in ds.river_name.values]
        lons, lats = self._get_river_sample_coords(river_names)
        return bgc_data.forcing_concentrations(
            ds["river_volume"],
            ds["abs_time"],
            lons,
            lats,
            straddle=self.grid.straddle,
            river_names=river_names,
        )

    def _move_rivers_to_closest_coast(self, target_coords, data):
        """Move river mouths to the closest coastal grid cell.

        Uses cKDTree for nearest-neighbor lookup instead of pairwise distance computation,
        making it significantly faster for large river datasets

        Parameters
        ----------
        target_coords : dict
            A dictionary containing the following keys:
            - "lon" (xarray.DataArray): Longitude coordinates of the target grid points.
            - "lat" (xarray.DataArray): Latitude coordinates of the target grid points.
            - "straddle" (bool): A flag indicating whether the river mouth crosses the
            International Date Line.

        data : RiverDataset
            the river dataset that contains the dataset and related variables. It must have
            the following attributes:
            - `ds`: The dataset containing river information.
            - `var_names`: A dictionary of variable names in the dataset (e.g.,
            longitude, latitude, station names).

        Returns
        -------
        indices : dict[str, list[tuple]]
            A dictionary consisting of river names as keys, and each value is a list
            of tuples. Each tuple represents a pair of indices corresponding to the
            `eta_rho` and `xi_rho` grid coordinates of the river.
        """
        from roms_tools.setup.utils import (
            build_kdtree_from_latlon,
            query_kdtree_nearest,
        )

        # Retrieve longitude and latitude of river mouths.
        river_lon = data.ds[data.var_names["longitude"]].values
        river_lat = data.ds[data.var_names["latitude"]].values

        # Adjust longitude based on whether it crosses the International Date Line (straddle case).
        if target_coords["straddle"]:
            river_lon = np.where(river_lon > 180, river_lon - 360, river_lon)
        else:
            river_lon = np.where(river_lon < 0, river_lon + 360, river_lon)

        # Identify coastal grid cells — land cells adjacent to ocean. Must use the
        # same definition as check_river_locations_are_along_coast so that a
        # YAML round-trip accepts every location chosen here.
        coast = find_coastal_cells(
            self.grid.ds.mask_rho.values, interior_only=self.convention == "myroms"
        )

        # Get eta, xi indices and lat/lon of coastal cells
        coast_eta, coast_xi = np.where(coast)
        grid_lat = target_coords["lat"].values
        grid_lon = target_coords["lon"].values
        coast_lat = grid_lat[coast_eta, coast_xi]
        coast_lon = grid_lon[coast_eta, coast_xi]

        # Find the indices of the closest coastal grid cell to the river mouth using kdtree.
        tree = build_kdtree_from_latlon(coast_lat, coast_lon)
        station_names = data.ds[data.var_names["name"]].values

        eta_argmin, xi_argmin, _ = query_kdtree_nearest(
            tree,
            river_lat,
            river_lon,
            coast_eta,
            coast_xi,
            labels=list(station_names),
        )
        river_indices = {
            str(station_names[i]): [(int(eta_argmin[i]), int(xi_argmin[i]))]
            for i in range(len(station_names))
        }

        return river_indices

    def _find_shareable_cells(
        self, data: RiverDataset, adjusted: xr.Dataset | None
    ) -> frozenset[tuple[int, int]]:
        """Find the cells that a river in ``spread_cells`` may share.

        These are the cells whose other rivers together bring less than
        ``spread_shares_below``. That is judged by the time-independent discharge of the
        dataset times any ``discharge_factor``, so that it does not depend on the
        requested time window. A river without such a value keeps its cells to itself.
        """
        if self.spread_shares_below is None:
            return frozenset()
        assert self.indices is not None and self.spread_cells is not None

        discharge = data.long_term_discharge()
        if adjusted is not None:
            for station, factor in zip(
                adjusted["adjusted_station"].values,
                adjusted["adjusted_discharge_factor"].values,
            ):
                discharge[str(station)] *= float(factor)

        into_cell: dict[tuple[int, int], list[float]] = defaultdict(list)
        for name, cells in self.indices.items():
            if name not in self.spread_cells:
                for cell in cells:
                    into_cell[cell].append(discharge[name] / len(cells))
        # fsum, since the order of the rivers differs between a new forcing and one from
        # YAML; a missing value makes the comparison false
        return frozenset(
            cell
            for cell, parts in into_cell.items()
            if math.fsum(parts) < self.spread_shares_below
        )

    def _cells_of_spread_rivers(self) -> list[SpreadCell]:
        """List the cells of the rivers in ``spread_cells``, in order of river name and
        then of distance from its own cell, with the small rivers they are shared with.

        Those are in order of name, too. Must run before :meth:`_share_cells`.
        """
        assert self.spread_cells is not None
        src_fraction = self._source_volume_fraction()
        holders = {
            cell: name
            for name, cells in src_fraction.items()
            if name not in self.spread_cells
            for cell in cells
        }
        placement = self._placement()
        spread_cells = []
        for river in sorted(self.spread_cells):
            for cell, share in placement[river].items():
                entry = holders.get(cell)
                small_rivers = {} if entry is None else src_fraction[entry][cell]
                spread_cells.append(
                    SpreadCell(
                        river, cell, share, entry, dict(sorted(small_rivers.items()))
                    )
                )
        return spread_cells

    def _own_tracers(
        self,
        ds: xr.Dataset,
        spread_cells: list[SpreadCell],
        supplied: dict[str, xr.DataArray] | None,
    ) -> dict[tuple[str, str], np.ndarray]:
        """Tracers of each river that shares a cell with a spread river, as they are
        before any mixing.

        Must run before ``station_adjustments`` changes the merged rivers.

        Parameters
        ----------
        ds : xr.Dataset
            The river forcing, in which the spread rivers are still entries of their own.
        spread_cells : list[SpreadCell]
            The cells of the spread rivers.
        supplied : dict[str, xr.DataArray] or None
            What the BGC source supplies, as returned by :meth:`_apply_bgc_tracers`;
            ``None`` without BGC.

        Returns
        -------
        dict[tuple[str, str], np.ndarray]
            Tracers ``(river_time, ntracers)`` by river and the entry that holds it, with
            NaN where the BGC source has no value.
        """
        # A source with values for each station has those of the river itself. Any other
        # source was sampled at the entry, and has one value for all rivers in it.
        per_station = (
            supplied is not None and self._get_bgc_dataset().precomputed_concentrations
        )
        entry_of: dict[tuple[str, str], str] = {}
        for spread_cell in spread_cells:
            if spread_cell.entry is not None:
                entry_of[spread_cell.river, spread_cell.river] = spread_cell.river
                for name in spread_cell.small_rivers:
                    entry_of[name, spread_cell.entry] = (
                        name if per_station else spread_cell.entry
                    )
        names = ds["river_name"].values.tolist()
        rows = [names.index(name) for name in entry_of.values()]

        tracers = (
            ds["river_tracer"]
            .isel(nriver=rows)
            .transpose("nriver", "river_time", "ntracers")
            .values.astype(np.float64)
        )
        # any other tracer is the same constant in all rivers
        for i, tracer_name in enumerate(ds["tracer_name"].values):
            if supplied is not None and tracer_name in supplied:
                values = supplied[tracer_name].isel(nriver=rows)
                tracers[:, :, i] = values.transpose("nriver", "river_time").values
        return dict(zip(entry_of, tracers))

    def _share_cells(
        self,
        ds: xr.Dataset,
        spread_cells: list[SpreadCell],
        own_tracers: dict[tuple[str, str], np.ndarray],
        station_volume: xr.DataArray,
        adjusted: xr.Dataset | None,
        data: RiverDataset,
    ) -> tuple[xr.Dataset, xr.Dataset]:
        """Mix the rivers in ``spread_cells`` with the small rivers in their cells.

        Each shared cell becomes an ``overlap_*`` river of its own, with the summed
        discharge and the tracers of :func:`mix_by_discharge`. The entries that held the
        water before give it up; no other entry changes. A small river that is zero for
        the minimum discharge stays so.

        Parameters
        ----------
        ds : xr.Dataset
            The finished river forcing, but for its grid cells, in which the spread
            rivers are entries of their own.
        spread_cells : list[SpreadCell]
            The cells of the spread rivers.
        own_tracers : dict[tuple[str, str], np.ndarray]
            Tracers of the rivers in the shared cells, from :meth:`_own_tracers`.
        station_volume : xr.DataArray
            Discharge of each river of the source before any were merged.
        adjusted : xr.Dataset or None
            The record of the stations that ``station_adjustments`` adjusts.
        data : RiverDataset
            The source, for the positions of the spread rivers.

        Returns
        -------
        tuple[xr.Dataset, xr.Dataset]
            The river forcing, not yet sorted, and the record of all cells of the spread
            rivers.
        """
        row = {str(name): i for i, name in enumerate(ds["river_name"].values)}
        stations = [str(name) for name in station_volume["river_name"].values]

        def discharge_of(volume: xr.DataArray, i: int) -> np.ndarray:
            return np.nan_to_num(volume.isel(nriver=i).values.astype(np.float64))

        # What was written after `own_tracers` was taken: the given alkalinity and DIC of
        # a station, and the air temperature at an entry
        given: set[str] = set()
        carbon: list[int] = []
        if adjusted is not None and self.include_bgc:
            has_carbon = np.isfinite(adjusted["adjusted_alk"].values[:, 0])
            given = {str(n) for n in adjusted["adjusted_station"].values[has_carbon]}
            carbon = [_tracer_index(ds.tracer_name.values, n) for n in CARBON_TRACERS]
        temp: list[int] = []
        if self.surface_forcing_source is not None:
            temp = [_tracer_index(ds.tracer_name.values, "temp")]
        # read at once, since `river_tracer` can be lazy
        rewritten = set()
        for spread_cell in spread_cells:
            if spread_cell.entry is not None:
                members = {spread_cell.river, *spread_cell.small_rivers}
                rewritten |= members & given
                if temp:
                    rewritten |= {spread_cell.river, spread_cell.entry}
        final_rows = sorted(rewritten)
        final = dict(
            zip(
                final_rows,
                ds["river_tracer"]
                .isel(nriver=[row[name] for name in final_rows])
                .transpose("nriver", "river_time", "ntracers")
                .values,
            )
        )

        mixed = []
        flows = []
        for spread_cell in spread_cells:
            river, cell, share, entry, small_rivers = spread_cell
            discharge = {river: share * discharge_of(ds["river_volume"], row[river])}
            if entry is not None:
                has_water = discharge_of(ds["river_volume"], row[entry]).any()
                for name, fraction in small_rivers.items():
                    volume = discharge_of(station_volume, stations.index(name))
                    discharge[name] = has_water * fraction * volume
                shares = {river: share, **small_rivers}
                tracers = []
                for name in shares:
                    holder = river if name == river else entry
                    values = own_tracers[name, holder].copy()
                    if name in given:
                        values[:, carbon] = final[name][:, carbon]
                    if temp:
                        values[:, temp] = final[holder][:, temp]
                    tracers.append(values)
                flow = np.stack([discharge[name] for name in shares])
                mixture = mix_by_discharge(
                    np.stack(tracers), flow, np.array(list(shares.values()))
                )
                mixed.append(SharedEntry(list(shares), cell, flow.sum(axis=0), mixture))
            means = {name: float(flow.mean()) for name, flow in discharge.items()}
            flows.append((spread_cell, means.pop(river), means))

        source = data.ds
        positions = dict(
            zip(
                source[data.var_names["name"]].values.astype(str).tolist(),
                zip(
                    source[data.var_names["longitude"]].values.tolist(),
                    source[data.var_names["latitude"]].values.tolist(),
                ),
            )
        )
        record = spread_cells_record(
            flows, self.grid.ds.lon_rho.values, self.grid.ds.lat_rho.values, positions
        )
        return self._add_shared_entries(ds, spread_cells, mixed), record

    def _add_shared_entries(
        self,
        ds: xr.Dataset,
        spread_cells: list[SpreadCell],
        mixed: list[SharedEntry],
    ) -> xr.Dataset:
        """Add the entries of the shared cells to the river forcing and to
        ``self.indices``, and take their water from the entries that held it before.
        """
        assert self.indices is not None
        names = [str(name) for name in ds["river_name"].values]
        donors = {c.river for c in spread_cells}
        donors |= {c.entry for c in spread_cells if c.entry is not None}
        # an `overlap_*` river has one cell, which goes to the new entry as a whole
        gone = {name for name in donors if name.startswith(OVERLAP_RIVER_PREFIX)}
        staying = [name for name in names if name not in gone]

        def placed() -> dict[str, float]:
            """Sum of the shares that each river has in cells of its own."""
            return {
                name: sum(sum(shares.values()) for shares in cells.values())
                for name, cells in self._source_volume_fraction().items()
            }

        before = placed()
        for name in gone:
            del self.indices[name]
        # after all others, whose names do not change, and in a fixed order
        mixed = sorted(mixed, key=lambda entry: (entry.members, entry.cell))
        used_names = set(staying)
        new_names = [self._new_overlap_name(e.members, used_names) for e in mixed]
        for name, entry in zip(new_names, mixed):
            self.indices[name] = [entry.cell]
            self._shared_cells[entry.cell] = name
        after = placed()

        # the new entries start as copies of the first one
        rows = [names.index(name) for name in staying] + [0] * len(mixed)
        attrs = ds["river_name"].attrs
        ds = ds.isel(nriver=rows).compute()
        ds = ds.assign_coords(
            river_name=("nriver", np.array(staying + new_names), attrs)
        )
        for name in donors - gone:
            ds["river_volume"][{"nriver": staying.index(name)}] *= (
                after[name] / before[name]
            )
        # where no river in the cell has a value
        fill = self._get_fill_defaults() if self.include_bgc else {}
        default = [fill.get(str(name), np.nan) for name in ds["tracer_name"].values]
        for i, entry in enumerate(mixed, start=len(staying)):
            ds["river_volume"][{"nriver": i}] = entry.discharge
            ds["river_tracer"][{"nriver": i}] = xr.DataArray(
                np.where(np.isnan(entry.tracers), default, entry.tracers),
                dims=("river_time", "ntracers"),
            )

        for river in sorted({c.river for c in spread_cells}):
            cells = [c for c in spread_cells if c.river == river]
            logging.info(
                "River `%s` is spread over %d cells; it shares %d of them with %d other "
                "river(s).",
                river,
                len(cells),
                sum(c.entry is not None for c in cells),
                len({name for c in cells for name in c.small_rivers}),
            )
        return ds

    def _find_adjusted_stations(self, data: RiverDataset) -> xr.Dataset | None:
        """Find the stations of ``data`` that ``station_adjustments`` adjusts.

        Returns
        -------
        xr.Dataset or None
            The record of :func:`find_adjusted_stations`, or ``None`` without
            adjustments.
        """
        if self.station_adjustments is None:
            return None
        adjusted = find_adjusted_stations(
            self.station_adjustments,
            data.ds[data.var_names["name"]].values,
            data.ds[data.var_names["latitude"]].values,
            data.ds[data.var_names["longitude"]].values,
        )
        for entry in self.station_adjustments:
            stations = adjusted["adjusted_station"].values[
                adjusted["adjusted_entry"].values == entry["name"]
            ]
            logging.info(
                "`station_adjustments` entry %r adjusts %d station(s): %s.",
                entry["name"],
                len(stations),
                ", ".join(stations),
            )
        if (
            isinstance(self.bgc_source, Rivr2oBgcSource)
            and self.bgc_source.discharge_accounting == "per_river"
            and np.any(adjusted["adjusted_discharge_factor"].values != 1)
        ):
            logging.warning(
                "RIVR2O in 'per_river' mode divides a yearly export by the discharge. A "
                "`discharge_factor` leaves the export of a river as it is and changes "
                "the concentrations, also in other rivers on the same RIVR2O cell."
            )
        return adjusted

    @staticmethod
    def _record_discharge(
        ds: xr.Dataset, adjusted: xr.Dataset
    ) -> tuple[xr.Dataset, xr.Dataset]:
        """Move the mean discharge of the adjusted stations, before and after the
        factor, from ``ds`` into the record.

        Must run before rivers are merged and small ones are set to zero.
        """
        names = [str(name) for name in ds.river_name.values]
        rows = [names.index(name) for name in adjusted["adjusted_station"].values]
        volumes = {
            "before": ds[UNSCALED_VOLUME],
            "after": ds["river_volume"].isel(nriver=rows),
        }
        adjusted = adjusted.copy()
        for when, volume in volumes.items():
            adjusted[f"adjusted_discharge_{when}"] = (
                STATION_DIM,
                volume.astype(np.float64).mean("river_time").values,
                {
                    "long_name": f"Mean discharge of the station {when} the factor, "
                    "over the records of this file; not yet merged with other "
                    "stations or set to zero below the minimum discharge",
                    "units": "m^3/s",
                },
            )
        return ds.drop_vars(UNSCALED_VOLUME), adjusted

    def _apply_adjusted_carbon(
        self, ds: xr.Dataset, adjusted: xr.Dataset, station_volume: xr.DataArray
    ) -> xr.Dataset:
        """Write the alkalinity and DIC of ``station_adjustments`` into
        ``river_tracer``.

        An adjusted station has the given values. A river merged from stations that
        share a cell has the mean over its stations, weighted by the discharge each
        puts there, or, when there is none, by its share alone. The other stations of
        such a river count with the values they have without the merging.

        Parameters
        ----------
        ds : xr.Dataset
            The river forcing with its final rivers and BGC tracers.
        adjusted : xr.Dataset
            The record of the adjusted stations.
        station_volume : xr.DataArray
            Discharge of each station before rivers were merged.

        Returns
        -------
        xr.Dataset
            ``ds`` with the four alkalinity and DIC tracers of these rivers replaced.
        """
        adjusted = adjusted.isel(
            {STATION_DIM: np.isfinite(adjusted["adjusted_alk"].values[:, 0])}
        )
        given = {str(n): i for i, n in enumerate(adjusted["adjusted_station"].values)}

        # Each river that takes given values, with its stations and their shares
        members: dict[str, dict[str, float]] = {}
        for river, cells in self._source_volume_fraction().items():
            shares = {src: f for cell in cells.values() for src, f in cell.items()}
            if river in given:
                members[river] = {river: 1.0}
            elif given.keys() & shares.keys():
                members[river] = dict(sorted(shares.items()))
        if not members:
            return ds

        # A climatology has no calendar dates, only months
        month = ds["month"] if "month" in ds.coords else ds["abs_time"].dt.month
        by_record = {
            "adjusted_month": xr.DataArray(month.values - 1, dims="river_time")
        }
        alk = adjusted["adjusted_alk"].isel(by_record)
        dic = adjusted["adjusted_dic"].isel(by_record)
        carbon = {"ALK": alk, "DIC": dic, **BGCMarbl.derive_alt_co2(dic, alk)}

        volume = {
            str(name): np.nan_to_num(station_volume.isel(nriver=i).values)
            for i, name in enumerate(station_volume["river_name"].values)
            if any(name in shares for shares in members.values())
        }
        row = {str(name): i for i, name in enumerate(ds.river_name.values)}
        rows = [row[river] for river in members]
        # A source with values for each station gave the other members their own. Any
        # other source was sampled at the merged river, and gave it one for all of them.
        per_station = self._get_bgc_dataset().precomputed_concentrations

        for tracer_name, table in carbon.items():
            tracer = {"ntracers": _tracer_index(ds.tracer_name.values, tracer_name)}
            source = ds["river_tracer"].isel(tracer).to_numpy().copy()
            values = table.transpose(STATION_DIM, "river_time").values
            mixed = np.empty((source.shape[0], len(members)))
            for k, (river, shares) in enumerate(members.items()):
                concentration = np.stack(
                    [
                        values[given[src]]
                        if src in given
                        else source[:, row[src if per_station else river]]
                        for src in shares
                    ]
                )
                share = np.array(list(shares.values()))[:, np.newaxis]
                weight = share * np.stack([volume[src] for src in shares])
                weight = np.where(weight.sum(axis=0) > 0, weight, share)
                mixed[:, k] = (weight * concentration).sum(axis=0) / weight.sum(axis=0)
            source[:, rows] = mixed
            ds["river_tracer"][tracer] = source
        return ds

    def _create_river_forcing(
        self, data: RiverDataset, adjusted: xr.Dataset | None = None
    ):
        """Create river forcing data for volume flux and tracers (temperature, salinity,
        BGC tracers).

        This method computes the river volume flux and associated tracers (temperature, salinity, BGC tracers)
        based on the provided input data. It generates a new `xarray.Dataset` that contains:
        - `river_volume`: The river volume flux, calculated as the product of river flux and a specified ratio, with units of m³/s.
        - `river_tracer`: A tracer array containing temperature, salinity, and BGC tracer values for each river over time.

        The method also handles climatological adjustments for missing or incomplete data, depending on the `convert_to_climatology` setting.

        Parameters
        ----------
        data : RiverDataset
            A river dataset providing the necessary data and variables for river forcing creation, with the following attributes:
            - `ds`: The dataset containing the river flux, ratio, and other related variables.
            - `var_names`: A dictionary mapping variable names (e.g., `"flux"`, `"ratio"`, `"name"`) to the corresponding variable names in the dataset.
            - `dim_names`: A dictionary mapping dimension names (e.g., `"time"`, `"station"`) to the corresponding dimension names in the dataset.

        adjusted : xr.Dataset, optional
            The record of the stations that `station_adjustments` adjusts, whose
            discharge is multiplied by its factors.

        Returns
        -------
        xr.Dataset
            A new `xarray.Dataset` containing the computed river forcing data. The dataset includes:
            - `river_volume`: A `DataArray` representing the river volume flux (m³/s).
            - `river_tracer`: A `DataArray` representing tracer data for temperature, salinity and BGC tracers (if specified) for each river over time.
            - `UNSCALED_VOLUME`: only with ``adjusted``, the volume flux of its stations before the factor.
        """
        source = self.source
        if source is None:
            raise RuntimeError("source must be set.")
        if source["climatology"]:
            self.climatology = True
        else:
            if self.convert_to_climatology in ["never", "if_any_missing"]:
                data_ds = data.select_relevant_times(data.ds)
                if self.convert_to_climatology == "if_any_missing":
                    if data_ds[data.var_names["flux"]].isnull().any():
                        data.compute_climatology()
                        self.climatology = True
                    else:
                        data.ds = data_ds
                        self.climatology = False
                else:
                    data.ds = data_ds
                    self.climatology = False
            elif self.convert_to_climatology == "always":
                data.compute_climatology()
                self.climatology = True

        ds = xr.Dataset()

        # Tracer metadata
        # The single seam defining the file's ordered ntracers axis. A future
        # schema-driven axis (e.g. PR #673's CDRTracerSchema for CDR_LITE
        # runs, where rivers would carry zero for every CDR tracer) plugs in
        # here by passing its own ordered name list via `tracer_names=`.
        ds = add_tracer_metadata_to_ds(
            ds,
            self.include_bgc,
            tracer_names=self.bgc_model.TRACER_NAMES if self.include_bgc else None,
        )

        # River volume
        river_volume = (
            data.ds[data.var_names["flux"]] * data.ds[data.var_names["ratio"]]
        ).astype(np.float32)
        river_volume = river_volume.rename(
            {data.dim_names["time"]: "river_time", data.dim_names["station"]: "nriver"}
        )
        if adjusted is not None:
            names = data.ds[data.var_names["name"]].values.astype(str).tolist()
            rows = [names.index(name) for name in adjusted["adjusted_station"].values]
            unscaled = river_volume.isel(nriver=rows).transpose("river_time", "nriver")
            ds[UNSCALED_VOLUME] = (("river_time", STATION_DIM), unscaled.data)
            factors = np.ones(len(names))
            factors[rows] = adjusted["adjusted_discharge_factor"].values
            river_volume = (river_volume * xr.DataArray(factors, dims="nriver")).astype(
                np.float32
            )
        ds["river_volume"] = river_volume
        ds["river_volume"].attrs["long_name"] = "River volume flux"
        ds["river_volume"].attrs["units"] = "m^3/s"

        n_tracers = len(ds["tracer_name"])
        n_river_time = (
            len(ds["river_time"])
            if "river_time" in ds
            else river_volume.sizes["river_time"]
        )
        n_rivers = river_volume.sizes["nriver"]

        ds["river_tracer"] = xr.DataArray(
            np.zeros((n_river_time, n_tracers, n_rivers), dtype=np.float32),
            dims=("river_time", "ntracers", "nriver"),
        )
        ds["river_tracer"].attrs = {"long_name": "River tracer data"}

        if self.include_bgc:
            ds["river_tracer"] = ds["river_tracer"] * np.nan
            if self.bgc_source is not None:
                bgc = self._get_bgc_dataset()
                if bgc.precomputed_concentrations:
                    self._attach_precomputed_station_concentrations(ds, data, bgc)
        else:
            defaults = BGCMarbl.river_defaults()
            for ntracer in range(ds.ntracers.size):
                tracer_name = ds.tracer_name[ntracer].item()
                ds["river_tracer"].loc[{"ntracers": ntracer}] = defaults[tracer_name]

        # River names
        river_names = data.ds[data.var_names["name"]].rename(
            {data.dim_names["station"]: "nriver"}
        )
        river_names.attrs["long_name"] = "River name"
        ds = ds.assign_coords({"river_name": river_names})

        # River IDs
        nriver = xr.DataArray(np.arange(1, len(ds.nriver) + 1), dims="nriver")
        nriver.attrs["long_name"] = "River ID (1-based Fortran indexing)"
        ds = ds.assign_coords({"nriver": nriver})

        # River time
        ds["river_time"] = data.ds[data.dim_names["time"]].rename(
            {"time": "river_time"}
        )
        ds, time = add_time_info_to_ds(
            ds, self.model_reference_date, self.climatology, time_name="river_time"
        )
        ds = ds.assign_coords({"river_time": time})

        if self.climatology and self.bgc_source is not None:
            bgc = self._get_bgc_dataset()
            if bgc.requires_calendar_discharge_time:
                ds = expand_monthly_climatology_time_axis(
                    ds,
                    self.start_time,
                    self.end_time,
                    self.model_reference_date,
                    discharge_climatology_attr=DISCHARGE_CLIMATOLOGY_ATTR,
                )

        logging.info("Loading river discharge volume and tracer data from source...")
        with ProgressBar():
            if adjusted is not None:
                # together, so that the source is read once
                volumes = ds[["river_volume", UNSCALED_VOLUME]].compute()
                ds = ds.assign(volumes.data_vars)
            ds["river_volume"] = ds["river_volume"].compute(keep_attrs=True)
            ds["river_tracer"] = ds["river_tracer"].compute(keep_attrs=True)

        return ds

    def _attach_precomputed_station_concentrations(
        self, ds: xr.Dataset, data: RiverDataset, bgc: RiverBGCDataset
    ) -> None:
        """Write a ``precomputed_concentrations`` BGC source's per-station
        values into ``ds["river_tracer"]`` in place, before overlap merging,
        so ``_handle_overlapping_rivers`` combines co-located stations
        correctly.
        """
        station_concentrations = bgc.extract_station_concentrations(data)
        tracer_names_arr = ds.tracer_name.values
        for tracer_name, values in station_concentrations.items():
            if tracer_name not in tracer_names_arr:
                continue
            values = values.transpose(
                data.dim_names["time"], data.dim_names["station"]
            ).values.astype(np.float32)
            ntracer_idx = _tracer_index(tracer_names_arr, tracer_name)
            ds["river_tracer"].loc[{"ntracers": ntracer_idx}] = values

    def _handle_overlapping_rivers(self, ds: xr.Dataset) -> xr.Dataset:
        """Detect and resolve overlapping river grid cell assignments.

        If multiple rivers are assigned to the same grid cell (i.e., overlapping index pairs),
        this method creates new uniquely named rivers that consolidate the contributions
        from all original rivers sharing that location. Each is named after its
        alphabetically first member ("overlap_<river>"), with "_2", "_3", ... added
        when that name repeats.

        For each overlapping grid cell:
        - A new river is registered in `self.indices` and appended to the dataset.
        - Its volume sums each member's volume times its fraction on that cell
          (``_source_volume_fraction``); its tracers are the volume-weighted mix.
        - Each member's own volume is reduced by the fraction it gave up.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing the existing river forcing fields, including:
            - `river_volume` : volume transport per river [river_time, nriver]
            - `river_tracer` : tracer concentration per river [river_time, ntracers, nriver]
            - `river_name`   : river name labels [nriver]

        Returns
        -------
        xr.Dataset
            A new dataset with overlapping rivers resolved and new entries added.
        """
        overlapping_rivers = self._get_overlapping_rivers()
        if not overlapping_rivers:
            return self._reduce_river_volumes(ds.copy())

        logging.info(
            f"Creating {len(overlapping_rivers)} synthetic river(s) to handle overlapping entries."
        )
        assert self.indices is not None

        # Name and register every overlap river first, so every owner is known.
        # Fixed group order so names match between auto-discovery and the
        # YAML-roundtrip path, whose dict-iteration orders differ.
        groups = sorted(
            overlapping_rivers.items(), key=lambda kv: (sorted(kv[1]), kv[0])
        )
        used_names = {str(n) for n in ds.river_name.values}
        new_rivers = []
        for idx_pair, river_list in groups:
            name = self._new_overlap_name(river_list, used_names)
            logging.debug(f"{name} at {idx_pair}: {', '.join(river_list)}")
            self.indices[name] = [idx_pair]
            new_rivers.append((name, tuple(idx_pair)))

        src_fraction = self._source_volume_fraction()
        name_to_idx = {name: i for i, name in enumerate(ds.river_name.values)}
        combined = [
            self._create_combined_river(
                ds,
                name,
                ds.sizes["nriver"] + i + 1,
                src_fraction[name][cell],
                name_to_idx,
            )
            for i, (name, cell) in enumerate(new_rivers)
        ]

        ds_reduced = self._reduce_river_volumes(ds.copy())
        ds_updated = xr.Dataset()
        ds_updated["river_volume"] = xr.concat(
            [ds_reduced["river_volume"], *(vol for vol, _ in combined)], dim="nriver"
        )
        ds_updated["river_tracer"] = xr.concat(
            [ds_reduced["river_tracer"], *(tr for _, tr in combined)], dim="nriver"
        )
        ds_updated.attrs = ds.attrs
        return ds_updated

    def _new_overlap_name(self, members: list[str], used_names: set[str]) -> str:
        """Name the river that merges ``members``, and add the name to ``used_names``."""
        base = OVERLAP_RIVER_PREFIX + sorted(members)[0].replace(
            self._river_name_prefix, ""
        )
        name, k = base, 1
        while name in used_names:
            k += 1
            name = f"{base}_{k}"
        used_names.add(name)
        return name

    def _placement(self) -> dict[str, dict[tuple[int, int], float]]:
        """For each river in ``self.indices``: the grid cells it enters through,
        each mapped to the share of the river's volume placed there.

        A river's volume is split evenly over its cells in ``self.indices``,
        except for a river in ``spread_cells``, which is spread from its one cell
        there (``_spread_over_nearest_cells``), in order of river name. Such a river
        skips the cells of other rivers, but for those in ``_find_shareable_cells``.

        Raises
        ------
        ValueError
            If ``spread_cells`` names an unknown river or a river with more than
            one cell, or there are too few free cells.
        """
        assert self.indices is not None
        placement = {
            name: {cell: 1 / len(cells) for cell in cells}
            for name, cells in self.indices.items()
        }
        if not self.spread_cells:
            return placement

        unknown = sorted(set(self.spread_cells) - set(self.indices))
        if unknown:
            raise ValueError(
                f"Unknown river(s) in `spread_cells`: {', '.join(unknown)}. "
                f"Name the river itself, not a merged `{OVERLAP_RIVER_PREFIX}*` river. "
                f"Available rivers: {', '.join(sorted(self.indices))}."
            )
        faces = count_wet_faces(
            self.grid.ds.mask_rho.values, interior_only=self.convention == "myroms"
        )
        for name in self.spread_cells:
            if len(self.indices[name]) > 1:
                raise ValueError(
                    f"River `{name}` is in `spread_cells` but has "
                    f"{len(self.indices[name])} cells in `indices`. Give it one "
                    "origin cell or drop it from `spread_cells`."
                )
        origins = {name: self.indices[name][0] for name in self.spread_cells}
        taken = {
            cell
            for name, cells in self.indices.items()
            if name not in origins
            for cell in cells
        } - self._shareable_cells
        for name, n in sorted(self.spread_cells.items()):
            # the origin of another spread river is free only if it is also this one's
            other_origins = set(origins.values()) - {origins[name]}
            placement[name] = _spread_over_nearest_cells(
                faces, origins[name], n, taken | other_origins, name
            )
            taken |= placement[name].keys()
        return placement

    def _source_volume_fraction(self) -> TSourceVolumeFraction:
        """For each river in ``self.indices``: its grid cells and, per cell, the
        fraction of each source river's volume placed there.

        A source river places on each of its cells the share given by
        ``_placement``; a cell shared by several sources belongs to their
        ``overlap_*`` river. Volume scaling, merged volumes, placement fractions
        and sort keys all derive from this. A river in ``spread_cells`` has all its
        cells to itself until ``_share_cells`` mixes it with the others there.
        """
        placement = self._placement()
        overlap_names = {
            name for name in placement if name.startswith(OVERLAP_RIVER_PREFIX)
        }
        owners = {cell: name for name in overlap_names for cell in placement[name]}
        src_fraction: TSourceVolumeFraction = {name: {} for name in placement}
        for src, shares in placement.items():
            if src in overlap_names:
                continue
            spread = src in (self.spread_cells or ())
            cell_owners = self._shared_cells if spread else owners
            for cell, share in shares.items():
                owner = cell_owners.get(cell, src)
                src_fraction[owner].setdefault(cell, {})[src] = share
        return src_fraction

    def _sort_rivers(
        self, ds: xr.Dataset, size: dict[str, float]
    ) -> tuple[xr.Dataset, list[int]]:
        """Order the rivers of ``ds`` and ``self.indices`` largest first and number them
        from 1.

        By a time-independent size (``_static_sort_keys``), so that the order and the
        river IDs do not depend on the requested time window.

        Returns
        -------
        tuple[xr.Dataset, list[int]]
            The ordered dataset, and the former position of each of its rivers.
        """
        assert self.indices is not None
        names = [str(n) for n in ds.river_name.values]
        sort_keys = self._static_sort_keys(names, size)
        sorted_nriver = sorted(
            range(len(names)), key=lambda i: (-sort_keys[i], names[i])
        )
        sorted_names = [names[i] for i in sorted_nriver]
        self.indices = {
            name: self.indices[name] for name in sorted_names if name in self.indices
        }
        ds = ds.isel(nriver=sorted_nriver)
        return self._reindex_nriver(ds), sorted_nriver

    def _static_sort_keys(self, names: list[str], size: dict[str, float]) -> np.ndarray:
        """Time-independent size of each river in ``names`` after overlap merging:
        the sum of ``size`` over its source fractions (``_source_volume_fraction``).
        Rivers missing from ``size`` count as 0.
        """
        src_fraction = self._source_volume_fraction()
        return np.array(
            [
                sum(
                    fraction * size.get(src, 0.0)
                    for members in src_fraction.get(name, {}).values()
                    for src, fraction in members.items()
                )
                for name in names
            ]
        )

    def _resolve_min_discharge(self, data: RiverDataset) -> float | None:
        """Resolve the min-discharge floor (m3/s), or ``None`` if disabled.

        The user's ``min_discharge_m3s`` override wins when set; otherwise the
        source dataset's own ``MIN_DISCHARGE_M3S`` class default applies (the
        per-source value lives on the dataset class, alongside the source's
        preprocessing conventions -- e.g. 1.0 for GloFAS, ``None`` for Dai).
        """
        if self.min_discharge_m3s is not None:
            return self.min_discharge_m3s
        return data.MIN_DISCHARGE_M3S

    def _zero_rivers_below_min_discharge(
        self,
        ds: xr.Dataset,
        data: RiverDataset,
        mean_discharge: np.ndarray,
    ) -> xr.Dataset:
        """Set ``river_volume`` to 0 for rivers whose ``mean_discharge`` is below
        the resolved min-discharge floor (see ``_resolve_min_discharge``).

        Rivers that share a cell are judged on their summed discharge, also when one
        of them is spread away from it (``_mean_discharge_at_origin``). Rivers keep
        their IDs and grid cells.
        """
        min_discharge = self._resolve_min_discharge(data)
        if min_discharge is None:
            return ds

        judged = self._mean_discharge_at_origin(
            [str(n) for n in ds.river_name.values], mean_discharge
        )
        low = (judged < min_discharge) & (mean_discharge > 0)
        if low.any():
            logging.info(
                "Zeroing discharge of %d river(s) with mean discharge below %.2f m3/s.",
                int(low.sum()),
                min_discharge,
            )
            attrs = ds["river_volume"].attrs
            ds["river_volume"] = ds["river_volume"].where(
                ~xr.DataArray(low, dims="nriver"), 0.0
            )
            ds["river_volume"].attrs = attrs
        return ds

    def _mean_discharge_at_origin(
        self, names: list[str], mean_discharge: np.ndarray
    ) -> np.ndarray:
        """``mean_discharge`` of each river in ``names``, but rivers that share the
        origin cell of a river in ``spread_cells`` each get their summed discharge.

        If only one river on the origin is not in ``spread_cells``, it counts with
        its discharge into all of its cells, except those it shares with another
        river that is not in ``spread_cells``. If several are not, only their
        ``overlap_*`` river counts, as without ``spread_cells``. Missing values are
        skipped.
        """
        if not self.spread_cells:
            return mean_discharge

        assert self.indices is not None
        origins = {name: self.indices[name][0] for name in self.spread_cells}
        src_fraction = self._source_volume_fraction()
        judged = mean_discharge.copy()
        for origin in set(origins.values()):
            at_origin = [
                origins.get(name) == origin or origin in src_fraction[name]
                for name in names
            ]
            judged[at_origin] = np.maximum(
                judged[at_origin], np.nansum(mean_discharge[at_origin])
            )
        return judged

    @staticmethod
    def _reindex_nriver(ds: xr.Dataset) -> xr.Dataset:
        """Reassign sequential 1-based ``nriver`` IDs, preserving attrs."""
        return ds.assign_coords(
            nriver=xr.DataArray(
                np.arange(1, ds.sizes["nriver"] + 1),
                dims="nriver",
                attrs=ds["nriver"].attrs,
            )
        )

    def _get_overlapping_rivers(self) -> TRiverIndex:
        """Identify grid cells shared by multiple rivers.

        Scans through the river indices and finds all grid cell indices
        (as tuples) that are associated with more than one river. Rivers in
        ``spread_cells`` are left out: they share cells only through ``_share_cells``.

        Returns
        -------
        overlapping_rivers : dict[tuple[int, int], list[str]]
            A dictionary mapping grid cell indices (eta_rho, xi_rho) to a list
            of river names that overlap at that grid cell.
        """
        if self.indices is None:
            return {}

        index_to_rivers: TRiverIndex = defaultdict(list)

        # Collect all index pairs used by multiple rivers
        for river_name, cells in self._placement().items():
            if river_name in (self.spread_cells or ()):
                continue
            for idx_pair in cells:
                index_to_rivers[idx_pair].append(river_name)

        overlapping_rivers = {
            idx: names for idx, names in index_to_rivers.items() if len(names) > 1
        }

        return overlapping_rivers

    def _create_combined_river(
        self,
        ds: xr.Dataset,
        name: str,
        new_nriver: int,
        members: dict[str, float],
        name_to_idx: dict[str, int],
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Create a combined river entry from multiple overlapping rivers.

        This method generates a synthetic river by merging contributions from several rivers
        that map to the same grid cell. It performs a weighted sum of river volumes and
        computes volume-weighted averages of tracer concentrations.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing river data, including `river_volume`, `river_tracer`, and `river_name`.
        name : str
            Name for the new synthetic river Derived from the first contributing river
            name with the dataset prefix removed (e.g., "overlap_Mississippi" for Dai/Trenberth,
            "overlap_12.5N_34.2E" for GloFAS coordinate-based names).
        new_nriver : int
            Index for the new river along the nriver dimension.
        members : dict[str, float]
            Contributing river names mapped to the fraction of their volume placed
            on the shared cell (from ``_source_volume_fraction``).
        name_to_idx : dict
            It's a dictionary built from the river_name coordinate of the dataset,
            mapping each river's name (string) to its integer position along the nriver dimension.

        Returns
        -------
        combined_river_volume : xr.DataArray
            The total river volume at the overlapping grid cell, as a new 1-entry DataArray with updated coordinates.
        combined_river_tracer : xr.DataArray
            The volume-weighted tracer concentration at the overlapping grid cell,
            as a new 1-entry DataArray with updated coordinates.
        """
        contributing_indices = [name_to_idx[rname] for rname in members]
        weighted_volumes = xr.concat(
            [
                (ds["river_volume"].isel(nriver=idx) * fraction).astype("float64")
                for idx, fraction in zip(contributing_indices, members.values())
            ],
            dim="tmp",
        )
        combined_river_volume = weighted_volumes.sum(dim="tmp", skipna=True)

        # Volume-weighted sum of river tracer contributions at the overlapping location
        weighted_tracers = xr.concat(
            [
                (ds["river_tracer"].isel(nriver=idx) * weight.fillna(0.0)).astype(
                    "float64"
                )
                for idx, weight in zip(contributing_indices, weighted_volumes)
            ],
            dim="tmp",
        )
        combined_river_tracer = (
            weighted_tracers.sum(dim="tmp", skipna=True) / combined_river_volume
        )
        # If combined_river_volume is 0.0, the result will be NaN. Replace with default for clarity.
        # This is mainly for plotting and to avoid confusing users—ROMS will ignore tracers with zero volume anyway.
        defaults = BGCMarbl.river_defaults()
        for ntracer in range(combined_river_tracer.sizes["ntracers"]):
            tracer_name = combined_river_tracer.tracer_name[ntracer].item()
            default = defaults[tracer_name]
            combined_river_tracer.loc[{"ntracers": ntracer}] = (
                combined_river_tracer.loc[{"ntracers": ntracer}].fillna(default)
            )

        # Expand, assign coordinates, and name for both volume and tracer
        combined_river_volume = combined_river_volume.expand_dims(nriver=1)
        combined_river_volume = combined_river_volume.assign_coords(
            nriver=[new_nriver], river_name=name
        )
        combined_river_tracer = combined_river_tracer.expand_dims(nriver=1)
        combined_river_tracer = combined_river_tracer.assign_coords(
            nriver=[new_nriver], river_name=name
        )

        return combined_river_volume, combined_river_tracer

    def _reduce_river_volumes(self, ds: xr.Dataset) -> xr.Dataset:
        """Reduce river volumes for rivers contributing to overlapping grid cells.

        Each river in ``ds`` keeps the sum of its own fractions on the cells it
        still owns (``_source_volume_fraction``).

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing `river_name` and `river_volume` variables.

        Returns
        -------
        ds : xr.Dataset
            Updated dataset with reduced river volumes.
        """
        if self.indices is None:
            raise ValueError(
                "`self.indices` must be set before calling _reduce_river_volumes"
            )

        src_fraction = self._source_volume_fraction()
        names = [str(n) for n in ds["river_name"].values]
        scale_factors = np.ones(len(names), dtype=np.float64)
        for i, name in enumerate(names):
            if name in src_fraction:
                scale_factors[i] = sum(m[name] for m in src_fraction[name].values())

        # Apply all scale factors in a single operation
        attrs = ds["river_volume"].attrs
        ds["river_volume"] = ds["river_volume"] * xr.DataArray(
            scale_factors, dims="nriver"
        )
        ds["river_volume"].attrs = attrs

        return ds

    def _write_indices_into_dataset(self, ds):
        """Adds river location indices to the dataset as the "river_index" and
        "river_fraction" variables.

        Builds numpy arrays first and wraps in xr.DataArray at the end, avoiding repeated
        xarray indexing overhead in the assignment loop.

        Each river's volume is divided over its cells in
        ``_source_volume_fraction`` in proportion to the shares placed there; a
        river with no cells there is not placed.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset to which the "river_index" and "river_fraction" variables will be added.

        Returns
        -------
        xarray.Dataset
            The modified dataset with the "river_index" and "river_fraction" variables added.
        """
        river_index_arr = np.zeros(self.grid.ds.h.shape, dtype=np.float32)
        river_fraction_arr = np.zeros(self.grid.ds.h.shape, dtype=np.float32)

        river_names = ds["river_name"].values
        nriver_vals = ds["nriver"].values

        src_fraction = self._source_volume_fraction()

        for river_name, nriver_val in zip(river_names, nriver_vals):
            shares = {
                cell: sum(members.values())
                for cell, members in src_fraction[str(river_name)].items()
            }
            total = sum(shares.values())
            for (eta_index, xi_index), share in shares.items():
                river_index_arr[eta_index, xi_index] = nriver_val
                river_fraction_arr[eta_index, xi_index] = share / total

        river_index = xr.DataArray(
            river_index_arr,
            dims=self.grid.ds.h.dims,
            attrs={"long_name": "River ID", "units": "none"},
        )
        river_fraction = xr.DataArray(
            river_fraction_arr,
            dims=self.grid.ds.h.dims,
            attrs={"long_name": "River volume fraction", "units": "none"},
        )

        ds["river_index"] = river_index
        ds["river_fraction"] = river_fraction
        ds = ds.drop_vars([v for v in ["lat_rho", "lon_rho"] if v in ds])

        return ds

    def _to_myroms(self, ds):
        """Convert to the point sources read by myroms (``frc_rivers.cdl``).

        Each river's flux through the faces of its cells is written as point sources.
        The u- or v-face indices number the faces between rho-points i-1 and i (or j-1
        and j) as i (or j).
        """
        lwsrc = self.myroms_point_source == "LwSrc"
        river_index = ds["river_index"].values
        river_fraction = ds["river_fraction"].values
        eta, xi = np.nonzero(river_index)
        # interior ocean cells (river placement uses only these for myroms),
        # padded with land
        wet = np.pad(self.grid.ds.mask_rho.values[1:-1, 1:-1], 2) == 1

        # west, east, south and north neighbors: (d_eta, d_xi, direction)
        neighbors = [(0, -1, 0), (0, 1, 0), (-1, 0, 1), (1, 0, 1)]
        is_wet = [wet[eta + 1 + d_eta, xi + 1 + d_xi] for d_eta, d_xi, _ in neighbors]
        faces = np.sum(is_wet, axis=0)

        cell, xpos, epos, direction, sign = [], [], [], [], []
        for (d_eta, d_xi, dir_flag), wet_face in zip(neighbors, is_wet):
            n = wet_face.sum()
            cell.append(np.flatnonzero(wet_face))
            # LwSrc: the ocean cell behind the face; LuvSrc: the face itself
            xpos.append(xi[wet_face] + (d_xi if lwsrc else max(d_xi, 0)))
            epos.append(eta[wet_face] + (d_eta if lwsrc else max(d_eta, 0)))
            direction.append(np.full(n, 2 if lwsrc else dir_flag))
            sign.append(np.full(n, 1 if lwsrc else d_eta + d_xi))
        cell, xpos, epos, direction, sign = (
            np.concatenate(a) for a in [cell, xpos, epos, direction, sign]
        )
        order = np.lexsort((xpos, epos, river_index[eta[cell], xi[cell]]))
        cell, xpos, epos, direction, sign = (
            a[order] for a in [cell, xpos, epos, direction, sign]
        )

        ids = river_index[eta[cell], xi[cell]].astype(int)
        weight = sign * river_fraction[eta[cell], xi[cell]] / faces[cell]
        sources = ds.sel(nriver=ids).transpose("river_time", "ntracers", "nriver", ...)
        names = sources["river_name"].values.astype(str)
        transport = sources["river_volume"].values * weight
        tracer_names = ds["tracer_name"].values
        tracers = {
            name: sources["river_tracer"].values[:, _tracer_index(tracer_names, name)]
            for name in ["temp", "salt"]
        }

        if lwsrc:
            # one source per ocean cell
            _, first, group = np.unique(
                epos * wet.shape[1] + xpos, return_index=True, return_inverse=True
            )

            def total(a):
                out = np.zeros((a.shape[0], len(first)))
                np.add.at(out, (slice(None), group), a)
                return out

            combined = total(transport)
            for name, tracer in tracers.items():
                weighted = total(transport * tracer) / np.where(
                    combined > 0, combined, np.nan
                )
                # a cell without discharge takes the mean of its sources
                mean = total(tracer) / np.bincount(group)
                tracers[name] = np.where(combined > 0, weighted, mean)
            transport = combined
            names = np.array(
                [", ".join(dict.fromkeys(names[group == g])) for g in range(len(first))]
            )
            xpos, epos, direction = xpos[first], epos[first], direction[first]

        N = self.grid.N
        dims = ("river_time", "s_rho", "river")

        # keep the time coordinates and global attributes
        ds_myroms = ds.drop_vars(list(ds.data_vars)).drop_dims(["nriver", "ntracers"])
        ds_myroms["river"] = ("river", np.arange(1.0, len(xpos) + 1))
        ds_myroms["river"].attrs["long_name"] = "river runoff identification number"
        ds_myroms["river_name"] = ("river", names)
        ds_myroms["river_name"].attrs["long_name"] = "River name"
        ds_myroms["river_direction"] = ("river", direction.astype(float))
        ds_myroms["river_direction"].attrs = {
            "long_name": "river runoff grid-cell face flag",
            "flag_values": "0, 1, 2",
            "flag_meanings": "flow across U-face, flow across V-face, "
            "flow across W-face",
        }
        ds_myroms["river_Xposition"] = ("river", xpos.astype(float))
        ds_myroms["river_Xposition"].attrs = {
            "long_name": "river XI-position at RHO-points",
            "LuvSrc_meaning": "i-index grid cell of U- or V-face source/sink",
            "LwSrc_meaning": "i-index grid cell of W-face source/sink",
        }
        ds_myroms["river_Eposition"] = ("river", epos.astype(float))
        ds_myroms["river_Eposition"].attrs = {
            "long_name": "river ETA-position at RHO-points",
            "LuvSrc_meaning": "j-index grid cell of U- or V-face source/sink",
            "LwSrc_meaning": "j-index grid cell of W-face source/sink",
        }
        ds_myroms["river_Vshape"] = (("s_rho", "river"), np.full((N, len(xpos)), 1 / N))
        ds_myroms["river_Vshape"].attrs = {
            "long_name": "river runoff mass transport vertical profile",
            "requires": "must sum to 1 over the s_rho coordinate",
        }
        ds_myroms["river_transport"] = (("river_time", "river"), transport)
        ds_myroms["river_transport"].attrs = {
            "long_name": "river runoff vertically integrated mass transport",
            "units": "meter3 second-1",
            "positive": "LuvSrc: flow in positive u,v direction; "
            "LwSrc: flow into the RHO-cell",
        }
        for name, long_name in [
            ("temp", "river runoff potential temperature"),
            ("salt", "river runoff salinity"),
        ]:
            n_time, n_river = tracers[name].shape
            ds_myroms[f"river_{name}"] = (
                dims,
                np.broadcast_to(tracers[name][:, np.newaxis, :], (n_time, N, n_river)),
            )
            ds_myroms[f"river_{name}"].attrs = {"long_name": long_name}
        ds_myroms["river_temp"].attrs["units"] = "Celsius"

        ds_myroms = set_myroms_time(ds_myroms, "river_time", self.model_reference_date)
        ds_myroms.encoding = ds.encoding

        return ds_myroms

    def _validate(self, ds):
        """Validates the dataset by checking for NaN values in river forcing data.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset to validate.

        Raises
        ------
        Warning
            If NaN values are found in any of the dataset variables, a warning message is logged.
        """
        var_name = "river_volume"
        da = ds[var_name]
        if da.isnull().any().values:
            logging.warning(
                f"NaNs detected in '{var_name}' and set to zero. This may indicate missing river data and affect model accuracy. "
            )
            if not self.climatology:
                logging.warning(
                    "Consider `convert_to_climatology='if_any_missing'` to fill missing values with climatological data."
                )

    def adjusted_stations(self) -> pd.DataFrame:
        """Table of the river stations that ``station_adjustments`` adjusted.

        Everything is read from the ``adjusted_*`` variables of :attr:`ds`, which the
        forcing file holds, too.

        Returns
        -------
        pd.DataFrame
            One row per station, in the order of the entries and then by distance;
            empty without adjustments.

            - ``entry``, ``station``: name of the entry, and of the station in the
              source.
            - ``lat``, ``lon``: position of the station in the source, in degrees.
            - ``distance``: distance from the position of the entry, in km.
            - ``discharge_factor``: the factor, 1 if the entry has none.
            - ``discharge_before``, ``discharge_after``: mean discharge of the station
              before and after the factor, in m3/s, over the records of the forcing.
              It is not yet merged with that of other stations, or set to zero below
              the minimum discharge.
            - ``alk_01`` to ``alk_12``, ``dic_01`` to ``dic_12``: alkalinity (meq/m3)
              and DIC (mmol/m3) given for each calendar month; missing if the station
              kept those of the source.
        """
        return adjusted_stations_table(self.ds)

    def spread_river_cells(self) -> pd.DataFrame:
        """Table of the cells of the rivers in ``spread_cells``, with the small rivers
        they share them with.

        Everything is read from the ``spread_*`` variables of :attr:`ds`, which the
        forcing file holds, too. They exist only with ``spread_shares_below``.

        Returns
        -------
        pd.DataFrame
            One row for each cell of a spread river and each small river in it, in order
            of river name, distance in grid cells and name of the small river. A cell
            that is not shared has one row. Empty without ``spread_shares_below``.

            - ``river``: name of the spread river.
            - ``eta_rho``, ``xi_rho``: the cell, counted from 0.
            - ``lon``, ``lat``: position of the cell, in degrees.
            - ``distance``: distance of the cell from the position of the river in the
              source, in km.
            - ``share``: fraction of the discharge of the river that enters the cell.
            - ``discharge``: mean discharge of the river into the cell, in m3/s, over
              the records of the forcing. It is the same in all rows of a cell, so count
              it once.
            - ``small_river``: name of the small river, or empty if the cell is not
              shared.
            - ``small_river_discharge``: mean discharge of the small river into the cell,
              in m3/s, over the records of the forcing; 0 if the river is set to zero for
              the minimum discharge, and missing if the cell is not shared.
        """
        return spread_river_cells_table(self.ds)

    def plot_locations(self, river_names: list[str] | str = INCLUDE_ALL_RIVER_NAMES):
        """Plots the original and updated river locations on a map projection.

        Parameters
        ----------
        river_names : list[str], or str, optional
            A list of release names to plot.
            If a string equal to "all", all rivers will be plotted.
            Defaults to "all".

        """
        if self.indices is None:
            return

        valid_river_names = list(self.indices or [])

        river_names = _validate_river_names(river_names, valid_river_names)
        if len(valid_river_names) > MAX_DISTINCT_COLORS:
            colors = assign_category_colors(river_names)
        else:
            colors = assign_category_colors(valid_river_names)

        field = self.grid.ds.mask_rho
        lon_deg = self.grid.ds.lon_rho
        lat_deg = self.grid.ds.lat_rho
        if self.grid.straddle:
            lon_deg = xr.where(lon_deg > 180, lon_deg - 360, lon_deg)
        field = field.assign_coords({"lon": lon_deg, "lat": lat_deg})

        vmax = 6
        vmin = 0
        cmap = plt.colormaps.get_cmap("Blues")
        kwargs = {"vmax": vmax, "vmin": vmin, "cmap": cmap}

        trans = get_projection(lon_deg, lat_deg)

        fig, ax = plt.subplots(1, 1, figsize=(5, 5), subplot_kw={"projection": trans})
        plot_2d_horizontal_field(field, kwargs=kwargs, ax=ax, add_colorbar=False)

        placement = self._placement()
        points: dict[str, dict] = {}
        for name in river_names:
            if name in placement:
                for i, (eta_index, xi_index) in enumerate(placement[name]):
                    lon = self.grid.ds.lon_rho[eta_index, xi_index].item()
                    lat = self.grid.ds.lat_rho[eta_index, xi_index].item()
                    key = name if i == 0 else f"_{name}_{i}"
                    points[key] = {
                        "lon": lon,
                        "lat": lat,
                        "color": colors[name],
                    }

        plot_location(
            grid_ds=self.grid.ds,
            points=points,
            ax=ax,
            include_legend=True,
        )
        ax.set_title("River locations")

    def plot(
        self,
        var_name: str = "river_volume",
        river_names: list[str] | str = INCLUDE_ALL_RIVER_NAMES,
    ):
        """Plots the river flux (e.g., volume, temperature, or salinity) over time for
        all rivers.

        This method generates a time-series plot for a specified river-related variable (such as river volume,
        river temperature, or river salinity) for each river in the dataset. It can handle climatology data
        as well as time series data, and customizes the x-axis and labels accordingly.

        Parameters
        ----------
        var_name : str, optional
            The variable to plot. It can be one of the following:

            - 'river_volume' : river volume flux.
            - 'river_temp' : river temperature (from river_tracer).
            - 'river_salt' : river salinity (from river_tracer).
            - 'river_PO4' : river PO4 (from river_tracer).
            - 'river_NO3' : river NO3 (from river_tracer).
            - 'river_SiO3' : river SiO3 (from river_tracer).
            - 'river_NH4' : river NH4 (from river_tracer).
            - 'river_Fe' : river Fe (from river_tracer).
            - 'river_Lig' : river Lig (from river_tracer).
            - 'river_O2' : river O2 (from river_tracer).
            - 'river_DIC' : river DIC (from river_tracer).
            - 'river_DIC_ALT_CO2' : river DIC_ALT_CO2 (from river_tracer).
            - 'river_ALK' : river ALK (from river_tracer).
            - 'river_ALK_ALT_CO2' : river ALK_ALT_CO2 (from river_tracer).
            - 'river_DOC' : river DOC (from river_tracer).
            - 'river_DON' : river DON (from river_tracer).
            - 'river_DOP' : river DOP (from river_tracer).
            - 'river_DOPr' : river DOPr (from river_tracer).
            - 'river_DONr' : river DONr (from river_tracer).
            - 'river_DOCr' : river DOCr (from river_tracer).
            - 'river_zooC' : river zooC (from river_tracer).
            - 'river_spChl' : river sphChl (from river_tracer).
            - 'river_spC' : river spC (from river_tracer).
            - 'river_spP' : river spP (from river_tracer).
            - 'river_spFe' : river spFe (from river_tracer).
            - 'river_spCaCO3' : river spCaCO3 (from river_tracer).
            - 'river_diatChl' : river diatChl (from river_tracer).
            - 'river_diatC' : river diatC (from river_tracer).
            - 'river_diatP' : river diatP (from river_tracer).
            - 'river_diatFe' : river diatFe (from river_tracer).
            - 'river_diatSi' : river diatSi (from river_tracer).
            - 'river_diazChl' : river diazChl (from river_tracer).
            - 'river_diazC' : river diazC (from river_tracer).
            - 'river_diazP' : river diazP (from river_tracer).
            - 'river_diazFe' : river diazFe (from river_tracer).

            The default is 'river_volume'.

        river_names : list[str], or str, optional
            A list of release names to plot.
            If a string equal to "all", all rivers will be plotted.
            Defaults to "all".

        """
        if self.convention == "myroms":
            raise NotImplementedError(
                "`plot` is not available for convention='myroms'; make the same "
                "RiverForcing with convention='ucla' to plot the river locations."
            )
        valid_river_names = list(self.indices or [])

        river_names = _validate_river_names(river_names, valid_river_names)
        if len(valid_river_names) > MAX_DISTINCT_COLORS:
            colors = assign_category_colors(river_names)
        else:
            colors = assign_category_colors(valid_river_names)

        discharge_climatology = (
            str(self.ds.attrs.get(DISCHARGE_CLIMATOLOGY_ATTR, "")).lower() == "true"
        )
        if self.climatology and not discharge_climatology:
            xticks = self.ds.month.values
            xlabel = "month"
        else:
            xticks = self.ds.abs_time.values
            xlabel = "time"

        if var_name == "river_volume":
            field = self.ds[var_name]
            units = f"${self.ds.river_volume.units}$"
            long_name = self.ds[var_name].long_name
        else:
            d = get_variable_metadata()
            var_name_wo_river = var_name.split("_")[1]
            field = (
                self.ds["river_tracer"]
                .isel(ntracers=self.ds.tracer_name == var_name_wo_river)
                .squeeze("ntracers")
            )
            units = d[var_name_wo_river]["units"]
            long_name = f"River {d[var_name_wo_river]['long_name']}"

        fig, ax = plt.subplots(1, 1, figsize=(9, 5))
        for name in river_names:
            nriver = np.where(self.ds["river_name"].values == name)[0].item()

            ax.plot(
                xticks,
                field.isel(nriver=nriver),
                marker=".",
                markersize=4,
                lw=1.5,
                label=name,
                color=colors[name],
            )

        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel)
        if discharge_climatology or not self.climatology:
            n = len(self.ds.river_time)
            ticks = self.ds.abs_time.values[:: n // 6 + 1]
            ax.set_xticks(ticks)
        ax.set_ylabel(units)
        ax.set_title(long_name)
        ax.grid()
        ax.legend(loc="center left", bbox_to_anchor=(1.1, 0.5))

    def save(
        self,
        filepath: str | Path,
        format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
    ) -> None:
        """Save the river forcing to a NetCDF file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The base path and filename for the output files.
        format : {"NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}, optional
            NetCDF file format. Defaults to ``"NETCDF4"``.

        Returns
        -------
        List[Path]
            A list of `Path` objects for the saved files. Each element in the list corresponds to a file that was saved.
        """
        # Ensure filepath is a Path object
        filepath = Path(filepath)

        # Remove ".nc" suffix if present
        if filepath.suffix == ".nc":
            filepath = filepath.with_suffix("")

        dataset_list = [self.ds]
        output_filenames = [str(filepath)]

        saved_filenames = save_datasets(
            dataset_list, output_filenames, format=format, convention=self.convention
        )

        return saved_filenames

    def to_yaml(self, filepath: str | Path) -> None:
        """Export the parameters of the class to a YAML file, including the version of
        roms-tools.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file where the parameters will be saved.
        """
        forcing_dict = to_dict(self, exclude=["climatology", "bgc_model"])
        # A class object is not YAML-serializable; store its registered name
        # (mirrors BoundaryForcing / InitialConditions).
        forcing_dict["RiverForcing"]["bgc_model"] = bgc_model_to_name(self.bgc_model)

        indices_data = forcing_dict.get("RiverForcing", {}).get("indices")
        if not indices_data:
            # If no indices, just write the dict as is
            write_to_yaml(forcing_dict, filepath)
            return

        # Convert tuple indices to string format for YAML
        serialized_indices: dict[str, str | list[str]] = {}
        for key, value in indices_data.items():
            serialized_indices[key] = [f"{tup[0]}, {tup[1]}" for tup in value]
        serialized_indices["_convention"] = "eta_rho, xi_rho"

        # Synthetic overlap rivers are recreated on load
        filtered_indices = {
            key: value
            for key, value in serialized_indices.items()
            if not key.startswith(OVERLAP_RIVER_PREFIX)
        }

        forcing_dict["RiverForcing"]["indices"] = filtered_indices

        write_to_yaml(forcing_dict, filepath)

    @classmethod
    def from_yaml(cls, filepath: str | Path) -> "RiverForcing":
        """Create an instance of the RiverForcing class from a YAML file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file from which the parameters will be read.

        Returns
        -------
        RiverForcing
            An instance of the RiverForcing class.
        """
        filepath = Path(filepath)

        grid = Grid.from_yaml(filepath)
        params = from_yaml(cls, filepath)

        # pop-if-present: YAML files written before the bgc_model field (e.g.
        # physics-only configs) resolve to the field default.
        bgc_model_name = params.pop("bgc_model", None)
        if bgc_model_name is not None:
            params["bgc_model"] = bgc_model_from_name(bgc_model_name)

        def convert_indices_format(indices):
            indices = {
                key: value for key, value in indices.items() if key != "_convention"
            }

            for river, index_list in indices.items():
                indices[river] = [tuple(map(int, idx.split(","))) for idx in index_list]

            return indices

        params["indices"] = convert_indices_format(params["indices"])

        return cls(grid=grid, **params)


def check_river_locations_are_along_coast(mask, indices, interior_only=False):
    """Check if the river locations are along the coast.

    This function checks if the river locations specified in the `indices` dictionary are located on coastal grid cells.
    A coastal grid cell is defined as a land grid cell adjacent to an ocean grid cell.

    Parameters
    ----------
    mask : xarray.DataArray
        A mask representing the land and ocean cells in the grid, where 1 represents ocean and 0 represents land.

    indices : dict
        A dictionary where the keys are river names, and the values are dictionaries containing the river's grid locations (`eta_rho` and `xi_rho`).
        Each entry should have keys `"eta_rho"` and `"xi_rho"`, which are lists of grid cell indices representing river mouth locations.

    interior_only : bool, optional
        Whether the adjacent ocean grid cell must be inside the domain, not on its
        outer rows and columns (as for myroms). Defaults to False.

    Raises
    ------
    ValueError
        If any river is not located on the coast.
    """
    # Use the same coast definition as the auto-discovery path
    # (find_coastal_cells). The previous xarray ``shift``-based implementation
    # produced NaN along the domain edges, so edge cells were never counted as
    # coast and RiverForcing.from_yaml rejected rivers that the auto-discovery
    # path had legitimately placed there.
    coast = find_coastal_cells(np.asarray(mask), interior_only=interior_only)

    for key, river_data in indices.items():
        for idx_pair in river_data:
            eta_rho, xi_rho = idx_pair

            # Check if the river location is along the coast
            if not coast[eta_rho, xi_rho]:
                raise ValueError(
                    f"River `{key}` is not located on the coast at grid cell ({eta_rho}, {xi_rho})."
                )


def _validate_river_names(
    river_names: list[str] | str, valid_river_names: list[str]
) -> list[str]:
    """
    Validate and filter a list of river names.

    Ensures that each river name exists in `valid_river_names` and limits the list
    to `MAX_RIVERS_TO_PLOT` entries with a warning if truncated.

    Parameters
    ----------
    river_names : list of str or INCLUDE_ALL_RIVER_NAMES
        Names of rivers to plot, or sentinel to include all.
    valid_river_names : list of str
        List of valid river names.

    Returns
    -------
    list of str
        Validated and truncated list of river names.

    Raises
    ------
    ValueError
        If any names are invalid.
    """
    return validate_names(
        river_names,
        valid_river_names,
        INCLUDE_ALL_RIVER_NAMES,
        MAX_RIVERS_TO_PLOT,
        label="river",
    )
