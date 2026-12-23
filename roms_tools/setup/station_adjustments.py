"""The ``station_adjustments`` option of river forcing.

Each entry scales the discharge of the river stations near a position, sets their
alkalinity and DIC, or both. This module checks the entries, finds their stations and
holds the record of what was adjusted; :class:`RiverForcing` applies it.
"""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from roms_tools.constants import R_EARTH
from roms_tools.setup.utils import (
    check_named_mappings,
    is_finite_number,
    latlon_to_xyz,
)

_KEYS = ("name", "lat", "lon", "within_km")
_OPTIONAL_KEYS = ("discharge_factor", "alk", "dic")

# Tracers that `alk` and `dic` set
CARBON_TRACERS = ("ALK", "DIC", "ALK_ALT_CO2", "DIC_ALT_CO2")

# Dimensions of the record in the forcing file: the adjusted stations, and the calendar
# months of their alkalinity and DIC
STATION_DIM = "nadjusted"
MONTH_DIM = "adjusted_month"


def check_station_adjustments(
    adjustments: Any, tracer_names: Collection[str]
) -> list[dict[str, Any]] | None:
    """Check the ``station_adjustments`` option and return it in plain YAML types.

    Parameters
    ----------
    adjustments : list of dict or None
        The option as described in :class:`RiverForcing`.
    tracer_names : collection of str
        The tracers of the river forcing.

    Returns
    -------
    list of dict or None
        A copy with text names and float numbers; None if there are no entries.

    Raises
    ------
    ValueError
        If the option is malformed. The message names the entry.
    """
    checked: list[dict[str, Any]] = []
    for where, entry in check_named_mappings(
        adjustments, "station_adjustments", "entry", _KEYS, _OPTIONAL_KEYS
    ):
        for key, low, high in [("lat", -90, 90), ("lon", -180, 360)]:
            if not is_finite_number(entry[key]) or not low <= entry[key] <= high:
                raise ValueError(
                    f"{where}: `{key}` must be a number of degrees from {low} to "
                    f"{high}; got {entry[key]!r}."
                )
        for key in ("within_km", "discharge_factor"):
            if key in entry and not (is_finite_number(entry[key]) and entry[key] > 0):
                raise ValueError(
                    f"{where}: `{key}` must be a positive, finite number; got "
                    f"{entry[key]!r}."
                )

        plain: dict[str, Any] = {"name": str(entry["name"])}
        plain |= {key: float(entry[key]) for key in ("lat", "lon", "within_km")}
        if "discharge_factor" in entry:
            plain["discharge_factor"] = float(entry["discharge_factor"])
        elif "alk" not in entry and "dic" not in entry:
            raise ValueError(
                f"{where} asks for nothing: give `discharge_factor`, or `alk` and "
                "`dic`, or all three."
            )
        if ("alk" in entry) != ("dic" in entry):
            given, missing = ("alk", "dic") if "alk" in entry else ("dic", "alk")
            raise ValueError(
                f"{where} has `{given}` but not `{missing}`: give both or neither."
            )
        if "alk" in entry:
            if absent := [name for name in CARBON_TRACERS if name not in tracer_names]:
                raise ValueError(
                    f"{where} sets `alk` and `dic`, but the river forcing has no "
                    f"{', '.join(absent)}. Set `include_bgc=True`, or drop them."
                )
            for key in ("alk", "dic"):
                plain[key] = _check_concentration(entry[key], f"{where}: `{key}`")
        checked.append(plain)
    return checked or None


def _check_concentration(value: Any, where: str) -> float | list[float]:
    """Return one number or twelve as floats, or raise a ValueError."""
    if isinstance(value, list | tuple):
        if len(value) != 12:
            raise ValueError(
                f"{where} must be one number or 12, January first; got {len(value)}."
            )
        values = value
    else:
        values = [value]
    for v in values:
        if not is_finite_number(v) or v < 0:
            raise ValueError(
                f"{where} must hold finite numbers of at least 0, in mmol/m3 (meq/m3 "
                f"for alkalinity); got {v!r}."
            )
    return float(value) if values is not value else [float(v) for v in value]


def find_adjusted_stations(
    adjustments: Sequence[Mapping[str, Any]],
    names: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> xr.Dataset:
    """Find the stations of each entry by their distance from its position.

    Parameters
    ----------
    adjustments : list of dict
        The entries, as returned by :func:`check_station_adjustments`.
    names, lats, lons : np.ndarray
        Name and position of each river station, in degrees. The longitudes may be in
        any convention.

    Returns
    -------
    xr.Dataset
        The record for the forcing file, but without the discharge: one element per
        adjusted station, in the order of the entries and then by distance. Alkalinity
        and DIC are NaN where the entry does not set them.

    Raises
    ------
    ValueError
        If an entry has no station, two entries have the same one, or the name of an
        adjusted station is not unique.
    """
    names = np.asarray(names).astype(str)
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    points = latlon_to_xyz(lats, lons)

    rows: list[tuple[int, float, int]] = []  # entry, distance, station
    owner: dict[int, str] = {}
    for i, entry in enumerate(adjustments):
        where = f"station_adjustments[{i}] ({entry['name']!r})"
        center = latlon_to_xyz(np.array([entry["lat"]]), np.array([entry["lon"]]))
        chord = np.linalg.norm(points - center, axis=1)
        distance = 2 * np.arcsin(np.minimum(chord / 2, 1)) * R_EARTH / 1000

        inside = np.flatnonzero(distance <= entry["within_km"])
        if inside.size == 0:
            nearest = int(np.nanargmin(distance))
            raise ValueError(
                f"{where}: no river station lies within {entry['within_km']:g} km of "
                f"{entry['lat']:g}N {entry['lon']:g}E. The nearest of the "
                f"{names.size} stations in use is `{names[nearest]}`, "
                f"{distance[nearest]:.1f} km away."
            )
        for station in inside.tolist():
            if station in owner:
                raise ValueError(
                    f"{where}: station `{names[station]}` is already adjusted by the "
                    f"entry {owner[station]!r}. A station can be in one entry only."
                )
            if np.count_nonzero(names == names[station]) > 1:
                raise ValueError(
                    f"{where}: several stations of the source are named "
                    f"`{names[station]}`. An adjusted station needs a name of its own."
                )
            owner[station] = entry["name"]
            rows.append((i, float(distance[station]), station))

    # by name where the distance is the same, so that the order of the stations, which
    # differs between a new forcing and one from YAML, does not matter
    rows.sort(key=lambda row: (row[0], row[1], names[row[2]]))
    entries = [adjustments[i] for i, _, _ in rows]
    stations = [station for _, _, station in rows]

    def monthly(key: str) -> np.ndarray:
        return np.array([np.full(12, entry.get(key, np.nan)) for entry in entries])

    record = xr.Dataset()
    for name, values, attrs in [
        (
            "adjusted_entry",
            np.array([entry["name"] for entry in entries]),
            {"long_name": "Entry of station_adjustments that adjusted the station"},
        ),
        ("adjusted_station", names[stations], {"long_name": "Name of the station"}),
        (
            "adjusted_lat",
            lats[stations],
            {"long_name": "Latitude of the station in the source", "units": "degrees"},
        ),
        (
            "adjusted_lon",
            lons[stations],
            {"long_name": "Longitude of the station in the source", "units": "degrees"},
        ),
        (
            "adjusted_distance",
            np.array([distance for _, distance, _ in rows]),
            {"long_name": "Distance from the position of the entry", "units": "km"},
        ),
        (
            "adjusted_discharge_factor",
            np.array([entry.get("discharge_factor", 1.0) for entry in entries]),
            {"long_name": "Factor on the discharge, 1 if none", "units": "1"},
        ),
    ]:
        record[name] = (STATION_DIM, values, attrs)
    for key, long_name, units in [
        ("alk", "Alkalinity", "meq/m^3"),
        ("dic", "Dissolved inorganic carbon", "mmol/m^3"),
    ]:
        record[f"adjusted_{key}"] = (
            (STATION_DIM, MONTH_DIM),
            monthly(key),
            {
                "long_name": f"{long_name} given for each calendar month, January "
                "first; missing if that of the source was kept",
                "units": units,
            },
        )
    return record


def adjusted_stations_table(ds: xr.Dataset) -> pd.DataFrame:
    """Table of the adjusted stations in a river forcing dataset.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset of a :class:`RiverForcing`, or an opened forcing file.

    Returns
    -------
    pd.DataFrame
        As described in :meth:`RiverForcing.adjusted_stations`.
    """
    columns: dict[str, Any] = {
        name: ds[f"adjusted_{name}"].values if STATION_DIM in ds.dims else []
        for name in (
            "entry",
            "station",
            "lat",
            "lon",
            "distance",
            "discharge_factor",
            "discharge_before",
            "discharge_after",
        )
    }
    for key in ("alk", "dic"):
        for month in range(12):
            columns[f"{key}_{month + 1:02d}"] = (
                ds[f"adjusted_{key}"].values[:, month] if STATION_DIM in ds.dims else []
            )
    return pd.DataFrame(columns)
