"""Input files of a flat, horizontally uniform box, made from numbers alone."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import cached_property
from numbers import Integral
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import xarray as xr

from roms_tools.constants import UCLA_VSTRETCHING, UCLA_VTRANSFORM
from roms_tools.setup.grid import Grid
from roms_tools.setup.mask import add_velocity_masks, set_rho_mask
from roms_tools.setup.topography import set_bathymetry
from roms_tools.setup.utils import (
    convert_to_relative_days,
    get_roms_tools_version_info,
    get_variable_metadata,
    is_finite_number,
)
from roms_tools.utils import save_datasets
from roms_tools.vertical_coordinate import compute_cs, compute_depth_coordinates

# the span of datetime64[ns], in whole days, and the longest time between two of its
# dates that timedelta64[ns] holds
_EARLIEST_RECORD = datetime(1677, 9, 22)
_LATEST_RECORD = datetime(2262, 4, 11)
_LONGEST_SPAN = timedelta(days=106751)
_RECORD_MARGIN = timedelta(days=1)

_FLOAT32_MAX = float(np.finfo(np.float32).max)


class _Flux(NamedTuple):
    """How one surface flux is written."""

    time: str
    dims: tuple[str, str]
    argument: str
    units: str
    long_name: str


def _surface_fluxes() -> dict[str, _Flux]:
    """The variables of the surface file, by name."""
    swrad = get_variable_metadata()["swrad"]
    return {
        "sustr": _Flux(
            "sms_time",
            ("eta_rho", "xi_u"),
            "wind_stress_x",
            "N/m^2",
            "surface momentum stress in x-direction",
        ),
        "svstr": _Flux(
            "sms_time",
            ("eta_v", "xi_rho"),
            "wind_stress_y",
            "N/m^2",
            "surface momentum stress in y-direction",
        ),
        "shflux": _Flux(
            "shf_time",
            ("eta_rho", "xi_rho"),
            "heat_flux",
            "W/m^2",
            "net surface heat flux, short-wave included, positive into the ocean",
        ),
        "swflux": _Flux(
            "swf_time",
            ("eta_rho", "xi_rho"),
            "freshwater_flux",
            "cm/day",
            "surface water flux, positive out of the ocean",
        ),
        "swrad": _Flux(
            "srf_time",
            ("eta_rho", "xi_rho"),
            "shortwave",
            swrad["units"],
            swrad["long_name"],
        ),
    }


def _to_datetime(name: str, value: Any) -> datetime:
    """Read a date given as a datetime, a date or an ISO 8601 string.

    A time with a UTC offset is converted to UTC.
    """
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"`{name}` is not an ISO 8601 date: {value!r}.") from None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            try:
                value = value.astimezone(UTC).replace(tzinfo=None)
            except OverflowError:
                raise ValueError(f"`{name}` is out of range in UTC: {value}.") from None
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    raise ValueError(f"`{name}` must be a date, got {value!r}.")


@dataclass(frozen=True, kw_only=True)
class IdealizedBox:
    """The input files of a flat box that is uniform in the horizontal.

    The box has no land, every point has the same latitude, longitude and depth, and
    the ocean starts at rest with a temperature that depends on depth alone. The
    surface fluxes are constant in space and time, for a model that reads prescribed
    fluxes. The files hold `nx` + 2 by `ny` + 2 rho-points.

    The constructor checks the arguments; `grid_ds`, `initial_conditions_ds` and
    `surface_forcing_ds` are made when first used. A box cannot be changed: make
    another one, for example with ``dataclasses.replace``. For a `Grid` object, save
    the box and open the grid file with ``Grid(filename=...)``. There is no YAML round
    trip.

    The ocean model may need a least number of cells in each direction
    (roms-marbl-gpu: 6 in each tile), so a single column is a uniform box of that
    size.

    Parameters
    ----------
    nx, ny : int
        Number of interior cells in the x- and y-direction.
    dx : float
        Grid spacing in both directions, in meters.
    depth : float
        Depth of the flat bottom, in meters.
    latitude : float
        Latitude of every point, in degrees North. It sets the Coriolis parameter.
    longitude : float, optional
        Longitude of every point, in degrees East. The default is 0.
    N : int
        Number of vertical levels.
    theta_s, theta_b : float
        Surface and bottom control parameters of the vertical coordinate.
    hc : float
        Critical depth of the vertical coordinate, in meters.
    start_time, end_time : datetime, date or str
        Window of the run. A string is read as ISO 8601.
    model_reference_date : datetime, date or str, optional
        Reference date of the model time. The default is January 1, 2000.
    surface_temperature : float
        Temperature at the surface, in degrees Celsius.
    temperature_gradient : float
        Fall of temperature with depth, in degrees Celsius per meter. Not negative.
    constant_below : float, optional
        Depth in meters below which the temperature is constant. By default, it
        falls to the bottom. Each level gets
        ``surface_temperature - temperature_gradient * min(z, constant_below)``,
        where ``z`` is the depth of its center.
    salinity : float
        Salinity of the whole box, in PSU.
    wind_stress_x, wind_stress_y : float, optional
        Wind stress on the ocean in the x-direction (eastward) and y-direction
        (northward), in N/m^2. The default is 0.
    heat_flux : float, optional
        Net surface heat flux in W/m^2, written as ``shflux``. **Positive warms the
        ocean**, so cooling is negative. It is the whole flux, **the sun included**.
        The default is 0.
    freshwater_flux : float, optional
        Surface water flux in cm/day, written as ``swflux``. The model takes it as
        evaporation minus precipitation: **a positive value removes water and makes
        the surface saltier; a negative value adds water and freshens it**. The
        default is 0. It changes the volume and so the salinity, but with prescribed
        fluxes the model's boundary-layer scheme does not see it as a buoyancy flux.
    shortwave : float, optional
        Downward short-wave radiation in W/m^2, written as ``swrad``. It is the part
        of `heat_flux` that penetrates below the surface, not an addition to it. Not
        negative. The default is 0.

    Examples
    --------
    >>> box = IdealizedBox(
    ...     nx=6,
    ...     ny=6,
    ...     dx=9000.0,
    ...     depth=1000.0,
    ...     latitude=45.0,
    ...     N=50,
    ...     theta_s=5.0,
    ...     theta_b=2.0,
    ...     hc=300.0,
    ...     start_time="2000-01-01",
    ...     end_time="2000-01-02",
    ...     surface_temperature=20.0,
    ...     temperature_gradient=0.01,
    ...     salinity=35.0,
    ...     heat_flux=-200.0,
    ... )
    >>> paths = box.save("box_inputs")  # doctest: +SKIP
    """

    nx: int
    ny: int
    dx: float
    depth: float
    latitude: float
    longitude: float = 0.0
    N: int
    theta_s: float
    theta_b: float
    hc: float
    start_time: datetime
    end_time: datetime
    model_reference_date: datetime = datetime(2000, 1, 1)
    surface_temperature: float
    temperature_gradient: float
    constant_below: float | None = None
    salinity: float
    wind_stress_x: float = 0.0
    wind_stress_y: float = 0.0
    heat_flux: float = 0.0
    freshwater_flux: float = 0.0
    shortwave: float = 0.0

    def __post_init__(self):
        for name in ("start_time", "end_time", "model_reference_date"):
            object.__setattr__(self, name, _to_datetime(name, getattr(self, name)))
        self._input_checks()

    @cached_property
    def grid_ds(self) -> xr.Dataset:
        """The grid of the box, as `Grid` writes one."""
        return self._grid.ds

    @cached_property
    def initial_conditions_ds(self) -> xr.Dataset:
        """The initial conditions, at rest."""
        return self._make_initial_conditions()

    @cached_property
    def surface_forcing_ds(self) -> xr.Dataset:
        """The surface fluxes, two records that enclose the window of the run."""
        return self._make_surface_forcing()

    def _input_checks(self):
        for name in ("nx", "ny", "N"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(
                    f"`{name}` must be an integer of at least 1, got {value!r}."
                )
            if value > np.iinfo(np.int32).max:
                raise ValueError(f"`{name}` is too large for an int32.")

        numbers = [
            "dx",
            "depth",
            "latitude",
            "longitude",
            "theta_s",
            "theta_b",
            "hc",
            "surface_temperature",
            "temperature_gradient",
            "salinity",
            *(flux.argument for flux in _surface_fluxes().values()),
        ]
        if self.constant_below is not None:
            numbers.append("constant_below")
        for name in numbers:
            value = getattr(self, name)
            try:
                finite = is_finite_number(value)
                too_large = finite and abs(value) > _FLOAT32_MAX
            except OverflowError:  # an int beyond a float
                finite = too_large = True
            if not finite:
                raise ValueError(f"`{name}` must be a finite number, got {value!r}.")
            if too_large:
                raise ValueError(f"`{name}` is too large for a float32.")
            object.__setattr__(self, name, float(value))

        for name in ("dx", "depth"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"`{name}` must be above 0, got {getattr(self, name)}."
                )
        # the grid file holds 1 / dx, and the initial file the temperature at depth
        if 1 / self.dx > _FLOAT32_MAX:
            raise ValueError("`dx` is too small: 1 / dx is too large for a float32.")
        bottom = self.depth if self.constant_below is None else self.constant_below
        coldest = self.surface_temperature - self.temperature_gradient * bottom
        if abs(coldest) > _FLOAT32_MAX:
            raise ValueError(
                "`temperature_gradient` gives a temperature too large for a float32."
            )
        if abs(self.latitude) > 90:
            raise ValueError(
                f"`latitude` must be between -90 and 90, got {self.latitude}."
            )
        for name in ("hc", "temperature_gradient", "salinity", "shortwave"):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"`{name}` must not be negative, got {getattr(self, name)}."
                )
        if self.constant_below is not None and not (
            0 <= self.constant_below <= self.depth
        ):
            raise ValueError(
                f"`constant_below` must be between 0 and `depth` ({self.depth}), "
                f"got {self.constant_below}."
            )
        # refuses theta_s and theta_b as `Grid` does
        compute_cs(0.0, self.theta_s, self.theta_b, UCLA_VSTRETCHING)
        self._check_dates()
        if self.end_time <= self.start_time:
            raise ValueError(
                f"`end_time` ({self.end_time}) must be after `start_time` "
                f"({self.start_time})."
            )

    def _check_dates(self):
        """Refuse dates whose records or times datetime64[ns] cannot hold."""
        reference = self.model_reference_date
        if not _EARLIEST_RECORD <= reference <= _LATEST_RECORD:
            raise ValueError(
                f"`model_reference_date` must be between {_EARLIEST_RECORD} and "
                f"{_LATEST_RECORD}, got {reference}."
            )
        # the surface records lie a day outside the window
        first = max(_EARLIEST_RECORD, reference - _LONGEST_SPAN) + _RECORD_MARGIN
        last = min(_LATEST_RECORD, reference + _LONGEST_SPAN) - _RECORD_MARGIN
        for name in ("start_time", "end_time"):
            value = getattr(self, name)
            if not first <= value <= last:
                raise ValueError(
                    f"`{name}` must be between {first} and {last} for the model "
                    f"reference date {reference}, got {value}."
                )

    @cached_property
    def _grid(self) -> Grid:
        """A `Grid` filled by hand, kept private: it cannot do all a `Grid` can."""
        return self._make_grid()

    def _make_grid(self) -> Grid:
        """Build a `Grid` whose points all lie at one position.

        `Grid` itself lays out a Mercator domain with coastlines and topography, so
        the instance is filled here, as `Grid` fills one it reads from a file.
        """
        grid = Grid.__new__(Grid)
        grid.nx, grid.ny = self.nx, self.ny
        grid.size_x = self.nx * self.dx / 1000
        grid.size_y = self.ny * self.dx / 1000
        grid.center_lon, grid.center_lat = self.longitude, self.latitude
        grid.rot = 0
        grid.parent_info = None

        shapes = {
            "": (self.ny + 2, self.nx + 2),
            "u": (self.ny + 2, self.nx + 1),
            "v": (self.ny + 1, self.nx + 2),
        }
        coords = {}
        for point, shape in shapes.items():
            coords[f"lon{point}"] = np.full(shape, np.deg2rad(self.longitude % 360))
            coords[f"lat{point}"] = np.full(shape, np.deg2rad(self.latitude))
        coords["angle"] = np.zeros(shapes[""])
        coords["pm"] = np.full(shapes[""], 1 / self.dx)
        coords["pn"] = np.full(shapes[""], 1 / self.dx)

        ds = grid._add_global_metadata(grid._create_grid_ds(coords))
        set_rho_mask(ds, np.ones(shapes[""]))
        grid.ds = add_velocity_masks(ds)
        grid._straddle()
        grid._coarsen()
        set_bathymetry(
            grid.ds,
            xr.DataArray(
                np.full(shapes[""], float(self.depth)), dims=("eta_rho", "xi_rho")
            ),
        )
        # sets N, theta_s, theta_b and hc on the grid, and refuses bad values
        grid.update_vertical_coordinate(
            N=self.N,
            theta_s=self.theta_s,
            theta_b=self.theta_b,
            hc=self.hc,
            vtransform=UCLA_VTRANSFORM,
            vstretching=UCLA_VSTRETCHING,
        )
        return grid

    def _make_initial_conditions(self) -> xr.Dataset:
        depth = compute_depth_coordinates(self.grid_ds, depth_type="layer").transpose(
            "s_rho", "eta_rho", "xi_rho"
        )
        floor = self.depth if self.constant_below is None else self.constant_below
        temp = self.surface_temperature - self.temperature_gradient * np.minimum(
            depth.values, floor
        )

        layout = {
            "temp": (("s_rho", "eta_rho", "xi_rho"), temp),
            "salt": (("s_rho", "eta_rho", "xi_rho"), self.salinity),
            "u": (("s_rho", "eta_rho", "xi_u"), 0.0),
            "v": (("s_rho", "eta_v", "xi_rho"), 0.0),
            "zeta": (("eta_rho", "xi_rho"), 0.0),
            "ubar": (("eta_rho", "xi_u"), 0.0),
            "vbar": (("eta_v", "xi_rho"), 0.0),
            "w": (("s_w", "eta_rho", "xi_rho"), 0.0),
        }

        metadata = get_variable_metadata()
        ds = xr.Dataset()
        for name, (dims, value) in layout.items():
            shape = (1, *(self.grid_ds.sizes[dim] for dim in dims))
            ds[name] = (
                ("ocean_time", *dims),
                np.broadcast_to(value, shape).astype(np.float32),
                {key: metadata[name][key] for key in ("long_name", "units")},
            )
        ds["Cs_r"] = self.grid_ds["Cs_r"]
        ds["Cs_w"] = self.grid_ds["Cs_w"]

        seconds = (self.start_time - self.model_reference_date).total_seconds()
        ds = ds.assign_coords(
            ocean_time=(
                "ocean_time",
                np.array([seconds], dtype=np.float64),
                {
                    "long_name": f"relative time: seconds since {self.model_reference_date!s}",
                    "units": "seconds",
                },
            ),
            abs_time=(
                "ocean_time",
                np.array([self.start_time], dtype="datetime64[ns]"),
                {"long_name": "absolute time"},
            ),
        )

        ds.attrs = {
            **self._global_attrs("initial conditions"),
            "ini_time": str(self.start_time),
            **{key: self.grid_ds.attrs[key] for key in ("theta_s", "theta_b", "hc")},
        }
        return ds

    def _make_surface_forcing(self) -> xr.Dataset:
        times = [
            self.start_time - timedelta(days=1),
            self.end_time + timedelta(days=1),
        ]
        days = convert_to_relative_days(times, self.model_reference_date)
        time_attrs = {
            "long_name": f"relative time: days since {self.model_reference_date!s}",
            "units": "days",
        }

        ds = xr.Dataset()
        for name, flux in _surface_fluxes().items():
            ds = ds.assign_coords({flux.time: (flux.time, days, time_attrs)})
            shape = (len(times), *(self.grid_ds.sizes[dim] for dim in flux.dims))
            # float64, so that the file holds the number given
            ds[name] = (
                (flux.time, *flux.dims),
                np.full(shape, getattr(self, flux.argument), dtype=np.float64),
                {"long_name": flux.long_name, "units": flux.units},
            )

        ds.attrs = {
            **self._global_attrs("surface forcing"),
            "start_time": str(self.start_time),
            "end_time": str(self.end_time),
        }
        return ds

    def _global_attrs(self, kind: str) -> dict[str, Any]:
        version = get_roms_tools_version_info()
        return {
            "title": f"ROMS {kind} file created by ROMS-Tools",
            **{key: value for key, value in version.items() if value is not None},
            "model_reference_date": str(self.model_reference_date),
        }

    def save(
        self,
        directory: str | Path,
        *,
        grid_name: str = "box_grid.nc",
        initial_conditions_name: str = "box_initial_conditions.nc",
        surface_forcing_name: str = "box_surface_forcing.nc",
    ) -> list[Path]:
        """Save the three input files as netCDF4, replacing files of the same names.

        Parameters
        ----------
        directory : str or Path
            Folder to write into; it is created if missing.
        grid_name, initial_conditions_name, surface_forcing_name : str, optional
            File names, ending in ``.nc``.

        Returns
        -------
        list of Path
            The grid, initial conditions and surface forcing files, in this order.
        """
        names = [grid_name, initial_conditions_name, surface_forcing_name]
        for name in names:
            if not name.endswith(".nc") or Path(name).name != name:
                raise ValueError(f"A file name must end in '.nc', got {name!r}.")
        if len(set(names)) < len(names):
            raise ValueError(f"The three file names must differ, got {names}.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # copies, because saving sets encodings on the datasets it is given
        datasets = [
            self.grid_ds.copy(),
            self.initial_conditions_ds.copy(),
            self.surface_forcing_ds.copy(),
        ]
        return save_datasets(
            datasets,
            [str(directory / name.removesuffix(".nc")) for name in names],
            format="NETCDF4",
        )
