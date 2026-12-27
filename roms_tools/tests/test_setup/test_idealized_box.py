import logging
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pytest
import xarray as xr

from roms_tools import Grid, IdealizedBox, InitialConditions
from roms_tools.datasets.download import download_test_data

# the vertical grid and profile whose depths and temperatures are known by hand
ARGS: dict[str, Any] = dict(
    nx=3,
    ny=2,
    dx=9000.0,
    depth=4000.0,
    latitude=43.3,
    N=100,
    theta_s=5.0,
    theta_b=2.0,
    hc=300.0,
    start_time=datetime(2012, 1, 1),
    end_time=datetime(2012, 1, 9),
    surface_temperature=20.0,
    temperature_gradient=0.01,
    constant_below=500.0,
    salinity=35.2,
)
FLUXES: dict[str, Any] = dict(
    wind_stress_x=0.1,
    wind_stress_y=-0.2,
    heat_flux=-75.3,
    freshwater_flux=-0.7,
    shortwave=12.1,
)


@pytest.fixture(scope="module")
def box() -> IdealizedBox:
    return IdealizedBox(**ARGS, **FLUXES)


def make(**changes) -> IdealizedBox:
    return IdealizedBox(**{**ARGS, **changes})


def test_temperature_at_level_centers(box):
    temp = box.initial_conditions_ds["temp"].isel(ocean_time=0, eta_rho=0, xi_rho=0)
    # s_rho runs from the bottom to the top
    assert temp[-1] == pytest.approx(19.98568, abs=1e-5)  # centered at 1.4321 m
    below = int(np.argmax(temp.values > 15.0))  # first level above 500 m
    assert temp[below] == pytest.approx(15.16205, abs=1e-5)  # at 483.795 m
    assert temp[below - 1] == 15.0  # at 509.299 m
    assert temp[0] == 15.0  # at 3968.714 m
    np.testing.assert_array_equal(temp[:below], 15.0)


def test_temperature_falls_to_the_bottom_without_constant_below():
    temp = make(constant_below=None).initial_conditions_ds["temp"]
    # 20 - 0.01 * 3968.714
    assert temp.isel(s_rho=0).values == pytest.approx(-19.68714, abs=1e-4)


def test_interface_depths(box):
    depth = -box.grid_ds["Cs_w"] * 4000.0 - 300.0 * box.grid_ds["sigma_w"]
    depth = depth * 4000.0 / 4300.0
    found = sorted(float(z) for z in depth if 30 < z < 70)
    assert found == pytest.approx(
        [31.85, 37.20, 42.88, 48.89, 55.24, 61.92, 68.96], abs=5e-3
    )


def test_every_field_is_horizontally_uniform(box):
    for ds in (box.grid_ds, box.initial_conditions_ds, box.surface_forcing_ds):
        for name, var in ds.variables.items():
            horizontal = [d for d in var.dims if d.startswith(("eta_", "xi_"))]
            if horizontal:
                first = var.isel({d: 0 for d in horizontal})
                assert bool((var == first).all()), name


def test_grid_values(box):
    ds = box.grid_ds
    assert ds.sizes["xi_rho"] == 5
    assert ds.sizes["eta_rho"] == 4
    np.testing.assert_array_equal(ds["pm"], 1 / 9000.0)
    np.testing.assert_array_equal(ds["pn"], 1 / 9000.0)
    np.testing.assert_array_equal(ds["h"], 4000.0)
    np.testing.assert_array_equal(ds["angle"], 0.0)
    np.testing.assert_allclose(ds["lat_rho"], 43.3, rtol=1e-14)
    np.testing.assert_array_equal(ds["lon_rho"], 0.0)
    for mask in ("mask_rho", "mask_u", "mask_v"):
        np.testing.assert_array_equal(ds[mask], 1)
    # 4 pi sin(43.3 degrees) / 86400 s
    np.testing.assert_allclose(ds["f"], 9.9749e-05, rtol=1e-4)
    assert ds["spherical"].item() == b"T"


@pytest.mark.parametrize("nx, ny", [(1, 1), (6, 6), (5, 3)])
def test_grid_file_opens_as_a_grid(tmp_path, caplog, nx, ny):
    box = make(nx=nx, ny=ny, longitude=-30.0)
    grid_path, *_ = box.save(tmp_path)

    caplog.clear()
    grid = Grid(filename=grid_path)

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert (grid.nx, grid.ny, grid.N) == (nx, ny, 100)
    assert (grid.theta_s, grid.theta_b, grid.hc) == (5.0, 2.0, 300.0)
    np.testing.assert_allclose(grid.ds["lon_rho"], 330.0, rtol=1e-14)


def test_surface_file_holds_the_numbers_given(box):
    ds = box.surface_forcing_ds
    expected = {
        "sustr": (0.1, "sms_time", "eta_rho", "xi_u"),
        "svstr": (-0.2, "sms_time", "eta_v", "xi_rho"),
        "shflux": (-75.3, "shf_time", "eta_rho", "xi_rho"),
        "swflux": (-0.7, "swf_time", "eta_rho", "xi_rho"),
        "swrad": (12.1, "srf_time", "eta_rho", "xi_rho"),
    }
    assert set(ds.data_vars) == set(expected)
    for name, (value, *dims) in expected.items():
        assert ds[name].dims == tuple(dims)
        np.testing.assert_array_equal(ds[name], value)


def test_surface_records_enclose_the_window(box):
    # 2000-01-01 to 2012-01-01 is 4383 days; one day before and after the window
    for name in ("sms_time", "shf_time", "swf_time", "srf_time"):
        time = box.surface_forcing_ds[name]
        np.testing.assert_array_equal(time, [4382.0, 4392.0])
        assert time.attrs["long_name"] == (
            "relative time: days since 2000-01-01 00:00:00"
        )
        assert "cycle_length" not in time.attrs
    attrs = box.surface_forcing_ds.attrs
    assert attrs["model_reference_date"] == "2000-01-01 00:00:00"


def test_initial_state_is_at_rest(box):
    ds = box.initial_conditions_ds
    for name in ("u", "v", "w", "ubar", "vbar", "zeta"):
        np.testing.assert_array_equal(ds[name], 0.0)
    np.testing.assert_array_equal(ds["salt"], np.float32(35.2))
    assert ds["ocean_time"].item() == 4383 * 86400


def test_files_read_back_equal_the_datasets(box, tmp_path):
    paths = box.save(tmp_path / "new")

    assert [p.name for p in paths] == [
        "box_grid.nc",
        "box_initial_conditions.nc",
        "box_surface_forcing.nc",
    ]
    datasets = [box.grid_ds, box.initial_conditions_ds, box.surface_forcing_ds]
    for path, ds in zip(paths, datasets):
        with xr.open_dataset(path, decode_times=False, decode_timedelta=False) as back:
            for name in ds.variables:
                if name != "abs_time":
                    np.testing.assert_array_equal(back[name], ds[name], err_msg=name)
                    assert back[name].dtype == ds[name].dtype, name


def _layout(ds: xr.Dataset, skip: tuple[str, ...]) -> dict:
    return {
        name: (
            var.dims,
            var.dtype,
            {k: v for k, v in var.attrs.items() if k not in skip},
        )
        for name, var in ds.variables.items()
    }


def test_initial_file_is_laid_out_as_initial_conditions_writes_it(box):
    real = InitialConditions(
        grid=Grid(
            nx=2,
            ny=2,
            size_x=500,
            size_y=1000,
            center_lon=0,
            center_lat=55,
            rot=10,
            N=100,
            theta_s=5.0,
            theta_b=2.0,
            hc=300.0,
        ),
        ini_time=datetime(2021, 6, 29),
        source={
            "name": "GLORYS",
            "path": download_test_data("GLORYS_coarse_test_data.nc"),
        },
        model_reference_date=datetime(2000, 1, 1),
    )
    # what comes from the source data and the regridding
    skip = ("regrid_method", "standard_name")

    assert _layout(box.initial_conditions_ds, skip) == _layout(real.ds, skip)
    assert set(box.initial_conditions_ds.coords) == set(real.ds.coords)
    assert set(real.ds.attrs) - set(box.initial_conditions_ds.attrs) == {
        "adjust_depth_for_sea_surface_height",
        "source",
        "prefill",
        "regrid_method",
        "extrap_method",
        "bottom_fill_blend_m",
    }
    # the grid file likewise
    assert _layout(box.grid_ds, ()) == _layout(real.grid.ds, ())
    assert set(real.grid.ds.attrs) - set(box.grid_ds.attrs) == {
        "close_narrow_channels",
        "topography_source_name",
        "hmin",
    }


@pytest.mark.parametrize(
    "value",
    [
        "2012-01-01",
        "2012-01-01T00:00:00",
        "2012-01-01T01:00:00+01:00",
        date(2012, 1, 1),
    ],
)
def test_date_forms(value):
    assert make(start_time=value).start_time == datetime(2012, 1, 1)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"nx": 0}, "`nx`"),
        ({"ny": 2.0}, "`ny`"),
        ({"N": 0}, "`N`"),
        ({"nx": True}, "`nx`"),
        ({"dx": 0.0}, "`dx` must be above 0"),
        ({"depth": -1.0}, "`depth` must be above 0"),
        ({"dx": "9e3"}, "`dx` must be a finite number"),
        ({"latitude": 90.5}, "`latitude`"),
        ({"longitude": float("inf")}, "`longitude`"),
        ({"end_time": datetime(2012, 1, 1)}, "`end_time`"),
        ({"end_time": "soon"}, "`end_time` is not an ISO 8601 date"),
        ({"start_time": 2012}, "`start_time` must be a date"),
        ({"temperature_gradient": -0.01}, "`temperature_gradient`"),
        ({"constant_below": -1.0}, "`constant_below`"),
        ({"constant_below": 4000.5}, "`constant_below`"),
        ({"surface_temperature": float("nan")}, "`surface_temperature`"),
        ({"salinity": -1.0}, "`salinity`"),
        ({"salinity": True}, "`salinity`"),
        ({"hc": -300.0}, "`hc`"),
        ({"heat_flux": float("nan")}, "`heat_flux`"),
        ({"shortwave": None}, "`shortwave`"),
        ({"shortwave": -1.0}, "`shortwave` must not be negative"),
        # what float32 cannot hold
        ({"salinity": 1e39}, "`salinity` is too large"),
        ({"heat_flux": -1e39}, "`heat_flux` is too large"),
        ({"dx": 10**400}, "`dx` is too large"),
        ({"dx": 1e-39}, "`dx` is too small"),
        ({"temperature_gradient": 1e38}, "`temperature_gradient` gives"),
        # refused by the code that Grid uses
        ({"theta_s": 11.0}, "theta_s must be between"),
        ({"theta_b": 0.0}, "theta_b must be between"),
    ],
)
def test_refused_values(changes, message):
    with pytest.raises(ValueError, match=message):
        make(**changes)


def test_missing_and_unknown_arguments_are_named():
    with pytest.raises(TypeError, match="salinity"):
        IdealizedBox(**{k: v for k, v in ARGS.items() if k != "salinity"})
    with pytest.raises(TypeError, match="salinty"):
        make(salinty=35.0)
    with pytest.raises(TypeError, match="nx"):
        IdealizedBox()


@pytest.mark.parametrize(
    "names, message",
    [
        ({"grid_name": "grid"}, "must end in"),
        ({"grid_name": "sub/grid.nc"}, "must end in"),
        ({"grid_name": "box_initial_conditions.nc"}, "must differ"),
    ],
)
def test_save_refuses_names(box, tmp_path, names, message):
    with pytest.raises(ValueError, match=message):
        box.save(tmp_path, **names)
    assert not list(tmp_path.iterdir())


# with the reference date 2000-01-01, the window may run from 1707-09-24, which is
# 106751 days (the range of timedelta64[ns]) before it and a day more, to
# 2262-04-10, a day inside the range of datetime64[ns]
@pytest.mark.parametrize(
    "changes",
    [
        {"start_time": "1707-09-24"},
        {"end_time": "2262-04-10"},
    ],
)
def test_dates_at_the_limits_are_written(changes):
    box = make(**changes)

    time = box.surface_forcing_ds["shf_time"].values
    reference = datetime(2000, 1, 1)
    day = timedelta(days=1)
    assert time.tolist() == [
        (box.start_time - day - reference) / day,
        (box.end_time + day - reference) / day,
    ]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"start_time": "1707-09-23"}, "`start_time` must be between 1707-09-24"),
        ({"end_time": "2262-04-11"}, "`end_time` must be between .* 2262-04-10"),
        ({"start_time": "1600-01-01"}, "`start_time` must be between"),
        ({"end_time": "2300-01-01"}, "`end_time` must be between"),
        ({"start_time": "0001-01-01"}, "`start_time` must be between"),
        ({"end_time": "9999-12-31"}, "`end_time` must be between"),
        ({"start_time": "0001-01-01T00:00:00+01:00"}, "`start_time` is out of range"),
        # the window is more than 292 years after this reference date
        ({"model_reference_date": "1700-01-01"}, "`start_time` must be between"),
        ({"model_reference_date": "0001-01-01"}, "`model_reference_date` must be"),
        ({"model_reference_date": "9999-12-31"}, "`model_reference_date` must be"),
    ],
)
def test_dates_beyond_the_limits_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        make(**changes)


def test_days_long_before_the_reference_date():
    box = make(start_time="1710-01-01", end_time="1710-01-02")

    # 1709-12-31 and 1710-01-03, counted from 2000-01-01
    np.testing.assert_array_equal(
        box.surface_forcing_ds["sms_time"], [-105921, -105918]
    )


def test_the_constructor_makes_no_field(monkeypatch):
    def fail(self):
        raise AssertionError("made a field")

    for name in ("_make_grid", "_make_initial_conditions", "_make_surface_forcing"):
        monkeypatch.setattr(IdealizedBox, name, fail)

    box = make()

    assert not hasattr(box, "grid")
    with pytest.raises(AssertionError, match="made a field"):
        _ = box.grid_ds


def test_swrad_is_described_by_the_variable_metadata(monkeypatch):
    monkeypatch.setattr(
        "roms_tools.setup.idealized_box.get_variable_metadata",
        lambda: {"swrad": {"long_name": "from the metadata", "units": "its units"}},
    )

    swrad = make().surface_forcing_ds["swrad"]

    assert swrad.attrs == {"long_name": "from the metadata", "units": "its units"}


def test_surface_units(box):
    ds = box.surface_forcing_ds

    assert {name: ds[name].attrs["units"] for name in ds.variables} == {
        "sustr": "N/m^2",
        "svstr": "N/m^2",
        "shflux": "W/m^2",
        "swflux": "cm/day",
        "swrad": "W/m^2",
        "sms_time": "days",
        "shf_time": "days",
        "swf_time": "days",
        "srf_time": "days",
    }


def test_stretching_curves_of_the_initial_file(box):
    def stretching(s):
        # Shchepetkin's curve with theta_s = 5 and theta_b = 2
        c = (1 - np.cosh(5.0 * s)) / (np.cosh(5.0) - 1)
        return (np.exp(2.0 * c) - 1) / (1 - np.exp(-2.0))

    ds = box.initial_conditions_ds

    np.testing.assert_allclose(
        ds["Cs_r"], stretching((np.arange(1, 101) - 100.5) / 100), rtol=1e-6
    )
    np.testing.assert_allclose(
        ds["Cs_w"], stretching((np.arange(101) - 100) / 100), rtol=1e-6
    )


def test_a_box_cannot_be_changed():
    """Fields made on first use would not follow a change, nor would it be checked."""
    box = make(heat_flux=-75.0)
    with pytest.raises(FrozenInstanceError):
        box.heat_flux = -500.0
    np.testing.assert_array_equal(box.surface_forcing_ds["shflux"], -75.0)

    other = replace(box, heat_flux=-500.0)
    np.testing.assert_array_equal(other.surface_forcing_ds["shflux"], -500.0)
    with pytest.raises(ValueError, match="`dx` must be above 0"):
        replace(box, dx=-9000.0)


def test_a_number_beyond_int64_is_written(tmp_path):
    """YAML gives a Python int, which netCDF attributes cannot hold beyond 64 bits."""
    longitude = 360 * 10**18
    paths = make(longitude=longitude).save(tmp_path)
    with xr.open_dataset(paths[0]) as ds:
        assert ds.attrs["center_lon"] == 3.6e20


@pytest.mark.parametrize("name", ["nx", "ny", "N"])
def test_counts_beyond_int32_are_refused(name):
    with pytest.raises(ValueError, match=f"`{name}` is too large"):
        make(**{name: 2**31})
