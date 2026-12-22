"""Tests of the `closed_areas` option of `add_mask`."""

import json
import logging

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import box

from roms_tools.setup.mask import (
    CLOSED_AREAS_ATTR,
    CLOSED_AREAS_FILLED_BASINS_ATTR,
    add_mask,
    get_closed_areas,
)
from roms_tools.setup.utils import deserialize_source_dict

STRAIT = {"name": "Strait", "lon": [21.5, 22.5], "lat": [4.5, 6.5]}


def _ds(lon, lat):
    """Dataset with rho-points at the given 1-D longitudes and latitudes."""
    lon, lat = np.meshgrid(lon, lat)
    dims = ("eta_rho", "xi_rho")
    return xr.Dataset(coords={"lon_rho": (dims, lon), "lat_rho": (dims, lat)})


@pytest.fixture()
def two_seas():
    """Rho-points every degree over lon 10-30 (xi_rho 0-20) and lat 0-10."""
    return _ds(np.arange(10.0, 31.0), np.arange(0.0, 11.0))


@pytest.fixture()
def coast(tmp_path):
    """Coastlines of an ocean (lon 10-21) and a sea (lon 23-30), joined by a strait at
    lon 22 and lat 5-6. A lake of 3 x 3 cells lies on an island in the ocean.
    """
    island = box(11.5, 1.5, 16.5, 6.5).difference(box(12.5, 2.5, 15.5, 5.5))
    wall = [box(21.5, -1, 22.5, 4.5), box(21.5, 6.5, 22.5, 11)]
    path = tmp_path / "coast.shp"
    gpd.GeoDataFrame(geometry=[island, *wall], crs="EPSG:4326").to_file(path)
    return path


@pytest.fixture()
def open_ocean(tmp_path):
    """Coastlines without land near any of the grids that use it."""
    path = tmp_path / "open_ocean.shp"
    gpd.GeoDataFrame(geometry=[box(90, 80, 91, 81)], crs="EPSG:4326").to_file(path)
    return path


def _record(ds):
    """The two attributes `closed_areas` writes, parsed."""
    return (
        json.loads(ds.attrs[CLOSED_AREAS_ATTR]),
        json.loads(ds.attrs[CLOSED_AREAS_FILLED_BASINS_ATTR]),
    )


def test_closed_strait_cuts_off_the_sea_behind_it(two_seas, coast):
    without = add_mask(two_seas.copy(), shapefile=coast)
    ds = add_mask(two_seas.copy(), shapefile=coast, closed_areas=[STRAIT])

    assert (without.mask_rho.isel(xi_rho=slice(13, None)) == 1).all()
    expected = without.mask_rho.copy()
    expected[:, 12:] = 0  # the strait and the sea
    xr.testing.assert_equal(ds.mask_rho, expected)

    areas, basins = _record(ds)
    assert areas == [{**STRAIT, "cells_closed": 2}]
    # The sea has 8 x 11 cells. The lake is filled without the closure too, so it is
    # not listed.
    assert without.mask_rho.sel(eta_rho=slice(3, 6), xi_rho=slice(3, 6)).sum() == 0
    assert [basin["cells"] for basin in basins] == [88]
    assert 24 < basins[0]["lon"] < 29
    assert 2 < basins[0]["lat"] < 8


def test_basins_are_listed_largest_first(two_seas, coast):
    """Splitting the sea behind the closed strait gives two cut-off basins."""
    split = {"name": "Split", "lon": [24.5, 25.5], "lat": [-1, 11]}
    ds = add_mask(two_seas, shapefile=coast, closed_areas=[STRAIT, split])

    areas, basins = _record(ds)
    assert [area["cells_closed"] for area in areas] == [2, 11]
    assert [basin["cells"] for basin in basins] == [55, 22]
    assert basins[0]["lon"] > 25.5 > 24.5 > basins[1]["lon"]


def test_area_that_cuts_nothing_off(two_seas, coast):
    """Closing half of the strait leaves the sea open, and the record says so."""
    half = {**STRAIT, "lat": [4.5, 5.5]}
    without = add_mask(two_seas.copy(), shapefile=coast)
    ds = add_mask(two_seas, shapefile=coast, closed_areas=[half])

    areas, basins = _record(ds)
    assert areas[0]["cells_closed"] == 1
    assert basins == []
    assert without.mask_rho.sum() - ds.mask_rho.sum() == 1


def test_closed_lake_is_not_a_cut_off_basin(two_seas, coast):
    """A lake that a closure splits would have been filled anyway."""
    area = {"name": "Lake", "lon": [13.5, 14.5], "lat": [2.5, 5.5]}
    ds = add_mask(two_seas, shapefile=coast, closed_areas=[area])

    areas, basins = _record(ds)
    assert areas[0]["cells_closed"] == 3
    assert basins == []


@pytest.mark.parametrize("close_narrow_channels", [False, True])
def test_areas_close_before_narrow_channels(two_seas, tmp_path, close_narrow_channels):
    """An area counts the water that the coastlines leave, even in a channel that
    closing the narrow channels would close too. The sea behind such a channel is lost
    without the closure as well, so it is not a consequence of it.
    """
    wall = [box(21.5, -1, 22.5, 4.5), box(21.5, 5.5, 22.5, 11)]
    path = tmp_path / "one_cell_strait.shp"
    gpd.GeoDataFrame(geometry=wall, crs="EPSG:4326").to_file(path)

    ds = add_mask(
        two_seas,
        shapefile=path,
        closed_areas=[STRAIT],
        close_narrow_channels=close_narrow_channels,
    )

    areas, basins = _record(ds)
    assert areas[0]["cells_closed"] == 1
    assert [basin["cells"] for basin in basins] == (
        [] if close_narrow_channels else [88]
    )


@pytest.mark.parametrize("close_narrow_channels", [False, True])
def test_no_areas_change_nothing(two_seas, coast, close_narrow_channels):
    kwargs = {"shapefile": coast, "close_narrow_channels": close_narrow_channels}
    without = add_mask(two_seas.copy(), **kwargs)

    for closed_areas in (None, []):
        ds = add_mask(two_seas.copy(), **kwargs, closed_areas=closed_areas)
        assert ds.identical(without)
        assert get_closed_areas(ds) is None
    assert set(without.attrs) == {"mask_shapefile", "close_narrow_channels"}

    expected = np.ones((11, 21), dtype=np.int32)
    expected[2:7, 2:7] = 0  # the island and its lake
    expected[[0, 1, 2, 3, 4, 7, 8, 9, 10], 12] = 0  # the wall beside the strait
    np.testing.assert_array_equal(without.mask_rho, expected)


def test_overlapping_areas_count_each_cell_once(two_seas, open_ocean):
    """A shared cell counts for the first area, and an area whose cells an earlier one
    took is not an error.
    """
    areas = [
        {"name": "A", "lon": [12, 14], "lat": [3, 5]},
        {"name": "B", "lon": [14, 16], "lat": [3, 5]},
        {"name": "Inside A", "lon": [12, 13], "lat": [3, 4]},
    ]
    ds = add_mask(two_seas, shapefile=open_ocean, closed_areas=areas)

    cells = [area["cells_closed"] for area in _record(ds)[0]]
    assert cells == [9, 6, 0]
    assert (ds.mask_rho == 0).sum() == sum(cells)


@pytest.mark.parametrize(
    "center, lon_ranges",
    [
        # ordinary, dateline, prime meridian; edges lie on rho-points
        (20.0, [[14.9, 25.1]]),
        (-60.0, [[-65.1, -54.9], [294.9, 305.1]]),
        (180.0, [[174.9, -174.9], [174.9, 185.1]]),
        (0.0, [[-5.1, 5.1], [354.9, 5.1]]),
    ],
)
@pytest.mark.parametrize("grid_is_0_to_360", [True, False])
def test_longitude_conventions(open_ocean, center, lon_ranges, grid_is_0_to_360):
    """The area closes the same cells whichever convention it and the grid use."""
    relative = np.array([-10.1, -7.1, -5.1, -4.9, 0, 4.9, 5.1, 7.1, 10.1])
    lon = (center + relative) % 360
    if not grid_is_0_to_360:
        lon = np.where(lon > 180, lon - 360, lon)
    expected = np.abs(relative) < 5.2

    for lon_range in lon_ranges:
        area = {"name": "Area", "lon": lon_range, "lat": [3, 6]}
        ds = add_mask(
            _ds(lon, np.arange(0.0, 11.0)), shapefile=open_ocean, closed_areas=[area]
        )
        closed = ds.mask_rho.values == 0
        np.testing.assert_array_equal(closed[4], expected)
        np.testing.assert_array_equal(closed.any(axis=1).nonzero()[0], [3, 4, 5, 6])


@pytest.mark.parametrize("lon_range", [[-180, 180], [0, 360]])
def test_area_around_the_globe(open_ocean, lon_range):
    area = {"name": "Polar cap", "lon": lon_range, "lat": [60, 90]}
    ds = add_mask(
        _ds(np.arange(0.0, 360.0, 30), np.arange(40.0, 90.0, 5)),
        shapefile=open_ocean,
        closed_areas=[area],
    )
    np.testing.assert_array_equal(ds.mask_rho[:, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    assert (ds.mask_rho == ds.mask_rho[:, 0]).all()


def test_area_on_the_outermost_cells_stays_closed(two_seas, open_ocean):
    """The mask on the edges of the grid is a copy of the cells next to them, which must
    not reopen an area that covers only the edge.
    """
    area = {"name": "Edge", "lon": [29.5, 30.5], "lat": [3, 6]}
    ds = add_mask(two_seas, shapefile=open_ocean, closed_areas=[area])

    assert (ds.mask_rho[3:7, -1] == 0).all()
    assert (ds.mask_rho == 0).sum() == _record(ds)[0][0]["cells_closed"] == 4


def test_sea_joined_along_the_outermost_cells_warns(two_seas, open_ocean, caplog):
    """An area that stops short of the edge of the grid leaves a link along it when
    basins are filled. Copying the mask to the edges then removes the link.
    """
    line = {"name": "Line", "lon": [21.5, 22.5], "lat": [0.5, 10.5]}
    beyond = {**line, "lat": [-0.5, 10.5]}

    ds = add_mask(two_seas.copy(), shapefile=open_ocean, closed_areas=[line])
    assert (ds.mask_rho[:, 13:] == 1).all()
    assert _record(ds)[1] == []
    assert "Let the areas reach beyond the edge of the grid" in caplog.text

    caplog.clear()
    ds = add_mask(two_seas.copy(), shapefile=open_ocean, closed_areas=[beyond])
    assert (ds.mask_rho[:, 13:] == 0).all()
    assert [basin["cells"] for basin in _record(ds)[1]] == [88]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_sea_joined_along_the_outermost_cells_by_the_coast(two_seas, tmp_path, caplog):
    """The coastlines alone can leave such a sea. An area elsewhere does not warn."""
    path = tmp_path / "wall.shp"
    wall = box(21.5, 0.5, 22.5, 11)
    gpd.GeoDataFrame(geometry=[wall], crs="EPSG:4326").to_file(path)
    area = {"name": "Elsewhere", "lon": [12.5, 14.5], "lat": [4.5, 6.5]}

    ds = add_mask(two_seas, shapefile=path, closed_areas=[area])

    assert (ds.mask_rho[:, 12] == 0).all()
    assert (ds.mask_rho[:, 13:] == 1).all()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    "closed_areas",
    [
        # all water
        [{"name": "Everything", "lon": [0, 40], "lat": [-1, 11]}],
        # all but the outermost cells, which then copy the land next to them
        [{"name": "Interior", "lon": [10.5, 29.5], "lat": [0.5, 9.5]}],
        # all but the lake, which would become the ocean
        [
            {"name": "South", "lon": [0, 40], "lat": [-1, 2]},
            {"name": "North", "lon": [0, 40], "lat": [6, 11]},
            {"name": "West", "lon": [0, 12], "lat": [2, 6]},
            {"name": "East", "lon": [16, 40], "lat": [2, 6]},
        ],
    ],
)
def test_areas_that_leave_no_ocean_raise(two_seas, coast, closed_areas):
    ds = add_mask(two_seas)
    before = ds.copy(deep=True)

    with pytest.raises(
        ValueError, match=f"that the grid has without them: '{closed_areas[0]['name']}'"
    ):
        add_mask(ds, shapefile=coast, closed_areas=closed_areas)

    assert ds.identical(before)


def test_area_of_exactly_180_degrees(open_ocean):
    """256.1 - 76.1 is slightly more than 180 in floating-point numbers."""
    area = {"name": "Half", "lon": [76.1, 256.1], "lat": [60, 90]}
    ds = add_mask(
        _ds(np.arange(0.0, 360.0, 30), np.arange(40.0, 90.0, 5)),
        shapefile=open_ocean,
        closed_areas=[area],
    )
    assert _record(ds)[0][0]["cells_closed"] == 6 * 6


def _strait(**changes):
    return {**STRAIT, **changes}


@pytest.mark.parametrize(
    "closed_areas, message",
    [
        (STRAIT, "must be a list of areas"),
        ("Strait", "must be a list of areas"),
        (["Strait"], r"closed_areas\[0\] must be a mapping"),
        ([STRAIT, {"lon": [1, 2], "lat": [1, 2]}], r"closed_areas\[1\] lacks name"),
        ([{"name": "Strait"}], r"'Strait'\) lacks lon, lat"),
        ([_strait(depth=3)], r"'Strait'\) has unknown keys: depth"),
        ([_strait(name="")], r"closed_areas\[0\] \(''\): `name` must be non-empty"),
        ([_strait(name=" ")], r"closed_areas\[0\] \(' '\): `name` must be non-empty"),
        ([_strait(name=5)], r"closed_areas\[0\] \(5\): `name` must be non-empty"),
        ([STRAIT, _strait(lat=[1, 2])], r"\[1\] \('Strait'\): another area has"),
        ([_strait(lat=[6.5, 4.5])], r"'Strait'\): `lat` must run from south to north"),
        ([_strait(lat=[5, 5])], r"'Strait'\): `lat` must run from south to north"),
        ([_strait(lat=[5, float("nan")])], r"'Strait'\): `lat` must lie within"),
        ([_strait(lat=[-float("inf"), 5])], r"'Strait'\): `lat` must lie within"),
        ([_strait(lat=[80, 100])], r"'Strait'\): `lat` must lie within"),
        ([_strait(lat=[4.5])], r"'Strait'\): `lat` must be a list of two numbers"),
        ([_strait(lat=5)], r"'Strait'\): `lat` must be a list of two numbers"),
        ([_strait(lon=["21", "22"])], r"'Strait'\): `lon` must be a list of two"),
        ([_strait(lon=[False, True])], r"'Strait'\): `lon` must be a list of two"),
        ([_strait(lon=[21, float("nan")])], r"'Strait'\): `lon` must lie within"),
        ([_strait(lon=[21, 361])], r"'Strait'\): `lon` must lie within"),
        # reversed: running eastward, it would close nearly the whole globe
        ([_strait(lon=[22.5, 21.5])], r"'Strait'\): `lon` must run eastward over at"),
        (
            [_strait(lon=[22 + 1e-10, 22])],
            r"'Strait'\): `lon` must run eastward over at",
        ),
        # meant to cross the dateline or the prime meridian
        ([_strait(lon=[-170, 170])], r"'Strait'\): `lon` must run eastward over at"),
        ([_strait(lon=[10, 350])], r"'Strait'\): `lon` must run eastward over at"),
        ([_strait(lon=[22, 22])], r"'Strait'\): `lon` must run eastward over at"),
        ([_strait(lon=[180, -180])], r"'Strait'\): `lon` must run eastward over at"),
        # two conventions in one range
        ([_strait(lon=[-5.3, 354.1])], r"'Strait'\): `lon` must lie within \[-180, 1"),
        ([_strait(lon=[-10, 350])], r"'Strait'\): `lon` must lie within \[-180, 1"),
    ],
)
def test_malformed_areas_raise(two_seas, coast, closed_areas, message):
    with pytest.raises(ValueError, match=message):
        add_mask(two_seas, shapefile=coast, closed_areas=closed_areas)


def test_areas_without_water_raise_and_leave_the_dataset_alone(two_seas, coast):
    ds = add_mask(two_seas)
    before = ds.copy(deep=True)

    with pytest.raises(ValueError) as error:
        add_mask(
            ds,
            shapefile=coast,
            closed_areas=[
                STRAIT,
                {"name": "Wall", "lon": [21.5, 22.5], "lat": [0.5, 3.5]},
                {"name": "Far away", "lon": [100, 101], "lat": [0, 5]},
            ],
        )

    message = str(error.value)
    assert "'Wall' (lon [21.5, 22.5], lat [0.5, 3.5]): its 3 grid points" in message
    assert "'Far away' (lon [100.0, 101.0], lat [0.0, 5.0]): no grid point" in message
    assert "'Strait'" not in message
    assert ds.identical(before)


def test_option_is_returned_in_plain_types(two_seas, coast):
    """Tuples and NumPy numbers would not survive a YAML round trip."""
    areas = [
        {"name": "Strait", "lon": (np.float32(21.5), 22.5), "lat": (np.int64(4), 6.5)}
    ]
    ds = add_mask(two_seas, shapefile=coast, closed_areas=areas)

    option = get_closed_areas(ds)
    assert option == [{"name": "Strait", "lon": [21.5, 22.5], "lat": [4.0, 6.5]}]
    assert all(type(v) is float for v in option[0]["lon"] + option[0]["lat"])


def test_area_name_with_a_slash_stays_text():
    """Reading the YAML of a forcing turns text with a "/" into a path elsewhere."""
    source = {"name": "ROMS", "path": "/a/b", "grid": {"closed_areas": [STRAIT]}}
    source["grid"]["closed_areas"][0] = _strait(name="Bay/Sound")

    grid = deserialize_source_dict(source)["grid"]

    assert grid["closed_areas"] == [_strait(name="Bay/Sound")]
