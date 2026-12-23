"""Tests of the ``station_adjustments`` option of ``RiverForcing``, on made-up rivers."""

import logging
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from roms_tools import Grid, RiverForcing, join_netcdf, partition_netcdf
from roms_tools.constants import R_EARTH
from roms_tools.datasets.river_datasets import SECONDS_PER_YEAR
from roms_tools.setup.bgc_model import BGCMarbl
from roms_tools.setup.station_adjustments import (
    CARBON_TRACERS,
    adjusted_stations_table,
    check_station_adjustments,
    find_adjusted_stations,
)
from roms_tools.setup.utils import count_wet_faces, to_dict
from roms_tools.tests.river_test_utils import (
    write_dai_file,
    write_glofas_file,
    write_glofas_file_with_rivr2o,
)
from roms_tools.tests.rivr2o_test_utils import write_rivr2o_file

# "west" and "west_b" share a grid cell
NAMES = ["west", "west_b", "cape", "north", "south"]
LATS = np.array([65.12, 65.10, 64.82, 65.47, 63.72])
LONS = np.array([-20.43, -20.40, -22.78, -23.62, -17.53])
FLOW = np.array([500.0, 200.0, 100.0, 300.0, 400.0], dtype=np.float32)
# The first and the last day of every month
DAYS = pd.date_range("1998-01-01", "1998-12-31")
TIMES = DAYS[DAYS.is_month_start | DAYS.is_month_end].to_numpy()
CONCENTRATIONS = {
    "ALK": [11.0, 10.0, 12.0, 13.0, 14.0],
    "DIC": [21.0, 20.0, 22.0, 23.0, 24.0],
    "ALK_ALT_CO2": [11.0, 10.0, 12.0, 13.0, 14.0],
    "DIC_ALT_CO2": [21.0, 20.0, 22.0, 23.0, 24.0],
    "NO3": [1.0, 2.0, 3.0, 4.0, 5.0],
}
RIVR2O = {"include_bgc": True, "bgc_source": {"name": "RIVR2O"}}

MONTHLY_ALK = [1000.0 + month for month in range(1, 13)]
MONTHLY_DIC = [1100.0 + month for month in range(1, 13)]


def entry(station, within_km=5.0, **values):
    """An entry at the position of a station, named after it."""
    i = NAMES.index(station)
    return {
        "name": f"the {station}",
        "lat": float(LATS[i]),
        "lon": float(LONS[i]),
        "within_km": within_km,
        **values,
    }


@pytest.fixture(scope="module")
def grid():
    return Grid(
        nx=18, ny=18, size_x=800, size_y=800, center_lon=-18, center_lat=65, rot=20, N=3
    )


@pytest.fixture(scope="module")
def write_source(tmp_path_factory):
    """Write a file with the made-up rivers, and return the ``source`` that reads it."""

    def write(name="GLOFAS", flow=FLOW, concentrations=CONCENTRATIONS):
        path = tmp_path_factory.mktemp("rivers") / "rivers.nc"
        args = (path, LATS, LONS)
        if name == "DAI":
            times = np.arange(199801, 199813)
            flow = np.broadcast_to(flow, (12, len(NAMES)))
            write_dai_file(*args, flow, NAMES, times, vol=FLOW)
        else:
            flow = np.broadcast_to(flow, (len(TIMES), len(NAMES)))
            if concentrations is None:
                write_glofas_file(*args, flow, NAMES, TIMES, vol=FLOW)
            else:
                write_glofas_file_with_rivr2o(
                    *args,
                    flow,
                    NAMES,
                    TIMES,
                    years=np.array([1998]),
                    rivr2o_concentrations={
                        k: np.array([v]) for k, v in concentrations.items()
                    },
                    vol=FLOW,
                )
        return {"name": name, "path": str(path)}

    return write


@pytest.fixture(scope="module")
def glofas(write_source):
    return write_source()


@pytest.fixture(scope="module")
def build(grid, glofas):
    def build(*adjustments, **kwargs):
        kwargs = {
            "source": glofas,
            "start_time": datetime(1998, 1, 1),
            "end_time": datetime(1998, 12, 31),
            **kwargs,
        }
        if adjustments:
            kwargs["station_adjustments"] = list(adjustments)
        return RiverForcing(grid=grid, **kwargs)

    return build


@pytest.fixture(scope="module")
def two_flows():
    """The first river has 500 m3/s in the first half of the year, then 100."""
    flow = np.tile(FLOW, (len(TIMES), 1))
    flow[len(TIMES) // 2 :, 0] = 100.0
    return flow


@pytest.fixture(scope="module")
def adjusted(build):
    """Three entries, one of them with two stations."""
    return build(
        entry("south", discharge_factor=0.5, alk=MONTHLY_ALK, dic=1600.0),
        entry("west", within_km=20, discharge_factor=0.1),
        entry("cape", alk=1500.0, dic=1600.0),
        **RIVR2O,
    )


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """The BGC options for made-up yearly exports, the same in every RIVR2O cell."""
    lat, lon = np.arange(55.0, 75.5, 0.5), np.arange(325.0, 355.5, 0.5)
    values = {"DIC": 900.0, "DOC_l": 300.0, "DIN": 1.0, "DOC_sl": 1.0, "DIP": 1.0}
    path = tmp_path_factory.mktemp("rivr2o") / "rivr2o_riverinputs_1998.nc"
    fields = {k: np.full((lat.size, lon.size), v) for k, v in values.items()}
    write_rivr2o_file(path, lat, lon, fields)
    bgc_source = {"name": "RIVR2O", "path": str(path)}
    return {
        "include_bgc": True,
        "bgc_source": {**bgc_source, "discharge_accounting": "per_river"},
    }


def tracer(rf, river, name):
    """Concentration of one tracer in one river of the forcing, per record."""
    ds = rf.ds
    return (
        ds["river_tracer"]
        .isel(
            nriver=ds["river_name"].values.tolist().index(river),
            ntracers=ds["tracer_name"].values.tolist().index(name),
        )
        .values
    )


def volume(rf, river):
    i = rf.ds["river_name"].values.tolist().index(river)
    return rf.ds["river_volume"].isel(nriver=i).values


def without_record(ds):
    return ds.drop_vars([name for name in ds.data_vars if name.startswith("adjusted_")])


def assert_same_except(rf, base, rivers, variables):
    """The forcings are identical but for these rivers of these variables, and but for
    ALK, DIC and their twins in ``river_tracer``.
    """
    ds, ds_base = without_record(rf.ds), base.ds
    assert list(ds.variables) == list(ds_base.variables)
    changed = np.isin(ds_base["river_name"].values, rivers)
    for name in ds_base.variables:
        a, b = ds[name], ds_base[name]
        assert a.dtype == b.dtype
        assert a.attrs == b.attrs
        if name in variables:
            a, b = a.isel(nriver=~changed), b.isel(nriver=~changed)
        np.testing.assert_array_equal(a.values, b.values)
    if "river_tracer" in variables:
        other = ~np.isin(ds_base["tracer_name"].values, CARBON_TRACERS)
        np.testing.assert_array_equal(
            ds["river_tracer"].isel(ntracers=other).values,
            ds_base["river_tracer"].isel(ntracers=other).values,
        )


class TestCarbon:
    @pytest.mark.parametrize("source_name", ["GLOFAS", "DAI"])  # with and without dask
    def test_values_by_month(self, build, write_source, source_name):
        """Twelve values are steps at the start of each month, one value is constant,
        and nothing else changes.
        """
        kwargs = {"source": write_source(source_name), "include_bgc": True}
        if source_name == "GLOFAS":
            kwargs |= RIVR2O
        base = build(**kwargs)
        rf = build(
            entry("cape", alk=MONTHLY_ALK, dic=MONTHLY_DIC),
            entry("south", alk=1500, dic=1600.5),
            **kwargs,
        )

        month = rf.ds["abs_time"].dt.month.values
        assert set(month) == set(range(1, 13))
        for name in ["ALK", "ALK_ALT_CO2"]:
            np.testing.assert_array_equal(tracer(rf, "cape", name), 1000 + month)
            np.testing.assert_array_equal(tracer(rf, "south", name), 1500)
        for name in ["DIC", "DIC_ALT_CO2"]:
            np.testing.assert_array_equal(tracer(rf, "cape", name), 1100 + month)
            np.testing.assert_array_equal(tracer(rf, "south", name), 1600.5)
        assert_same_except(rf, base, ["cape", "south"], ["river_tracer"])

    def test_climatology_with_another_reference_date(self, build):
        """The months of a climatology do not depend on the reference date, unlike its
        `abs_time`.
        """
        rf = build(
            entry("cape", alk=MONTHLY_ALK, dic=MONTHLY_DIC),
            convert_to_climatology="always",
            model_reference_date=datetime(2000, 6, 1),
            include_bgc=True,
        )

        assert rf.climatology
        assert rf.ds["abs_time"].dt.month.values[0] != 1
        np.testing.assert_array_equal(tracer(rf, "cape", "ALK"), MONTHLY_ALK)

    # Half of "west" is 250 m3/s and then 50, and "west_b" adds 200 to the same cell
    WEST = entry("west", within_km=0.1, discharge_factor=0.5, alk=100.0, dic=110.0)

    @staticmethod
    def assert_mixed(rf, expected):
        """``expected`` maps a tracer to the concentration in "west_b"."""
        for name, other in expected.items():
            given = 100.0 if name.startswith("ALK") else 110.0
            first = (250 * given + 200 * other) / 450
            second = (50 * given + 200 * other) / 250
            np.testing.assert_allclose(
                tracer(rf, "overlap_west", name),
                np.repeat([first, second], len(TIMES) // 2),
                rtol=1e-6,
            )
            # The table is kept in the row of the station, too
            np.testing.assert_array_equal(tracer(rf, "west", name), given)

    def test_mixing_with_attached_concentrations(self, build, write_source, two_flows):
        source = write_source(flow=two_flows)
        base = build(source=source, **RIVR2O)
        rf = build(self.WEST, source=source, **RIVR2O)

        self.assert_mixed(
            rf, {"ALK": 10, "DIC": 20, "ALK_ALT_CO2": 10, "DIC_ALT_CO2": 20}
        )
        # (250 * 110 + 200 * 20) / 450 and (50 * 110 + 200 * 20) / 250
        dic = tracer(rf, "overlap_west", "DIC")
        assert dic[0] == pytest.approx(70)
        assert dic[-1] == pytest.approx(38)
        # The factor changes the mix of the other tracers, as it does the flow
        no3 = tracer(rf, "overlap_west", "NO3")
        assert no3[0] == pytest.approx((250 * 1 + 200 * 2) / 450)
        np.testing.assert_array_equal(volume(rf, "west"), 0)
        np.testing.assert_array_equal(
            tracer(rf, "west_b", "DIC"), tracer(base, "west_b", "DIC")
        )

    def test_mixing_in_one_of_two_cells(self, build, write_source):
        """A river counts with the part of its discharge that enters the shared cell,
        and a river without data in a record does not count there.
        """
        cells = build().indices
        flow = np.tile(FLOW, (len(TIMES), 1))
        flow[0, NAMES.index("south")] = np.nan
        rf = build(
            entry("west", within_km=0.1, alk=100.0, dic=110.0),
            source=write_source(flow=flow),
            indices={"west": cells["west"] + cells["south"], "south": cells["south"]},
            convert_to_climatology="never",
            **RIVR2O,
        )

        np.testing.assert_array_equal(volume(rf, "west"), 250)
        dic = tracer(rf, "overlap_south", "DIC")
        assert dic[0] == 110
        np.testing.assert_allclose(dic[1:], (250 * 110 + 400 * 24) / 650, rtol=1e-6)

    @pytest.mark.parametrize("missing", [np.nan, -999.0, "twins"])
    def test_mixing_with_a_missing_concentration(self, build, write_source, missing):
        """A station that shares the cell and has no value of its own counts with the
        default, whether it holds NaN or the fill value, or the source has no such
        tracer.
        """
        if missing == "twins":
            present = {name: CONCENTRATIONS[name] for name in ["ALK", "DIC"]}
            concentrations = present
        else:
            present = {}
            concentrations = {
                name: [values[0], missing, *values[2:]]
                for name, values in CONCENTRATIONS.items()
            }
        rf = build(
            entry("west", within_km=0.1, alk=100.0, dic=110.0),
            source=write_source(concentrations=concentrations),
            **RIVR2O,
        )

        default = BGCMarbl.river_defaults()
        for name in CARBON_TRACERS:
            other = present[name][1] if name in present else default[name]
            given = 100.0 if name.startswith("ALK") else 110.0
            np.testing.assert_allclose(
                tracer(rf, "overlap_west", name),
                (500 * given + 200 * other) / 700,
                rtol=1e-6,
            )

    def test_mixing_with_constants(self, build, write_source, two_flows):
        rf = build(self.WEST, source=write_source(flow=two_flows), include_bgc=True)

        default = BGCMarbl.river_defaults()
        self.assert_mixed(rf, {name: default[name] for name in CARBON_TRACERS})

    def test_mixing_with_sampled_exports(
        self, build, write_source, two_flows, exports, caplog
    ):
        with caplog.at_level(logging.WARNING):
            rf = build(
                self.WEST,
                source=write_source(flow=two_flows, concentrations=None),
                **exports,
            )
        assert "also in other rivers on the same RIVR2O cell" in caplog.text

        # The yearly export over the mean discharge of the merged river, 350 m3/s
        per_export = 1e6 / SECONDS_PER_YEAR / 12.011 * 1000 / 350
        alk, dic = 900 * per_export, 1200 * per_export
        assert abs(alk - BGCMarbl.river_defaults()["ALK"]) > 100
        self.assert_mixed(
            rf, {"ALK": alk, "DIC": dic, "ALK_ALT_CO2": alk, "DIC_ALT_CO2": dic}
        )

    def test_climatology_on_calendar_months(self, build, write_source, exports):
        """Yearly exports turn a climatology into the months of the run."""
        flow = FLOW * np.arange(1, 13)[:, np.newaxis]
        adjustment = entry(
            "cape", discharge_factor=0.5, alk=MONTHLY_ALK, dic=MONTHLY_DIC
        )
        rf = build(
            adjustment,
            source=write_source("DAI", flow=flow.astype(np.float32)),
            convert_to_climatology="always",
            start_time=datetime(1998, 5, 1),
            end_time=datetime(1998, 9, 30),
            **exports,
        )

        month = rf.ds["abs_time"].dt.month.values
        assert month.tolist() == [5, 6, 7, 8, 9]
        np.testing.assert_array_equal(tracer(rf, "cape", "ALK"), 1000 + month)
        np.testing.assert_array_equal(volume(rf, "cape"), 50 * month)
        table = rf.adjusted_stations()
        assert table.loc[0, ["discharge_before", "discharge_after"]].tolist() == [
            700,
            350,
        ]

    @pytest.mark.parametrize("bgc", [RIVR2O, {"include_bgc": True}])
    def test_merged_river_of_adjusted_stations(self, build, write_source, bgc):
        """It holds the given values, also while it has no discharge."""
        flow = np.tile(FLOW, (len(TIMES), 1))
        flow[3:6, :2] = 0.0
        flow[6, :2] = np.nan
        rf = build(
            entry("west", within_km=20, alk=MONTHLY_ALK, dic=MONTHLY_DIC),
            source=write_source(flow=flow),
            convert_to_climatology="never",
            **bgc,
        )

        month = rf.ds["abs_time"].dt.month.values
        np.testing.assert_array_equal(volume(rf, "overlap_west")[3:7], 0)
        np.testing.assert_allclose(
            tracer(rf, "overlap_west", "ALK_ALT_CO2"), 1000 + month, rtol=1e-6
        )
        np.testing.assert_allclose(
            tracer(rf, "overlap_west", "DIC"), 1100 + month, rtol=1e-6
        )


class TestDischargeFactor:
    @pytest.mark.parametrize("source_name", ["GLOFAS", "DAI"])  # with and without dask
    def test_flows(self, build, write_source, source_name):
        rng = np.random.default_rng(1)
        n_times = {"GLOFAS": len(TIMES), "DAI": 12}[source_name]
        flow = (FLOW * rng.random((n_times, len(NAMES)))).astype(np.float32)
        source = write_source(source_name, flow=flow)
        base = build(source=source)
        rf = build(
            entry("cape", discharge_factor=0.3),
            entry("west_b", within_km=0.1, discharge_factor=2),
            source=source,
        )

        np.testing.assert_allclose(
            volume(rf, "cape"), 0.3 * volume(base, "cape"), rtol=1e-6
        )
        np.testing.assert_allclose(
            volume(rf, "overlap_west"), flow[:, 0] + 2 * flow[:, 1], rtol=1e-6
        )
        assert_same_except(rf, base, ["cape", "overlap_west"], ["river_volume"])

    def test_minimum_discharge(self, build):
        """A river that the factor takes below the minimum has no discharge."""
        adjustments = [
            entry("cape", discharge_factor=0.4),
            entry("south", discharge_factor=0.2),
            entry("west", within_km=20, discharge_factor=0.1),
        ]
        rf = build(*adjustments, min_discharge_m3s=60.0)

        np.testing.assert_array_equal(volume(rf, "cape"), 0)
        np.testing.assert_array_equal(volume(rf, "south"), 80)
        # 50 and 20 m3/s, judged together
        np.testing.assert_allclose(volume(rf, "overlap_west"), 70)
        table = rf.adjusted_stations().set_index("station")
        assert table.loc["cape", "discharge_after"] == pytest.approx(40)

    def test_spreading(self, build, grid):
        base = build(spread_cells={"south": 3})
        rf = build(entry("south", discharge_factor=0.5), spread_cells={"south": 3})

        for name in ["river_index", "river_fraction"]:
            np.testing.assert_array_equal(rf.ds[name].values, base.ds[name].values)
        river = rf.ds["river_name"].values.tolist().index("south") + 1
        cells = rf.ds["river_index"].values == river
        assert cells.sum() == 3
        faces = count_wet_faces(grid.ds["mask_rho"].values)[cells]
        flux = 200 * rf.ds["river_fraction"].values[cells] / faces
        np.testing.assert_allclose(flux, 200 / faces.sum(), rtol=1e-6)
        np.testing.assert_array_equal(volume(rf, "south"), 200)

    def test_factor_of_one(self, build):
        base = build(**RIVR2O)
        rf = build(entry("south", discharge_factor=1), **RIVR2O)

        xr.testing.assert_identical(without_record(rf.ds), base.ds)

    def test_myroms(self, build):
        base = build(convention="myroms")
        rf = build(entry("south", discharge_factor=0.5), convention="myroms")

        south = rf.ds["river_name"].values == "south"
        scaled = rf.ds["river_transport"] / base.ds["river_transport"]
        np.testing.assert_allclose(scaled.isel(river=south), 0.5, rtol=1e-6)
        np.testing.assert_array_equal(scaled.isel(river=~south), 1)
        assert rf.adjusted_stations()["station"].tolist() == ["south"]


class TestRecord:
    def test_table(self, adjusted):
        table = adjusted.adjusted_stations()

        assert table["entry"].tolist() == [
            "the south",
            "the west",
            "the west",
            "the cape",
        ]
        assert table["station"].tolist() == ["south", "west", "west_b", "cape"]
        np.testing.assert_allclose(table["lat"], LATS[[4, 0, 1, 2]])
        np.testing.assert_allclose(table["lon"], LONS[[4, 0, 1, 2]])
        # 0.02 degrees of latitude and 0.03 of longitude
        degree = np.pi * R_EARTH / 180 / 1000
        apart = np.hypot(0.02, 0.03 * np.cos(np.deg2rad(65.11))) * degree
        np.testing.assert_allclose(
            table["distance"], [0, 0, apart, 0], atol=1e-6, rtol=1e-4
        )
        np.testing.assert_array_equal(table["discharge_factor"], [0.5, 0.1, 0.1, 1])
        np.testing.assert_allclose(table["discharge_before"], [400, 500, 200, 100])
        np.testing.assert_allclose(table["discharge_after"], [200, 50, 20, 100])
        assert table.loc[0, "alk_01":"alk_12"].tolist() == MONTHLY_ALK
        assert table.loc[0, "dic_01":"dic_12"].tolist() == [1600] * 12
        assert table.loc[1:2, "alk_01":"dic_12"].isna().all(axis=None)
        assert table.loc[3, "alk_01":"alk_12"].tolist() == [1500] * 12

    def test_discharge_is_the_mean_over_the_records(self, build, write_source):
        rng = np.random.default_rng(2)
        flow = (FLOW * rng.random((len(TIMES), len(NAMES)))).astype(np.float32)
        window = {"start_time": datetime(1998, 3, 1), "end_time": datetime(1998, 5, 31)}
        source = write_source(flow=flow)
        rf = build(entry("cape", discharge_factor=0.5), source=source, **window)

        assert rf.ds.sizes["river_time"] < len(TIMES)
        before = build(source=source, **window)
        table = rf.adjusted_stations()
        assert table.loc[0, "discharge_before"] == pytest.approx(
            volume(before, "cape").mean()
        )
        assert table.loc[0, "discharge_after"] == pytest.approx(
            volume(rf, "cape").mean()
        )

    def test_file(self, adjusted, tmp_path):
        """The saved file and its partitions hold the record."""
        (path,) = adjusted.save(tmp_path / "rivers.nc")
        table = adjusted.adjusted_stations()

        with xr.open_dataset(path, decode_timedelta=False) as ds:
            assert ds.sizes["nadjusted"] == 4
            assert ds.sizes["nriver"] == adjusted.ds.sizes["nriver"]
            for name in ds.data_vars:
                if name.startswith("adjusted_"):
                    assert ds[name].attrs["long_name"]
            pd.testing.assert_frame_equal(adjusted_stations_table(ds), table)

        parts = partition_netcdf(path, np_eta=2, np_xi=3)
        assert len(parts) == 6
        for part in parts:
            with xr.open_dataset(part, decode_timedelta=False) as ds:
                pd.testing.assert_frame_equal(adjusted_stations_table(ds), table)
        joined = join_netcdf(parts, tmp_path / "joined.nc")
        with xr.open_dataset(joined, decode_timedelta=False) as ds:
            pd.testing.assert_frame_equal(adjusted_stations_table(ds), table)

    @pytest.mark.parametrize(
        "file_format", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"]
    )
    def test_file_formats(self, adjusted, tmp_path, file_format):
        (path,) = adjusted.save(tmp_path / "rivers.nc", format=file_format)

        with xr.open_dataset(path, decode_timedelta=False) as ds:
            pd.testing.assert_frame_equal(
                adjusted_stations_table(ds), adjusted.adjusted_stations()
            )

    def test_without_adjustments(self, build):
        for rf in [build(), build(station_adjustments=[])]:
            assert rf.station_adjustments is None
            assert not [n for n in rf.ds.variables if n.startswith("adjusted")]
            assert "nadjusted" not in rf.ds.dims
            table = rf.adjusted_stations()
            assert len(table) == 0
            assert "station_adjustments" not in to_dict(rf)["RiverForcing"]

        columns = build(entry("cape", discharge_factor=2)).adjusted_stations().columns
        assert table.columns.tolist() == columns.tolist()


@pytest.mark.parametrize("bgc", [RIVR2O, {"include_bgc": True}])
def test_yaml_roundtrip(build, tmp_path, bgc):
    adjustments = [
        # a name that looks like a path stays text
        {**entry("west", within_km=20, discharge_factor=0.3), "name": "west/delta.nc"},
        entry("cape", alk=tuple(MONTHLY_ALK), dic=np.float64(1600)),
        {**entry("south", discharge_factor=1, alk=5, dic=0), "name": "1998-01-01"},
    ]
    rf = build(*adjustments, spread_cells={"south": 2}, **bgc)
    rf.to_yaml(tmp_path / "rivers.yaml")

    restored = RiverForcing.from_yaml(tmp_path / "rivers.yaml")

    assert restored.station_adjustments == rf.station_adjustments
    assert rf.station_adjustments[0]["name"] == "west/delta.nc"
    assert rf.station_adjustments[1]["alk"] == MONTHLY_ALK
    assert type(rf.station_adjustments[1]["dic"]) is float
    xr.testing.assert_identical(restored.ds, rf.ds)


def test_the_given_list_is_not_changed(build):
    given = [entry("south", discharge_factor=1)]
    copy = [dict(given[0])]
    build(station_adjustments=given)
    assert given == copy


def test_prescribed_indices(build):
    """Only the rivers in ``indices`` can be adjusted, and by the position in the source,
    not by that of the cell.
    """
    cells = build().indices
    indices = {"cape": cells["south"], "north": cells["north"]}
    rf = build(entry("cape", discharge_factor=0.5), indices=indices)

    assert rf.adjusted_stations()["station"].tolist() == ["cape"]
    np.testing.assert_array_equal(volume(rf, "cape"), 50)
    with pytest.raises(ValueError, match="'the south'.*The nearest of the 2 stations"):
        build(entry("south", discharge_factor=0.5), indices=indices)


class TestFindAdjustedStations:
    def find(self, *adjustments, lons=LONS):
        adjustments = check_station_adjustments(adjustments, ())
        return find_adjusted_stations(adjustments, np.array(NAMES), LATS, lons)

    @pytest.mark.parametrize("shift_entry", [0, 360])
    @pytest.mark.parametrize("shift_stations", [0, 360])
    def test_longitude_convention(self, shift_entry, shift_stations):
        adjustment = entry("cape", discharge_factor=0.5)
        adjustment["lon"] += shift_entry
        found = self.find(adjustment, lons=LONS + shift_stations)
        assert found["adjusted_station"].values.tolist() == ["cape"]

    def test_distance(self):
        """One degree of latitude is 111.2 km."""
        adjustment = {**entry("cape", discharge_factor=0.5), "lat": LATS[2] - 1}
        found = self.find({**adjustment, "within_km": 111.3})
        assert found["adjusted_distance"].values == pytest.approx([111.2], abs=0.05)
        with pytest.raises(ValueError, match=r"`cape`, 111\.2 km away"):
            self.find({**adjustment, "within_km": 111.1})

    def test_repeated_name(self):
        """Stations are looked up by name later, so a repeated one is refused, but only
        if it is that of an adjusted station.
        """
        lats, lons = np.array([0.0, 10.0, 20.0]), np.zeros(3)
        names = np.array(["x_1", "x_2", "x_1"])

        def find(lat):
            entries = [
                {"name": "e", "lat": lat, "lon": 0.0, "within_km": 5.0}
                | {"discharge_factor": 0.5}
            ]
            return find_adjusted_stations(entries, names, lats, lons)

        assert find(10.0)["adjusted_station"].values.tolist() == ["x_2"]
        with pytest.raises(ValueError, match=r"'e'.*several stations.*`x_1`"):
            find(20.0)

    def test_order_does_not_depend_on_the_source(self):
        adjustments = [
            {**entry("cape", within_km=500, discharge_factor=0.5)},
        ]
        found = self.find(*adjustments)
        order = np.array([3, 1, 4, 0, 2])
        shuffled = find_adjusted_stations(
            adjustments, np.array(NAMES)[order], LATS[order], LONS[order]
        )
        assert found.sizes["nadjusted"] == 5
        assert np.all(np.diff(found["adjusted_distance"].values) >= 0)
        xr.testing.assert_identical(found, shuffled)


GOOD = entry("cape", discharge_factor=0.5)
CARBON = entry("cape", alk=1500.0, dic=1600.0)


def without(mapping, key):
    return {k: v for k, v in mapping.items() if k != key}


@pytest.mark.parametrize(
    "adjustments,match",
    [
        # which stations
        ([{**GOOD, "lat": 60.0}], "'the cape'.*no river station lies within 5 km"),
        (
            [GOOD, entry("north", 90, discharge_factor=2)],
            r"'the north'.*station `cape`.*'the cape'",
        ),
        # the values
        ([{**GOOD, "discharge_factor": 0}], "'the cape'.*`discharge_factor`.*got 0"),
        ([{**GOOD, "discharge_factor": -0.5}], "'the cape'.*`discharge_factor`"),
        ([{**GOOD, "discharge_factor": np.nan}], "'the cape'.*`discharge_factor`"),
        ([{**GOOD, "discharge_factor": np.inf}], "'the cape'.*`discharge_factor`"),
        ([{**GOOD, "discharge_factor": True}], "'the cape'.*`discharge_factor`"),
        ([{**GOOD, "discharge_factor": "0.5"}], "'the cape'.*`discharge_factor`"),
        ([{**GOOD, "discharge_factor": None}], "'the cape'.*`discharge_factor`"),
        ([without(CARBON, "dic")], "'the cape'.*has `alk` but not `dic`"),
        ([without(CARBON, "alk")], "'the cape'.*has `dic` but not `alk`"),
        ([{**GOOD, "dic": 5.0}], "'the cape'.*has `dic` but not `alk`"),
        ([{**CARBON, "alk": -1.0}], r"'the cape'.*`alk`.*at least 0.*got -1\.0"),
        ([{**CARBON, "dic": np.nan}], "'the cape'.*`dic`.*got nan"),
        ([{**CARBON, "dic": [*[1.0] * 11, np.inf]}], "'the cape'.*`dic`.*got inf"),
        ([{**CARBON, "alk": "1500"}], "'the cape'.*`alk`.*got '1500'"),
        ([{**CARBON, "alk": [1.0] * 11}], "'the cape'.*`alk`.*or 12.*got 11"),
        ([{**CARBON, "dic": [1.0]}], "'the cape'.*`dic`.*or 12.*got 1"),
        # the entry
        ([without(GOOD, "discharge_factor")], "'the cape'.*asks for nothing"),
        ([{**GOOD, "factor": 2}], "'the cape'.*unknown keys: factor"),
        ([without(GOOD, "within_km")], "'the cape'.*lacks within_km"),
        ([{**GOOD, "within_km": 0}], "'the cape'.*`within_km` must be a positive"),
        ([{**GOOD, "lat": 91}], "'the cape'.*`lat` must be"),
        ([{**GOOD, "lon": np.nan}], "'the cape'.*`lon` must be"),
        ([GOOD, {**entry("north", discharge_factor=2), "name": "the cape"}], "same"),
        ([{**GOOD, "name": " "}], r"station_adjustments\[0\].*non-empty"),
        # the option
        (["cape"], r"station_adjustments\[0\] must be a mapping"),
        (GOOD, "`station_adjustments` must be a list"),
    ],
)
def test_errors(build, monkeypatch, adjustments, match):
    # raised before the forcing is built
    monkeypatch.setattr(RiverForcing, "_create_river_forcing", None)
    with pytest.raises(ValueError, match=match):
        build(station_adjustments=adjustments, include_bgc=True)


def test_carbon_needs_bgc(build):
    with pytest.raises(ValueError, match="'the cape'.*Set `include_bgc=True`"):
        build(CARBON)
