"""Tests of the ``spread_shares_below`` option of ``RiverForcing``, on made-up rivers."""

import hashlib
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from roms_tools import Grid, RiverForcing, join_netcdf, partition_netcdf
from roms_tools.constants import R_EARTH
from roms_tools.setup.bgc_model import BGCMarbl
from roms_tools.setup.shared_cells import mix_by_discharge, spread_river_cells_table
from roms_tools.setup.station_adjustments import CARBON_TRACERS
from roms_tools.setup.utils import to_dict
from roms_tools.tests.river_test_utils import (
    write_dai_file,
    write_glofas_file,
    write_glofas_file_with_rivr2o,
)
from roms_tools.tests.rivr2o_test_utils import write_rivr2o_file

# The rivers with their cells and long-term discharges. The coastal cells nearest to that
# of "big" are, in this order, those of "ant", of "cow" and "dog", and of "eel", then
# (9, 13), (12, 10) and (8, 13), which no river has.
CELLS = {
    "ant": (11, 11),
    "big": (11, 12),
    "cow": (11, 13),
    "dog": (11, 13),
    "eel": (10, 13),
    "fox": (8, 6),
    "gnu": (8, 6),
    "hen": (12, 9),
}
NAMES = list(CELLS)
SIZE = {
    "ant": 32.0,
    "big": 8000.0,
    "cow": 16.0,
    "dog": 48.0,
    "eel": 512.0,
    "fox": 256.0,
    "gnu": 128.0,
    "hen": 64.0,
}
TIMES = pd.date_range("1998-01-01", "1998-12-01", freq="MS").to_numpy()
# Discharge in the file: up to three times the long-term one, differently in each river
FLOW = np.array(
    [
        [
            SIZE[name] * (1 + (3 * i + t * (i + 1)) % 9 / 4)
            for i, name in enumerate(NAMES)
        ]
        for t in range(len(TIMES))
    ],
    dtype=np.float32,
)
CONCENTRATIONS = {
    "ALK": [100.0, 1000.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
    "DIC": [150.0, 1100.0, 350.0, 450.0, 550.0, 650.0, 750.0, 850.0],
    "ALK_ALT_CO2": [100.0, 1000.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
    "DIC_ALT_CO2": [150.0, 1100.0, 350.0, 450.0, 550.0, 650.0, 750.0, 850.0],
    "NO3": [1.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0],
    "PO4": [0.5, 2.0, 0.25, 0.75, 1.0, 1.25, 1.5, 1.75],
    "DOC": [10.0, 200.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    "DON": [2.0, 40.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
    "DOP": [0.125, 1.0, 0.25, 0.5, 0.75, 0.375, 0.625, 0.875],
}
RIVR2O = {"include_bgc": True, "bgc_source": {"name": "RIVR2O"}}
CONSTANTS = {"include_bgc": True}
SPREAD = {"spread_cells": {"big": 4}}
SHARE = {**SPREAD, "spread_shares_below": 100.0}
DEFAULT = BGCMarbl.river_defaults()


@pytest.fixture(scope="module")
def grid():
    return Grid(
        nx=18, ny=18, size_x=800, size_y=800, center_lon=-18, center_lat=65, rot=20, N=3
    )


@pytest.fixture(scope="module")
def write_source(grid, tmp_path_factory):
    """Write a file with the made-up rivers, each at the center of its cell, and return
    the ``source`` that reads it.
    """
    eta, xi = np.array(list(CELLS.values())).T
    lats = grid.ds["lat_rho"].values[eta, xi]
    lons = grid.ds["lon_rho"].values[eta, xi]

    def write(name="GLOFAS", flow=FLOW, concentrations=CONCENTRATIONS, size=SIZE, **kw):
        path = tmp_path_factory.mktemp("rivers") / "rivers.nc"
        args = (path, lats, lons, flow, NAMES)
        kw["vol"] = np.array([size[river] for river in NAMES])
        if name == "DAI":
            write_dai_file(*args, np.arange(199801, 199813), **kw)
        elif concentrations is None:
            write_glofas_file(*args, TIMES, **kw)
        else:
            write_glofas_file_with_rivr2o(
                *args,
                TIMES,
                years=np.array([1998]),
                rivr2o_concentrations={
                    k: np.array([v]) for k, v in concentrations.items()
                },
                **kw,
            )
        return {"name": name, "path": str(path)}

    return write


@pytest.fixture(scope="module")
def glofas(write_source):
    return write_source()


@pytest.fixture(scope="module")
def build(grid, glofas):
    def build(**kwargs):
        kwargs = {
            "source": glofas,
            "start_time": datetime(1998, 1, 1),
            "end_time": datetime(1998, 12, 1),
            **kwargs,
        }
        return RiverForcing(grid=grid, **kwargs)

    return build


@pytest.fixture(scope="module")
def shared(build):
    return build(**SHARE, **RIVR2O)


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """The BGC options for made-up yearly exports that change from cell to cell."""
    lat, lon = np.arange(55.0, 75.5, 0.5), np.arange(325.0, 355.5, 0.5)
    pattern = 1 + np.add.outer(np.arange(lat.size), np.arange(lon.size)) % 7
    values = {"DIC": 900.0, "DOC_l": 300.0, "DIN": 1.0, "DOC_sl": 1.0, "DIP": 1.0}
    path = tmp_path_factory.mktemp("rivr2o") / "rivr2o_riverinputs_1998.nc"
    write_rivr2o_file(path, lat, lon, {k: v * pattern for k, v in values.items()})
    bgc_source = {"name": "RIVR2O", "path": str(path)}
    return {
        "include_bgc": True,
        "bgc_source": {**bgc_source, "discharge_accounting": "per_river"},
    }


def adjust(grid, river, **values):
    """An entry of ``station_adjustments`` for one river."""
    eta, xi = CELLS[river]
    return {
        "name": f"the {river}",
        "lat": float(grid.ds["lat_rho"][eta, xi]),
        "lon": float(grid.ds["lon_rho"][eta, xi]),
        "within_km": 5.0,
        **values,
    }


def flow_of(river):
    return FLOW[:, NAMES.index(river)].astype(np.float64)


def names_of(rf):
    return [str(name) for name in rf.ds["river_name"].values]


def entry_at(rf, cell):
    """Name of the entry that holds a cell, or None."""
    river = int(rf.ds["river_index"].values[cell])
    return names_of(rf)[river - 1] if river else None


def cells_of(rf, name):
    """``{(eta, xi): river_fraction}`` of one entry."""
    cells = np.argwhere(rf.ds["river_index"].values == names_of(rf).index(name) + 1)
    fraction = rf.ds["river_fraction"].values
    return {tuple(cell): float(fraction[tuple(cell)]) for cell in cells.tolist()}


def volume(rf, name):
    return rf.ds["river_volume"].isel(nriver=names_of(rf).index(name)).values


def tracer(rf, name, tracer_name):
    return (
        rf.ds["river_tracer"]
        .isel(
            nriver=names_of(rf).index(name),
            ntracers=rf.ds["tracer_name"].values.tolist().index(tracer_name),
        )
        .values
    )


def totals(rf):
    """Discharge and load of every tracer that enter through all cells, per record."""
    index, fraction = rf.ds["river_index"].values, rf.ds["river_fraction"].values
    volumes = rf.ds["river_volume"].transpose("river_time", "nriver").values
    tracers = rf.ds["river_tracer"].transpose("river_time", "ntracers", "nriver").values
    discharge = np.zeros(volumes.shape[0])
    load = np.zeros(tracers.shape[:2])
    for i, f in zip(index[index > 0].astype(int) - 1, fraction[index > 0]):
        discharge += volumes[:, i] * f
        load += (volumes[:, i] * f)[:, np.newaxis] * tracers[:, :, i].astype(np.float64)
    return discharge, load


def assert_same_totals(rf, base):
    for a, b in zip(totals(rf), totals(base)):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def without_record(ds):
    return ds.drop_vars([name for name in ds.data_vars if name.startswith("spread_")])


def digest(ds):
    """Hash of the variables of a dataset with their types, attributes and values, all
    but the positions of adjusted stations.
    """
    out = hashlib.sha256(repr(sorted(ds.attrs.items())).encode())
    for name, var in ds.variables.items():
        # from trigonometry, here or in the grid: the last bit may differ elsewhere
        if name not in ("adjusted_lat", "adjusted_lon", "adjusted_distance"):
            attrs = sorted(var.attrs.items())
            out.update(repr((name, var.dims, var.dtype.str, attrs)).encode())
            out.update(var.values.tobytes())
    return out.hexdigest()


class TestCells:
    def test_nearest_cells(self, build, shared):
        """The nearest cells are taken although small rivers hold them, but not that of
        "eel". (11, 13) has two wet faces and the others one.
        """
        base = build(**SPREAD, **RIVR2O)
        assert cells_of(base, "big") == pytest.approx(
            {(11, 12): 1 / 6, (9, 13): 1 / 6, (12, 10): 2 / 6, (8, 13): 2 / 6}
        )

        table = shared.spread_river_cells().drop_duplicates(["eta_rho", "xi_rho"])
        assert dict(
            zip(zip(table["eta_rho"], table["xi_rho"]), table["share"])
        ) == pytest.approx({(11, 12): 0.2, (11, 11): 0.2, (11, 13): 0.4, (9, 13): 0.2})
        # what "big" keeps for itself
        assert cells_of(shared, "big") == pytest.approx({(11, 12): 0.5, (9, 13): 0.5})
        np.testing.assert_allclose(
            volume(shared, "big"), 0.4 * flow_of("big"), rtol=1e-6
        )
        for name, cell in {"overlap_ant": (11, 11), "overlap_big": (11, 13)}.items():
            assert cells_of(shared, name) == {cell: 1.0}
            assert shared.indices[name] == [cell]
        assert entry_at(shared, (10, 13)) == "eel"
        # a small river has no water left outside the shared cell
        for name in ["ant", "cow", "dog"]:
            np.testing.assert_array_equal(volume(shared, name), 0)
            assert cells_of(shared, name) == {}

    @pytest.mark.parametrize(
        "limit,free",
        [
            (32.0, []),  # at the number, not below it
            (32.001, ["ant"]),
            (64.0, ["ant"]),  # "cow" and "dog" count together
            (64.001, ["ant", "cow", "dog"]),
            (512.0, ["ant", "cow", "dog"]),
            (512.001, ["ant", "cow", "dog", "eel"]),
        ],
    )
    def test_limit(self, build, limit, free):
        rf = build(**SPREAD, spread_shares_below=limit)
        small = set(rf.spread_river_cells()["small_river"]) - {""}
        assert small == set(free)

    def test_own_cell_is_shared_too(self, build):
        """Without the option, a spread river leaves its own cell to the other rivers."""
        indices = {"big": [(11, 12)], "ant": [(11, 12)], "hen": [(12, 9)]}
        base = build(indices=indices, spread_cells={"big": 2})
        rf = build(indices=indices, spread_cells={"big": 2}, spread_shares_below=100)

        assert set(cells_of(base, "big")) == {(11, 11), (11, 13)}
        assert entry_at(rf, (11, 12)) == "overlap_ant"
        assert set(cells_of(rf, "big")) == {(11, 11)}
        assert_same_totals(rf, base)

    def test_flow_into_the_cell_counts(self, build):
        """Of a river with two cells, only the half that enters the cell counts."""
        indices = {"big": [(11, 12)], "eel": [(11, 11), (8, 6)]}
        for limit, expected in [(256.0, ""), (256.001, "eel")]:
            rf = build(
                indices=indices, spread_cells={"big": 2}, spread_shares_below=limit
            )
            assert expected in rf.spread_river_cells()["small_river"].tolist()
        # the other half stays where it was
        assert cells_of(rf, "eel") == {(8, 6): 1.0}
        np.testing.assert_allclose(volume(rf, "eel"), 0.5 * flow_of("eel"), rtol=1e-6)

    def test_same_cells_in_every_year(self, build, write_source):
        """What counts is the long-term discharge, not that of the file's dates."""
        rf = build(**SHARE)
        for factor in [0.1, 10]:
            other = build(source=write_source(flow=factor * FLOW), **SHARE)
            assert other.indices == rf.indices
            np.testing.assert_array_equal(
                other.ds["river_index"].values, rf.ds["river_index"].values
            )

    def test_discharge_factor(self, build, grid):
        """The long-term discharge counts after the factor."""
        rf = build(
            **SHARE,
            station_adjustments=[
                adjust(grid, "eel", discharge_factor=0.125),
                adjust(grid, "ant", discharge_factor=4),
            ],
        )
        small = set(rf.spread_river_cells()["small_river"]) - {""}
        assert small == {"cow", "dog", "eel"}
        assert entry_at(rf, (11, 11)) == "ant"

    def test_unknown_size(self, build, write_source):
        """A river without a long-term discharge is not taken for a small one."""
        rf = build(source=write_source(size={**SIZE, "ant": np.nan}), **SHARE)
        assert entry_at(rf, (11, 11)) == "ant"

    def test_units(self, build, write_source):
        """The long-term discharge of Dai & Trenberth is in km3/yr, at the station and
        not at the mouth.
        """
        ratio = np.full(len(NAMES), 2.0, dtype=np.float32)
        per_year = 365.25 * 86400 / 1e9
        source = write_source(
            "DAI",
            size={name: size * per_year / 2 for name, size in SIZE.items()},
            ratio=ratio,
        )
        for limit, expected in [(31.9, set()), (32.1, {"ant"})]:
            rf = build(source=source, **SPREAD, spread_shares_below=limit)
            assert set(rf.spread_river_cells()["small_river"]) - {""} == expected

    def test_size_that_is_no_discharge(self, build, write_source, monkeypatch):
        """Some files hold the drainage area instead."""
        source = write_source()
        with xr.open_dataset(source["path"]) as ds:
            ds = ds.load()
        ds["vol_stn"].attrs["units"] = "m2"
        ds.to_netcdf(source["path"])

        build(source=source, **SPREAD)
        monkeypatch.setattr(RiverForcing, "_create_river_forcing", None)
        with pytest.raises(ValueError, match="`vol_stn` .* is in 'm2'"):
            build(source=source, **SHARE)

    @pytest.mark.parametrize("eel", [512.0, 1.0])
    def test_spread_rivers_share_nothing(self, build, write_source, eel):
        """Two spread rivers side by side, one of them small or both large."""
        source = write_source(size={**SIZE, "eel": eel})
        spread_cells = {"big": 4, "eel": 3}
        base = build(source=source, spread_cells=spread_cells)
        rf = build(source=source, spread_cells=spread_cells, spread_shares_below=1e6)

        table = rf.spread_river_cells()
        owners = table.groupby(["eta_rho", "xi_rho"])["river"].nunique()
        assert len(owners) == 7
        assert owners.max() == 1
        assert not set(table["small_river"]) & set(spread_cells)
        assert (10, 13) in cells_of(rf, "eel")
        assert_same_totals(rf, base)

    def test_too_few_cells(self, build):
        """Shared cells count when there are not enough others."""
        n = 24
        with pytest.raises(ValueError, match="Cannot spread river `big`"):
            build(spread_cells={"big": n})
        rf = build(spread_cells={"big": n}, spread_shares_below=1e6)
        assert len(rf.spread_river_cells().groupby(["eta_rho", "xi_rho"])) == n

    def test_placement_does_not_depend_on_the_state(self, build, monkeypatch):
        before = []
        create = RiverForcing._create_river_forcing

        def spy(self, *args):
            before.append(self._placement())
            return create(self, *args)

        monkeypatch.setattr(RiverForcing, "_create_river_forcing", spy)
        rf = build(**SHARE)
        after = rf._placement()
        assert after["big"] == before[0]["big"]

        points: dict = {}
        monkeypatch.setattr(
            "roms_tools.setup.river_forcing.plot_location",
            lambda **kwargs: points.update(kwargs["points"]),
        )
        rf.plot_locations(river_names=["big"])
        assert len(points) == 4
        rf.plot("river_volume", river_names=["big", "overlap_ant"])


class TestOtherEntries:
    """What no spread river touches."""

    def test_nothing_changes(self, build, shared):
        base = build(**SPREAD, **RIVR2O)
        untouched = ["eel", "fox", "gnu", "hen", "overlap_fox"]
        assert set(names_of(base)) == {*untouched, "ant", "big", "cow", "dog"} | {
            "overlap_cow"
        }
        for name in untouched:
            np.testing.assert_array_equal(volume(shared, name), volume(base, name))
            assert cells_of(shared, name) == cells_of(base, name)
            for tracer_name in base.ds["tracer_name"].values:
                np.testing.assert_array_equal(
                    tracer(shared, name, tracer_name), tracer(base, name, tracer_name)
                )

    def test_names(self, build):
        """An `overlap_*` river keeps its name, also if a shared cell would come first by
        the names of its rivers.
        """
        indices = {
            "ant": [(11, 11), (8, 6)],
            "big": [(11, 12)],
            "fox": [(8, 6)],
        }
        base = build(indices=indices, spread_cells={"big": 2})
        rf = build(indices=indices, spread_cells={"big": 2}, spread_shares_below=100)

        assert entry_at(base, (8, 6)) == entry_at(rf, (8, 6)) == "overlap_ant"
        assert entry_at(rf, (11, 11)) == "overlap_ant_2"
        np.testing.assert_array_equal(
            volume(rf, "overlap_ant"), volume(base, "overlap_ant")
        )

    @pytest.mark.parametrize("bgc", [{}, CONSTANTS, RIVR2O])
    def test_no_cell_to_share(self, build, bgc):
        """If all rivers are too large, only the record is new."""
        base = build(**SPREAD, **bgc)
        rf = build(**SPREAD, spread_shares_below=1.0, **bgc)

        assert rf.indices == base.indices
        xr.testing.assert_identical(without_record(rf.ds), base.ds)

    def test_missing_value_in_an_ordinary_cell(self, build, write_source):
        """A cell that is merged without the option still counts a missing value as zero.
        Its files must not change.
        """
        alk = [*CONCENTRATIONS["ALK"][:6], np.nan, 800.0]
        source = write_source(concentrations={**CONCENTRATIONS, "ALK": alk})
        for kwargs in [SPREAD, SHARE]:
            rf = build(source=source, **kwargs, **RIVR2O)
            fox, gnu = flow_of("fox"), flow_of("gnu")
            np.testing.assert_allclose(
                tracer(rf, "overlap_fox", "ALK"), 600 * fox / (fox + gnu), rtol=1e-6
            )

    # The digests were computed with commit 6f6d029c, the last one without the option.
    @pytest.mark.parametrize(
        "kwargs,adjusted,expected",
        [
            (
                {},
                False,
                "f7bcbb4dd9d6848ca2ce4519cb9904f91d89e0e2b7ead7fbc6f1be23f5cfce5c",
            ),
            (
                RIVR2O,
                False,
                "4d3400fa251769db0cd7fa84a9ce62bac534049160b63673f0a3399daaa854ed",
            ),
            (
                {**SPREAD, **RIVR2O},
                False,
                "f7b6e9cb7fd88a2cdcd1414d3fc1251b7b36625e0f2de6e1c6a5581f5e031022",
            ),
            (
                {**SPREAD, **RIVR2O},
                True,
                "5d009e27fb2d238e34440816747fe6021188d04680225912204d63d817b4c665",
            ),
        ],
    )
    def test_without_the_option(self, build, grid, kwargs, adjusted, expected):
        """The forcing is as it was before the option existed."""
        if adjusted:
            kwargs = {
                **kwargs,
                "station_adjustments": [
                    adjust(grid, "big", alk=2000.0, dic=2100.0),
                    adjust(grid, "gnu", discharge_factor=0.5, alk=5.0, dic=6.0),
                ],
            }
        rf = build(**kwargs)

        assert not [name for name in rf.ds.variables if name.startswith("spread")]
        assert digest(rf.ds) == expected


class TestTotals:
    @pytest.mark.parametrize("mode", ["none", "constants", "attached", "sampled"])
    @pytest.mark.parametrize("adjusted", [False, True])
    def test_unchanged(self, build, write_source, grid, exports, mode, adjusted):
        """The discharge and the load of every tracer, in every record."""
        kwargs = {
            "none": {},
            "constants": CONSTANTS,
            "attached": RIVR2O,
            "sampled": {"source": write_source(concentrations=None), **exports},
        }[mode]
        if adjusted:
            carbon = {} if mode == "none" else {"alk": 2000.0, "dic": 2100.0}
            kwargs = {
                **kwargs,
                "station_adjustments": [
                    adjust(grid, "ant", discharge_factor=2, **carbon),
                    adjust(grid, "big", discharge_factor=0.5, **carbon),
                    adjust(grid, "cow", discharge_factor=0.75, **carbon),
                ],
            }
        base = build(**SPREAD, **kwargs)
        rf = build(**SHARE, **kwargs)

        assert entry_at(rf, (11, 13)) == "overlap_big"
        assert_same_totals(rf, base)
        if mode == "sampled":
            no3 = tracer(rf, "big", "NO3")
            assert abs(no3 / tracer(rf, "ant", "NO3") - 1).min() > 0.1

    def test_minimum_discharge(self, build, write_source):
        """A small river below the minimum stays zero, and a spread river above it keeps
        all its water, though each part of it is below.
        """
        flow = FLOW.copy()
        flow[:, NAMES.index("ant")] = 0.5
        flow[:, NAMES.index("big")] = 2.0
        flow[:, NAMES.index("cow")] = 0.25
        flow[:, NAMES.index("dog")] = 0.25
        source = write_source(flow=flow)
        base = build(source=source, **SPREAD, **RIVR2O)
        rf = build(source=source, **SHARE, **RIVR2O)

        np.testing.assert_allclose(volume(rf, "big"), 0.8, rtol=1e-6)
        np.testing.assert_allclose(volume(rf, "overlap_ant"), 0.4, rtol=1e-6)
        np.testing.assert_allclose(volume(rf, "overlap_big"), 0.8, rtol=1e-6)
        np.testing.assert_allclose(tracer(rf, "overlap_ant", "ALK"), 1000, rtol=1e-6)
        assert_same_totals(rf, base)
        table = rf.spread_river_cells().set_index("small_river")
        assert table.loc["ant", "small_river_discharge"] == 0

    def test_minimum_discharge_at_the_own_cell(self, build, write_source):
        """Rivers on the spread river's own cell are judged together with it, as without
        the option. Each of these two is below the minimum.
        """
        flow = FLOW.copy()
        flow[:, NAMES.index("ant")] = 0.75
        flow[:, NAMES.index("big")] = 0.75
        kwargs = {
            "source": write_source(flow=flow),
            "indices": {"big": [(11, 12)], "ant": [(11, 12)], "hen": [(12, 9)]},
            "spread_cells": {"big": 4},
        }
        base = build(**kwargs)
        rf = build(**kwargs, spread_shares_below=100)

        np.testing.assert_allclose(volume(rf, "overlap_ant"), 0.9, rtol=1e-6)
        assert_same_totals(rf, base)

    def test_spread_river_below_the_minimum(self, build, write_source):
        flow = FLOW.copy()
        flow[:, NAMES.index("big")] = 0.5
        source = write_source(flow=flow)
        rf = build(source=source, **SHARE, **RIVR2O)

        np.testing.assert_array_equal(volume(rf, "big"), 0)
        np.testing.assert_allclose(volume(rf, "overlap_ant"), flow_of("ant"), rtol=1e-6)
        np.testing.assert_allclose(tracer(rf, "overlap_ant", "ALK"), 100, rtol=1e-6)

    def test_missing_discharge(self, build, write_source):
        """A record without data counts as no discharge."""
        flow = FLOW.copy()
        flow[2, NAMES.index("ant")] = np.nan
        flow[3, NAMES.index("big")] = np.nan
        kwargs = {
            "source": write_source(flow=flow),
            "convert_to_climatology": "never",
            **RIVR2O,
        }
        base, rf = build(**SPREAD, **kwargs), build(**SHARE, **kwargs)

        assert volume(rf, "overlap_ant")[2] == pytest.approx(0.2 * flow[2, 1])
        assert volume(rf, "overlap_ant")[3] == pytest.approx(flow[3, 0])
        assert tracer(rf, "overlap_ant", "ALK")[2] == pytest.approx(1000)
        assert tracer(rf, "overlap_ant", "ALK")[3] == pytest.approx(100)
        assert_same_totals(rf, base)

    def test_climatology(self, build):
        kwargs = {"convert_to_climatology": "always"}
        rf = build(**SHARE, **kwargs)
        assert rf.climatology
        assert entry_at(rf, (11, 11)) == "overlap_ant"
        assert_same_totals(rf, build(**SPREAD, **kwargs))

    def test_air_temperature(self, build, monkeypatch):
        """Each river brings the temperature it has without the sharing."""
        celsius = {"big": 20.0, "ant": 5.0, "overlap_cow": 10.0}

        def temperature(self, ds, river_names, **kwargs):
            values = [celsius.get(name, 1.0) for name in river_names]
            shape = (ds.sizes["river_time"], len(values))
            return xr.DataArray(
                np.broadcast_to(values, shape), dims=("river_time", "nriver")
            )

        monkeypatch.setattr(RiverForcing, "_get_river_surface_temp", temperature)
        kwargs = {"surface_forcing_source": {"name": "ERA5"}, **RIVR2O}
        base, rf = build(**SPREAD, **kwargs), build(**SHARE, **kwargs)

        big, ant = 0.2 * flow_of("big"), flow_of("ant")
        np.testing.assert_allclose(
            tracer(rf, "overlap_ant", "temp"),
            (20 * big + 5 * ant) / (big + ant),
            rtol=1e-6,
        )
        big, small = 0.4 * flow_of("big"), flow_of("cow") + flow_of("dog")
        np.testing.assert_allclose(
            tracer(rf, "overlap_big", "temp"),
            (20 * big + 10 * small) / (big + small),
            rtol=1e-6,
        )
        assert_same_totals(rf, base)

    @pytest.mark.parametrize("point_source", ["LwSrc", "LuvSrc"])
    def test_myroms(self, build, point_source):
        kwargs = {"convention": "myroms", "myroms_point_source": point_source}
        base, rf = build(**SPREAD, **kwargs), build(**SHARE, **kwargs)

        total = [abs(x.ds["river_transport"]).sum("river").values for x in (rf, base)]
        np.testing.assert_allclose(*total, rtol=1e-6)
        assert len(rf.spread_river_cells()) == 5


class TestMix:
    def check(self, rf, entry, tracer_name, members):
        """``members`` lists the discharge and the concentration of the rivers that
        count.
        """
        total = sum(flow for flow, _ in members)
        expected = sum(flow * value for flow, value in members) / total
        np.testing.assert_allclose(tracer(rf, entry, tracer_name), expected, rtol=1e-6)

    def test_by_discharge(self, shared):
        big, ant, cow, dog = (flow_of(name) for name in ["big", "ant", "cow", "dog"])

        np.testing.assert_allclose(
            volume(shared, "overlap_ant"), 0.2 * big + ant, rtol=1e-6
        )
        np.testing.assert_allclose(
            volume(shared, "overlap_big"), 0.4 * big + cow + dog, rtol=1e-6
        )
        for name, values in CONCENTRATIONS.items():
            of = dict(zip(NAMES, values))
            self.check(
                shared, "overlap_ant", name, [(0.2 * big, of["big"]), (ant, of["ant"])]
            )
            self.check(
                shared,
                "overlap_big",
                name,
                [(0.4 * big, of["big"]), (cow, of["cow"]), (dog, of["dog"])],
            )
            np.testing.assert_array_equal(tracer(shared, "big", name), of["big"])
        # not in the source
        np.testing.assert_allclose(
            tracer(shared, "overlap_ant", "SiO3"), DEFAULT["SiO3"], rtol=1e-6
        )

    @pytest.mark.parametrize("missing", [np.nan, -999.0])
    @pytest.mark.parametrize(
        "without",
        [
            ["ant", "cow"],  # the small river, or one of two
            ["big"],
            ["ant", "big", "cow", "dog"],
        ],
    )
    def test_missing_value(self, build, write_source, missing, without):
        """The mean is over the rivers that have a value, and the default stands only
        where none has.
        """
        alk = dict(zip(NAMES, CONCENTRATIONS["ALK"]))
        gaps = [missing if name in without else alk[name] for name in NAMES]
        rf = build(
            source=write_source(concentrations={**CONCENTRATIONS, "ALK": gaps}),
            **SHARE,
            **RIVR2O,
        )

        for entry, share, small in [
            ("overlap_ant", 0.2, ["ant"]),
            ("overlap_big", 0.4, ["cow", "dog"]),
        ]:
            flows = {"big": share * flow_of("big")} | {n: flow_of(n) for n in small}
            members = [(flows[n], alk[n]) for n in flows if n not in without]
            self.check(rf, entry, "ALK", members or [(flows["big"], DEFAULT["ALK"])])
            # the discharge and the other tracers do not depend on it
            np.testing.assert_allclose(
                volume(rf, entry), sum(flows.values()), rtol=1e-6
            )
            dic = dict(zip(NAMES, CONCENTRATIONS["DIC"]))
            self.check(rf, entry, "DIC", [(flows[n], dic[n]) for n in flows])

    def test_zero_is_a_value(self, build, write_source):
        no3 = [0.0, *CONCENTRATIONS["NO3"][1:]]
        source = write_source(concentrations={**CONCENTRATIONS, "NO3": no3})
        rf = build(source=source, **SHARE, **RIVR2O)
        self.check(
            rf, "overlap_ant", "NO3", [(0.2 * flow_of("big"), 20), (flow_of("ant"), 0)]
        )

    @pytest.mark.parametrize(
        "rivers", [["ant"], ["big"], ["cow", "dog"], ["ant", "big", "cow", "dog"]]
    )
    @pytest.mark.parametrize("missing", [False, True])
    def test_station_adjustments(self, build, write_source, grid, rivers, missing):
        """Given values count as those of the river, and make up for a missing one. The
        rivers without given values keep their own, or do not count.
        """
        given = {"ALK": 2000.0, "DIC": 2100.0}
        given |= {"ALK_ALT_CO2": 2000.0, "DIC_ALT_CO2": 2100.0}
        concentrations = dict(CONCENTRATIONS)
        if missing:  # in all rivers, and the twins in the whole file
            concentrations = {
                "ALK": [np.nan] * len(NAMES),
                "DIC": [-999.0] * len(NAMES),
                "NO3": CONCENTRATIONS["NO3"],
            }
        adjustments = [
            adjust(grid, name, discharge_factor=0.5, alk=2000.0, dic=2100.0)
            for name in rivers
            if name != "dog"  # in the same place as "cow"
        ]
        rf = build(
            source=write_source(concentrations=concentrations),
            station_adjustments=adjustments,
            **SHARE,
            **RIVR2O,
        )

        for entry, share, small in [
            ("overlap_ant", 0.2, ["ant"]),
            ("overlap_big", 0.4, ["cow", "dog"]),
        ]:
            flows = {"big": share * flow_of("big")} | {n: flow_of(n) for n in small}
            flows = {n: q / 2 if n in rivers else q for n, q in flows.items()}
            np.testing.assert_allclose(
                volume(rf, entry), sum(flows.values()), rtol=1e-6
            )
            for name in CARBON_TRACERS:
                own = dict(zip(NAMES, CONCENTRATIONS[name]))
                members = [
                    (flow, given[name] if river in rivers else own[river])
                    for river, flow in flows.items()
                    if river in rivers or not missing
                ]
                self.check(rf, entry, name, members or [(flows["big"], DEFAULT[name])])
            no3 = dict(zip(NAMES, CONCENTRATIONS["NO3"]))
            self.check(rf, entry, "NO3", [(flows[n], no3[n]) for n in flows])

    def test_station_adjustments_by_month(self, build, grid):
        """Of two small rivers in a cell, one with given values."""
        alk = [1000.0 + month for month in range(1, 13)]
        rf = build(
            indices={"big": [(11, 12)], "ant": [(11, 11)], "cow": [(11, 11)]},
            spread_cells={"big": 2},
            spread_shares_below=100,
            station_adjustments=[adjust(grid, "ant", alk=alk, dic=1.0)],
            **RIVR2O,
        )
        self.check(
            rf,
            "overlap_ant",
            "ALK",
            [
                (0.5 * flow_of("big"), 1000),
                (flow_of("ant"), np.array(alk)),
                (flow_of("cow"), 300),
            ],
        )

    def test_station_adjustments_with_constants(self, build, grid):
        """A river with the constants for its source has them as its values."""
        rf = build(
            **SHARE,
            **CONSTANTS,
            station_adjustments=[adjust(grid, "ant", alk=5.0, dic=6.0)],
        )
        big, ant = 0.2 * flow_of("big"), flow_of("ant")
        self.check(rf, "overlap_ant", "ALK", [(big, DEFAULT["ALK"]), (ant, 5.0)])
        self.check(rf, "overlap_ant", "NO3", [(big, DEFAULT["NO3"])])

    def test_sampled_exports(self, build, write_source, exports):
        """Each river brings the concentration it has without the sharing, that of its
        own place in the yearly exports.
        """
        kwargs = {"source": write_source(concentrations=None), **exports}
        base = build(**SPREAD, **kwargs)
        rf = build(**SHARE, **kwargs)

        self.check(
            rf,
            "overlap_big",
            "DIC",
            [
                (0.4 * flow_of("big"), tracer(base, "big", "DIC")),
                (
                    flow_of("cow") + flow_of("dog"),
                    tracer(base, "overlap_cow", "DIC"),
                ),
            ],
        )


class TestMixByDischarge:
    def test_dry_spell(self):
        """Without discharge the shares are the weights; a missing value never counts."""
        values = np.array([[[10.0], [10.0], [np.nan]], [[40.0], [40.0], [40.0]]])
        discharge = np.array([[3.0, 0.0, 5.0], [1.0, 0.0, 0.0]])
        mixed = mix_by_discharge(values, discharge, np.array([0.5, 1.0]))
        np.testing.assert_allclose(mixed[:, 0], [70 / 4, 45 / 1.5, 40])

    def test_river_without_any_discharge(self):
        """It does not count, unless no river has discharge."""
        values = np.array([[[np.nan]], [[40.0]]])
        share = np.array([1.0, 1.0])
        mixed = mix_by_discharge(values, np.array([[1.0], [0.0]]), share)
        assert np.isnan(mixed).all()
        mixed = mix_by_discharge(values, np.zeros((2, 1)), share)
        np.testing.assert_array_equal(mixed, 40)


class TestRecord:
    def test_table(self, shared, grid):
        table = shared.spread_river_cells()

        assert table["river"].tolist() == ["big"] * 5
        cells = list(zip(table["eta_rho"], table["xi_rho"]))
        assert cells == [(11, 12), (11, 11), (11, 13), (11, 13), (9, 13)]
        assert table["small_river"].tolist() == ["", "ant", "cow", "dog", ""]
        lat, lon = (
            np.array([grid.ds[name].values[cell] for cell in cells])
            for name in ["lat_rho", "lon_rho"]
        )
        np.testing.assert_array_equal(table["lat"], lat)
        np.testing.assert_array_equal(table["lon"], lon)
        # the position of "big" is the center of the first cell
        dlat, dlon = np.deg2rad(lat - lat[0]), np.deg2rad(lon - lon[0])
        middle = np.deg2rad((lat + lat[0]) / 2)
        distance = np.hypot(dlat, dlon * np.cos(middle)) * R_EARTH / 1000
        np.testing.assert_allclose(table["distance"], distance, rtol=1e-3, atol=1e-2)
        assert table["distance"].iloc[1:].min() > 30
        np.testing.assert_allclose(table["share"], [0.2, 0.2, 0.4, 0.4, 0.2])
        np.testing.assert_allclose(
            table["discharge"], table["share"] * flow_of("big").mean(), rtol=1e-6
        )
        small = [np.nan, *(flow_of(n).mean() for n in ["ant", "cow", "dog"]), np.nan]
        np.testing.assert_allclose(table["small_river_discharge"], small, rtol=1e-6)

    def test_distance_is_from_the_source(self, build, grid):
        """Not from the cell that ``indices`` gives the river."""
        rf = build(
            indices={"big": [(8, 6)]}, spread_cells={"big": 1}, spread_shares_below=1
        )
        origin, cell = (11, 12), (8, 6)
        lat, lon = (np.deg2rad(grid.ds[n].values) for n in ["lat_rho", "lon_rho"])
        angle = np.arccos(
            np.sin(lat[origin]) * np.sin(lat[cell])
            + np.cos(lat[origin]) * np.cos(lat[cell]) * np.cos(lon[origin] - lon[cell])
        )
        assert rf.spread_river_cells()["distance"].tolist() == pytest.approx(
            [angle * R_EARTH / 1000], rel=1e-5
        )

    def test_small_rivers_in_order_of_name(self, build):
        """Also if a later one is larger outside the shared cell."""
        rf = build(
            indices={"big": [(11, 12)], "dog": [(11, 11), (8, 6)], "cow": [(11, 11)]},
            spread_cells={"big": 2},
            spread_shares_below=100,
        )
        table = rf.spread_river_cells()
        assert table["small_river"].tolist() == ["", "cow", "dog"]
        np.testing.assert_allclose(
            table["small_river_discharge"][1:],
            [flow_of("cow").mean(), flow_of("dog").mean() / 2],
            rtol=1e-6,
        )

    def test_agrees_with_the_forcing(self, shared):
        """The rows of a cell add up to the discharge of its entry."""
        table = shared.spread_river_cells()
        for cell, rows in table.groupby(["eta_rho", "xi_rho"]):
            name = entry_at(shared, cell)
            total = rows["discharge"].iloc[0] + rows["small_river_discharge"].sum()
            into_cell = volume(shared, name).mean() * cells_of(shared, name)[cell]
            assert total == pytest.approx(into_cell, rel=1e-6)

    def test_file(self, shared, tmp_path):
        """The saved file and its partitions hold the record."""
        (path,) = shared.save(tmp_path / "rivers.nc")
        table = shared.spread_river_cells()

        with xr.open_dataset(path, decode_timedelta=False) as ds:
            assert ds.sizes["nspread"] == 5
            for name in ds.data_vars:
                if name.startswith("spread_"):
                    assert ds[name].attrs["long_name"]
            pd.testing.assert_frame_equal(spread_river_cells_table(ds), table)

        parts = partition_netcdf(path, np_eta=2, np_xi=3)
        for part in parts:
            with xr.open_dataset(part, decode_timedelta=False) as ds:
                pd.testing.assert_frame_equal(spread_river_cells_table(ds), table)
        joined = join_netcdf(parts, tmp_path / "joined.nc")
        with xr.open_dataset(joined, decode_timedelta=False) as ds:
            pd.testing.assert_frame_equal(spread_river_cells_table(ds), table)

    @pytest.mark.parametrize("limit", [100.0, 1.0])  # with and without a shared cell
    @pytest.mark.parametrize(
        "file_format",
        ["NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"],
    )
    def test_file_formats(self, build, tmp_path, file_format, limit):
        rf = build(**SPREAD, spread_shares_below=limit)
        (path,) = rf.save(tmp_path / "rivers.nc", format=file_format)

        with xr.open_dataset(path, decode_timedelta=False) as ds:
            pd.testing.assert_frame_equal(
                spread_river_cells_table(ds), rf.spread_river_cells()
            )

    def test_without_the_option(self, build, shared):
        rf = build(**SPREAD)
        assert "nspread" not in rf.ds.dims
        assert "spread_shares_below" not in to_dict(rf)["RiverForcing"]
        table = rf.spread_river_cells()
        assert len(table) == 0
        assert table.columns.tolist() == shared.spread_river_cells().columns.tolist()

    def test_log(self, build, caplog):
        with caplog.at_level(logging.INFO):
            build(**SHARE)
        assert "`big` is spread over 4 cells; it shares 2 of them with 3" in caplog.text


@pytest.mark.parametrize("indices", [None, "reversed", "two cells"])
@pytest.mark.parametrize("bgc", [RIVR2O, CONSTANTS])
def test_yaml_roundtrip(build, grid, tmp_path, indices, bgc):
    if indices is not None:
        cells = {name: [CELLS[name]] for name in reversed(NAMES)}
        if indices == "two cells":
            cells["ant"].append(CELLS["cow"])
        indices = cells
    rf = build(
        indices=indices,
        spread_cells={"hen": 2, "big": 4},
        spread_shares_below=np.float64(100),
        station_adjustments=[adjust(grid, "cow", alk=5.0, dic=6.0)],
        **bgc,
    )
    rf.to_yaml(tmp_path / "rivers.yaml")

    restored = RiverForcing.from_yaml(tmp_path / "rivers.yaml")

    assert type(rf.spread_shares_below) is float
    assert restored.spread_shares_below == 100
    assert restored.indices == rf.indices
    xr.testing.assert_identical(restored.ds, rf.ds)
    # and once more through the indices of the forcing itself
    again = build(
        indices=rf.indices,
        spread_cells=rf.spread_cells,
        spread_shares_below=rf.spread_shares_below,
        station_adjustments=rf.station_adjustments,
        **bgc,
    )
    xr.testing.assert_identical(again.ds, rf.ds)


@pytest.mark.parametrize(
    "limit", [0, -1.0, np.nan, np.inf, True, "1000", [1000.0], {"big": 1000.0}]
)
def test_malformed_limit(build, monkeypatch, limit):
    # raised before the forcing is built
    monkeypatch.setattr(RiverForcing, "_create_river_forcing", None)
    with pytest.raises(ValueError, match="`spread_shares_below` must be a positive"):
        build(**SPREAD, spread_shares_below=limit)


@pytest.mark.parametrize("spread_cells", [None, {}])
def test_needs_spread_cells(build, monkeypatch, spread_cells):
    monkeypatch.setattr(RiverForcing, "_create_river_forcing", None)
    with pytest.raises(ValueError, match="only applies to the rivers in `spread_cel"):
        build(spread_cells=spread_cells, spread_shares_below=1000.0)
