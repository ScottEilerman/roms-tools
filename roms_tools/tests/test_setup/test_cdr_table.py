"""Releases read from a table, and the map from tracers back to releases."""

import logging
from datetime import date, datetime, timedelta
from functools import partial

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from roms_tools import (
    CDRForcing,
    Grid,
    TracerPerturbation,
    VolumeRelease,
    cdr_tracer_map,
)
from roms_tools.setup.bgc_model import BGCCdrLite, parse_generated_tracer

START = datetime(2012, 1, 1)
END = datetime(2013, 1, 1)
DAY = 86400.0

#: Five releases starting in four different months, of both kinds, sized by rate or
#: by amount, one of them from the run's start and one to its end.
TABLE = """\
name,run,kind,lat,lon,depth,hsc,vsc,start,end,rate,amount
west-may,A,oae,10.5,-30.25,5,1000,10,2012-05-01,2012-06-01,250.0,
east-jan,A,dor,-3,-20,0,0,0,2012-01-01,2012-02-01,,8.64e9
north-may,A,oae,20,-31,12.5,2000,20,2012-05-01,2012-05-10 06:00,,5.0e8
south-aug,A,oae,-12,-25,0,500,5,2012-08-15 06:00,2012-08-15 18:00,1.5,
late,A,dor,1,-28.125,3,1500,15,2012-11-01,2013-01-01,40,
"""

#: What the table asks for, worked out by hand: (start, end, signed total).
EXPECTED = {
    "west-may": (datetime(2012, 5, 1), datetime(2012, 6, 1), 250.0 * 31 * DAY),
    "east-jan": (datetime(2012, 1, 1), datetime(2012, 2, 1), -8.64e9),
    "north-may": (datetime(2012, 5, 1), datetime(2012, 5, 10, 6), 5.0e8),
    "south-aug": (datetime(2012, 8, 15, 6), datetime(2012, 8, 15, 18), 1.5 * DAY / 2),
    "late": (datetime(2012, 11, 1), END, -40.0 * 61 * DAY),
}


@pytest.fixture(autouse=True)
def _quiet():
    """No grid is given here: drop the warning each release then logs."""
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def write(tmp_path, text, **kwargs):
    path = tmp_path / "releases.csv"
    path.write_text(text, **kwargs)
    return path


def from_text(tmp_path, text, **kwargs):
    return CDRForcing.from_table(write(tmp_path, text), START, END, **kwargs)


def one_row(**changes):
    """Return a table of one valid row, with some cells changed."""
    row = {
        "name": "r",
        "kind": "oae",
        "lat": "1",
        "lon": "2",
        "depth": "3",
        "hsc": "4",
        "vsc": "5",
        "start": "2012-02-01",
        "end": "2012-03-01",
        "rate": "6",
        "amount": "",
    } | changes
    return pd.DataFrame([row])


def read_as_roms(filepath):
    """Read a saved file with no help from the code under test.

    Returns the record times (days), and each release's flux summed over all
    tracers, each record of which ROMS holds until the next.
    """
    with xr.open_dataset(filepath, decode_times=False) as ds:
        days = ds["cdr_time"].values
        flux = ds["cdr_trcflx"].sum("ntracers").transpose("time", "ncdr").values
    return days, flux


def held_totals(filepath):
    days, flux = read_as_roms(filepath)
    return (flux[:-1] * np.diff(days)[:, np.newaxis] * DAY).sum(axis=0)


class TestFromTable:
    def test_file_matches_the_table(self, tmp_path):
        """Totals, dates and positions in the saved file are those of the table."""
        cdr = from_text(tmp_path, TABLE)
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        reference = datetime(2000, 1, 1)
        days, flux = read_as_roms(filepath)
        times = [reference + timedelta(days=float(day)) for day in days]

        with xr.open_dataset(filepath, decode_times=False) as ds:
            assert list(ds["release_name"].values) == list(EXPECTED)
            assert ds["cdr_lat"].values.tolist() == [10.5, -3, 20, -12, 1]
            assert ds["cdr_lon"].values.tolist() == [-30.25, -20, -31, -25, -28.125]
            assert ds["cdr_dep"].values.tolist() == [5, 0, 12.5, 0, 3]
            assert ds["cdr_hsc"].values.tolist() == [1000, 0, 2000, 500, 1500]
            assert ds["cdr_vsc"].values.tolist() == [10, 0, 20, 5, 15]

        totals = held_totals(filepath)
        for ncdr, (start, end, total) in enumerate(EXPECTED.values()):
            assert totals[ncdr] == pytest.approx(total, rel=1e-12)
            releasing = [t for t, value in zip(times, flux[:, ncdr]) if value != 0]
            assert releasing[0] == start
            assert all(start <= t < end for t in releasing)
            assert flux[times.index(end), ncdr] == 0

    def test_tracer_map_lists_the_table(self, tmp_path):
        """The map of the saved file: OAE pairs and DOR tracers in row order."""
        cdr = from_text(tmp_path, TABLE)
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        found = cdr_tracer_map(filepath, time_interpolation=False)

        assert found[
            ["itrc", "tracer", "number", "release", "kind"]
        ].values.tolist() == [
            [3, "CDR_OAE_ALK1", 1, "west-may", "oae"],
            [4, "CDR_OAE_DIC1", 1, "west-may", "oae"],
            [5, "CDR_OAE_ALK2", 2, "north-may", "oae"],
            [6, "CDR_OAE_DIC2", 2, "north-may", "oae"],
            [7, "CDR_OAE_ALK3", 3, "south-aug", "oae"],
            [8, "CDR_OAE_DIC3", 3, "south-aug", "oae"],
            [9, "CDR_DOR_DIC1", 1, "east-jan", "dor"],
            [10, "CDR_DOR_DIC2", 2, "late", "dor"],
        ]
        table = pd.read_csv(tmp_path / "releases.csv").set_index("name")
        for row in found.itertuples():
            start, end, total = EXPECTED[row.release]
            assert (row.start, row.end) == (start, end)
            fed = not row.tracer.startswith("CDR_OAE_DIC")
            assert row.amount == pytest.approx(total if fed else 0.0, rel=1e-12)
            assert row.units == ("meq" if "ALK" in row.tracer else "mmol")
            for column in ("lat", "lon", "depth", "hsc", "vsc"):
                assert getattr(row, column) == table.loc[row.release, column]

        pd.testing.assert_frame_equal(found, cdr.tracer_map())

    def test_totals_match_the_table(self, tmp_path):
        totals = from_text(tmp_path, TABLE).compute_total_cdr_source(dt=3600)
        for name, (_, _, total) in EXPECTED.items():
            assert totals.loc[name].drop("units", errors="ignore").sum() == (
                pytest.approx(total, rel=1e-12)
            )

    def test_hundred_releases_of_one_kind(self, tmp_path):
        """Each release keeps its own times, amount and tracer number."""
        count = 100
        starts = [START + timedelta(days=3 * i, hours=i % 24) for i in range(count)]
        table = pd.DataFrame(
            {
                "name": [f"r{i:03}" for i in range(count)],
                "kind": "oae",
                "lat": np.linspace(-10, 10, count),
                "lon": 0.0,
                "depth": 0.0,
                "hsc": 0.0,
                "vsc": 0.0,
                "start": starts,
                "end": [start + timedelta(days=30) for start in starts],
                "amount": np.arange(1, count + 1) * 1e6,
            }
        )
        cdr = CDRForcing.from_table(table, START, END)
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        np.testing.assert_allclose(held_totals(filepath), table["amount"], rtol=1e-9)

        found = cdr_tracer_map(filepath, time_interpolation=False)
        alk = found[found["tracer"].str.startswith("CDR_OAE_ALK")]
        assert alk["tracer"].tolist() == [f"CDR_OAE_ALK{i + 1}" for i in range(count)]
        assert alk["number"].tolist() == list(range(1, count + 1))
        assert alk["release"].tolist() == table["name"].tolist()
        assert alk["start"].tolist() == starts
        assert alk["end"].tolist() == table["end"].tolist()
        assert alk["itrc"].tolist() == [3 + 2 * i for i in range(count)]

    def test_row_order_decides_the_tracer_numbers(self, tmp_path):
        header, *rows = TABLE.splitlines()
        reordered = "\n".join([header, *reversed(rows)])
        assert from_text(tmp_path, TABLE).release_tracers["west-may"][0] == (
            "CDR_OAE_ALK1"
        )
        assert from_text(tmp_path, reordered).release_tracers["west-may"][0] == (
            "CDR_OAE_ALK3"
        )

    def test_dataframe_gives_the_same_forcing_as_csv(self, tmp_path):
        """Also with typed cells, and with the date types pandas and Excel give."""
        from_csv = from_text(tmp_path, TABLE)
        frame = pd.read_csv(tmp_path / "releases.csv")
        for column in ("start", "end"):
            frame[column] = pd.to_datetime(frame[column], format="ISO8601")
        assert CDRForcing.from_table(frame, START, END).ds.identical(from_csv.ds)
        frame["start"] = pd.Series(
            [date(2012, 5, 1), *frame["start"].dt.to_pydatetime()[1:]], dtype=object
        )
        assert CDRForcing.from_table(frame, START, END).ds.identical(from_csv.ds)

    def test_spreadsheet_csv(self, tmp_path):
        """A byte order mark, blank rows and columns, padding, capitals in the kind
        and Windows line ends change nothing.
        """
        lines = [
            ", ".join(line.split(",")) + " ,," for line in TABLE.strip().splitlines()
        ]
        lines.insert(3, ",,,")
        text = "\r\n".join([*lines, "," * 13, "", ""]).replace(" oae", " OAE")
        assert text.count("OAE") == 3
        path = write(tmp_path, text, encoding="utf-8-sig", newline="")
        assert path.read_bytes().startswith(b"\xef\xbb\xbf")
        spreadsheet = CDRForcing.from_table(path, START, END)
        assert spreadsheet.ds.identical(from_text(tmp_path, TABLE).ds)

    @pytest.mark.parametrize("name", ["NA", "001", "nan", "1.0"])
    def test_names_are_kept_as_written(self, tmp_path, name):
        cdr = from_text(tmp_path, one_row(name=name).to_csv(index=False))
        assert [release.name for release in cdr.releases] == [name]

    def test_whole_numbers_from_pandas_stay_whole(self):
        """A blank row makes pandas read the names 1 and 2 as 1.0 and 2.0."""
        table = pd.concat([one_row(name=1, run=3), one_row(name=2, run=3)])
        table.loc[len(table) + 1] = None
        table = table.astype({"name": float, "run": float})
        cdr = CDRForcing.from_table(table, START, END, where={"run": "3"})
        assert [release.name for release in cdr.releases] == ["1", "2"]

    def test_yaml_round_trip(self, tmp_path):
        """The YAML gives back the same dataset, read as plain keyword arguments (no
        grid needed) and with ``from_yaml``.
        """
        cdr = from_text(tmp_path, TABLE)
        cdr.to_yaml(tmp_path / "cdr.yaml")
        documents = yaml.safe_load_all((tmp_path / "cdr.yaml").read_text())
        (kwargs,) = [d["CDRForcing"] for d in documents if "CDRForcing" in d]
        kwargs.pop("_tracer_metadata")
        assert CDRForcing(**kwargs).ds.identical(cdr.ds)

        grid = Grid(
            nx=10,
            ny=10,
            size_x=500,
            size_y=500,
            center_lon=-25,
            center_lat=66,
            rot=0,
            N=3,
        )
        on_grid = CDRForcing.from_table(
            one_row(lat=66.0, lon=-25.0), START, END, grid=grid, include_marbl_bgc=True
        )
        on_grid.to_yaml(tmp_path / "grid.yaml")
        restored = CDRForcing.from_yaml(tmp_path / "grid.yaml")
        assert restored.include_marbl_bgc
        assert restored.ds.identical(on_grid.ds)

    def test_grid_checks_the_positions(self):
        grid = Grid(
            nx=10,
            ny=10,
            size_x=500,
            size_y=500,
            center_lon=-25,
            center_lat=66,
            rot=0,
            N=3,
        )
        with pytest.raises(ValueError, match="'r' is outside of the grid domain"):
            CDRForcing.from_table(one_row(lat=10), START, END, grid=grid)

    def test_model_reference_date(self):
        reference = datetime(2010, 1, 1)
        cdr = CDRForcing.from_table(
            one_row(), START, END, model_reference_date=reference
        )
        assert cdr.ds["cdr_time"].values[0] == (START - reference).days


class TestWhere:
    TABLE = pd.DataFrame(
        {
            **{
                column: one_row()[column].iloc[0]
                for column in ("kind", "lat", "lon", "depth", "hsc", "vsc")
            },
            "name": ["a", "b", "a", "c"],
            "run": ["A", "A", "B", "B"],
            "part": [1, 2, 1, 2],
            "start": "2012-02-01",
            # the second run is a year later
            "end": ["2012-03-01", "2012-04-01", "2013-03-01", "2013-04-01"],
            "rate": [1.0, 2.0, 3.0, 4.0],
        }
    )

    def names(self, tmp_path, where, end=END):
        """Select from the DataFrame and from its CSV, which must agree."""
        self.TABLE.to_csv(tmp_path / "runs.csv", index=False)
        forcings = [
            CDRForcing.from_table(table, START, end, where=where)
            for table in (self.TABLE, tmp_path / "runs.csv")
        ]
        assert forcings[0].ds.identical(forcings[1].ds)
        return [release.name for release in forcings[0].releases]

    def test_selects_the_rows_of_one_run(self, tmp_path):
        """The other run's rows are not checked: they repeat a name and lie outside
        this run's window.
        """
        assert self.names(tmp_path, {"run": "A"}) == ["a", "b"]
        assert self.names(tmp_path, {"run": "B"}, datetime(2014, 1, 1)) == ["a", "c"]

    @pytest.mark.parametrize("part", [2, 2.0, "2"])
    def test_a_number_matches_its_text(self, tmp_path, part):
        assert self.names(tmp_path, {"run": "A", "part": part}) == ["b"]

    @pytest.mark.parametrize(
        "run, names", [(1, ["a", "b", "c"]), (1.0, ["a", "b", "c"]), ("1", ["a"])]
    )
    def test_a_number_matches_the_same_number_and_text_its_text(
        self, tmp_path, run, names
    ):
        rows = [("a", "1"), ("b", "1.0"), ("c", "01"), ("d", "2"), ("e", "x")]
        table = pd.concat([one_row(name=name, run=value) for name, value in rows])
        path = write(tmp_path, table.to_csv(index=False))
        cdr = CDRForcing.from_table(path, START, END, where={"run": run})
        assert [release.name for release in cdr.releases] == names

    @pytest.mark.parametrize("cell", ["1_000", True])
    def test_a_number_does_not_match_what_is_not_one(self, cell):
        with pytest.raises(ValueError, match="No row"):
            CDRForcing.from_table(
                one_row(run=cell),
                START,
                END,
                where={"run": 1000 if cell == "1_000" else 1},
            )

    @pytest.mark.parametrize("order", [("run", "part"), ("part", "run")])
    def test_blank_cells_are_found_in_rows_left_out(self, order):
        table = self.TABLE.copy()
        table.loc[3, "part"] = None  # a row of run B
        wanted = {"run": "A", "part": 1}
        where = {column: wanted[column] for column in order}
        with pytest.raises(ValueError, match=r"'part': it is blank in row\(s\) \[5\]"):
            CDRForcing.from_table(table, START, END, where=where)

    @pytest.mark.parametrize(
        "where, message",
        [
            ({"run": "C"}, r"No row .* 'run' equal to 'C'. Values found: \['A', 'B'\]"),
            ({"run": "a"}, "No row"),
            ({"run": "A", "part": 3}, "No row .* 'part' equal to 3"),
            ({"Run": "A"}, "column 'Run', which the release table does not have"),
        ],
    )
    def test_refuses_a_selection_that_finds_nothing(self, where, message):
        with pytest.raises(ValueError, match=message):
            CDRForcing.from_table(self.TABLE, START, END, where=where)

    def test_refuses_a_blank_cell(self):
        """A row that names no run would otherwise be in none of them."""
        table = self.TABLE.copy()
        table.loc[1, "run"] = None
        with pytest.raises(ValueError, match=r"'run': it is blank in row\(s\) \[3\]"):
            CDRForcing.from_table(table, START, END, where={"run": "A"})


class TestRefusals:
    @pytest.mark.parametrize("column", ["name", "kind", "lat", "hsc", "start", "end"])
    def test_missing_column(self, column):
        with pytest.raises(ValueError, match=f"has no column '{column}'"):
            CDRForcing.from_table(one_row().drop(columns=column), START, END)

    def test_missing_rate_and_amount(self):
        table = one_row().drop(columns=["rate", "amount"])
        with pytest.raises(ValueError, match="has no column 'rate or amount'"):
            CDRForcing.from_table(table, START, END)

    @pytest.mark.parametrize(
        "changes, message",
        [
            ({"kind": "mcdr"}, "unknown kind 'mcdr'"),
            ({"kind": ""}, "'kind' is blank"),
            ({"name": " "}, "row 2: 'name' is blank"),
            ({"amount": "7"}, "either 'rate' or 'amount', got both"),
            ({"rate": ""}, "either 'rate' or 'amount', got neither"),
            ({"rate": "0"}, "'rate' must be positive"),
            ({"rate": "", "amount": "-7"}, "'amount' must be positive"),
            ({"kind": "dor", "rate": "-7"}, "'rate' must be positive"),
            ({"rate": "nan"}, "'rate' is not a finite number"),
            ({"rate": "inf"}, "'rate' is not a finite number"),
            ({"rate": "1,000"}, "'rate' is not a finite number"),
            ({"rate": "1_000"}, "'rate' is not a finite number"),
            ({"rate": True}, "'rate' is not a finite number"),
            ({"lat": np.True_}, "'lat' is not a finite number"),
            ({"lat": ""}, "'lat' is blank"),
            ({"lat": None}, "'lat' is blank"),
            ({"lat": "95"}, "less than or equal to 90"),
            ({"lon": "2W"}, "'lon' is not a finite number"),
            ({"lon": np.inf}, "'lon' is not a finite number"),
            ({"depth": "-3"}, "greater than or equal to 0"),
            ({"hsc": np.nan}, "'hsc' is blank"),
            ({"start": ""}, "'start' is blank"),
            ({"start": pd.NaT}, "'start' is blank"),
            ({"start": "1/2/2012"}, "'start' is not an ISO date"),
            ({"start": "2012-02-30"}, "'start' is not an ISO date"),
            ({"start": 20120201}, "'start' is not a date"),
            ({"start": "20120201"}, "'start' is not an ISO date"),
            ({"start": "2012-02-01+05:30"}, "'start' is not an ISO date"),
            ({"start": "2012-02-01T00:00+05:30"}, "'start' has a time zone"),
            ({"start": "2012-02-01T00:00Z"}, "'start' has a time zone"),
            ({"end": pd.Timestamp("2012-03-01", tz="UTC")}, "'end' has a time zone"),
            ({"end": "2012-02-01"}, "not after 'start'"),
            ({"end": "2012-01-15"}, "not after 'start'"),
        ],
    )
    def test_bad_cell_names_the_row(self, changes, message):
        with pytest.raises(ValueError, match=message) as error:
            CDRForcing.from_table(one_row(**changes), START, END)
        assert "row 2" in str(error.value)

    @pytest.mark.parametrize(
        "changes, message",
        [
            ({"start": "2011-12-31"}, "'r' is before start_time"),
            ({"end": "2013-01-02"}, "'r' is after end_time"),
            ({"start": "2014-01-01", "end": "2014-02-01"}, "'r' is after end_time"),
        ],
    )
    def test_outside_the_run(self, changes, message):
        with pytest.raises(ValueError, match=message):
            CDRForcing.from_table(one_row(**changes), START, END)

    def test_duplicate_names(self):
        table = pd.concat([one_row(name="twin"), one_row(name=" twin ")])
        with pytest.raises(ValueError, match="share the following name.*'twin'"):
            CDRForcing.from_table(table, START, END)

    def test_empty_tables(self, tmp_path):
        with pytest.raises(ValueError, match="has no rows"):
            CDRForcing.from_table(one_row().iloc[:0], START, END)
        with pytest.raises(ValueError, match="has no rows"):
            from_text(tmp_path, TABLE.splitlines()[0] + "\n,,,\n")
        with pytest.raises(ValueError, match="has no column 'name'"):
            from_text(tmp_path, "")
        with pytest.raises(FileNotFoundError):
            CDRForcing.from_table(tmp_path / "none.csv", START, END)

    @pytest.mark.parametrize(
        "old, new, message",
        [
            # a comma too many or too few shifts the cells after it: read by
            # position, 5,000 is 5, and an amount one comma early is a rate
            ("250.0,\n", "5,000,\n", "row 2 has 13 cells, but the header has 12"),
            (",,8.64e9", ",8.64e9", "row 3 has 11 cells, but the header has 12"),
            ("lat,lon", "lat,", "row 2 has a value in a column without a name"),
            ("lat,lon", "lat,lat", r"repeats the column\(s\) \['lat'\]"),
            # an unclosed quote would swallow the rows after it
            ("west-may", '"west-may', "Cannot read the release table"),
        ],
    )
    def test_malformed_csv(self, tmp_path, old, new, message):
        with pytest.raises(ValueError, match=message):
            from_text(tmp_path, TABLE.replace(old, new, 1))

    @pytest.mark.parametrize("extra", ["5,", ",5"])
    def test_value_in_one_of_two_unnamed_columns(self, tmp_path, extra):
        header, row, *_ = TABLE.splitlines()
        with pytest.raises(ValueError, match="row 2 has a value in a column without"):
            from_text(tmp_path, f"{header},,\n{row},{extra}\n")
        assert len(from_text(tmp_path, f"{header},,\n{row},,\n").releases) == 1

    def test_csv_that_is_not_utf8(self, tmp_path):
        text = TABLE.replace("west-may", "île")
        assert from_text(tmp_path, text).releases[0].name == "île"
        for encoding in ("cp1252", "utf-16"):
            path = write(tmp_path, text, encoding=encoding)
            with pytest.raises(ValueError, match="releases.csv as .* UTF-8 text"):
                CDRForcing.from_table(path, START, END)

    def test_unnamed_pandas_index(self, tmp_path):
        one_row().to_csv(tmp_path / "indexed.csv")
        with pytest.raises(ValueError, match="column without a name.*index=False"):
            CDRForcing.from_table(tmp_path / "indexed.csv", START, END)


def step(name, start, end, rate, **kwargs):
    """Return a release that holds ``rate`` from ``start`` to ``end``."""
    return TracerPerturbation(
        name=name,
        lat=0.0,
        lon=0.0,
        depth=0,
        times=[start, end],
        tracer_fluxes={"DIC": [rate, 0.0]},
        **kwargs,
    )


class TestStaggeredReleases:
    def test_plain_releases_keep_their_amounts(self, tmp_path):
        """Four one-month releases in one file each carry what they ask for."""
        months = [
            (datetime(2012, month, 1), datetime(2012, month + 1, 1))
            for month in (2, 5, 8, 11)
        ]
        cdr = CDRForcing(
            releases=[
                step(f"s{i}", *month, -1000.0, tracer_set="cdr_lite")
                for i, month in enumerate(months)
            ],
            start_time=START,
            end_time=END,
        )
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        asked = np.array([-1000.0 * (b - a).total_seconds() for a, b in months])
        np.testing.assert_allclose(held_totals(filepath) / asked, 1.0, rtol=1e-12)
        assert cdr.tracer_map()["start"].tolist() == [start for start, _ in months]


class TestTracerMap:
    def forcing(self, *releases, **kwargs):
        return CDRForcing(releases=releases, start_time=START, end_time=END, **kwargs)

    def test_interpolated_flux(self, tmp_path):
        """The amount and the dates follow the rule the run reads the file by."""
        peak = datetime(2012, 3, 1)
        release = TracerPerturbation(
            name="ramp",
            lat=0.0,
            lon=0.0,
            depth=0,
            times=[START, datetime(2012, 2, 1), peak, datetime(2012, 3, 31), END],
            tracer_set="cdr_lite",
            tracer_fluxes={"DIC": [0.0, 0.0, -6.0, 0.0, 0.0]},
            time_interpolation=True,
        )
        cdr = self.forcing(release)
        row = cdr.tracer_map().iloc[0]
        assert (row.start, row.end) == (datetime(2012, 2, 1), datetime(2012, 3, 31))
        assert row.amount == pytest.approx(-6.0 * (29 + 30) / 2 * DAY)

        # the same file, held: only the peak record releases, until the next one
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        row = cdr_tracer_map(filepath, time_interpolation=False).iloc[0]
        assert (row.start, row.end) == (peak, datetime(2012, 3, 31))
        assert row.amount == pytest.approx(-6.0 * 30 * DAY)

    def test_flux_that_is_nil_at_both_records(self):
        """Water starts as all its concentrations end: tracer enters between the
        two records only.
        """
        dye = VolumeRelease(
            name="dye",
            lat=0.0,
            lon=0.0,
            depth=0,
            times=[START, END],
            tracer_set="passive",
            volume_fluxes=[0.0, 2.0],
            # temp and salt too: they count as something released
            tracer_concentrations={
                name: [10.0, 0.0] for name in ("temp", "salt", "passive_tracer")
            },
            time_interpolation=True,
        )
        row = self.forcing(dye).tracer_map().iloc[0]
        assert (row.start, row.end) == (START, END)
        assert row.amount == pytest.approx(10.0 / 3 * (END - START).total_seconds())

    def test_saved_file_where_xarray_decodes_days(self, tmp_path, monkeypatch):
        """Older xarray reads ``cdr_time``, in units of days, as time differences."""
        cdr = from_text(tmp_path, TABLE)
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        monkeypatch.setattr(
            xr, "open_dataset", partial(xr.open_dataset, decode_timedelta=True)
        )
        found = cdr_tracer_map(filepath, time_interpolation=False)
        pd.testing.assert_frame_equal(found, cdr.tracer_map())

    @pytest.mark.parametrize(
        "time_interpolation, mean", [(False, 2.0 * 10.0), (True, 50.0 / 3)]
    )
    def test_volume_release(self, time_interpolation, mean):
        """The volume flux and the concentration are read separately, as in ROMS."""
        dye = VolumeRelease(
            name="dye",
            lat=0.0,
            lon=0.0,
            depth=0,
            times=[START, END],
            tracer_set="passive",
            volume_fluxes=[2.0, 0.0],
            tracer_concentrations={"passive_tracer": [10.0, 30.0]},
            time_interpolation=time_interpolation,
        )
        cdr = self.forcing(dye)
        row = cdr.tracer_map().iloc[0]
        assert (row.tracer, row.number, row.kind) == ("passive_tracer1", 1, "passive")
        assert (row.start, row.end) == (START, END)
        assert row.units == "mmol"
        seconds = (END - START).total_seconds()
        assert row.amount == pytest.approx(mean * seconds)
        totals = cdr.compute_total_cdr_source(dt=3600)
        assert totals.loc["dye", "passive_tracer"] == pytest.approx(
            row.amount, rel=1e-3
        )

    def test_combined_release_and_mixed_tracer_sets(self):
        """A marbl release has no tracer of its own; a combined one feeds both of
        its pair.
        """
        middle = datetime(2012, 7, 1)
        combined = TracerPerturbation(
            name="both",
            lat=0.0,
            lon=0.0,
            depth=0,
            times=[START, middle],
            tracer_set="cdr_lite",
            tracer_fluxes={"ALK": [2.0, 0.0], "DIC": [-1.0, 0.0]},
        )
        found = self.forcing(step("m", START, END, 1.0), combined).tracer_map()
        seconds = (middle - START).total_seconds()
        assert found["tracer"].tolist() == ["CDR_OAE_ALK1", "CDR_OAE_DIC1"]
        assert found["release"].tolist() == ["both", "both"]
        assert found["amount"].tolist() == pytest.approx([2 * seconds, -seconds])

    def test_release_of_nothing_has_no_dates(self):
        found = self.forcing(step("off", START, END, 0.0, tracer_set="cdr_lite"))
        row = found.tracer_map().iloc[0]
        assert pd.isna(row.start) and pd.isna(row.end)
        assert row.amount == 0

    def test_marbl_forcing_cannot_be_mapped(self, tmp_path):
        cdr = self.forcing(step("m", START, END, 1.0))
        with pytest.raises(ValueError, match="Cannot map tracers to releases"):
            cdr.tracer_map()
        (filepath,) = cdr.save(tmp_path / "cdr.nc")
        with pytest.raises(ValueError, match="Cannot map tracers to releases"):
            cdr_tracer_map(filepath, time_interpolation=False)

    @pytest.mark.parametrize(
        "records", [slice(0, 0), slice(0, 1), slice(None, None, -1)]
    )
    def test_file_without_ordered_records_cannot_be_mapped(self, tmp_path, records):
        cdr = self.forcing(step("d", START, END, 1.0, tracer_set="cdr_lite"))
        cdr.ds.isel(time=records).to_netcdf(tmp_path / "cut.nc")
        with pytest.raises(ValueError, match="two or more records in increasing order"):
            cdr_tracer_map(tmp_path / "cut.nc", time_interpolation=False)

    def test_file_of_another_kind_cannot_be_mapped(self, tmp_path):
        xr.Dataset({"h": ("x", [1.0])}).to_netcdf(tmp_path / "other.nc")
        with pytest.raises(ValueError, match="Cannot map tracers to releases"):
            cdr_tracer_map(tmp_path / "other.nc", time_interpolation=False)

    def test_tracer_fed_by_two_releases_cannot_be_mapped(self, tmp_path):
        """The amount would be only a part of what the tracer gets."""
        cdr = from_text(tmp_path, TABLE)
        cdr.ds["cdr_trcflx"][:, 2, 1] = 1.0
        with pytest.raises(ValueError, match="CDR_OAE_ALK1 is fed by .* 'west-may'"):
            cdr.tracer_map()

    def test_tracer_of_an_unknown_release_cannot_be_mapped(self, tmp_path):
        cdr = from_text(tmp_path, TABLE)
        cdr.ds["tracer_release"][2] = ""
        with pytest.raises(ValueError, match="CDR_OAE_ALK1 belongs to '', which is"):
            cdr.tracer_map()

    def test_the_rule_must_be_a_bool(self, tmp_path):
        """Any text is true, ``"False"`` included."""
        with pytest.raises(TypeError, match="must be True or False, got 'False'"):
            cdr_tracer_map(tmp_path / "any.nc", time_interpolation="False")

    @pytest.mark.parametrize("format", ["NETCDF4", "NETCDF3_64BIT_OFFSET"])
    def test_csv_and_file_formats(self, tmp_path, format):
        cdr = from_text(tmp_path, TABLE)
        (filepath,) = cdr.save(tmp_path / "cdr.nc", format=format)
        found = cdr_tracer_map(filepath, time_interpolation=False)
        pd.testing.assert_frame_equal(found, cdr.tracer_map())
        saved = pd.read_csv(
            cdr.save_tracer_map(tmp_path / "map.csv"), parse_dates=["start", "end"]
        )
        pd.testing.assert_frame_equal(saved, found, check_dtype=False)

    def test_generated_names_are_recognized(self):
        """Every name the schema generates is parsed, and no other tracer's."""
        schema = BGCCdrLite.TracerSchema(
            n_passive=1, n_oae_pairs=12, n_dor=1, include_marbl_bgc=True
        )
        parsed = {name: parse_generated_tracer(name) for name in schema.tracer_names}
        generated = {name: found for name, found in parsed.items() if found}
        assert len(generated) == 1 + 2 * 12 + 1
        assert generated["passive_tracer1"] == ("passive", 1, "mmol")
        assert generated["CDR_OAE_ALK12"] == ("oae", 12, "meq")
        assert generated["CDR_OAE_DIC12"] == ("oae", 12, "mmol")
        assert generated["CDR_DOR_DIC1"] == ("dor", 1, "mmol")
        assert parse_generated_tracer("12") is None
