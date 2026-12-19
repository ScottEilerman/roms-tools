import logging

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from roms_tools.analysis import cdr_budget as cb
from roms_tools.analysis.cdr_analysis import (
    check_cdr_metrics_inputs,
    compute_cdr_metrics,
)

NT = 5  # records, so 4 budget windows
NS, NE, NX = 3, 6, 7
NINT = NS * (NE - 2) * (NX - 2)  # interior cells
L = 3600.0  # _cdr window length (s)
MILLI = 1e-3  # native (meq, mmol) to mol
SIDE_DIMS = {"south": "xi_rho", "north": "xi_rho", "east": "eta_rho", "west": "eta_rho"}
SIDE_LEN = {"xi_rho": NX, "eta_rho": NE}
DIMS4 = ("time", "s_rho", "eta_rho", "xi_rho")
DIMS2 = ("time", "eta_rho", "xi_rho")
UNITS_H = {"ALK": "meters meq/m^3", "DIC": "meters mmol/m^3"}


class Case:
    """Synthetic ``_cdr``/``_uscl`` data with a known, closing budget (native units)."""

    def __init__(self, m=2, sides=cb.SIDES, h_units=None, tracer_units=None):
        """Build the case with `m` ``_uscl`` windows per ``_cdr`` window."""
        self.m = m  # _uscl windows per _cdr window
        self.sides = list(sides)
        rng = np.random.default_rng(0)
        k = np.arange(NT)
        eta = np.arange(NE)[:, None]
        xi = np.arange(NX)[None, :]
        self.area = 1.0 + eta + 0.1 * xi + 0 * xi
        self.pattern = 1.0 + rng.random((NS, NE, NX))
        interior = (slice(None), slice(1, -1), slice(1, -1))
        # Per-record release rate, flux anomaly (per cell, native units)
        self.alk_rate = 1.5 + 0.5 * k
        self.dic_rate = -0.8 * self.alk_rate
        self.fg = 0.02 * (k + 1)
        # Per-window export (native), per side: (tracer, side) -> (NT - 1, m)
        self.flux = {
            (x, s): 0.1 * (1 + i + 2 * j) * rng.random((NT - 1, m)) * 1e3
            for j, x in enumerate(cb.TRACERS)
            for i, s in enumerate(self.sides)
        }
        area_i = self.area[1:-1, 1:-1]
        self.release = {
            "ALK": np.concatenate([[0], np.cumsum(self.alk_rate[1:] * L * NINT)]),
            "DIC": np.concatenate([[0], np.cumsum(self.dic_rate[1:] * L * NINT)]),
        }
        self.uptake = np.concatenate([[0], np.cumsum(self.fg[1:] * area_i.sum() * L)])
        self.export = {
            x: np.concatenate(
                [
                    np.zeros((1, len(self.sides))),
                    np.cumsum(
                        [
                            [self.flux[x, s][w].sum() for s in self.sides]
                            for w in range(NT - 1)
                        ],
                        axis=0,
                    ),
                ]
            )
            for x in cb.TRACERS
        }
        total = {x: self.export[x].sum(axis=1) for x in cb.TRACERS}
        self.inventory = {
            "ALK": 7.0 + self.release["ALK"] - total["ALK"],
            "DIC": 9.0 + self.release["DIC"] + self.uptake - total["DIC"],
        }
        p = (self.pattern[interior] * area_i).sum()
        alt = {x: 2.0 + rng.random((NT, NS, NE, NX)) for x in cb.TRACERS}
        data = {}
        for x in cb.TRACERS:
            anom = (self.inventory[x] / p)[:, None, None, None] * self.pattern
            hu = (h_units or UNITS_H)[x]
            data[f"h{x}"] = (DIMS4, alt[x] + anom, {"units": hu})
            data[f"h{x}_ALT_CO2"] = (DIMS4, alt[x], {"units": hu})
        ring = np.ones((NS, NE, NX))
        ring[interior] = 0
        for x, rate, base, alt_src in (
            ("ALK", self.alk_rate, 0.25, 0.25),
            ("DIC", self.dic_rate, -0.1, -0.1),
        ):
            su = "meq/s" if x == "ALK" else "mmol/s"
            alt_f = np.broadcast_to(alt_src * 0.5 + 0 * ring, (NT, NS, NE, NX)).copy()
            src = (
                alt_f
                + rate[:, None, None, None] * (1 - ring)
                + 0.3 * ring * np.sign(base)
            )
            alt_f = alt_f + 0.3 * ring * np.sign(base)
            data[f"{x}_source"] = (DIMS4, src, {"units": su})
            data[f"{x}_ALT_source"] = (DIMS4, alt_f, {"units": su})
        fg_alt = rng.random((NT, NE, NX))
        data["FG_CO2"] = (
            DIMS2,
            fg_alt + self.fg[:, None, None],
            {"units": "mmol/m^2/s"},
        )
        data["FG_ALT_CO2"] = (DIMS2, fg_alt, {"units": "mmol/m^2/s"})
        data["avg_begin_time"] = (("time",), L * (k - 1.0))
        data["avg_end_time"] = (("time",), L * k.astype(float))
        self.ds = xr.Dataset(data)
        self.grid = xr.Dataset(
            {
                "pm": (("eta_rho", "xi_rho"), np.ones((NE, NX))),
                "pn": (("eta_rho", "xi_rho"), 1.0 / self.area),
            }
        )
        # _uscl: m windows per _cdr window, starting at e_0 = 0 (one extra before it)
        j = np.arange(-m, (NT - 1) * m)
        ul = L / m
        b = {
            "avg_begin_time": (("time",), ul * j, {"units": "second"}),
            "avg_end_time": (("time",), ul * (j + 1), {"units": "second"}),
        }
        bd: dict = dict(b)
        for x in cb.TRACERS:
            for s in self.sides:
                n = SIDE_LEN[SIDE_DIMS[s]]
                f = self.flux[x, s].reshape(-1)  # per window after e_0
                val = np.zeros((j.size, NS, n))
                val[m:] = (f / (ul * NS * n))[:, None, None]
                val[:m] = 5.0  # a window before e_0 that must be ignored
                tu = (tracer_units or {}).get(
                    x, "meq/m^3" if x == "ALK" else "mmol/m^3"
                )
                bd[f"{x}_add_{s}"] = (
                    ("time", "s_rho", SIDE_DIMS[s]),
                    val,
                    {"units": f"{tu} * m3/s"},
                )
        self.boundary = xr.Dataset(bd)

    def run(self, **kwargs):
        kwargs.setdefault("boundary", self.boundary)
        return compute_cdr_metrics(self.ds, self.grid, **kwargs)


@pytest.fixture
def case():
    return Case()


def _mol(x):
    return np.asarray(x) * MILLI


def test_closure_and_values(case):
    out = case.run()
    for x in cb.TRACERS:
        scale = np.abs(case.inventory[x]).max() * MILLI
        np.testing.assert_allclose(out[cb.RESIDUAL[x]], 0, atol=1e-12 * scale)
        np.testing.assert_allclose(
            out[cb.INVENTORY[x]], _mol(case.inventory[x]), rtol=1e-12
        )
        np.testing.assert_allclose(
            out[cb.CUMULATIVE_RELEASE[x]], _mol(case.release[x]), rtol=1e-12
        )
        assert out[cb.INVENTORY[x]].attrs["units"] == "mol"
        assert out[cb.RESIDUAL_FRACTION[x]].attrs["units"] == "nondimensional"
    np.testing.assert_allclose(out[cb.CUMULATIVE_UPTAKE], _mol(case.uptake), rtol=1e-12)
    assert out[cb.CUMULATIVE_UPTAKE][0] == 0
    # A tampered export breaks the closure: the residual is sensitive to it.
    bad = Case()
    bad.boundary["ALK_add_south"] = bad.boundary["ALK_add_south"] * 2
    assert np.abs(bad.run()[cb.RESIDUAL["ALK"]]).max() > 1e-6 * scale


def test_residual_fraction_uses_alk_release_including_window_zero(case):
    out = case.run()
    bad = Case()
    bad.boundary["DIC_add_east"] = bad.boundary["DIC_add_east"] * 0
    res = bad.run()
    denom = _mol(np.cumsum(case.alk_rate * L * NINT))
    for x in cb.TRACERS:
        np.testing.assert_allclose(
            res[cb.RESIDUAL_FRACTION[x]], res[cb.RESIDUAL[x]] / denom, rtol=1e-12
        )
    assert out[cb.RESIDUAL_FRACTION["DIC"]].dims == ("time",)


def test_export_per_side_total_and_cumulative(case):
    out = case.run()
    assert list(out["boundary"].values) == list(cb.SIDES)
    for x in cb.TRACERS:
        cum = out[cb.CUMULATIVE_EXPORT[x]]
        per = out[cb.EXPORT[x]]
        assert cum.dims == ("time", "boundary")
        np.testing.assert_allclose(cum, _mol(case.export[x]), rtol=1e-12)
        assert (cum.isel(time=0) == 0).all()
        assert per.isel(time=0).isnull().all()
        np.testing.assert_allclose(
            per.isel(time=slice(1, None)), np.diff(_mol(case.export[x]), axis=0)
        )
        np.testing.assert_allclose(
            out[cb.CUMULATIVE_EXPORT_TOTAL[x]],
            _mol(case.export[x]).sum(axis=1),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            out[cb.EXPORT_TOTAL[x]].isel(time=slice(1, None)),
            np.diff(_mol(case.export[x]).sum(axis=1)),
        )
        assert np.isnan(out[cb.EXPORT_TOTAL[x]].isel(time=0))
        # Each _cdr window sums its two _uscl windows
        s0 = case.flux[x, "south"]
        np.testing.assert_allclose(
            per.sel(boundary="south").values[1:], _mol(s0.sum(axis=1))
        )


def test_missing_sides_are_dropped_in_order():
    case = Case(sides=("west", "north"))
    out = case.run()
    assert list(out["boundary"].values) == ["north", "west"]
    assert cb.EXPORT["ALK"] in out
    np.testing.assert_allclose(out[cb.RESIDUAL["ALK"]], 0, atol=1e-9)


def test_boundary_without_sides_or_half_a_side_raises(case):
    with pytest.raises(ValueError, match="no ALK_add"):
        case.run(boundary=case.boundary[["avg_begin_time", "avg_end_time"]])
    with pytest.raises(ValueError, match="only one of"):
        case.run(boundary=case.boundary.drop_vars("DIC_add_east"))
    with pytest.raises(ValueError, match="avg_begin_time"):
        case.run(boundary=case.boundary.drop_vars("avg_begin_time"))


def test_uscl_windows_must_align(case):
    b = case.boundary
    shifted = b.assign(
        avg_begin_time=b["avg_begin_time"] + 100, avg_end_time=b["avg_end_time"] + 100
    )
    with pytest.raises(ValueError, match="No _uscl window begins") as err:
        case.run(boundary=shifted)
    assert "whole multiple of the _uscl period" in str(err.value)

    gap = b.assign(
        avg_begin_time=b["avg_begin_time"].where(
            b["time"] != 3, b["avg_begin_time"] + 50
        )
    )
    with pytest.raises(ValueError, match="not contiguous"):
        case.run(boundary=gap)

    short = b.isel(time=slice(0, -1))
    with pytest.raises(ValueError, match="not _uscl window ends"):
        case.run(boundary=short)


def test_cdr_period_must_be_a_multiple_of_uscl_period():
    case = Case(m=2)
    b = case.boundary
    # _uscl period 2400 s: _cdr ends at 3600 s are not window ends
    j = np.arange(-2, 8)
    odd = b.assign(
        avg_begin_time=("time", 2400.0 * j[:]),
        avg_end_time=("time", 2400.0 * (j + 1)),
    )
    with pytest.raises(ValueError, match="not _uscl window ends"):
        case.run(boundary=odd)


def test_cdr_gap_raises(case):
    ds = case.ds.copy()
    ds["avg_begin_time"] = ds["avg_begin_time"].where(
        ds["time"] != 2, ds["avg_begin_time"] + 10
    )
    with pytest.raises(ValueError, match="_cdr windows are not contiguous"):
        compute_cdr_metrics(ds, case.grid, boundary=case.boundary)


def _as_timedelta(seconds):
    return (seconds * 1e9).astype("timedelta64[ns]")


def test_timedelta_times_equal_float_seconds(case):
    # Called directly: the efficiency metrics of compute_cdr_metrics need floats.
    area = 1 / (case.grid["pm"] * case.grid["pn"])
    interior = {"eta_rho": slice(1, -1), "xi_rho": slice(1, -1)}
    ref = cb.compute_cdr_budget(case.ds, area, interior, case.boundary)
    ds = case.ds.copy()
    b = case.boundary.copy()
    for d in (ds, b):
        for name in ("avg_begin_time", "avg_end_time"):
            d[name] = _as_timedelta(d[name])
    out = cb.compute_cdr_budget(ds, area, interior, b)
    assert out[cb.EXPORT["ALK"]].notnull().any()
    xr.testing.assert_allclose(out, ref)


def test_datetime_times_raise(case):
    ds = case.ds.copy()
    for name in ("avg_begin_time", "avg_end_time"):
        ds[name] = np.datetime64("2000-01-01", "ns") + _as_timedelta(ds[name])
    with pytest.raises(ValueError, match="decode_times=False"):
        compute_cdr_metrics(ds, case.grid, boundary=case.boundary)


@pytest.mark.parametrize(
    ("units", "factor"),
    [
        ("meters meq/m^3", 1e-3),
        ("meq/m^3 * m3/s", 1e-3),
        ("mmol/m^2/s", 1e-3),
        ("mMol m-3", 1e-3),
        ("µmol/m^3", 1e-6),
        ("umol", 1e-6),
        ("mol", 1.0),
        ("eq", 1.0),
    ],
)
def test_amount_parser_accepts(units, factor):
    assert cb._amount_to_mol(units, "v") == factor


@pytest.mark.parametrize("units", [None, "", "kg/m^3", "mmol meq", "mol mmol"])
def test_amount_parser_rejects(units):
    with pytest.raises(ValueError, match="'v'"):
        cb._amount_to_mol(units, "v")


def test_old_style_units_still_close():
    case = Case(h_units={"ALK": "mMol m-3", "DIC": "mMol m-3"})
    out = case.run()
    np.testing.assert_allclose(out[cb.RESIDUAL["DIC"]], 0, atol=1e-9)
    np.testing.assert_allclose(out[cb.INVENTORY["ALK"]], _mol(case.inventory["ALK"]))


def test_unreadable_units_name_the_variable(case):
    case.ds["hALK"].attrs["units"] = "kg"
    with pytest.raises(ValueError, match="hALK"):
        case.run()
    case = Case()
    case.boundary["DIC_add_west"].attrs["units"] = "mmol meq"
    with pytest.raises(ValueError, match="DIC_add_west"):
        case.run()


def test_anomaly_source_on_outer_ring_raises(case):
    case.ds["ALK_source"][:, :, 0, :] += 1.0
    with pytest.raises(ValueError, match="outer ring"):
        case.run()


def test_matched_ring_source_does_not_raise(case):
    # The fixture already has the same nonzero ring in source and ALT source.
    assert (case.ds["ALK_source"].isel(eta_rho=0) != 0).all()
    out = case.run()
    np.testing.assert_allclose(out[cb.RESIDUAL["ALK"]], 0, atol=1e-9)


def test_alt_source_is_subtracted(case):
    case.ds["ALK_source"] = case.ds["ALK_ALT_source"]
    case.ds["DIC_source"] = case.ds["DIC_ALT_source"]
    out = case.run()
    assert (out[cb.CUMULATIVE_RELEASE["ALK"]] == 0).all()
    assert out[cb.RESIDUAL_FRACTION["ALK"]].isnull().all()


@pytest.mark.parametrize("kind", ["boundary", "region_masks"])
def test_missing_budget_variables_raise_only_when_requested(case, kind):
    ds = case.ds.drop_vars(["hALK_ALT_CO2", "DIC_ALT_source"])
    extra = (
        {"boundary": case.boundary}
        if kind == "boundary"
        else {
            "region_masks": xr.Dataset(
                {"a": (("eta_rho", "xi_rho"), np.ones((NE, NX), bool))}
            )
        }
    )
    with pytest.raises(KeyError, match="hALK_ALT_CO2.*DIC_ALT_source"):
        compute_cdr_metrics(ds, case.grid, **extra)
    out = compute_cdr_metrics(ds, case.grid)
    assert not set(cb.BUDGET_VARS) & set(out.variables)


def test_negative_anomaly_share_value_and_warning(case, caplog):
    area_i = case.area[1:-1, 1:-1]
    ds = case.ds.copy(deep=True)
    # Make one interior cell negative at the last record
    ds["hALK"][NT - 1, 0, 2, 2] = ds["hALK_ALT_CO2"][NT - 1, 0, 2, 2] - 2e4
    with caplog.at_level(logging.WARNING):
        out = compute_cdr_metrics(ds, case.grid, boundary=case.boundary)
    anom = (ds["hALK"] - ds["hALK_ALT_CO2"]).values[:, :, 1:-1, 1:-1]
    weighted = anom * area_i
    inv = weighted.sum(axis=(1, 2, 3))
    neg = np.where(anom < 0, weighted, 0).sum(axis=(1, 2, 3))
    expected = np.where(inv > 0, -neg / inv, np.nan)
    np.testing.assert_allclose(out[cb.NEGATIVE_SHARE["ALK"]], expected)
    assert out[cb.NEGATIVE_SHARE["ALK"]][-1] > 0.01
    assert any(cb.NEGATIVE_SHARE["ALK"] in r.message for r in caplog.records)
    assert not any(cb.NEGATIVE_SHARE["DIC"] in r.message for r in caplog.records)
    # Positive everywhere: no negative part, no warning
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        clean = case.run()
    assert (clean[cb.NEGATIVE_SHARE["ALK"]] == 0).all()
    assert not caplog.records


def test_negative_share_nan_where_inventory_not_positive(case):
    ds = case.ds.copy(deep=True)
    ds["hDIC"][1] = ds["hDIC_ALT_CO2"][1] - 1.0
    out = compute_cdr_metrics(ds, case.grid, boundary=case.boundary)
    share = out[cb.NEGATIVE_SHARE["DIC"]]
    assert np.isnan(share[1])
    assert np.isfinite(share[0])


def _halves():
    left = np.zeros((NE, NX), bool)
    left[:, :4] = True
    return xr.Dataset(
        {"left": (("eta_rho", "xi_rho"), left), "right": (("eta_rho", "xi_rho"), ~left)}
    )


def test_regions_partition_the_domain(case):
    out = case.run(region_masks=_halves())
    assert list(out["region"].values) == ["left", "right"]
    for x in cb.TRACERS:
        np.testing.assert_allclose(
            out[cb.REGION_INVENTORY[x]].sum("region"), out[cb.INVENTORY[x]], rtol=1e-12
        )
        np.testing.assert_allclose(
            out[cb.REGION_RELEASE[x]].sum("region"),
            out[cb.CUMULATIVE_RELEASE[x]],
            rtol=1e-12,
        )
        assert out[cb.REGION_INVENTORY[x]].dims == ("time", "region")
    np.testing.assert_allclose(
        out[cb.REGION_UPTAKE].sum("region"), out[cb.CUMULATIVE_UPTAKE], rtol=1e-12
    )
    # Left region has fewer interior columns (xi 1..3 of 5) than the right (xi 4..5)
    ratio = (
        out[cb.REGION_RELEASE["ALK"]].sel(region="left")
        / out[cb.CUMULATIVE_RELEASE["ALK"]]
    )
    np.testing.assert_allclose(ratio[1:], 3 / 5)


def test_region_outflow_is_domain_export_for_whole_interior(case):
    whole = np.ones((NE, NX), bool)
    out = case.run(region_masks=xr.Dataset({"all": (("eta_rho", "xi_rho"), whole)}))
    for x in cb.TRACERS:
        np.testing.assert_allclose(
            out[cb.REGION_OUTFLOW[x]].sel(region="all"),
            out[cb.CUMULATIVE_EXPORT_TOTAL[x]],
            atol=1e-9,
        )


def test_regions_without_boundary(case):
    out = case.run(boundary=None, region_masks=_halves())
    assert cb.INVENTORY["ALK"] in out
    assert cb.CUMULATIVE_RELEASE["DIC"] in out
    assert cb.REGION_OUTFLOW["ALK"] in out
    assert cb.EXPORT["ALK"] not in out
    assert cb.RESIDUAL["ALK"] not in out
    assert "boundary" not in out.dims


def test_boundary_only_has_no_region_variables(case):
    out = case.run()
    assert "region" not in out.dims


@pytest.mark.parametrize(
    "mask",
    [
        np.full((NE, NX), 2, dtype=int),
        np.full((NE, NX), 0.5),
        np.ones((NE, NX - 1), bool),
    ],
)
def test_bad_masks_raise(case, mask):
    dims = ("eta_rho", "xi_rho")
    with pytest.raises(ValueError, match="Mask 'bad'"):
        case.run(region_masks=xr.Dataset({"bad": (dims, mask)}))


@pytest.mark.parametrize(
    "shape", [(NX, NE), (NE, NX)], ids=["transposed", "swapped_dim_names"]
)
def test_transposed_mask_raises(case, shape):
    with pytest.raises(ValueError, match="Mask 'bad'"):
        case.run(
            region_masks=xr.Dataset(
                {"bad": (("xi_rho", "eta_rho"), np.ones(shape, bool))}
            )
        )


def test_zero_release_gives_nan_fractions_and_finite_exports(case):
    case.ds["ALK_source"] = case.ds["ALK_ALT_source"]
    case.ds["DIC_source"] = case.ds["DIC_ALT_source"]
    out = case.run()
    for x in cb.TRACERS:
        assert out[cb.RESIDUAL_FRACTION[x]].isnull().all()
        assert np.isfinite(out[cb.CUMULATIVE_EXPORT[x]]).all()


def test_dask_backed_matches_numpy(case):
    ref = case.run(region_masks=_halves())
    case.ds = case.ds.chunk({"time": 1})
    out = case.run(region_masks=_halves())
    for name in cb.BUDGET_VARS:
        if name in ref:
            xr.testing.assert_allclose(out[name], ref[name])
            assert not hasattr(out[name].data, "dask")


def test_existing_outputs_unchanged_without_budget_inputs(case):
    base = compute_cdr_metrics(case.ds, case.grid)
    same = compute_cdr_metrics(case.ds, case.grid, boundary=None, region_masks=None)
    assert list(base.variables) == list(same.variables)
    assert not set(cb.BUDGET_VARS) & set(base.variables)
    xr.testing.assert_identical(base, same)
    with_budget = case.run(region_masks=_halves())
    for name in base.data_vars:
        xr.testing.assert_identical(base[name], with_budget[name])


def test_source_sign_error_comes_before_ring_error(case):
    # Both the sign check and the ring check would fail; the cheap sign check of
    # the metrics runs first, so the ring error is not what is reported.
    case.ds["ALK_source"] = case.ds["ALK_source"] - 1e3
    case.ds["ALK_ALT_source"][:, :, 0, :] += 1.0
    with pytest.raises(ValueError, match="'ALK_source' contains negative"):
        case.run()


def test_budget_errors_come_before_the_source_check(case):
    case.ds["ALK_source"] = case.ds["ALK_source"] - 1e3
    case.ds["hALK"].attrs["units"] = "kg"
    with pytest.raises(ValueError, match="hALK"):
        case.run()


def _counted(arr, counts, name):
    """A dask array of `arr` with one chunk per record, counting chunk loads."""

    def load(i):
        counts[name] += 1
        return arr[i]

    chunks = [
        da.from_delayed(dask.delayed(load)(i), arr.shape[1:], arr.dtype)
        for i in range(arr.shape[0])
    ]
    return da.stack(chunks)


def test_each_field_is_read_once_with_a_budget(case):
    counts = {}
    ds = case.ds.copy()
    fields = [v for v in ds.data_vars if ds[v].ndim >= 3]
    for v in fields:
        counts[v] = 0
        ds[v] = (ds[v].dims, _counted(ds[v].values, counts, v), ds[v].attrs)
    with dask.config.set(scheduler="synchronous"):
        compute_cdr_metrics(ds, case.grid, boundary=case.boundary)
    passes = {v: counts[v] / NT for v in fields}
    # _validate_source reads each source once, the metrics and budget share one pass.
    expected = {v: 1 for v in fields}
    expected["ALK_source"] = expected["DIC_source"] = 2
    assert passes == expected


def test_fill_and_nan_window_times_name_the_averaging_flag(case):
    fill = cb._NC_FILL_DOUBLE
    for bad in (fill, np.nan):
        ds = case.ds.copy()
        ds["avg_begin_time"] = ds["avg_begin_time"] * 0 + bad
        ds["avg_end_time"] = ds["avg_end_time"] * 0 + bad
        with pytest.raises(ValueError, match="wrt_cdr_avg = .true."):
            compute_cdr_metrics(ds, case.grid, boundary=case.boundary)
        b = case.boundary.copy()
        b["avg_begin_time"] = b["avg_begin_time"] * 0 + bad
        with pytest.raises(ValueError, match="boundary avg_begin_time holds fill"):
            case.run(boundary=b)


@pytest.mark.parametrize("dtype", [np.float32, np.int8, bool])
def test_numeric_masks_equal_bool_masks(case, dtype):
    ref = case.run(region_masks=_halves())
    masks = xr.Dataset({k: v.astype(dtype) for k, v in _halves().items()})
    out = case.run(region_masks=masks)
    xr.testing.assert_identical(out, ref)


@pytest.mark.parametrize("bad", [0.5, np.nan])
def test_non_binary_float_masks_raise(case, bad):
    mask = np.zeros((NE, NX))
    mask[0, 0] = bad
    with pytest.raises(ValueError, match="only 0 and 1"):
        case.run(region_masks=xr.Dataset({"m": (("eta_rho", "xi_rho"), mask)}))


def test_uscl_gap_outside_the_used_span_is_accepted(case):
    ref = case.run()
    b = case.boundary
    # The windows before the first _cdr end (the first two) get a gap.
    gap = b.assign(
        avg_begin_time=b["avg_begin_time"].where(
            b["time"] != 1, b["avg_begin_time"] - 50
        )
    )
    out = case.run(boundary=gap)
    xr.testing.assert_identical(out, ref)
    # A gap after the last used window is accepted too.
    tail = b.isel(time=[-1]).assign(
        avg_begin_time=b["avg_begin_time"].isel(time=[-1]) + L / case.m + 50,
        avg_end_time=b["avg_end_time"].isel(time=[-1]) + 2 * L / case.m + 50,
    )
    after = xr.concat([b, tail], dim="time")
    xr.testing.assert_identical(case.run(boundary=after), ref)
    # A gap inside the used span still raises.
    inside = b.assign(
        avg_begin_time=b["avg_begin_time"].where(
            b["time"] != 5, b["avg_begin_time"] + 50
        )
    )
    with pytest.raises(ValueError, match="window 5 begins"):
        case.run(boundary=inside)


def test_unsorted_uscl_records_give_the_same_export(case):
    ref = case.run()
    order = np.random.default_rng(3).permutation(case.boundary.sizes["time"])
    assert (order != np.arange(order.size)).any()
    out = case.run(boundary=case.boundary.isel(time=order))
    xr.testing.assert_identical(out, ref)


def _bad_inputs():
    """Named (ds, boundary, region_masks, extra) cases that fail before any read."""
    fill = cb._NC_FILL_DOUBLE
    cases = {}

    def make():
        return Case()

    c = make()
    c.ds["avg_begin_time"] = c.ds["avg_begin_time"] * 0 + fill
    c.ds["avg_end_time"] = c.ds["avg_end_time"] * 0 + fill
    cases["fill"] = c
    c = make()
    c.ds["avg_begin_time"] = c.ds["avg_begin_time"] * 0 + np.nan
    cases["nan"] = c
    c = make()
    c.boundary = c.boundary.assign(
        avg_begin_time=c.boundary["avg_begin_time"] + 100,
        avg_end_time=c.boundary["avg_end_time"] + 100,
    )
    cases["misaligned"] = c
    c = make()
    c.ds["hALK"].attrs["units"] = "kg"
    cases["units"] = c
    c = make()
    c.boundary["DIC_add_west"].attrs["units"] = "mmol meq"
    cases["boundary_units"] = c
    c = make()
    c.boundary["DIC_add_west"].attrs["units"] = 5
    cases["boundary_units_number"] = c
    c = make()
    c.ds = c.ds.drop_vars("hALK_ALT_CO2")
    cases["missing_variable"] = c
    c = make()
    c.grid = c.grid.drop_vars("pm")
    cases["missing_grid"] = c
    c = make()
    c.extra = {"source_role": "bogus"}
    cases["source_role"] = c
    for label, mask in (("half", 0.5), ("nan_mask", np.nan)):
        c = make()
        values = np.zeros((NE, NX))
        values[0, 0] = mask
        c.extra = {"region_masks": xr.Dataset({"m": (("eta_rho", "xi_rho"), values)})}
        cases[f"mask_{label}"] = c
    c = make()
    c.extra = {
        "region_masks": xr.Dataset(
            {"m": (("eta_rho", "xi_rho"), np.ones((NE, NX - 1), bool))}
        )
    }
    cases["mask_shape"] = c
    return cases


@pytest.mark.parametrize("name", list(_bad_inputs()))
def test_check_raises_what_compute_raises(name):
    case = _bad_inputs()[name]
    kwargs = {"boundary": case.boundary, **getattr(case, "extra", {})}
    with pytest.raises((ValueError, KeyError)) as expected:
        compute_cdr_metrics(case.ds, case.grid, **kwargs)
    with pytest.raises(type(expected.value)) as got:
        check_cdr_metrics_inputs(case.ds, case.grid, **kwargs)
    assert str(got.value) == str(expected.value)


def test_check_reads_no_3d_field_and_returns_none(case):
    counts = {}
    ds = case.ds.copy()
    fields = [v for v in ds.data_vars if ds[v].ndim >= 3]
    for v in fields:
        counts[v] = 0
        ds[v] = (ds[v].dims, _counted(ds[v].values, counts, v), ds[v].attrs)
    with dask.config.set(scheduler="synchronous"):
        result = check_cdr_metrics_inputs(
            ds, case.grid, boundary=case.boundary, region_masks=_halves()
        )
    assert result is None
    assert counts == dict.fromkeys(fields, 0)


def test_budget_validation_runs_once_in_compute(case, monkeypatch):
    calls = []
    real = cb._plan_budget
    monkeypatch.setattr(
        "roms_tools.analysis.cdr_analysis._plan_budget",
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    case.run()
    assert len(calls) == 1
