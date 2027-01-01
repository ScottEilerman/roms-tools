import numpy as np
import pytest
import xarray as xr

from roms_tools.regrid import (
    LateralRegridToROMS,
    VerticalRegrid,
    per_variable_mask_name,
    select_source_mask,
    select_source_mask_name,
    source_mask_name,
)
from roms_tools.tests.regrid_test_utils import (
    assert_targets_end_mapped,
    spy_on_regridder,
)

try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None

from roms_tools.regrid import LateralRegridFromROMS


# Lateral regridding
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_lateral_regrid_with_curvilinear_grid():
    """Test that LateralRegridFromROMS regrids data correctly from a curvilinear ROMS
    grid.
    """
    # Define ROMS curvilinear grid dimensions
    eta_rho, xi_rho = 10, 20

    # Create a mock ROMS grid with curvilinear coordinates
    lat_rho = np.linspace(-10, 10, eta_rho).reshape(-1, 1) * np.ones((1, xi_rho))
    lon_rho = np.linspace(120, 140, xi_rho).reshape(1, -1) * np.ones((eta_rho, 1))

    ds_in = xr.Dataset(
        {
            "temp": (("eta_rho", "xi_rho"), np.random.rand(eta_rho, xi_rho)),
        },
        coords={
            "lat": (("eta_rho", "xi_rho"), lat_rho),
            "lon": (("eta_rho", "xi_rho"), lon_rho),
        },
    )

    # Define target latitude and longitude coordinates
    target_coords = {
        "lat": np.linspace(-5, 5, 5),
        "lon": np.linspace(125, 135, 10),
    }

    # Instantiate the regridder
    regridder = LateralRegridFromROMS(ds_in, target_coords, method="bilinear")

    # Apply the regridding to the input data
    regridded_da = regridder.apply(ds_in["temp"])

    # Assertions to verify that the output is as expected
    assert isinstance(regridded_da, xr.DataArray)
    assert regridded_da.shape == (5, 10)
    assert np.allclose(regridded_da.coords["lat"], target_coords["lat"])
    assert np.allclose(regridded_da.coords["lon"], target_coords["lon"])


@pytest.mark.skipif(xesmf is not None, reason="xesmf has to be missing")
def test_lateral_regrid_import_error():
    """Test that LateralRegridFromROMS raises ImportError when xesmf is missing."""
    # Define mock ROMS curvilinear grid dimensions
    eta_rho, xi_rho = 10, 20

    # Create a mock ROMS grid with curvilinear coordinates
    lat_rho = np.linspace(-10, 10, eta_rho).reshape(-1, 1) * np.ones((1, xi_rho))
    lon_rho = np.linspace(120, 140, xi_rho).reshape(1, -1) * np.ones((eta_rho, 1))

    ds_in = xr.Dataset(
        {
            "temp": (("eta_rho", "xi_rho"), np.random.rand(eta_rho, xi_rho)),
        },
        coords={
            "lat": (("eta_rho", "xi_rho"), lat_rho),
            "lon": (("eta_rho", "xi_rho"), lon_rho),
        },
    )

    # Define target latitude and longitude coordinates
    target_coords = {
        "lat": np.linspace(-5, 5, 5),
        "lon": np.linspace(125, 135, 10),
    }

    # Check that ImportError is raised when xesmf is missing
    with pytest.raises(
        ImportError, match="xesmf is required for this regridding task.*"
    ):
        LateralRegridFromROMS(ds_in, target_coords, method="bilinear")


# Vertical regridding
@pytest.mark.parametrize(
    "source_depth_values, target_depth_values, temp_data",
    [
        ([5, 50, 100, 150], [130, 100, 70, 30, 10], [30, 25, 10, 2]),
        ([5, 50, 100, 150], [130, 100, 70, 30, 2], [30, 25, 10, 2]),
        ([5, 50, 100, 150], [200, 100, 70, 30, 10], [30, 25, 10, 2]),
        ([5, 50, 100, 150], [200, 100, 70, 30, 1], [30, 25, 10, 2]),
    ],
)
def test_vertical_regrid_from_depth_to_1d_roms(
    source_depth_values, target_depth_values, temp_data
):
    ds = xr.Dataset({"temp": (["depth"], temp_data)})
    vertical_regrid = VerticalRegrid(ds, source_dim="depth")

    source_depth_coords = xr.DataArray(source_depth_values, dims="depth")
    target_depth_coords = xr.DataArray(target_depth_values, dims="s_rho")

    # with masked edges
    regridded = vertical_regrid.apply(
        ds["temp"],
        source_depth_coords=source_depth_coords,
        target_depth_coords=target_depth_coords,
        mask_edges=True,
    )
    expected = np.interp(
        target_depth_values, source_depth_values, temp_data, left=np.nan, right=np.nan
    )
    assert np.allclose(expected, regridded.data, equal_nan=True)

    # without masked edges
    regridded = vertical_regrid.apply(
        ds["temp"],
        source_depth_coords=source_depth_coords,
        target_depth_coords=target_depth_coords,
        mask_edges=False,
    )
    expected = np.interp(target_depth_values, source_depth_values, temp_data)
    assert np.allclose(expected, regridded.data, equal_nan=True)


def test_vertical_regrid_from_depth_to_3d_roms():
    source_depth_values = np.array([5, 50, 100, 150])
    temp_data = np.array([30, 25, 10, 2])

    s_rho = 4
    eta = 2
    xi = 3

    # Source dataset: 1D in depth
    ds = xr.Dataset(
        {
            "temp": (["depth"], temp_data),
        }
    )
    vertical_regrid = VerticalRegrid(ds, source_dim="depth")

    source_depth_coords = xr.DataArray(
        source_depth_values,
        dims=["depth"],
    )

    # Spatially varying 3D target depths (s_rho, eta, xi)
    base_depths = np.array([130, 100, 70, 30])[:, None, None]
    perturbation = np.linspace(0, 10, eta * xi).reshape(eta, xi)
    target_depth_coords = xr.DataArray(
        base_depths + perturbation,
        dims=["s_rho", "eta", "xi"],
    )

    # Apply regridding
    regridded = vertical_regrid.apply(
        ds["temp"],
        source_depth_coords=source_depth_coords,
        target_depth_coords=target_depth_coords,
        mask_edges=True,
    )
    regridded = regridded.transpose("s_rho", "eta", "xi")

    # Expected: interp at each (eta, xi)
    expected = np.empty((s_rho, eta, xi))
    for j in range(eta):
        for i in range(xi):
            expected[:, j, i] = np.interp(
                target_depth_coords[:, j, i],
                source_depth_values,
                temp_data,
                left=np.nan,
                right=np.nan,
            )

    assert np.allclose(regridded.data, expected, equal_nan=True)


# Test VerticalRegrid
def test_vertical_regrid_2d_depths_different_vertical_levels():
    """
    Vertical regridding with 2D (eta, xi) depth coordinates where
    source and target have different numbers of vertical levels.
    """
    # --- dimensions ---
    time = xr.DataArray(
        np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[ns]"),
        dims="time",
    )

    s_rho_src = xr.DataArray(np.arange(6), dims="s_rho")  # source: 6 levels
    s_rho_tgt = xr.DataArray(np.arange(10), dims="s_rho")  # target: 10 levels

    eta = xr.DataArray(np.arange(3), dims="eta")
    xi = xr.DataArray(np.arange(4), dims="xi")

    # --- source depth coords: 2D + s_rho ---
    base_depth = -(100 + 10 * eta.values[:, None] + 5 * xi.values[None, :])

    source_depth = xr.DataArray(
        base_depth,
        dims=("eta", "xi"),
        coords={"eta": eta, "xi": xi},
    ).expand_dims(time=time, s_rho=s_rho_src)

    source_depth = source_depth + 20 * s_rho_src

    # --- target depth coords: 2D + different s_rho ---
    target_depth = xr.DataArray(
        base_depth,
        dims=("eta", "xi"),
        coords={"eta": eta, "xi": xi},
    ).expand_dims(s_rho=s_rho_tgt)

    target_depth = target_depth + 20 * s_rho_tgt

    # --- synthetic temperature field: varies linearly with depth ---
    temp_data = xr.DataArray(
        np.broadcast_to(
            s_rho_src.values[None, :, None, None] * 2.0,
            (len(time), len(s_rho_src), len(eta), len(xi)),
        ),
        dims=("time", "s_rho", "eta", "xi"),
        coords={
            "time": time,
            "s_rho": s_rho_src,
            "eta": eta,
            "xi": xi,
        },
        name="temp",
    )

    ds = xr.Dataset(
        {
            "temp": temp_data,
        },
        coords={
            "time": time,
            "s_rho": s_rho_src,
            "eta": eta,
            "xi": xi,
        },
    )

    # --- regrid ---
    regridder = VerticalRegrid(ds, source_dim="s_rho")
    out = regridder.apply(
        temp_data,
        source_depth_coords=source_depth,
        target_depth_coords=target_depth,
    )

    # --- assertions ---
    assert isinstance(out, xr.DataArray)

    # vertical dimension changed to target resolution
    assert out.sizes["s_rho"] == s_rho_tgt.size

    # horizontal + time preserved
    assert out.sizes["time"] == time.size
    assert out.sizes["eta"] == eta.size
    assert out.sizes["xi"] == xi.size

    # output contains finite values
    assert np.isfinite(out).any()

    # interpolation stays within source bounds
    assert out.min() >= temp_data.min()
    assert out.max() <= temp_data.max()


def test_vertical_regrid_mask_edges():
    """Values outside source depth range should be masked when mask_edges=True."""
    s_rho = xr.DataArray(np.linspace(-1, 0, 5), dims="s_rho")
    source_depth = xr.DataArray([-100, -75, -50, -25, 0], dims="s_rho")

    target_depth = xr.DataArray([-200, -50, 10], dims="s_rho")

    data = xr.DataArray(
        source_depth.values,
        dims="s_rho",
        coords={"s_rho": s_rho},
    )

    ds = xr.Dataset(
        {"data": data, "depth": source_depth},
        coords={"s_rho": s_rho},
    )

    regridder = VerticalRegrid(ds, source_dim="s_rho")
    out = regridder.apply(data, source_depth, target_depth, mask_edges=True)

    assert np.isnan(out[0])
    assert np.isnan(out[-1])
    assert not np.isnan(out[1])


# Source mask selection
def _masked_source(*mask_names):
    """A source with a tracer ``silicate``, a ``u`` and the named 1 x 2 masks."""
    ds = xr.Dataset(
        {"silicate": (("y", "x"), np.ones((1, 2))), "u": (("y", "x"), np.ones((1, 2)))}
    )
    for name in mask_names:
        ds[name] = (("y", "x"), np.array([[1, 0]]))
    return ds


@pytest.mark.parametrize(
    ("masks", "var_name", "is_vector", "expected"),
    [
        (("mask", "mask_vel", "mask_silicate"), "silicate", False, "mask_silicate"),
        # The variable's own mask wins over mask_vel, even for a vector.
        (("mask", "mask_vel", "mask_silicate"), "silicate", True, "mask_silicate"),
        (("mask", "mask_vel", "mask_silicate"), "u", True, "mask_vel"),
        (("mask", "mask_vel"), "u", False, "mask"),
        (("mask",), "u", True, "mask"),
        (("mask", "mask_vel"), None, True, "mask_vel"),
        (("mask", "mask_vel"), None, False, "mask"),
        ((), "silicate", False, None),
        ((), "u", True, None),
        # A mask of a variable that is not in the source is not that variable's.
        (("mask", "mask_oxygen"), "silicate", False, "mask"),
    ],
)
def test_source_mask_name_precedence(masks, var_name, is_vector, expected):
    ds = _masked_source(*masks)
    assert source_mask_name(ds, var_name, is_vector=is_vector) == expected


def test_per_variable_mask_name():
    assert per_variable_mask_name("silicate") == "mask_silicate"


def test_select_source_mask_picks_a_shared_mask_only_on_the_masked_path():
    ds = _masked_source("mask", "mask_vel", "mask_silicate")
    kwargs = {"use_xesmf": True, "prefill": None}
    assert select_source_mask(ds, is_vector=False, **kwargs).name == "mask"
    assert select_source_mask(ds, is_vector=True, **kwargs).name == "mask_vel"
    # A prefilled source, or the scipy path, uses no mask at all.
    assert (
        select_source_mask(
            ds, is_vector=False, use_xesmf=True, prefill="2d_lateral_fill"
        )
        is None
    )
    assert (
        select_source_mask(ds, is_vector=False, use_xesmf=False, prefill=None) is None
    )
    # No mask in the source: nothing to select.
    assert select_source_mask(_masked_source(), is_vector=False, **kwargs) is None


def test_select_source_mask_name_applies_the_guard_once():
    ds = _masked_source("mask", "mask_vel", "mask_silicate")
    kwargs = {"is_vector": False, "var_name": "silicate"}
    assert (
        select_source_mask_name(ds, use_xesmf=True, prefill=None, **kwargs)
        == "mask_silicate"
    )
    assert (
        select_source_mask_name(ds, is_vector=True, use_xesmf=True, prefill=None)
        == "mask_vel"
    )
    # A prefilled source, or the scipy path, uses no mask at all.
    assert (
        select_source_mask_name(ds, use_xesmf=True, prefill="2d_lateral_fill", **kwargs)
        is None
    )
    assert select_source_mask_name(ds, use_xesmf=False, prefill=None, **kwargs) is None
    # No mask in the source: nothing to select.
    assert (
        select_source_mask_name(
            _masked_source(), use_xesmf=True, prefill=None, **kwargs
        )
        is None
    )


# Extrapolating regridders
requires_xesmf = pytest.mark.skipif(xesmf is None, reason="xesmf required")

EXTRAP = ["inverse_dist", "nearest_s2d"]


def _source(masked=True):
    """A 1 degree source, valid west of 8E when masked."""
    lat, lon = np.arange(15.0), np.arange(20.0)
    ds = xr.Dataset(coords={"lat": lat, "lon": lon})
    if masked:
        ds["mask"] = (("lat", "lon"), np.tile(lon < 8, (lat.size, 1)).astype("int32"))
    return ds


def _line_regridder(extrap_method="inverse_dist"):
    """Regrid onto a boundary line that starts on valid source and ends on masked."""
    source = _source()
    line = np.linspace(3.3, 16.7, 4)
    target = {
        "lat": xr.DataArray(np.full(4, 7.4), dims="xi_rho"),
        "lon": xr.DataArray(line, dims="xi_rho"),
    }
    return LateralRegridToROMS(
        target,
        {"latitude": "lat", "longitude": "lon"},
        source_ds=source,
        use_xesmf=True,
        source_mask=source["mask"],
        extrap_method=extrap_method,
    ).regridder


def _dense(regridder):
    return np.asarray(regridder.weights.data.todense())


@requires_xesmf
@pytest.mark.parametrize("extrap_method", EXTRAP)
def test_extrapolation_target_ends_with_a_mapped_row(monkeypatch, extrap_method):
    real, calls = spy_on_regridder(monkeypatch)
    regridder = _line_regridder(extrap_method)

    assert_targets_end_mapped(real, calls)
    assert regridder.shape_out == (1, 4)


@requires_xesmf
def test_repeated_builds_leave_no_target_point_without_weights():
    for build in range(200):
        assert not np.isnan(_dense(_line_regridder())).any(), f"build {build}"


def _target(kind):
    """Target points inside and outside the source, and on masked source."""
    if kind == "rectilinear":
        # The source's own nodes: points on the edges that cells share.
        return xr.Dataset(coords={"lat": np.arange(15.0), "lon": np.arange(20.0)})
    lon, lat = np.meshgrid(np.linspace(-1.3, 22.1, 9), np.linspace(2.2, 12.6, 5))
    lat = lat + 0.07 * lon
    if kind == "line":
        lon, lat = lon[:1], lat[:1]
    return xr.Dataset({"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)})


def _curvilinear_source():
    source = _source()
    lon, lat = np.meshgrid(source.lon.values, source.lat.values)
    return xr.Dataset(
        {
            "lat": (("j", "i"), lat + 0.1 * lon),
            "lon": (("j", "i"), lon - 0.1 * lat),
            "mask": (("j", "i"), source.mask.values),
        }
    )


@requires_xesmf
@pytest.mark.parametrize("extrap_method", EXTRAP)
@pytest.mark.parametrize("target_kind", ["line", "curvilinear", "rectilinear"])
@pytest.mark.parametrize("source_kind", ["masked", "unmasked", "curvilinear"])
def test_extra_row_does_not_change_the_weights(source_kind, target_kind, extrap_method):
    from roms_tools.regrid import _build_bilinear_regridder

    if source_kind == "curvilinear":
        source = _curvilinear_source()
    else:
        source = _source(masked=source_kind == "masked")
    target = _target(target_kind)

    # The plain build can itself lose a point; take one that is complete.
    for _ in range(50):
        plain = xesmf.Regridder(
            source,
            target,
            method="bilinear",
            unmapped_to_nan=True,
            extrap_method=extrap_method,
        )
        if not np.isnan(_dense(plain)).any():
            break
    built = _build_bilinear_regridder(source, target, extrap_method)

    assert not np.isnan(_dense(plain)).any()
    assert built.shape_out == plain.shape_out
    assert built.out_horiz_dims == plain.out_horiz_dims
    np.testing.assert_array_equal(_dense(built), _dense(plain))


@requires_xesmf
def test_extrapolation_kwargs_reach_the_weights():
    from roms_tools.regrid import _build_bilinear_regridder

    source, target = _source(), _target("curvilinear")
    for _ in range(50):
        plain = xesmf.Regridder(
            source,
            target,
            method="bilinear",
            unmapped_to_nan=True,
            extrap_method="inverse_dist",
            extrap_num_src_pnts=3,
            extrap_dist_exponent=1.0,
        )
        if not np.isnan(_dense(plain)).any():
            break
    built = _build_bilinear_regridder(
        source, target, "inverse_dist", {"num_src_pnts": 3, "dist_exponent": 1.0}
    )
    default = _build_bilinear_regridder(source, target, "inverse_dist")

    np.testing.assert_array_equal(_dense(built), _dense(plain))
    assert not np.array_equal(_dense(built), _dense(default))


def _fake_regridder(monkeypatch):
    """Stand in for ``xe.Regridder``: released xESMF rejects ``creep_fill``."""
    calls = []

    def fake(ds_in, ds_out, **kwargs):
        calls.append((ds_in, ds_out, kwargs))

    monkeypatch.setattr(xesmf, "Regridder", fake)
    return calls


@requires_xesmf
@pytest.mark.parametrize("extrap_method", [None, "creep_fill"])
def test_no_extra_row_without_a_point_list(monkeypatch, extrap_method):
    from roms_tools.regrid import _build_bilinear_regridder

    calls = _fake_regridder(monkeypatch)
    target = _target("curvilinear")
    _build_bilinear_regridder(_source(), target, extrap_method)

    ((_, ds_out, kwargs),) = calls
    assert ds_out is target
    assert "weights" not in kwargs
    assert kwargs["extrap_method"] == extrap_method


@requires_xesmf
def test_no_valid_source_cell_builds_directly(monkeypatch):
    from roms_tools.regrid import _build_bilinear_regridder

    source = _source()
    # Valid points, but no cell with four valid corners.
    source["mask"] = source["mask"] * 0
    source["mask"][::2, :] = 1
    target = _target("line")
    _, calls = spy_on_regridder(monkeypatch)
    _build_bilinear_regridder(source, target, "nearest_s2d")

    ((_, ds_out, kwargs),) = calls
    assert ds_out is target
    assert "weights" not in kwargs


@pytest.mark.parametrize(
    ("lat", "lon", "expected"),
    [
        ([0.0, 1.0], [10.0, 11.0], (0.5, 10.5)),
        # The cell across the 0/360 line, then across -180/180, is passed over.
        ([0.0, 1.0], [359.0, 0.0, 1.0], (0.5, 0.5)),
        ([0.0, 1.0], [179.0, -180.0, -179.0], (0.5, -179.5)),
        # So is a cell that touches a pole.
        ([90.0, 89.0, 88.0], [10.0, 11.0], (88.5, 10.5)),
        # A NaN coordinate.
        ([0.0, 1.0], [np.nan, 11.0, 12.0], (0.5, 11.5)),
        # No cell at all.
        ([0.0], [10.0, 11.0], None),
        ([0.0, 1.0], [10.0], None),
        ([], [], None),
    ],
)
def test_mapped_anchor_point(lat, lon, expected):
    from roms_tools.regrid import _mapped_anchor_point

    ds = xr.Dataset(coords={"lat": np.array(lat), "lon": np.array(lon)})
    anchor = _mapped_anchor_point(ds)
    if expected is None:
        assert anchor is None
    else:
        # the center on the sphere is not quite the mean latitude
        assert anchor == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize(
    ("invalid", "expected_lon"),
    [((0, 0), 11.5), ((1, 0), 11.5), ((0, 1), 12.5), ((1, 1), 12.5)],
)
def test_mapped_anchor_point_is_in_a_cell_with_four_valid_corners(
    invalid, expected_lon
):
    from roms_tools.regrid import _mapped_anchor_point

    mask = np.ones((2, 4))
    mask[invalid] = 0
    ds = xr.Dataset(
        {"mask": (("lon", "lat"), mask.T)},  # stored transposed
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0, 12.0, 13.0]},
    )
    assert _mapped_anchor_point(ds) == pytest.approx((0.5, expected_lon), abs=0.01)
    ds["mask"] = ds["mask"] * 0
    assert _mapped_anchor_point(ds) is None


@requires_xesmf
@pytest.mark.parametrize("south", [-60.1, 0.0, 60.0])
@pytest.mark.parametrize("width", [1.0, 10.0])
def test_esmf_maps_the_anchor_point(south, width):
    """Great circles bulge poleward: the mean latitude of a wide cell can be outside."""
    from roms_tools.regrid import _mapped_anchor_point

    source = xr.Dataset(
        coords={"lat": south + 0.1 * np.arange(2), "lon": width * np.arange(2)}
    )
    lat, lon = _mapped_anchor_point(source)
    point = xr.Dataset({"lat": (("y", "x"), [[lat]]), "lon": (("y", "x"), [[lon]])})

    plain = xesmf.Regridder(source, point, method="bilinear", unmapped_to_nan=True)

    assert _dense(plain).sum() == pytest.approx(1)


def _without_extrapolation(monkeypatch):
    """Make ``xe.Regridder`` lose every point that it should extrapolate."""
    real = xesmf.Regridder

    def losing(ds_in, ds_out, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith("extrap")}
        return real(ds_in, ds_out, **kwargs)

    monkeypatch.setattr(xesmf, "Regridder", losing)


@requires_xesmf
@pytest.mark.parametrize("rows", ["all", "every-other"])
def test_lost_points_are_warned_of(monkeypatch, caplog, rows):
    from roms_tools.regrid import _build_bilinear_regridder

    source = _source()
    lost = 7
    if rows == "every-other":
        # Valid points, but no cell with four valid corners.
        source["mask"][1::2, :] = 0
        lost = 9
    _without_extrapolation(monkeypatch)

    with caplog.at_level("WARNING"):
        _build_bilinear_regridder(source, _target("line"), "inverse_dist")

    assert f"{lost} of 9 target points got no" in caplog.text


@requires_xesmf
@pytest.mark.parametrize(
    ("valid", "extrap_method"), [(1, "inverse_dist"), (0, "inverse_dist"), (1, None)]
)
def test_no_warning_if_no_point_is_lost(caplog, valid, extrap_method):
    """Nor if the source has no valid point, or no extrapolation was asked for."""
    from roms_tools.regrid import _build_bilinear_regridder

    source = _source()
    source["mask"] = source["mask"] * valid

    with caplog.at_level("WARNING"):
        _build_bilinear_regridder(source, _target("line"), extrap_method)

    assert "target points got no" not in caplog.text
