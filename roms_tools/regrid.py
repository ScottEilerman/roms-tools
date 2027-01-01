import logging
import warnings

import numpy as np
import xarray as xr
import xgcm

from roms_tools.processing_methods import ExtrapMethod


def _xesmf_extrap_kwargs(method: str | None, kwargs: dict | None) -> dict:
    """Map friendly extrapolation kwargs to ``xe.Regridder`` ``extrap_*`` kwargs.

    Both the destination-side extrapolation in :class:`LateralRegridToROMS` and
    the source-on-source fill in ``LatLonDataset.apply_xesmf_source_fill`` accept the
    same user-facing keys; this centralizes the translation to xESMF's
    ``extrap_num_levels`` / ``extrap_num_src_pnts`` / ``extrap_dist_exponent``.

    The set of keys each method accepts comes from the single-source-of-truth
    registry (``METHOD_META``); each user-facing key ``k`` maps to ``extrap_<k>``.

    Parameters
    ----------
    method : str or None
        The xESMF extrapolation method (``"inverse_dist"``, ``"nearest_s2d"``,
        ``"creep_fill"``). ``None`` (or any method with no tunable kwargs) returns
        an empty mapping.
    kwargs : dict or None
        User-facing kwargs: ``num_levels`` (creep_fill), ``num_src_pnts`` /
        ``dist_exponent`` (inverse_dist). ``None``/missing values are skipped so
        xESMF defaults apply.

    Returns
    -------
    dict
        Keyword arguments to splat into ``xe.Regridder(...)``.
    """
    from roms_tools.processing_methods import METHOD_META

    if not method:
        return {}
    kwargs = kwargs or {}
    spec = METHOD_META.get(method)
    allowed_keys = spec.allowed_kwargs if spec is not None else frozenset()
    out: dict = {}
    for key in allowed_keys:
        value = kwargs.get(key)
        if value is not None:
            out[f"extrap_{key}"] = value
    return out


def _mapped_anchor_point(ds_in: xr.Dataset) -> tuple[float, float] | None:
    """Return a point that bilinear regridding from ``ds_in`` is sure to map.

    This is the center of the first source cell whose four corners are all valid
    (nonzero ``"mask"``, or any corner if there is no mask). It is the center on the
    sphere: ESMF's cells have great circles for sides, and the mean latitude and
    longitude of a wide, flat cell can lie outside them. Cells that cross the 0/360
    or -180/180 line, or touch a pole, are passed over.

    Parameters
    ----------
    ds_in : xarray.Dataset
        Source grid as given to ``xe.Regridder``: ``"lat"`` and ``"lon"`` (1D
        axes or 2D curvilinear) and optionally ``"mask"``.

    Returns
    -------
    tuple of float or None
        ``(lat, lon)`` of the point, or ``None`` if no source cell qualifies.
    """
    lat = np.asarray(ds_in["lat"])
    lon = np.asarray(ds_in["lon"])
    rectilinear = lat.ndim == 1
    shape = (lat.size, lon.size) if rectilinear else lat.shape

    mask = None
    if "mask" in ds_in:
        dims = (
            (ds_in["lat"].dims[0], ds_in["lon"].dims[0])
            if rectilinear
            else ds_in["lat"].dims
        )
        mask = np.asarray(ds_in["mask"].transpose(*dims))

    # One row of cells at a time, so that no array of the source's size is built.
    for j in range(shape[0] - 1):
        valid = (
            np.ones((2, shape[1]), dtype=bool) if mask is None else mask[j : j + 2] != 0
        )
        cells = valid[0, :-1] & valid[0, 1:] & valid[1, :-1] & valid[1, 1:]
        for i in np.flatnonzero(cells):
            if rectilinear:
                corner_lon, corner_lat = np.meshgrid(lon[i : i + 2], lat[j : j + 2])
            else:
                corner_lat = lat[j : j + 2, i : i + 2]
                corner_lon = lon[j : j + 2, i : i + 2]
            # A NaN coordinate fails both comparisons.
            if np.ptp(corner_lon) < 180 and np.abs(corner_lat).max() < 90:
                return _center_on_sphere(corner_lat, corner_lon)
    return None


def _center_on_sphere(lat: np.ndarray, lon: np.ndarray) -> tuple[float, float]:
    """Return ``(lat, lon)`` in degrees of the mean direction of some nearby points."""
    west = float(lon.min())
    phi, lam = np.deg2rad(lat), np.deg2rad(lon - west)
    x = (np.cos(phi) * np.cos(lam)).mean()
    y = (np.cos(phi) * np.sin(lam)).mean()
    z = np.sin(phi).mean()
    return (
        float(np.rad2deg(np.arctan2(z, np.hypot(x, y)))),
        west + float(np.rad2deg(np.arctan2(y, x))),
    )


def _warn_of_lost_points(regridder) -> None:
    """Warn if target points of an extrapolating regridder got no weight."""
    weights = regridder.weights.data
    lost = np.unique(weights.coords[0][np.isnan(weights.data)]).size
    if lost:
        logging.warning(
            f"{lost} of {weights.shape[0]} target points got no regridding weight, "
            "although they should be extrapolated, and come out as NaN. This is usually "
            "a defect in ESMF that comes and goes: build again. If the same points are "
            "lost each time, check their coordinates."
        )


def _build_bilinear_regridder(
    ds_in: xr.Dataset,
    ds_out: xr.Dataset,
    extrap_method: str | None,
    extrap_kwargs: dict | None = None,
):
    """Build a bilinear ``xe.Regridder`` and keep ESMF from losing target points.

    ESMF (``_create_pointlist_of_points_not_in_wmat`` in ``ESMCI_Extrap.C``,
    versions 8.1.1 to 8.9.1 at least) reads past the end of its sorted map of
    weights for target points that follow the last mapped one. Now and then such
    a point is then left without a weight, and comes out as NaN. So for
    ``inverse_dist`` and ``nearest_s2d`` the weights are computed on the target
    plus one last row of points that are sure to be mapped, and that row's
    weights are dropped. This can be removed once ESMF is fixed.

    ``creep_fill`` does not use that list of points, and the extra row would
    change its result, so it is built directly, as is ``None``.

    Parameters
    ----------
    ds_in : xarray.Dataset
        Source grid: ``"lat"``, ``"lon"`` and optionally ``"mask"``.
    ds_out : xarray.Dataset
        Target grid: ``"lat"`` and ``"lon"``, both 1D (rectilinear axes) or both
        2D with the same dimensions.
    extrap_method : str or None
        xESMF extrapolation method.
    extrap_kwargs : dict, optional
        User-facing kwargs of the method, see :func:`_xesmf_extrap_kwargs`.

    Returns
    -------
    xesmf.Regridder
        A regridder from ``ds_in`` to ``ds_out``. If no source cell has four
        valid corners, there is no point to anchor the extra row on and the
        regridder is built directly. The defect above can then still occur, and a
        warning says so when it does.
    """
    import xesmf as xe

    kwargs = dict(
        method="bilinear",
        extrap_method=extrap_method,
        **_xesmf_extrap_kwargs(extrap_method, extrap_kwargs),
    )
    extrapolates = extrap_method in (
        ExtrapMethod.inverse_dist,
        ExtrapMethod.nearest_s2d,
    )
    anchor = _mapped_anchor_point(ds_in) if extrapolates else None

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="xesmf")
        if anchor is None:
            regridder = xe.Regridder(ds_in, ds_out, unmapped_to_nan=True, **kwargs)
        else:
            lat = np.asarray(ds_out["lat"])
            lon = np.asarray(ds_out["lon"])
            if lat.ndim == 1:
                lon, lat = np.meshgrid(lon, lat)
            else:
                lon = np.asarray(ds_out["lon"].transpose(*ds_out["lat"].dims))
            row = np.ones((1, lat.shape[1]))
            ds_extended = xr.Dataset(
                {
                    "lat": (("y", "x"), np.concatenate([lat, anchor[0] * row])),
                    "lon": (("y", "x"), np.concatenate([lon, anchor[1] * row])),
                }
            )
            weights = xe.Regridder(
                ds_in, ds_extended, unmapped_to_nan=False, **kwargs
            ).weights.data

            # The extra row comes last, so the target's own points keep their numbers.
            keep = weights.coords[0] < lat.size
            regridder = xe.Regridder(
                ds_in,
                ds_out,
                unmapped_to_nan=True,
                weights={
                    "row_dst": weights.coords[0][keep] + 1,
                    "col_src": weights.coords[1][keep] + 1,
                    "weights": weights.data[keep],
                },
                **kwargs,
            )

    # A source without a valid point has nothing to extrapolate from.
    if extrapolates and ("mask" not in ds_in or bool((ds_in["mask"] != 0).any())):
        _warn_of_lost_points(regridder)
    return regridder


class LateralRegridToROMS:
    """Handles lateral regridding of data onto a ROMS grid.

    Two modes are supported:

    * **scipy interpolation (default, ``use_xesmf=False``):** uses
      :meth:`xarray.DataArray.interp` with the requested ``method``. This is the
      historical behavior and requires no optional dependencies. The caller is
      responsible for filling NaNs in the source beforehand (otherwise NaNs
      propagate into the regridded field).
    * **xESMF bilinear (``use_xesmf=True``):** uses ``xesmf`` bilinear
      interpolation with an ``extrap_method`` (default ``"inverse_dist"``) to
      fill targets whose source neighbors are all masked/out of range, producing
      NaN-free output without any separate fill step. When a ``source_mask`` is
      supplied (for
      sources that still contain land NaNs, e.g. GLORYS), it is applied as
      ``mask_in`` so the bilinear weights are renormalized over only the valid
      ocean cells; when omitted (for already NaN-free sources), plain bilinear
      is used. Requires ``xesmf`` (install ``roms-tools`` via conda).
    """

    def __init__(
        self,
        target_coords,
        source_dim_names,
        source_ds=None,
        use_xesmf=False,
        source_mask=None,
        extrap_method="inverse_dist",
        extrap_kwargs=None,
    ):
        """Initialize the regridder.

        Parameters
        ----------
        target_coords : dict
            Dictionary containing 'lon' and 'lat' as xarray.DataArrays representing
            the longitude and latitude values of the target grid.
        source_dim_names : dict
            Dictionary specifying names for the latitude and longitude dimensions,
            typically using keys "latitude" and "longitude".
        source_ds : xarray.Dataset, optional
            The source dataset. Required when ``use_xesmf=True`` (used for the
            source latitude/longitude coordinates).
        use_xesmf : bool, optional
            If True, use xESMF masked bilinear regridding with nearest-neighbor
            extrapolation. If False (default), use scipy interpolation via
            :meth:`xarray.DataArray.interp`.
        source_mask : xarray.DataArray, optional
            A 2D source ocean mask (1 = valid/ocean, 0 = masked/land) with the
            source latitude/longitude dimensions, used as ``mask_in`` in the
            xESMF path so bilinear weights are renormalized over valid ocean
            cells. Pass the field-appropriate mask (e.g. ``ds["mask"]`` for
            tracers, ``ds["mask_vel"]`` for velocities) for sources that still
            contain land NaNs. When omitted, plain (unmasked) bilinear is used —
            appropriate for sources that are already NaN-free (e.g. a source
            laterally filled during preprocessing).
        extrap_method : str, optional
            xESMF extrapolation method used to fill target points whose source
            neighbors are all masked/out of range, guaranteeing NaN-free output.
            Options are ``"inverse_dist"`` (default; inverse-distance-weighted
            average of the nearest source points, giving smoothly varying values)
            and ``"nearest_s2d"`` (single nearest source point). Only used in the
            xESMF path. Pass ``None`` to disable extrapolation (plain bilinear),
            e.g. when the source has already been pre-filled and is NaN-free.
        extrap_kwargs : dict, optional
            Method-specific tuning for ``extrap_method``: ``num_src_pnts`` /
            ``dist_exponent`` for ``"inverse_dist"``, ``num_levels`` for
            ``"creep_fill"``. Translated to xESMF's ``extrap_*`` kwargs via
            :func:`_xesmf_extrap_kwargs`. Only used in the xESMF path.

        Raises
        ------
        ImportError
            If ``use_xesmf=True`` but xESMF is not installed.
        ValueError
            If ``use_xesmf=True`` but ``source_ds`` is not provided.
        """
        self.use_xesmf = use_xesmf

        if not use_xesmf:
            # Backward-compatible scipy interpolation path.
            self.coords = {
                source_dim_names["latitude"]: target_coords["lat"],
                source_dim_names["longitude"]: target_coords["lon"],
            }
            return

        if source_ds is None:
            raise ValueError(
                "source_ds must be provided when use_xesmf=True (needed for the "
                "source latitude/longitude coordinates)."
            )
        try:
            import xesmf  # noqa: F401
        except ImportError:
            raise ImportError(
                "xesmf is required for masked regridding. Please install `roms-tools` via conda, which includes xesmf."
            )

        lat_name = source_dim_names["latitude"]
        lon_name = source_dim_names["longitude"]
        source_lat = np.asarray(source_ds[lat_name].values)
        source_lon = np.asarray(source_ds[lon_name].values)

        # Build the source grid on the source's own horizontal dim names (rather than
        # generic "lat"/"lon") so xESMF records them as ``in_horiz_dims`` and matches
        # input DataArrays by name instead of by position. This lets fields whose
        # horizontal dims are not last (e.g. climatology sources ordered
        # ``(lat, lon, time)``) regrid correctly without a manual transpose.
        ds_in = xr.Dataset(
            {
                "lat": xr.DataArray(source_lat, dims=lat_name),
                "lon": xr.DataArray(source_lon, dims=lon_name),
            }
        )

        # xESMF reads masking from a variable named "mask" in the input dataset
        # (1 = valid, 0 = masked); masked cells are excluded and the bilinear
        # weights are renormalized over the remaining valid cells. We add it only
        # when the caller supplies a ``source_mask`` (sources that still contain
        # land NaNs, e.g. GLORYS/CESM). Sources that are already NaN-free (e.g.
        # the pre-filled UNIFIED BGC dataset) pass ``source_mask=None`` and use
        # plain bilinear, which is equivalent to an all-ocean mask.
        if source_mask is not None:
            # Rebuild as a bare (lat, lon) DataArray so its coordinates can't
            # conflict with the explicit lat/lon axes assigned to ``ds_in``.
            ds_in["mask"] = xr.DataArray(
                source_mask.transpose(lat_name, lon_name).values.astype(np.int32),
                dims=(lat_name, lon_name),
            )

        # A 1D target (e.g. a ROMS boundary line where lat and lon share a single
        # dimension) is a line of points. We do NOT use ``locstream_out=True``
        # here: xESMF silently ignores ``extrap_method`` for locstream output, so
        # boundary points whose source neighbors are all masked would be left as
        # NaN. Instead we promote the line to a (1, N) structured grid (adding a
        # singleton ``_dummy_y`` dimension), which keeps nearest-neighbor
        # extrapolation working, and squeeze that dimension back out in ``apply``.
        # A 2D (curvilinear) target is already a structured grid.
        self._dummy_dim = None
        ds_out = xr.Dataset()
        if target_coords["lat"].ndim == 1:
            self._dummy_dim = "_dummy_y"
            line_dim = target_coords["lat"].dims[0]
            ds_out["lat"] = xr.DataArray(
                target_coords["lat"].values[None, :], dims=(self._dummy_dim, line_dim)
            )
            ds_out["lon"] = xr.DataArray(
                target_coords["lon"].values[None, :], dims=(self._dummy_dim, line_dim)
            )
        else:
            ds_out["lat"] = target_coords["lat"]
            ds_out["lon"] = target_coords["lon"]

        self.regridder = _build_bilinear_regridder(
            ds_in, ds_out, extrap_method, extrap_kwargs
        )

    def apply(self, da, method="linear"):
        """Regrid the provided data array.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to regrid.
        method : str, optional
            Interpolation method for the scipy path. Ignored when
            ``use_xesmf=True``. Default is "linear".

        Returns
        -------
        xarray.DataArray
            The regridded data array.
        """
        if self.use_xesmf:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="xesmf")
                regridded = self.regridder(da, keep_attrs=True)
            if self._dummy_dim is not None:
                # Remove the singleton dimension added to promote a 1D boundary
                # line to a (1, N) structured target grid.
                regridded = regridded.isel({self._dummy_dim: 0})
            return regridded

        return da.interp(self.coords, method=method).drop_vars(list(self.coords.keys()))


def per_variable_mask_name(var_name):
    """Return the name of the per-variable source mask for ``var_name``.

    Some sources (e.g. GLODAP) have variables whose wet cells differ, so a single
    shared ``"mask"`` would mark cells as ocean where a variable has no data. Such
    sources store a dedicated ``ds[per_variable_mask_name(var)]`` for each variable
    whose pattern differs. This is the only place that name is derived.

    Parameters
    ----------
    var_name : str
        Name of the data variable in the source dataset.

    Returns
    -------
    str
        The name of that variable's dedicated mask.
    """
    return f"mask_{var_name}"


def source_mask_name(ds, var_name, *, is_vector):
    """Return the name of the source mask a variable uses, or ``None``.

    In order: the variable's own mask (:func:`per_variable_mask_name`) when the
    source carries one; ``"mask_vel"`` for velocity components when present;
    ``"mask"`` when present; otherwise ``None``.

    Parameters
    ----------
    ds : xarray.Dataset
        The source dataset.
    var_name : str or None
        Name of the data variable in ``ds``; ``None`` skips the per-variable lookup.
    is_vector : bool
        Whether the field is a velocity component.

    Returns
    -------
    str or None
        The mask variable name, or ``None`` when the source has no applicable mask.
    """
    if var_name is not None:
        name = per_variable_mask_name(var_name)
        if name in ds.data_vars:
            return name
    if is_vector and "mask_vel" in ds.data_vars:
        return "mask_vel"
    if "mask" in ds.data_vars:
        return "mask"
    return None


def select_source_mask_name(ds, *, is_vector, use_xesmf, prefill, var_name=None):
    """Return the name of the source mask for the xESMF masked-bilinear path, or ``None``.

    A mask is only meaningful on the xESMF path with no source prefill (a prefilled
    source is already NaN-free, so plain bilinear is used); this is the one place
    that guard lives. Which mask applies is decided by :func:`source_mask_name`.

    Parameters
    ----------
    ds : xarray.Dataset
        The source dataset.
    is_vector : bool
        Whether the field being regridded is a velocity component.
    use_xesmf : bool
        Whether the xESMF engine is in use (``RegridConfig.use_xesmf``).
    prefill : str or None
        The resolved source prefill (``RegridConfig.prefill``); ``None`` means no
        whole-domain source fill was applied.
    var_name : str, optional
        Name of the data variable in ``ds``, for sources with per-variable masks.

    Returns
    -------
    str or None
        The mask variable name, or ``None`` when masking does not apply.
    """
    if not (use_xesmf and prefill is None):
        return None
    return source_mask_name(ds, var_name, is_vector=is_vector)


def select_source_mask(ds, *, is_vector, use_xesmf, prefill):
    """Pick the shared source mask for the xESMF masked-bilinear path, or ``None``.

    Reproduces the per-field mask selection used across the setup classes (e.g.
    ``boundary_forcing.py``): ``"mask_vel"`` for velocity fields, else the
    scalar-field ``"mask"``, and ``None`` off the xESMF/no-prefill path (see
    :func:`select_source_mask_name`, which also picks per-variable masks).

    Parameters
    ----------
    ds : xarray.Dataset
        The source dataset.
    is_vector : bool
        Whether the field being regridded is a velocity component.
    use_xesmf : bool
        Whether the xESMF engine is in use (``RegridConfig.use_xesmf``).
    prefill : str or None
        The resolved source prefill (``RegridConfig.prefill``); ``None`` means no
        whole-domain source fill was applied.

    Returns
    -------
    xarray.DataArray or None
        The source mask, or ``None`` when masking does not apply.
    """
    name = select_source_mask_name(
        ds, is_vector=is_vector, use_xesmf=use_xesmf, prefill=prefill
    )
    return None if name is None else ds[name]


def build_lateral_regridder(target_coords, data, regrid_config, source_mask):
    """Construct a :class:`LateralRegridToROMS` from a resolved ``RegridConfig``.

    Centralizes the extrapolation contract in one place: the regridder is passed
    ``regrid_config.regrid_extrap_method`` (which the config returns as ``None``
    when a prefill is set), rather than relying on the ``"inverse_dist"`` default
    of :class:`LateralRegridToROMS`. This guarantees that a NaN-free prefilled
    source is regridded with plain bilinear (no destination extrapolation).

    Parameters
    ----------
    target_coords : dict
        Target-grid ``{"lat": ..., "lon": ...}`` DataArrays (extra keys ignored).
    data : LatLonDataset
        The (already subset/prefilled) source dataset object; ``data.ds`` and
        ``data.dim_names`` are used.
    regrid_config : RegridConfig
        The resolved regrid configuration.
    source_mask : xarray.DataArray or None
        The source mask, typically from :func:`select_source_mask`.

    Returns
    -------
    LateralRegridToROMS
        A regridder wired to the config's engine and extrapolation settings.
    """
    return LateralRegridToROMS(
        target_coords,
        data.dim_names,
        source_ds=data.ds,
        use_xesmf=regrid_config.use_xesmf,
        source_mask=source_mask,
        extrap_method=regrid_config.regrid_extrap_method,
        extrap_kwargs=regrid_config.regrid_extrap_kwargs,
    )


class LateralRegridFromROMS:
    """Regrids data from a curvilinear ROMS grid onto latitude-longitude coordinates
    using xESMF.

    It requires the `xesmf` library, which can be installed by installing `roms-tools` via conda.

    Parameters
    ----------
    source_grid_ds : xarray.Dataset
        The source dataset containing the curvilinear ROMS grid with 'lat_rho' and 'lon_rho'.

    target_coords : dict
        A dictionary containing 'lat' and 'lon' arrays representing the target
        latitude and longitude coordinates for regridding.

    method : str, optional
        The regridding method to use. Default is "bilinear". Other options include "nearest_s2d" and "conservative".

    Raises
    ------
    ImportError
        If xESMF is not installed.
    """

    def __init__(self, ds_in, target_coords, method="bilinear"):
        """Initializes the regridder with the source and target grids.

        Parameters
        ----------
        ds_in : xarray.Dataset or xarray.DataArray
            The source dataset or dataarray containing the curvilinear ROMS grid with coordinates 'lat' and 'lon'.

        target_coords : dict
            A dictionary containing 'lat' and 'lon' arrays representing the target latitude
            and longitude coordinates for regridding.

        method : str, optional
            The regridding method to use. Default is "bilinear". Other options include
            "nearest_s2d" and "conservative".

        Raises
        ------
        ImportError
            If xESMF is not installed.
        """
        try:
            import xesmf as xe

        except ImportError:
            raise ImportError(
                "xesmf is required for this regridding task. Please install `roms-tools` via conda, which includes xesmf."
            )

        ds_out = xr.Dataset()
        ds_out["lat"] = target_coords["lat"]
        ds_out["lon"] = target_coords["lon"]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="xesmf")
            self.regridder = xe.Regridder(
                ds_in, ds_out, method=method, unmapped_to_nan=True
            )

    def apply(self, da):
        """Applies the regridding to the provided data array.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to regrid. This should have the same dimension names as the
            source grid (e.g., 'lat' and 'lon').

        Returns
        -------
        xarray.DataArray
            The regridded data array.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="xesmf")
            regridded = self.regridder(da, keep_attrs=True)
        return regridded

    def destroy(self):
        """Release memory held by the underlying regridder.

        Call this when the regridder is no longer needed to avoid accumulating
        weight matrices across many regridding operations.
        """
        try:
            del self.regridder.weights
        except Exception:
            pass
        try:
            del self.regridder
        except Exception:
            pass


class VerticalRegrid:
    """Regrid ROMS variables along the vertical.

    This class uses the `xgcm` package. Both the source and target coordinates can vary spatially
    (i.e., they can be 3D fields).

    Attributes
    ----------
    grid : xgcm.Grid
        The XGCM grid object used for vertical regridding, initialized with the input dataset `ds`.
    """

    def __init__(self, ds: "xr.Dataset", source_dim: str):
        """Initialize the VerticalRegrid object with a ROMS dataset.

        Parameters
        ----------
        ds : xarray.Dataset
            A ROMS source dataset containing the vertical coordinate `s_rho`.
        source_dim : str
            Name of the vertical source dimension in the dataset.
        """
        self.grid = xgcm.Grid(
            ds,
            coords={source_dim: {"center": source_dim}},
            padding="fill",
            autoparse_metadata=False,
        )
        self.source_dim = source_dim

    def apply(
        self,
        da: "xr.DataArray",
        source_depth_coords: "xr.DataArray",
        target_depth_coords: "xr.DataArray",
        mask_edges: bool = False,
    ) -> "xr.DataArray":
        """Regrid a ROMS variable from source vertical coordinates to target vertical coordinates.

        This method supports spatially varying vertical coordinates for both source and target,
        meaning that the depth levels can vary across the horizontal grid.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to regrid. Must have a vertical dimension corresponding to `self.source_dim.

        source_depth_coords : array-like (1D or 3D)
            Depth coordinates of the source data. Can be a 1D array (same for all horizontal points)
            or a 3D array (e.g., terrain-following coordinate).

        target_depth_coords : array-like (1D or 3D)
            Desired depth coordinates of the regridded data. Can also be 1D or 3D.

        mask_edges : bool, optional
            If True, target values outside the range of source depth coordinates are masked with NaN.
            Defaults to False.

        Returns
        -------
        xarray.DataArray
            A new `DataArray` containing the regridded variable at the target depth coordinates.
        """
        target_dim = None
        dims = ["s_w", "s_rho"]
        for dim in dims:
            if dim in target_depth_coords.dims:
                target_dim = dim

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="xgcm")
            transformed = self.grid.transform(
                da,
                self.source_dim,
                target=target_depth_coords,
                target_data=source_depth_coords,
                target_dim=target_dim,
                mask_edges=mask_edges,
            )

        return transformed
