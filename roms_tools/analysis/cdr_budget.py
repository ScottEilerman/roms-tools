"""Per-domain alkalinity and carbon budget of CDR output, with open-boundary export."""

import logging
import re
import typing as t
from dataclasses import dataclass

import dask
import numpy as np
import xarray as xr

TRACERS: t.Final[tuple[str, ...]] = ("ALK", "DIC")
# Order in which open sides appear along the ``boundary`` dimension.
SIDES: t.Final[tuple[str, ...]] = ("south", "east", "north", "west")
BOUNDARY_DIM: t.Final = "boundary"
REGION_DIM: t.Final = "region"

# Output variable names; the per-tracer ones are keyed by tracer.
INVENTORY: t.Final = {x: f"cdr_{x}_inventory" for x in TRACERS}
CUMULATIVE_RELEASE: t.Final = {x: f"cdr_cumulative_{x}_release" for x in TRACERS}
CUMULATIVE_UPTAKE: t.Final = "cdr_cumulative_DIC_uptake"
EXPORT: t.Final = {x: f"cdr_{x}_export" for x in TRACERS}
EXPORT_TOTAL: t.Final = {x: f"cdr_{x}_export_total" for x in TRACERS}
CUMULATIVE_EXPORT: t.Final = {x: f"cdr_cumulative_{x}_export" for x in TRACERS}
CUMULATIVE_EXPORT_TOTAL: t.Final = {
    x: f"cdr_cumulative_{x}_export_total" for x in TRACERS
}
RESIDUAL: t.Final = {x: f"cdr_{x}_budget_residual" for x in TRACERS}
RESIDUAL_FRACTION: t.Final = {x: f"cdr_{x}_budget_residual_fraction" for x in TRACERS}
NEGATIVE_SHARE: t.Final = {x: f"cdr_{x}_negative_anomaly_share" for x in TRACERS}
REGION_INVENTORY: t.Final = {x: f"cdr_{x}_region_inventory" for x in TRACERS}
REGION_RELEASE: t.Final = {x: f"cdr_cumulative_{x}_region_release" for x in TRACERS}
REGION_UPTAKE: t.Final = "cdr_cumulative_DIC_region_uptake"
REGION_OUTFLOW: t.Final = {x: f"cdr_cumulative_{x}_region_outflow" for x in TRACERS}

# Variables of ``ds`` the budget needs on top of those of the efficiency metrics.
REQUIRED_VARS: t.Final[tuple[str, ...]] = (
    "hALK",
    "hALK_ALT_CO2",
    "hDIC",
    "hDIC_ALT_CO2",
    "ALK_ALT_source",
    "DIC_ALT_source",
)

_DIMS_3D: t.Final = ("s_rho", "eta_rho", "xi_rho")
_DIMS_2D: t.Final = ("eta_rho", "xi_rho")
# Window times are compared to this tolerance (s); output is written to the second.
_TIME_TOL_S: t.Final = 1.0
# netCDF's default double fill value: what ucla-roms writes into avg_begin_time and
# avg_end_time when averaging is off.
_NC_FILL_DOUBLE: t.Final = 9.969209968386869e36
_NEGATIVE_SHARE_WARN: t.Final = 0.01
_AMOUNT = re.compile(r"(?<![a-z])([mu]?)(eq|mol)(?![a-z])")
_AMOUNT_FACTOR: t.Final = {"": 1.0, "m": 1e-3, "u": 1e-6}


def _meta(long_name: str, units: str, description: str) -> dict[str, str]:
    return {"long_name": long_name, "units": units, "description": description}


def _build_meta() -> dict[str, dict[str, str]]:
    """Attributes of every budget variable, keyed by variable name."""
    meta = {
        CUMULATIVE_UPTAKE: _meta(
            "Cumulative DIC air-sea uptake anomaly",
            "mol",
            "Interior area-integral of FG_CO2 - FG_ALT_CO2, cumulative over windows "
            "1..k (0 at the first record)",
        )
    }
    meta[REGION_UPTAKE] = _meta(
        "Cumulative DIC air-sea uptake anomaly per region",
        "mol",
        "Cumulative uptake restricted to each region mask (within the interior)",
    )
    for x in TRACERS:
        mol = "mol" if x == "DIC" else "mol-equivalent"
        meta[INVENTORY[x]] = _meta(
            f"{x} anomaly inventory",
            "mol",
            f"Interior volume-integral of h{x} - h{x}_ALT_CO2 at the end of each "
            f"window, in {mol}",
        )
        meta[CUMULATIVE_RELEASE[x]] = _meta(
            f"Cumulative {x} release",
            "mol",
            f"Interior {x}_source - {x}_ALT_source integrated over windows 1..k "
            "(0 at the first record)",
        )
        meta[EXPORT[x]] = _meta(
            f"{x} anomaly export through each open side, per window",
            "mol",
            "Window mean outward transport of the anomaly times the window length, "
            "summed over the _uscl windows inside each _cdr window; NaN at the "
            "first record",
        )
        meta[EXPORT_TOTAL[x]] = _meta(
            f"{x} anomaly export through all open sides, per window",
            "mol",
            "Sum of the per-side export over the sides present",
        )
        meta[CUMULATIVE_EXPORT[x]] = _meta(
            f"Cumulative {x} anomaly export through each open side",
            "mol",
            "Per-window export summed over windows 1..k (0 at the first record)",
        )
        meta[CUMULATIVE_EXPORT_TOTAL[x]] = _meta(
            f"Cumulative {x} anomaly export through all open sides",
            "mol",
            "Sum of the cumulative per-side export over the sides present",
        )
        meta[NEGATIVE_SHARE[x]] = _meta(
            f"Negative share of the {x} anomaly inventory",
            "nondimensional",
            f"Minus the area-weighted sum of the negative part of h{x} - "
            f"h{x}_ALT_CO2 divided by the inventory; NaN where the inventory is "
            "not positive",
        )
        meta[REGION_INVENTORY[x]] = _meta(
            f"{x} anomaly inventory per region", "mol", "Inventory within each mask"
        )
        meta[REGION_RELEASE[x]] = _meta(
            f"Cumulative {x} release per region",
            "mol",
            "Cumulative release within each mask",
        )
    meta[RESIDUAL["ALK"]] = _meta(
        "ALK budget residual",
        "mol",
        "Inventory change minus (release - export); zero when the budget closes",
    )
    meta[RESIDUAL["DIC"]] = _meta(
        "DIC budget residual",
        "mol",
        "Inventory change minus (release + uptake - export); zero when the budget "
        "closes",
    )
    for x in TRACERS:
        meta[RESIDUAL_FRACTION[x]] = _meta(
            f"{x} budget residual as a fraction of the ALK release",
            "nondimensional",
            f"{x} residual divided by the interior ALK anomaly release summed over "
            "windows 0..k of the records given (from window 0 of the files passed, "
            "not from the start of the release); NaN where that is zero",
        )
    meta[REGION_OUTFLOW["ALK"]] = _meta(
        "Cumulative ALK net outflow per region",
        "mol",
        "Release minus inventory change within each mask",
    )
    meta[REGION_OUTFLOW["DIC"]] = _meta(
        "Cumulative DIC net outflow per region",
        "mol",
        "Release plus uptake minus inventory change within each mask",
    )
    return meta


_META: t.Final = _build_meta()
# Every variable the budget can add to a dataset.
BUDGET_VARS: t.Final[tuple[str, ...]] = tuple(_META)


def compute_cdr_budget(
    ds: xr.Dataset,
    area: xr.DataArray,
    interior: dict[str, slice],
    boundary: xr.Dataset | None = None,
    region_masks: xr.Dataset | None = None,
) -> xr.Dataset:
    """
    Close the interior ALK and DIC budgets of a domain, with open-boundary export.

    Everything is an anomaly (a tracer minus its ``_ALT_CO2`` counterpart) and is
    summed over the interior cells only. Records are the end-of-window snapshots
    k = 0..n of ``ds``; the budget starts at record 0, so cumulative terms are 0
    there and per-window export is NaN. See `compute_cdr_metrics` for the inputs.

    The residual fraction divides by the cumulative ALK release over the records
    of `ds`, from its window 0, not since the release began: for a later segment
    of a run it is relative to that segment's release.

    Parameters
    ----------
    ds : xr.Dataset
        ``_cdr`` output with `REQUIRED_VARS`, the sources, ``FG_CO2``/``FG_ALT_CO2``
        and the window times. The caller has checked that the variables exist.
    area : xr.DataArray
        Grid cell area (m^2) with dims (eta_rho, xi_rho).
    interior : dict[str, slice]
        Slices selecting the interior rho points.
    boundary : xr.Dataset, optional
        ``_uscl`` output: ``ALK_add_<side>``/``DIC_add_<side>`` per open side.
        Required for the export and residual variables.
    region_masks : xr.Dataset, optional
        Data variables are (eta_rho, xi_rho) masks: bool, or numeric holding only
        0 and 1 (no NaN), as a netCDF integer mask with a ``_FillValue`` decodes.

    Returns
    -------
    xr.Dataset
        The budget variables (see `BUDGET_VARS`), in mol.

    Raises
    ------
    ValueError
        On bad window times or coverage, units that are not a single recognized
        amount, malformed `boundary` or `region_masks`, or a nonzero anomaly source
        on the outer ring of the grid.
    """
    plan = _plan_budget(ds, area, interior, boundary, region_masks)
    (done,) = dask.compute(plan.terms)
    return _finish_budget(done, plan)


@dataclass(frozen=True)
class _BudgetPlan:
    """What `_finish_budget` needs besides the computed reductions."""

    terms: dict[str, xr.DataArray]
    export: dict[str, xr.DataArray] | None
    has_regions: bool


def _plan_budget(
    ds: xr.Dataset,
    area: xr.DataArray,
    interior: dict[str, slice],
    boundary: xr.Dataset | None,
    region_masks: xr.Dataset | None,
) -> _BudgetPlan:
    """
    Validate the budget inputs and build its reductions without computing them.

    Nothing here realizes a 3-D field, so a caller can run its own checks before
    computing `_BudgetPlan.terms` (together with its own reductions, to read each
    field once) and passing the result to `_finish_budget`.

    Raises
    ------
    ValueError
        As `compute_cdr_budget`, except for the outer-ring check, which needs the
        computed values.
    """
    begin, end = _cdr_window_times(ds)
    like = ds["avg_end_time"]
    window = xr.DataArray(end - begin, dims=like.dims, coords=like.coords)
    export = _export_series(boundary, end, like) if boundary is not None else None
    masks = _region_masks(region_masks, area) if region_masks is not None else None

    area_i = area.isel(interior)
    ring = xr.ones_like(area, dtype=bool)
    ring[interior] = False
    fg_anom = (_scaled(ds, "FG_CO2") - _scaled(ds, "FG_ALT_CO2")).isel(interior)
    # Reductions stay lazy so the caller computes them in one pass over each field.
    terms = {"uptake": (fg_anom * area_i).sum(_DIMS_2D) * window}
    if masks is not None:
        masks_i = masks.isel(interior)
        areas_i = masks_i * area_i
        terms["region_uptake"] = xr.dot(fg_anom, areas_i, dim=_DIMS_2D) * window
    for x in TRACERS:
        h_anom = (_scaled(ds, f"h{x}") - _scaled(ds, f"h{x}_ALT_CO2")).isel(interior)
        src_anom = _scaled(ds, f"{x}_source") - _scaled(ds, f"{x}_ALT_source")
        src_i = src_anom.isel(interior)
        weighted = h_anom * area_i
        terms[f"inventory_{x}"] = weighted.sum(_DIMS_3D)
        terms[f"negative_{x}"] = weighted.where(h_anom < 0, 0.0).sum(_DIMS_3D)
        terms[f"release_{x}"] = src_i.sum(_DIMS_3D) * window
        terms[f"ring_{x}"] = abs(src_anom).where(ring, 0.0).sum()
        if masks is not None:
            terms[f"region_inventory_{x}"] = xr.dot(h_anom, areas_i, dim=_DIMS_3D)
            terms[f"region_release_{x}"] = xr.dot(src_i, masks_i, dim=_DIMS_3D) * window
    return _BudgetPlan(terms, export, masks is not None)


def _finish_budget(done: dict[str, xr.DataArray], plan: _BudgetPlan) -> xr.Dataset:
    """
    Check the computed reductions and assemble the budget dataset.

    Raises
    ------
    ValueError
        If the anomaly source is nonzero on the outer ring of the grid.
    """
    export = plan.export
    for x in TRACERS:
        if float(done[f"ring_{x}"]) != 0.0:
            raise ValueError(
                f"{x}_source - {x}_ALT_source is nonzero on the outer ring of the "
                "grid; the budget counts the interior only, so the release there "
                "would be missed."
            )

    out: dict[str, xr.DataArray] = {}
    inventory = {x: done[f"inventory_{x}"] for x in TRACERS}
    release = {x: _cumulative_from_first(done[f"release_{x}"]) for x in TRACERS}
    uptake = _cumulative_from_first(done["uptake"])
    for x in TRACERS:
        out[INVENTORY[x]] = inventory[x]
        out[CUMULATIVE_RELEASE[x]] = release[x]
        share = -done[f"negative_{x}"] / inventory[x].where(inventory[x] > 0)
        out[NEGATIVE_SHARE[x]] = share
        peak = float(share.max())
        if peak > _NEGATIVE_SHARE_WARN:
            logging.warning(
                "%s reaches %.3g (more than %.0f%%): the %s anomaly has a "
                "substantial negative part, so the inventory understates the "
                "perturbation magnitude.",
                NEGATIVE_SHARE[x],
                peak,
                100 * _NEGATIVE_SHARE_WARN,
                x,
            )
    out[CUMULATIVE_UPTAKE] = uptake

    if export is not None:
        out.update(export)
        # Release of window 0 is in the denominator but not in the budget.
        denominator = done["release_ALK"].cumsum("time")
        denominator = denominator.where(denominator != 0)
        gain = {"ALK": release["ALK"], "DIC": release["DIC"] + uptake}
        for x in TRACERS:
            residual = (
                inventory[x]
                - inventory[x].isel(time=0)
                - (gain[x] - export[CUMULATIVE_EXPORT_TOTAL[x]])
            )
            out[RESIDUAL[x]] = residual
            out[RESIDUAL_FRACTION[x]] = residual / denominator

    if plan.has_regions:
        region_uptake = _cumulative_from_first(done["region_uptake"])
        out[REGION_UPTAKE] = region_uptake
        for x in TRACERS:
            region_inventory = done[f"region_inventory_{x}"]
            region_release = _cumulative_from_first(done[f"region_release_{x}"])
            out[REGION_INVENTORY[x]] = region_inventory
            out[REGION_RELEASE[x]] = region_release
            gained = region_release + (region_uptake if x == "DIC" else 0.0)
            out[REGION_OUTFLOW[x]] = gained - (
                region_inventory - region_inventory.isel(time=0)
            )

    ds_out = xr.Dataset({name: da.transpose(*_dims(da)) for name, da in out.items()})
    for name in ds_out.data_vars:
        ds_out[name].attrs = dict(_META[str(name)])
    return ds_out


def _dims(da: xr.DataArray) -> tuple[str, ...]:
    """Dimension order of a budget variable: time first, then boundary or region."""
    return ("time", *(d for d in da.dims if d != "time"))


def _cumulative_from_first(per_window: xr.DataArray) -> xr.DataArray:
    """Cumulate over windows 1..k (window 0 precedes the budget): 0 at record 0."""
    cumulative = per_window.cumsum("time")
    return cumulative - cumulative.isel(time=0)


def _scaled(ds: xr.Dataset, name: str) -> xr.DataArray:
    """Variable `name` of `ds` converted to mol (or mol-equivalent) amounts."""
    return ds[name] * _amount_to_mol(ds[name].attrs.get("units"), name)


def _amount_to_mol(units: object, name: str) -> float:
    """
    Factor from the amount in `units` (``mmol``, ``meq``, ...) to mol.

    Raises
    ------
    ValueError
        If `units` is missing, is not a string, holds no amount, or holds two
        different amounts.
    """
    tokens = (
        set(_AMOUNT.findall(units.lower().replace("µ", "u")))
        if isinstance(units, str)
        else set()
    )
    if len(tokens) != 1:
        raise ValueError(
            f"Cannot read exactly one amount unit (eq, mol, with an m or u prefix) "
            f"from the units {units!r} of {name!r}."
        )
    ((prefix, _),) = tokens
    return _AMOUNT_FACTOR[prefix]


def _to_seconds(da: xr.DataArray, name: str) -> np.ndarray:
    """Window times as float seconds, from float or timedelta64 values."""
    values = np.asarray(da.values)
    if np.issubdtype(values.dtype, np.datetime64):
        raise ValueError(
            f"{name} is datetime64 ({values[:2]}...); window times must be seconds "
            "or timedeltas. Open the output with decode_times=False."
        )
    if np.issubdtype(values.dtype, np.timedelta64):
        values = values / np.timedelta64(1, "s")
    values = values.astype(float)
    if (~np.isfinite(values) | (values == _NC_FILL_DOUBLE)).any():
        raise ValueError(
            f"{name} holds fill or NaN values, so its windows are unknown: the output "
            "was written without averaging, or a record was never written. The "
            "budget needs averaged output (for _cdr output, wrt_cdr_avg = .true. in "
            "the ROMS namelist)."
        )
    return values


def _check_contiguous(
    begin: np.ndarray, end: np.ndarray, label: str, offset: int = 0
) -> None:
    """
    Raise if a window begins away from the end of the one before it.

    `offset` is the index of the first window given, for the message.
    """
    gaps = np.abs(begin[1:] - end[:-1]) > _TIME_TOL_S
    if gaps.any():
        k = int(np.argmax(gaps)) + 1
        raise ValueError(
            f"{label} windows are not contiguous: window {k + offset} begins at "
            f"{begin[k]} s but window {k + offset - 1} ends at {end[k - 1]} s."
        )


def _cdr_window_times(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Begin and end seconds of the ``_cdr`` windows, checked to be contiguous."""
    begin = _to_seconds(ds["avg_begin_time"], "avg_begin_time")
    end = _to_seconds(ds["avg_end_time"], "avg_end_time")
    if (end <= begin).any():
        raise ValueError(
            f"_cdr windows must have positive length; begin={begin}, end={end}."
        )
    _check_contiguous(begin, end, "_cdr")
    return begin, end


def _first_within_tol(values: np.ndarray, target: float) -> int | None:
    """Index of the first of `values` within the time tolerance of `target`."""
    hits = np.flatnonzero(np.abs(values - target) <= _TIME_TOL_S)
    return int(hits[0]) if hits.size else None


def _open_sides(boundary: xr.Dataset) -> list[str]:
    """Open sides of `boundary`, in `SIDES` order; each has both tracers."""
    sides = []
    for side in SIDES:
        present = [f"{x}_add_{side}" in boundary for x in TRACERS]
        if any(present) and not all(present):
            raise ValueError(
                f"boundary has only one of {[f'{x}_add_{side}' for x in TRACERS]}; "
                "both are needed."
            )
        if all(present):
            sides.append(side)
    if not sides:
        raise ValueError("boundary has no ALK_add_<side>/DIC_add_<side> variables.")
    return sides


def _export_series(
    boundary: xr.Dataset,
    end: np.ndarray,
    like: xr.DataArray,
) -> dict[str, xr.DataArray]:
    """
    Per-window and cumulative export through each open side, per ``_cdr`` record.

    The ``_uscl`` strips are small, so they are realized here.
    """
    sides = _open_sides(boundary)
    for name in ("avg_begin_time", "avg_end_time"):
        if name not in boundary:
            raise ValueError(f"boundary is missing {name!r}.")
    b_begin = _to_seconds(boundary["avg_begin_time"], "boundary avg_begin_time")
    b_end = _to_seconds(boundary["avg_end_time"], "boundary avg_end_time")
    order = np.argsort(b_begin, kind="stable")
    b_begin, b_end = b_begin[order], b_end[order]

    # The budget starts at e_0; every later _cdr record must end on a _uscl window.
    first = _first_within_tol(b_begin, end[0])
    if first is None:
        raise ValueError(
            f"No _uscl window begins at the first _cdr window end ({end[0]} s); the "
            "_cdr period must be a whole multiple of the _uscl period, with a _uscl "
            f"window beginning at the first _cdr window end. _uscl windows span {b_begin[0]} to {b_end[-1]} s."
        )
    last = [_first_within_tol(b_end[first:], e) for e in end[1:]]
    uncovered = [float(e) for e, j in zip(end[1:], last, strict=True) if j is None]
    if uncovered:
        raise ValueError(
            f"_cdr window ends {uncovered} s are not _uscl window ends (a _cdr "
            "period must be a whole multiple of the _uscl period and covered by "
            f"it); _uscl windows end at {b_end[0]} to {b_end[-1]} s."
        )
    index = np.array([j for j in last if j is not None], dtype=int)
    # Windows before the first _cdr end or after the last are not used.
    used = first + (int(index.max()) if index.size else 0) + 1
    _check_contiguous(b_begin[first:used], b_end[first:used], "_uscl", first)
    length = (b_end - b_begin)[first:]

    out: dict[str, xr.DataArray] = {}
    for x in TRACERS:
        cumulative = np.zeros((end.size, len(sides)))
        for i, side in enumerate(sides):
            name = f"{x}_add_{side}"
            da = boundary[name]
            transport = da.sum([d for d in da.dims if d != "time"]).values
            window_mol = transport[order][first:] * length
            window_mol = window_mol * _amount_to_mol(da.attrs.get("units"), name)
            cumulative[1:, i] = np.cumsum(window_mol)[index]
        per_window = np.vstack(
            [np.full((1, len(sides)), np.nan), np.diff(cumulative, axis=0)]
        )
        coords = {**like.coords, BOUNDARY_DIM: sides}
        dims = (*like.dims, BOUNDARY_DIM)
        per_side = {
            EXPORT[x]: per_window,
            CUMULATIVE_EXPORT[x]: cumulative,
        }
        for key, values in per_side.items():
            out[key] = xr.DataArray(values, dims=dims, coords=coords)
        out[EXPORT_TOTAL[x]] = out[EXPORT[x]].sum(BOUNDARY_DIM, skipna=False)
        out[CUMULATIVE_EXPORT_TOTAL[x]] = out[CUMULATIVE_EXPORT[x]].sum(BOUNDARY_DIM)
    return out


def _region_masks(region_masks: xr.Dataset, area: xr.DataArray) -> xr.DataArray:
    """Stack the masks into one float (region, eta_rho, xi_rho) array, checked."""
    if not region_masks.data_vars:
        raise ValueError("region_masks has no data variables.")
    stacked = []
    for name, mask in region_masks.data_vars.items():
        values = np.asarray(mask.values)
        if mask.dims != area.dims or values.shape != area.shape:
            raise ValueError(
                f"Mask {name!r} has dims {mask.dims} and shape {values.shape}; "
                f"expected {area.dims} and {area.shape}."
            )
        numeric = (
            values.dtype == bool
            or np.issubdtype(values.dtype, np.integer)
            or np.issubdtype(values.dtype, np.floating)
        )
        if not (numeric and np.isin(values, (0, 1)).all()):
            raise ValueError(
                f"Mask {name!r} must hold only 0 and 1 (bool or numeric), no NaN."
            )
        stacked.append(values.astype(float))
    return xr.DataArray(
        np.stack(stacked),
        dims=(REGION_DIM, *area.dims),
        coords={REGION_DIM: [str(n) for n in region_masks.data_vars]},
    )
