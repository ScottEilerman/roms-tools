import logging
import typing as t

import dask
import numpy as np
import xarray as xr

from roms_tools.analysis.cdr_budget import (
    REQUIRED_VARS,
    _BudgetPlan,
    _finish_budget,
    _plan_budget,
)

# Molar mass of CO2 (kg mol^-1), 44.0095 g mol^-1 (IUPAC-style value for conversions).
_MOLAR_MASS_CO2_KG_PER_MOL = 44.0095e-3

# "release" is the CDR intervention itself; "transfer" is a parent domain receiving
# the child's boundary perturbation (ucla-roms ``upscale_output.F90`` writes
# ``ALK_add = ALK_rate - ALK_alt_rate``, same for DIC, so transfer sources
# legitimately take both signs).
SourceRole = t.Literal["release", "transfer"]
SOURCE_ROLES: t.Final[tuple[str, ...]] = t.get_args(SourceRole)

# The outermost rho row and column on each side are boundary points whose values the
# boundary condition sets. What reaches them has left the domain: ucla-roms exports
# it to an upscaled parent across the faces inside them, so the parent counts it.
_INTERIOR: t.Final[dict[str, slice]] = {
    "eta_rho": slice(1, -1),
    "xi_rho": slice(1, -1),
}


def check_cdr_metrics_inputs(
    ds: xr.Dataset,
    grid_ds: xr.Dataset,
    source_role: SourceRole = "release",
    boundary: xr.Dataset | None = None,
    region_masks: xr.Dataset | None = None,
) -> None:
    """
    Check the inputs of `compute_cdr_metrics` without reading any 3-D field.

    Raises what `compute_cdr_metrics` raises for these inputs before it reads a
    3-D field: the `source_role` check, the missing-variable errors and, when
    `boundary` or `region_masks` is given, the budget's checks of window times,
    ``_uscl`` alignment, units and masks. It does not check the release sign of
    the sources or the outer ring, which need the 3-D fields. Use it to check
    several lazily opened datasets before computing any of them: on dask-backed
    data it reads no 3-D field of `ds`, only the window times, the region masks
    and the side totals of the ``boundary`` strips, while on data already in
    memory it also evaluates the budget's other reductions.

    Parameters
    ----------
    ds, grid_ds, source_role, boundary, region_masks
        As for `compute_cdr_metrics`.

    Raises
    ------
    ValueError
        As `compute_cdr_metrics`, before any 3-D field is read.
    KeyError
        As `compute_cdr_metrics`.
    """
    _check_inputs(ds, grid_ds, source_role, boundary, region_masks)


def _check_inputs(
    ds: xr.Dataset,
    grid_ds: xr.Dataset,
    source_role: SourceRole,
    boundary: xr.Dataset | None,
    region_masks: xr.Dataset | None,
) -> tuple[xr.DataArray, _BudgetPlan | None]:
    """
    Run the checks that read no 3-D field; return the grid cell area and the budget.

    The budget is None when neither `boundary` nor `region_masks` is given.
    """
    if source_role not in SOURCE_ROLES:
        raise ValueError(
            f"source_role must be one of {SOURCE_ROLES}, got {source_role!r}"
        )

    # Define required variables
    ds_vars = [
        "avg_begin_time",
        "avg_end_time",
        "ALK_source",
        "DIC_source",
        "FG_CO2",
        "FG_ALT_CO2",
        "hDIC",
        "hDIC_ALT_CO2",
    ]
    budget_requested = boundary is not None or region_masks is not None
    if budget_requested:
        ds_vars += [v for v in REQUIRED_VARS if v not in ds_vars]
    grid_vars = ["pm", "pn"]

    # Check that all required variables exist
    missing_ds = [var for var in ds_vars if var not in ds]
    missing_grid = [var for var in grid_vars if var not in grid_ds]

    if missing_ds:
        raise KeyError(f"Missing required variables in ds: {missing_ds}")
    if missing_grid:
        raise KeyError(f"Missing required variables in grid_ds: {missing_grid}")

    area = 1 / (grid_ds["pm"] * grid_ds["pn"])
    area.attrs.update(long_name="Grid cell area", units="m^2")
    plan = (
        _plan_budget(ds, area, _INTERIOR, boundary, region_masks)
        if budget_requested
        else None
    )
    return area, plan


def compute_cdr_metrics(
    ds: xr.Dataset,
    grid_ds: xr.Dataset,
    source_role: SourceRole = "release",
    boundary: xr.Dataset | None = None,
    region_masks: xr.Dataset | None = None,
) -> xr.Dataset:
    """
    Compute Carbon Dioxide Removal (CDR) metrics from model output.

    Calculates CDR uptake efficiency and total carbon uptake using two methods:
      1. Flux-based: from area-integrated CO2 flux differences (time-cumulative
         for uptake).
      2. DIC difference-based: from volume-integrated DIC differences

    Both integrals cover the interior rho points only. The outermost row and
    column on each side are boundary points set by the boundary condition; a
    perturbation there has already left the domain (and, in a nested experiment,
    has been exported to the parent, which counts it).

    Copies selected tracer and flux variables and computes grid cell areas
    and averaging window durations.

    When `boundary` or `region_masks` is given, the interior alkalinity and DIC
    budgets are also computed (see `compute_cdr_budget`): the change in inventory
    equals release (plus air-sea uptake for DIC) minus the export through the open
    boundaries, in mol. Without them the output is unchanged. To check several
    datasets before computing any, call `check_cdr_metrics_inputs` on each first.

    Parameters
    ----------
    ds : xr.Dataset
        Model output with required variables:
        'avg_begin_time', 'avg_end_time', 'ALK_source', 'DIC_source',
        'FG_CO2', 'FG_ALT_CO2', 'hDIC', 'hDIC_ALT_CO2'.

    grid_ds : xr.Dataset
        Grid dataset with 'pm', 'pn' (inverse grid spacing).

    source_role : {"release", "transfer"}, optional
        Role of ``ALK_source``/``DIC_source`` in this domain. ``"release"`` (default)
        is the CDR intervention itself: the source must satisfy
        ``ALK_source >= 0`` and ``DIC_source <= 0``, and efficiencies are the uptake
        normalised by the cumulative source. ``"transfer"`` marks a parent domain
        that receives the child's boundary perturbation re-injected as a source
        (signed, not a new release): the sign checks are skipped and the efficiency
        variables are all-NaN, because the domain's source is not a release. Uptake
        (tonnes CO2) is computed identically for both roles, but for a transfer the
        DIC-difference-based value is the domain's excess DIC, including carbon
        received from the child; its air-sea uptake is the flux-based value.

    boundary : xr.Dataset, optional
        ``_uscl`` output, opened with ``decode_times=False``, with
        ``ALK_add_<side>``/``DIC_add_<side>`` per open side; adds the export and
        residual variables (see `compute_cdr_budget`).

    region_masks : xr.Dataset, optional
        Data variables are (eta_rho, xi_rho) masks: bool, or numeric holding only
        0 and 1 (no NaN), as a netCDF integer mask with a ``_FillValue`` decodes.
        Adds the per-region variables.

    Returns
    -------
    ds_cdr : xr.Dataset
        Dataset containing:
        - 'area', 'window_length'
        - copied flux/tracer variables
        - 'cdr_efficiency_from_flux' and 'cdr_efficiency_from_DIC_difference'
          (dimensionless; all-NaN for ``source_role="transfer"``)
        - 'cdr_cumulative_source' (time-cumulative volume-integrated
          ``ALK_source - DIC_source``; the efficiency denominator for a release,
          the net perturbation received for a transfer)
        - 'cdr_carbon_uptake_from_flux' (cumulative flux-based uptake, tonnes CO2)
        - 'cdr_carbon_uptake_from_DIC_difference' (DIC-difference-based uptake, tonnes
          CO2; for a transfer, the excess DIC including carbon received from the child)

        Both uptake variables carry a ``tonnes_co2_per_native_unit`` attribute (the
        scale applied to the native integrated carbon amount), and
        ``ds_cdr.attrs["cdr_source_role"]`` records `source_role`, so the dataset
        is self-describing for downstream combination.

    Raises
    ------
    ValueError
        If `source_role` is not one of ``SOURCE_ROLES``, or if ``source_role="release"``
        and the source violates the release sign constraints. With `boundary` or
        `region_masks`: malformed window times, units, `boundary` or masks, or a
        nonzero anomaly source on the outer ring (see `compute_cdr_budget`).
    KeyError
        If required variables are missing from `ds` or `grid_ds` (including the
        budget variables when `boundary` or `region_masks` is given).
    """
    area, plan = _check_inputs(ds, grid_ds, source_role, boundary, region_masks)

    ds_cdr = xr.Dataset()

    # Copy relevant variables
    vars_to_copy = ["FG_CO2", "FG_ALT_CO2", "hDIC", "hDIC_ALT_CO2"]
    for var_name in vars_to_copy:
        ds_cdr[var_name] = ds[var_name]

    ds_cdr["area"] = area

    # Duration of each averaging window
    ds_cdr["window_length"] = ds["avg_end_time"] - ds["avg_begin_time"]
    ds_cdr["window_length"].attrs.update(
        long_name="Duration of each averaging window",
        units="s",
    )

    # The checks above read no 3-D field; _validate_source does, so it follows them.
    _validate_source(ds, source_role)

    # Cumulative alkalinity source
    source = (
        (ds["ALK_source"] - ds["DIC_source"]).sum(dim=["s_rho", "eta_rho", "xi_rho"])
        * ds_cdr["window_length"]
    ).cumsum(dim="time")

    # Cumulative flux-based uptake (Method 1)
    flux = (
        ((ds["FG_CO2"] - ds["FG_ALT_CO2"]) * ds_cdr["area"])
        .isel(_INTERIOR)
        .sum(dim=["eta_rho", "xi_rho"])
        * ds_cdr["window_length"]
    ).cumsum(dim="time")

    # DIC difference-based uptake (Method 2)
    diff_DIC = (
        ((ds["hDIC"] - ds["hDIC_ALT_CO2"]) * ds_cdr["area"])
        .isel(_INTERIOR)
        .sum(dim=["s_rho", "eta_rho", "xi_rho"])
    )

    # One compute for the metrics and the budget, so each field is read once.
    metrics = {"source": source, "flux": flux, "diff_DIC": diff_DIC}
    if plan is None:
        (done_metrics,) = dask.compute(metrics)
    else:
        done_metrics, done_budget = dask.compute(metrics, plan.terms)
        ds_cdr.update(_finish_budget(done_budget, plan))
    source, flux, diff_DIC = (done_metrics[k] for k in ("source", "flux", "diff_DIC"))

    if source_role == "release":
        # Normalize by cumulative source with safe division (NaN where source=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            uptake_efficiency_flux = (flux / source).where(np.isfinite(flux / source))
            uptake_efficiency_diff = (diff_DIC / source).where(
                np.isfinite(diff_DIC / source)
            )

        _validate_uptake_efficiency(uptake_efficiency_flux, uptake_efficiency_diff)
        description_suffix = ""
    else:
        uptake_efficiency_flux = xr.full_like(source, np.nan, dtype=float)
        uptake_efficiency_diff = xr.full_like(source, np.nan, dtype=float)
        description_suffix = (
            " (not defined for source_role='transfer': the domain's source is a "
            "transfer, not a release)"
        )

    flux_units = ds["FG_CO2"].attrs.get("units")
    hdic_units = ds["hDIC"].attrs.get("units")
    flux_scale = _native_carbon_amount_to_tonnes_co2_scale(flux_units)
    dic_scale = _native_carbon_amount_to_tonnes_co2_scale(hdic_units)
    flux_tonnes_co2 = flux * flux_scale
    diff_dic_tonnes_co2 = diff_DIC * dic_scale

    source_units = ds["ALK_source"].attrs.get("units") or "mmol"
    source_units = source_units.removesuffix("/s")

    # Store results with metadata
    ds_cdr["cdr_cumulative_source"] = source
    ds_cdr["cdr_cumulative_source"].attrs.update(
        long_name="Cumulative CDR source",
        units=source_units,
        description=(
            "Time-cumulative volume-integrated (ALK_source - DIC_source); for "
            "source_role='release' this is the denominator of the efficiency, for "
            "'transfer' it is the net perturbation received from a child domain"
        ),
    )

    ds_cdr["cdr_efficiency_from_flux"] = uptake_efficiency_flux
    ds_cdr["cdr_efficiency_from_flux"].attrs.update(
        long_name="CDR uptake efficiency (from flux differences)",
        units="nondimensional",
        description="Carbon Dioxide Removal efficiency computed using area-integrated CO2 flux differences"
        + description_suffix,
    )
    ds_cdr["cdr_efficiency_from_DIC_difference"] = uptake_efficiency_diff
    ds_cdr["cdr_efficiency_from_DIC_difference"].attrs.update(
        long_name="CDR uptake efficiency (from DIC differences)",
        units="nondimensional",
        description="Carbon Dioxide Removal efficiency computed using volume-integrated DIC differences"
        + description_suffix,
    )

    ds_cdr["cdr_carbon_uptake_from_flux"] = flux_tonnes_co2
    ds_cdr["cdr_carbon_uptake_from_flux"].attrs.update(
        long_name="CDR carbon uptake (cumulative flux differences)",
        units="tonnes CO2",
        description="Time-cumulative CO2 uptake mass from area-integrated CO2 flux differences",
        tonnes_co2_per_native_unit=flux_scale,
    )

    ds_cdr["cdr_carbon_uptake_from_DIC_difference"] = diff_dic_tonnes_co2
    ds_cdr["cdr_carbon_uptake_from_DIC_difference"].attrs.update(
        long_name="CDR carbon uptake (from DIC differences)",
        units="tonnes CO2",
        description=("CO2-equivalent mass from the volume-integrated DIC difference"),
        tonnes_co2_per_native_unit=dic_scale,
    )
    if source_role == "transfer":
        # Only the label differs: `UpscaledCDR` sums this variable over all
        # domains, so its name and values must not depend on the role. It also
        # copies the label into the combined dataset, where the flux variable of
        # this name is the total, so the text says whose value it means.
        ds_cdr["cdr_carbon_uptake_from_DIC_difference"].attrs.update(
            long_name="Excess DIC, including carbon received from a child domain",
            description=(
                "CO2-equivalent mass from the volume-integrated DIC difference; for "
                "source_role='transfer' this is the domain's excess DIC, including "
                "carbon received from a child domain, and not its air-sea CO2 uptake, "
                "which is the domain's own flux-based value "
                "(cdr_carbon_uptake_from_flux in the metrics of that domain alone)"
            ),
        )

    ds_cdr.attrs["cdr_source_role"] = source_role

    return ds_cdr


def _validate_uptake_efficiency(
    uptake_efficiency_flux: xr.DataArray,
    uptake_efficiency_diff: xr.DataArray,
) -> float:
    """
    Compute and log the maximum absolute difference between two uptake efficiency estimates.

    Parameters
    ----------
    uptake_efficiency_flux : xr.DataArray
        Uptake computed from fluxes.
    uptake_efficiency_diff : xr.DataArray
        Uptake computed from DIC differences.

    Returns
    -------
    max_abs_diff : float
        Maximum absolute difference between uptake_flux and uptake_diff.
    """
    abs_diff = np.abs(uptake_efficiency_flux - uptake_efficiency_diff)
    max_abs_diff = float(abs_diff.max())

    logging.info(
        "Max absolute difference between flux-based and DIC-based uptake efficiency: %.3e",
        max_abs_diff,
    )

    return max_abs_diff


def _validate_source(ds: xr.Dataset, source_role: SourceRole):
    """
    Validate ALK_source and DIC_source in a ROMS dataset for the given source role.

    The presence of both variables is always checked. For ``source_role="release"``
    the release sign constraints are also enforced:

    - 'ALK_source' must be non-negative (≥ 0).
    - 'DIC_source' must be non-positive (≤ 0).

    A ``"transfer"`` source is signed, so no sign check is applied.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset expected to contain 'ALK_source' and 'DIC_source'.
    source_role : {"release", "transfer"}
        Role of the source; the sign constraints apply only to ``"release"``.

    Raises
    ------
    KeyError
        If 'ALK_source' or 'DIC_source' are missing from the dataset.
    ValueError
        If ``source_role="release"`` and 'ALK_source' or 'DIC_source' violate the
        release constraints.
    """
    constraints = {
        "ALK_source": lambda x: x >= 0,
        "DIC_source": lambda x: x <= 0,
    }

    for var, check in constraints.items():
        if var not in ds.data_vars:
            raise KeyError(f"Dataset is missing required variable '{var}'.")
        if source_role == "release" and not check(ds[var]).all():
            sign = "negative" if var == "ALK_source" else "positive"
            raise ValueError(
                f"'{var}' contains {sign} values, which violates release constraints."
            )


def _native_carbon_amount_to_tonnes_co2_scale(units: str | None) -> float:
    """
    Scale factor from integrated ROMS-style DIC carbon amounts to tonnes CO2.

    For each mole of DIC carbon counted in the flux or inventory difference, we
    assign one mole of CO2 (air-sea CO2 exchange bookkeeping), then convert to
    mass using the molar mass of CO2:

        tonnes CO2 = n_C (mol) * M_CO2 (kg mol^-1) / (1000 kg tonne^-1)

    ``n_C`` is obtained from the native amount (e.g. mmol) using metadata units
    when present; missing units default to mmol (typical ROMS BGC).
    """
    mol_per_native = _native_dic_amount_to_mol_multiplier(units)
    kg_co2_per_native = mol_per_native * _MOLAR_MASS_CO2_KG_PER_MOL
    return kg_co2_per_native / 1000.0


def _native_dic_amount_to_mol_multiplier(units: str | None) -> float:
    """Convert one native unit of DIC carbon inventory to moles carbon."""
    if units is None:
        logging.warning(
            "DIC carbon amount units are missing; assuming mmol for conversion to tonnes CO2."
        )
        return 1e-3
    u = units.strip().lower().replace(" ", "").replace("µ", "u")
    if u.startswith("mmol") or "mmol/" in u:
        return 1e-3
    if u.startswith("umol") or "umol/" in u or "micromol" in u:
        logging.warning(
            "DIC carbon amount units %r are not mmol; using umol-to-mol conversion.",
            units,
        )
        return 1e-6
    if (u.startswith("mol") or u.startswith("mole")) and not u.startswith("mmol"):
        logging.warning(
            "DIC carbon amount units %r are not mmol; using mol-to-mol conversion.",
            units,
        )
        return 1.0
    logging.warning(
        "DIC carbon amount units %r are not recognized as mmol; assuming mmol.",
        units,
    )
    return 1e-3
