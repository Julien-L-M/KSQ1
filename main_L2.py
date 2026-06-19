# -*- coding: utf-8 -*-
"""
Draft L2 scientific validation workflow for EMSO delayed-mode data.

Input:
- L1 NetCDF file produced by the L1 QC workflow

Output:
- L2 NetCDF file
- L2 correction log CSV

Main L2 concepts:
- preserve L1 data and flags
- apply optional offset/drift correction using reference data
- compare with climatology or expected scientific envelope
- optionally test vertical consistency for mooring data
- document every correction and flag change

written by Beatrice Giambenedetti, beatrice.giambenedetti@ingv.it
"""

import numpy as np
import pandas as pd
import xarray as xr
import logging
from pathlib import Path


# =============================================================================
# SETTINGS
# =============================================================================

L1_FILE = "Data_L1/E2M3A_CTD_2006_2023_TS_L1_QC.nc"
OUTDIR = Path("Data_L2")
LOGDIR = Path("Logs")

OUTDIR.mkdir(exist_ok=True)
LOGDIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOGDIR / "L2_QC_log.txt",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger()


L2_CONFIG = {
    "TEMP": {
        "apply_offset": False,
        "offset": 0.0,
        "apply_linear_drift": False,
        "drift_start": 0.0,
        "drift_end": 0.0,
        "climatology_min": None,
        "climatology_max": None,
        "max_abs_correction": None,
    },
    "PSAL": {
        "apply_offset": False,
        "offset": 0.0,
        "apply_linear_drift": False,
        "drift_start": 0.0,
        "drift_end": 0.0,
        "climatology_min": None,
        "climatology_max": None,
        "max_abs_correction": None,
    },
    "DOX": {
        "apply_offset": False,
        "offset": 0.0,
        "apply_linear_drift": False,
        "drift_start": 0.0,
        "drift_end": 0.0,
        "climatology_min": None,
        "climatology_max": None,
        "max_abs_correction": None,
    },
}

# CNDC is intentionally not listed above: L2 salinity validation uses PSAL.
LOG_COLUMNS = ["variable", "process", "details", "n_changed"]


# =============================================================================
# FUNCTIONS
# =============================================================================

def detect_parameter(var_name):
    """Infer broad parameter family from EMSO-style variable names."""
    upper = var_name.upper()

    if "TEMP" in upper:
        return "TEMP"
    if "PSAL" in upper or "SALT" in upper:
        return "PSAL"
    if "DOX" in upper or "DOXY" in upper or "OXY" in upper:
        return "DOX"
    if "CNDC" in upper:
        return "CNDC"

    return None


def apply_offset_correction(values, offset):
    """Apply constant scientific offset correction."""
    return values + offset


def apply_linear_drift_correction(values, drift_start, drift_end):
    """
    Apply a linear drift correction across the deployment.

    drift_start and drift_end are the correction values at the beginning
    and end of the record.
    """
    drift = linear_drift_array(values, drift_start, drift_end)
    return values + drift


def linear_drift_array(values, drift_start, drift_end):
    """Return a drift correction array matching the variable shape."""
    n_time = values.shape[0]
    drift = np.linspace(drift_start, drift_end, n_time)

    if values.ndim > 1:
        drift = drift.reshape((n_time,) + (1,) * (values.ndim - 1))
        drift = np.broadcast_to(drift, values.shape)

    return drift


def climatology_check(values, clim_min=None, clim_max=None):
    """
    Return boolean mask for values outside expected scientific envelope.

    This is not a gross range test: it should use site/depth/month-specific
    climatology when available.
    """
    check = np.zeros(values.shape, dtype=bool)

    if clim_min is not None:
        check |= values < clim_min

    if clim_max is not None:
        check |= values > clim_max

    return check


def correction_limit_check(total_correction, max_abs_correction=None):
    """Return True where the absolute L2 correction is larger than expected."""
    if max_abs_correction is None:
        return np.zeros(total_correction.shape, dtype=bool)

    return np.abs(total_correction) > max_abs_correction


def update_flag(existing_flag, condition, new_flag=3):
    """
    Update QC flag where condition is True.

    Suggested flag logic:
    - 1: good
    - 2: probably good
    - 3: probably bad / suspicious
    - 4: bad
    - 5 or 8: changed/interpolated, depending on EMSO/OceanSITES convention used
    """
    flag = existing_flag.copy()

    if np.issubdtype(flag.dtype, np.floating):
        flag = np.nan_to_num(flag, nan=1)

    flag[condition] = np.maximum(flag[condition], new_flag)

    return flag


def add_log_entry(log_entries, variable, process, details, n_changed):
    log_entries.append({
        "variable": variable,
        "process": process,
        "details": details,
        "n_changed": int(n_changed),
    })


def make_data_array(template, values, name, attrs=None, copy_attrs=True):
    """Create an xarray variable with the same dimensions and coordinates."""
    output_attrs = template.attrs.copy() if copy_attrs else {}
    if attrs:
        output_attrs.update(attrs)

    return xr.DataArray(
        values,
        dims=template.dims,
        coords=template.coords,
        name=name,
        attrs=output_attrs,
    )


def make_check_array(template, mask, name, description):
    """Store boolean checks as 0/1 values for NetCDF compatibility."""
    return xr.DataArray(
        mask.astype(np.int8),
        dims=template.dims,
        coords=template.coords,
        name=name,
        attrs={
            "long_name": description,
            "flag_values": np.array([0, 1], dtype=np.int8),
            "flag_meanings": "not_checked_or_passed failed_check",
        },
    )


# =============================================================================
# MAIN L2 WORKFLOW
# =============================================================================

def run_l2_qc(l1_file, config):
    ds = xr.open_dataset(l1_file)
    try:
        ds.load()
    finally:
        ds.close()

    ds_l2 = ds.copy(deep=True)

    log_entries = []

    data_variables = [
        v for v in ds.data_vars
        if not v.endswith("_QC")
        and not v.endswith("_QC_L1")
        and not v.endswith("_QC_L2")
        and not v.endswith("_L2")
        and "_QC_L1_" not in v
        and "_L2_" not in v
    ]

    for var in data_variables:
        parameter = detect_parameter(var)

        if parameter == "CNDC":
            logger.info("Skipping %s: CNDC is not processed at L2 because PSAL is used", var)
            add_log_entry(
                log_entries,
                var,
                "skip",
                "CNDC intentionally skipped at L2 because PSAL is used for salinity validation",
                0
            )
            continue

        if parameter not in config:
            logger.info("Skipping %s: no L2 config found", var)
            continue

        qc_l1_name = f"{var}_QC_L1"
        qc_source = "default_good_flags"

        if qc_l1_name in ds:
            qc_in = ds[qc_l1_name].values.copy()
            qc_source = qc_l1_name
        elif f"{var}_QC" in ds:
            qc_in = ds[f"{var}_QC"].values.copy()
            qc_source = f"{var}_QC"
        else:
            qc_in = np.ones(ds[var].shape, dtype=int)

        values_l1 = ds[var].values.astype(float)
        values_l2 = values_l1.copy()
        total_correction = np.zeros(values_l1.shape, dtype=float)
        corrected = np.zeros(values_l1.shape, dtype=bool)
        qc_l2 = qc_in.copy()

        cfg = config[parameter]

        # Offset correction
        if cfg.get("apply_offset", False):
            offset = cfg.get("offset", 0.0)
            values_l2 = apply_offset_correction(values_l2, offset)

            changed = np.isfinite(values_l1) & (offset != 0.0)
            total_correction[changed] += offset
            corrected |= changed
            qc_l2 = update_flag(qc_l2, changed, new_flag=2)

            add_log_entry(
                log_entries,
                var,
                "offset_correction",
                f"Applied constant offset: {offset}",
                changed.sum()
            )

        # Linear drift correction
        if cfg.get("apply_linear_drift", False):
            drift_start = cfg.get("drift_start", 0.0)
            drift_end = cfg.get("drift_end", 0.0)
            drift = linear_drift_array(values_l2, drift_start, drift_end)

            values_l2 = apply_linear_drift_correction(
                values_l2,
                drift_start,
                drift_end
            )

            changed = np.isfinite(values_l1) & (drift != 0.0)
            total_correction[changed] += drift[changed]
            corrected |= changed
            qc_l2 = update_flag(qc_l2, changed, new_flag=2)

            add_log_entry(
                log_entries,
                var,
                "linear_drift_correction",
                f"Applied linear drift correction from {drift_start} to {drift_end}",
                changed.sum()
            )

        # Climatology / scientific envelope check
        clim_check = climatology_check(
            values_l2,
            clim_min=cfg.get("climatology_min"),
            clim_max=cfg.get("climatology_max")
        )

        if clim_check.any():
            qc_l2 = update_flag(qc_l2, clim_check, new_flag=3)

            add_log_entry(
                log_entries,
                var,
                "climatology_check",
                "Values outside configured scientific envelope",
                clim_check.sum()
            )

        # Correction magnitude check
        corr_check = correction_limit_check(
            total_correction,
            max_abs_correction=cfg.get("max_abs_correction")
        )

        if corr_check.any():
            qc_l2 = update_flag(qc_l2, corr_check, new_flag=3)

            add_log_entry(
                log_entries,
                var,
                "correction_limit_check",
                "Absolute L2 correction larger than configured limit",
                corr_check.sum()
            )

        qc_l2 = np.nan_to_num(qc_l2, nan=1).astype(np.int16)

        var_l2_name = f"{var}_L2"
        ds_l2[var_l2_name] = make_data_array(
            ds[var],
            values_l2,
            var_l2_name,
            attrs={
                "processing_level": "L2",
                "source_variable": var,
                "source_qc_variable": qc_source,
                "L2_processing": (
                    "Scientifically validated L2 variable. "
                    "The original L1 variable is preserved unchanged."
                ),
            },
        )

        ds_l2[f"{var}_QC_L2"] = make_data_array(
            ds[var],
            qc_l2,
            f"{var}_QC_L2",
            copy_attrs=False,
            attrs={
                "long_name": f"L2 quality flag for {var_l2_name}",
                "source_qc_variable": qc_source,
                "flag_values": np.array([1, 2, 3, 4], dtype=np.int16),
                "flag_meanings": "good_data probably_good_data probably_bad_data bad_data",
            },
        )

        ds_l2[f"{var}_L2_total_correction"] = make_data_array(
            ds[var],
            total_correction,
            f"{var}_L2_total_correction",
            attrs={
                "long_name": f"Total correction applied to create {var_l2_name}",
                "source_variable": var,
            },
        )

        ds_l2[f"{var}_L2_was_corrected"] = make_check_array(
            ds[var],
            corrected,
            f"{var}_L2_was_corrected",
            f"Samples corrected while creating {var_l2_name}",
        )

        ds_l2[f"{var}_L2_climatology_check"] = make_check_array(
            ds[var],
            clim_check,
            f"{var}_L2_climatology_check",
            f"Configured L2 climatology check for {var_l2_name}",
        )

        ds_l2[f"{var}_L2_correction_limit_check"] = make_check_array(
            ds[var],
            corr_check,
            f"{var}_L2_correction_limit_check",
            f"Configured L2 correction magnitude check for {var_l2_name}",
        )

    return ds_l2, pd.DataFrame(log_entries, columns=LOG_COLUMNS)


if __name__ == "__main__":
    output_file = OUTDIR / Path(L1_FILE).name.replace("_L1_QC.nc", "_L2_QC.nc")
    correction_log = LOGDIR / "L2_correction_log.csv"

    ds_l2, log_df = run_l2_qc(L1_FILE, L2_CONFIG)

    ds_l2.to_netcdf(output_file)
    log_df.to_csv(correction_log, index=False)

    print(f"Saved L2 NetCDF: {output_file}")
    print(f"Saved L2 correction log: {correction_log}")
