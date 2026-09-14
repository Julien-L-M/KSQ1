# -*- coding: utf-8 -*-
### Explicit EMSO L2 scientific QC for one-dimensional time series.
### code written by Beatrice Giambenedetti, beatrice.giambenedetti@ingv.it

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import gsw

from L2_plots import save_l2_overview_plot
from variable_naming import is_valid_variable_name


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Change this to the L1 NetCDF that you want to process.
L1_FILE = Path("Data_L1/example_L1_QC.nc")
OUTDIR = Path("Data_L2")
SUMMARY_DIR = Path("Logs")
FIGURE_DIR = Path("Figures_L2")

# Optional provenance and scientific input CSVs. See README.md.
OPERATOR = ""
CALIBRATION_FILE = None
MANUAL_DECISIONS_FILE = None

# Main configuration. A failure can set QC=3 (suspect), QC=4 (bad), or be
# diagnostic only (no_update). Thresholds below are examples: set them for the
# site, instrument and units before enabling a check.
L2_CHECKS = {
    "TEMP": {
        "climatology": {"enabled": False, "file": None, "qc_on_fail": "suspect"},
        "reference": {
            "enabled": False, "file": None, "time_tolerance": "12h",
            "max_abs_difference": 0.05, "qc_on_fail": "suspect",
        },
        "drift": {
            "enabled": False, "reference_file": None, "time_tolerance": "12h",
            "min_points": 5, "max_abs_slope_per_day": 0.001,
            "qc_on_fail": "suspect",
        },
    },
    "PSAL": {
        "climatology": {"enabled": False, "file": None, "qc_on_fail": "suspect"},
        "reference": {
            "enabled": False, "file": None, "time_tolerance": "12h",
            "max_abs_difference": 0.02, "qc_on_fail": "suspect",
        },
        "drift": {
            "enabled": False, "reference_file": None, "time_tolerance": "12h",
            "min_points": 5, "max_abs_slope_per_day": 0.0005,
            "qc_on_fail": "suspect",
        },
    },
    "DOX": {
        "climatology": {"enabled": False, "file": None, "qc_on_fail": "suspect"},
        "reference": {
            "enabled": False, "file": None, "time_tolerance": "12h",
            "max_abs_difference": 10.0, "qc_on_fail": "suspect",
        },
        "drift": {
            "enabled": False, "reference_file": None, "time_tolerance": "12h",
            "min_points": 5, "max_abs_slope_per_day": 0.1,
            "qc_on_fail": "suspect",
        },
    },
}


# =============================================================================
# 2. QC CONVENTIONS
# =============================================================================

QC_FLAGS = {
    "no_qc": 0, "good": 1, "probably_good": 2, "suspect": 3, "bad": 4,
    "nominal": 7, "interpolated": 8, "missing": 9,
}
VALID_QC_FLAGS = set(QC_FLAGS.values())
CHECK_FLAGS = {"not_evaluated": 0, "passed": 1, "failed": 2}
SUPPORTED_PARAMETERS = ("TEMP", "PSAL", "DOX")
SUMMARY_COLUMNS = [
    "variable", "test_or_action", "status", "n_evaluated", "n_failed",
    "n_corrected", "details", "source", "period_start", "period_end", "comment",
]


# =============================================================================
# 3. SMALL GENERAL HELPERS
# =============================================================================

def detect_parameter(name, attrs=None):
    """Identify only the TEMP, PSAL and dissolved-oxygen variables used here."""
    if not is_valid_variable_name(name):
        return None
    attrs = attrs or {}
    upper_name = name.upper()
    standard_name = str(attrs.get("standard_name", "")).lower()
    urn = str(attrs.get("sdn_parameter_urn", "")).upper()
    if "_QC" in upper_name or "_L2" in upper_name:
        return None
    if (upper_name == "TEMP" or upper_name.startswith("TEMP_")
            or standard_name == "sea_water_temperature"
            or urn.startswith("SDN:P01::TEMPPR")):
        return "TEMP"
    if (upper_name == "PSAL" or upper_name.startswith("PSAL_")
            or standard_name == "sea_water_salinity"
            or urn.startswith("SDN:P01::PSLT")):
        return "PSAL"
    if (upper_name.startswith(("DOX", "DOXY"))
            or "oxygen_in_sea_water" in standard_name
            or urn.startswith("SDN:P01::DOX")):
        return "DOX"
    if (upper_name == "CNDC" or upper_name.startswith("CNDC_")
            or standard_name == "sea_water_electrical_conductivity"
            or urn.startswith("SDN:P01::CNDC")):
        return "CNDC"
    return None


def data_variables(ds):
    return [name for name, data in ds.data_vars.items()
            if detect_parameter(name, data.attrs) in SUPPORTED_PARAMETERS]


def _find_parameter_variable(ds, parameter):
    matches = [name for name, data in ds.data_vars.items()
               if detect_parameter(name, data.attrs) == parameter]
    return matches[0] if matches else None


def _conductivity_to_millisiemens_per_cm(data):
    units = str(data.attrs.get("units", "")).strip().lower().replace(" ", "")
    if units in {"s/m", "s.m-1", "sm-1", "siemenspermeter"}:
        return data * 10.0
    if units in {
        "ms/cm", "ms.cm-1", "mscm-1", "millisiemenspercentimeter",
        "millisiemenspercentimetre", "millisiemens/centimeter",
        "millisiemens/centimetre",
    }:
        return data
    raise ValueError(
        f"{data.name}: unsupported conductivity units {data.attrs.get('units')!r}; "
        "expected S/m or mS/cm for TEOS-10 salinity derivation"
    )


def _find_coordinate_or_variable(ds, names):
    for name in names:
        if name in ds:
            return ds[name]
    return None


def derive_psal_from_conductivity(ds):
    """Add TEOS-10 practical salinity when L1 contains conductivity only."""
    if _find_parameter_variable(ds, "PSAL") is not None:
        return ds
    conductivity_name = _find_parameter_variable(ds, "CNDC")
    temperature_name = _find_parameter_variable(ds, "TEMP")
    if conductivity_name is None or temperature_name is None:
        return ds

    conductivity = ds[conductivity_name]
    temperature = ds[temperature_name]
    validate_time_series(conductivity)
    validate_time_series(temperature)
    if conductivity.dims != temperature.dims:
        raise ValueError("Conductivity and temperature dimensions must match for PSAL derivation")

    pressure = _find_coordinate_or_variable(ds, ("PRES", "pressure"))
    pressure_source = "PRES"
    if pressure is not None:
        if pressure.dims != conductivity.dims:
            raise ValueError("Pressure dimensions must match conductivity for PSAL derivation")
        pressure_values = np.asarray(pressure.values, dtype=float)
        pressure_units = str(pressure.attrs.get("units", "")).lower()
        if "pa" in pressure_units and "dbar" not in pressure_units:
            pressure_values = pressure_values / 10000.0
    else:
        depth = _find_coordinate_or_variable(ds, ("DEPH", "DEPTH", "depth"))
        latitude = _find_coordinate_or_variable(ds, ("latitude", "LATITUDE", "lat", "LAT"))
        if depth is None:
            vertical_min = ds.attrs.get("geospatial_vertical_min")
            vertical_max = ds.attrs.get("geospatial_vertical_max")
            if vertical_min is not None and vertical_max is not None and float(vertical_min) == float(vertical_max):
                depth = xr.DataArray(float(vertical_min), name="geospatial_vertical")
        if latitude is None:
            latitude_value = ds.attrs.get("geospatial_lat_min", ds.attrs.get("geospatial_lat_max"))
            if latitude_value is not None:
                latitude = xr.DataArray(float(latitude_value), name="geospatial_latitude")
        if depth is None or latitude is None:
            raise ValueError(
                "PSAL derivation needs PRES or both depth (DEPH/DEPTH) and latitude"
            )
        if depth.ndim > 0 and depth.dims != conductivity.dims:
            raise ValueError("Depth dimensions must match conductivity for PSAL derivation")
        depth_values = np.asarray(depth.values, dtype=float)
        latitude_values = np.asarray(latitude.values, dtype=float)
        if latitude_values.ndim == 0:
            latitude_values = np.full(depth_values.shape, float(latitude_values))
        elif latitude.dims != conductivity.dims:
            raise ValueError("Latitude dimensions must match conductivity for PSAL derivation")
        pressure_values = gsw.p_from_z(-depth_values, latitude_values)
        pressure_source = "TEOS-10 pressure from depth and latitude"

    salinity = gsw.SP_from_C(
        np.asarray(_conductivity_to_millisiemens_per_cm(conductivity).values, dtype=float),
        np.asarray(temperature.values, dtype=float),
        pressure_values,
    )
    ds["PSAL"] = xr.DataArray(
        salinity, dims=conductivity.dims, coords=conductivity.coords,
        name="PSAL",
        attrs={
            "standard_name": "sea_water_practical_salinity",
            "long_name": "TEOS-10 practical salinity derived from conductivity",
            "units": "1",
            "comment": "Derived with TEOS-10 gsw.SP_from_C.",
            "conductivity_source": conductivity_name,
            "temperature_source": temperature_name,
            "pressure_source": pressure_source,
        },
    )
    qc_name = f"{conductivity_name}_QC_L1"
    if qc_name in ds and "PSAL_QC_L1" not in ds:
        ds["PSAL_QC_L1"] = ds[qc_name].copy(deep=True)
        ds["PSAL_QC_L1"].attrs.update({
            "long_name": "QC flags inherited from conductivity for derived salinity",
            "source": qc_name,
        })
    return ds


def validate_time_series(data):
    """Return the time index; this workflow deliberately handles 1-D data."""
    if data.ndim != 1 or data.dims[0].lower() != "time":
        raise ValueError(
            f"{data.name}: L2 expects one-dimensional data with dimensions "
            f"('time',), found {data.dims}. Profile/multidimensional reference "
            "matching needs an explicit scientific method and is not guessed."
        )
    if data.dims[0] not in data.coords:
        raise ValueError(f"{data.name}: the time coordinate is missing")
    times = pd.DatetimeIndex(pd.to_datetime(data[data.dims[0]].values, utc=True))
    times = times.tz_localize(None).as_unit("ns")
    if times.hasnans:
        raise ValueError(f"{data.name}: the time coordinate contains missing times")
    if not times.is_monotonic_increasing:
        raise ValueError(f"{data.name}: time must be increasing")
    if times.has_duplicates:
        raise ValueError(f"{data.name}: duplicate times are not supported at L2")
    return times


def normalise_optional_time(value, default):
    if value is None or pd.isna(value) or str(value).strip() == "":
        return default
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def period_mask(data, start_time, end_time):
    times = validate_time_series(data)
    start = normalise_optional_time(start_time, times.min())
    end = normalise_optional_time(end_time, times.max())
    if end < start:
        raise ValueError(f"{data.name}: end_time precedes start_time")
    selected = np.asarray((times >= start) & (times <= end))
    if not selected.any():
        raise ValueError(
            f"{data.name}: period {start.isoformat()} to {end.isoformat()} selects no samples"
        )
    return selected


def require_columns(table, required, description):
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"{description} is missing columns: {sorted(missing)}")


def load_optional_csv(path, description, required):
    if path in (None, "", False):
        return None
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    table = pd.read_csv(path)
    if table.empty:
        raise ValueError(f"{description} is empty: {path}")
    require_columns(table, required, description)
    return table


def matching_rows(table, variable, parameter):
    """A CSV target may be the exact NetCDF name or TEMP/PSAL/DOX."""
    if table is None:
        return None
    target = table["variable"].fillna("").astype(str).str.strip().str.upper()
    return table[(target == variable.upper()) | (target == parameter)]


def dataset_period(times):
    return times.min().isoformat(), times.max().isoformat()


def summary_row(variable, action, status, n_evaluated=0, n_failed=0,
                n_corrected=0, details="", source="", period_start="",
                period_end="", comment=""):
    def clean(value):
        return "" if value is None or pd.isna(value) else str(value)

    return {
        "variable": variable, "test_or_action": action, "status": status,
        "n_evaluated": int(n_evaluated), "n_failed": int(n_failed),
        "n_corrected": int(n_corrected), "details": clean(details),
        "source": clean(source), "period_start": clean(period_start),
        "period_end": clean(period_end), "comment": clean(comment),
    }


def read_l1_qc(ds, variable, values):
    """Initialise QC_L2 from QC_L1, preserving missing values as QC=9."""
    for name in (f"{variable}_QC_L1", f"{variable}_QC"):
        if name not in ds:
            continue
        qc_data = ds[name]
        if qc_data.dims != ds[variable].dims:
            raise ValueError(
                f"{name}: dimensions {qc_data.dims} do not match "
                f"{variable} dimensions {ds[variable].dims}"
            )
        raw = np.asarray(qc_data.values, dtype=float)
        finite_flags = raw[np.isfinite(raw)]
        if np.any(finite_flags != np.floor(finite_flags)):
            raise ValueError(f"{name}: QC values must be integers")
        unknown = set(finite_flags.astype(int)) - VALID_QC_FLAGS
        if unknown:
            raise ValueError(f"{name}: unsupported QC flags {sorted(unknown)}")
        qc = np.where(np.isfinite(raw), raw, QC_FLAGS["no_qc"]).astype(np.int8)
        qc[~np.isfinite(values)] = QC_FLAGS["missing"]
        return qc, name
    qc = np.full(values.shape, QC_FLAGS["no_qc"], dtype=np.int8)
    qc[~np.isfinite(values)] = QC_FLAGS["missing"]
    return qc, "generated: no L1 QC variable"


def worsen_qc(qc, failed, action, values):
    """Apply an automatic failure without treating QC codes as ordered numbers."""
    if action == "no_update":
        return qc.copy()
    if action not in {"suspect", "bad"}:
        raise ValueError("qc_on_fail must be 'no_update', 'suspect' or 'bad'")
    result = qc.copy()
    eligible = failed & np.isfinite(values) & (result != QC_FLAGS["missing"])
    target = QC_FLAGS[action]
    if action == "suspect":
        eligible &= result != QC_FLAGS["bad"]
    result[eligible] = target
    result[~np.isfinite(values)] = QC_FLAGS["missing"]
    return result


def check_array(values):
    return np.full(values.shape, CHECK_FLAGS["not_evaluated"], dtype=np.int8)


def csv_units_match(row, data, description):
    if "units" not in row.index or pd.isna(row["units"]) or not str(row["units"]).strip():
        return
    file_units = str(row["units"]).strip()
    data_units = str(data.attrs.get("units", "")).strip()
    if not data_units:
        raise ValueError(f"{data.name}: cannot verify {description} units; NetCDF units are missing")
    if file_units != data_units:
        raise ValueError(
            f"{data.name}: {description} units {file_units!r} do not match NetCDF units {data_units!r}"
        )


def positive_tolerance(value):
    tolerance = pd.Timedelta(value)
    if tolerance <= pd.Timedelta(0):
        raise ValueError("time_tolerance must be greater than zero")
    return tolerance


# =============================================================================
# 4. APPROVED CALIBRATION CORRECTIONS
# =============================================================================

def apply_calibration_corrections(variable, parameter, data, values, table, source):
    corrected = values.copy()
    total_correction = np.zeros(values.shape, dtype=float)
    rows = matching_rows(table, variable, parameter)
    times = validate_time_series(data)
    if rows is None or rows.empty:
        start, end = dataset_period(times)
        return corrected, total_correction, [summary_row(
            variable, "calibration_correction", "not_evaluated", source=source or "",
            period_start=start, period_end=end,
            comment="No approved calibration correction supplied for this variable.",
        )]

    events = []
    for row_number, row in rows.iterrows():
        correction_type = str(row["correction_type"]).strip().lower()
        selected = period_mask(data, row.get("start_time"), row.get("end_time"))
        csv_units_match(row, data, "calibration")
        before = corrected.copy()
        if correction_type == "offset":
            if "value" not in row.index or pd.isna(row["value"]):
                raise ValueError(f"Calibration row {row_number + 2}: offset needs value")
            offset = float(row["value"])
            corrected[selected & np.isfinite(corrected)] += offset
            details = f"offset={offset:g}"
        elif correction_type == "linear_drift":
            needed = {"value_start", "value_end"}
            if not needed.issubset(row.index) or pd.isna(row["value_start"]) or pd.isna(row["value_end"]):
                raise ValueError(
                    f"Calibration row {row_number + 2}: linear_drift needs value_start and value_end"
                )
            start_value, end_value = float(row["value_start"]), float(row["value_end"])
            idx = np.flatnonzero(selected)
            elapsed = (times[idx] - times[idx[0]]).total_seconds().to_numpy(float)
            fraction = np.zeros(len(idx)) if elapsed[-1] == 0 else elapsed / elapsed[-1]
            additions = start_value + fraction * (end_value - start_value)
            finite = np.isfinite(corrected[idx])
            corrected[idx[finite]] += additions[finite]
            details = f"linear_drift={start_value:g} to {end_value:g}"
        else:
            raise ValueError(
                f"Calibration row {row_number + 2}: correction_type must be offset or linear_drift"
            )
        changed = selected & ~np.isclose(before, corrected, equal_nan=True, rtol=0, atol=0)
        total_correction += np.where(changed, corrected - before, 0.0)
        events.append(summary_row(
            variable, "calibration_correction", "applied",
            n_evaluated=selected.sum(), n_corrected=changed.sum(), details=details,
            source=row.get("source", source or ""),
            period_start=times[selected].min().isoformat(),
            period_end=times[selected].max().isoformat(),
            comment=row.get("comment", ""),
        ))
    return corrected, total_correction, events


# =============================================================================
# 5. AUTOMATIC SCIENTIFIC CHECKS
# =============================================================================

def run_climatology_check(variable, parameter, data, values, config):
    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)
    if not config.get("enabled", False):
        return status, summary_row(
            variable, "climatology", "not_evaluated", source=config.get("file") or "",
            period_start=start, period_end=end, comment="Check disabled in L2_CHECKS.",
        )
    path = config.get("file")
    if not path:
        raise ValueError(f"{parameter} climatology check is enabled but no file is set")
    table = load_optional_csv(
        path, "Climatology file",
        {"variable", "month", "climatology_min", "climatology_max"},
    )
    rows = matching_rows(table, variable, parameter)
    if rows.empty:
        return status, summary_row(
            variable, "climatology", "not_evaluated", source=path,
            period_start=start, period_end=end, comment="No matching climatology rows.",
        )

    evaluated = np.zeros(values.shape, dtype=bool)
    failed = np.zeros(values.shape, dtype=bool)
    bounds_used = []
    for row_number, row in rows.iterrows():
        csv_units_match(row, data, "climatology")
        lower = None if pd.isna(row["climatology_min"]) else float(row["climatology_min"])
        upper = None if pd.isna(row["climatology_max"]) else float(row["climatology_max"])
        if lower is None and upper is None:
            raise ValueError(f"Climatology row {row_number + 2}: at least one bound is required")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"Climatology row {row_number + 2}: minimum exceeds maximum")
        if pd.isna(row["month"]) or str(row["month"]).strip() == "":
            selected = np.ones(values.shape, dtype=bool)
        else:
            month_value = float(row["month"])
            if not month_value.is_integer() or month_value < 1 or month_value > 12:
                raise ValueError(f"Climatology row {row_number + 2}: month must be 1 to 12")
            month = int(month_value)
            selected = np.asarray(times.month == month)
        month_label = "all months" if pd.isna(row["month"]) or str(row["month"]).strip() == "" else f"month {month}"
        bounds_used.append(
            f"{month_label}: min={lower if lower is not None else 'none'}, "
            f"max={upper if upper is not None else 'none'}"
        )
        usable = selected & np.isfinite(values)
        this_failed = np.zeros(values.shape, dtype=bool)
        if lower is not None:
            this_failed |= usable & (values < lower)
        if upper is not None:
            this_failed |= usable & (values > upper)
        evaluated |= usable
        failed |= this_failed
    status[evaluated] = CHECK_FLAGS["passed"]
    status[failed] = CHECK_FLAGS["failed"]
    return status, summary_row(
        variable, "climatology", "completed", n_evaluated=evaluated.sum(),
        n_failed=failed.sum(),
        details=(f"{'; '.join(bounds_used)}; "
                 f"qc_on_fail={config.get('qc_on_fail', 'suspect')}"),
        source=path, period_start=start, period_end=end,
    )


def matched_reference_rows(data, table, tolerance):
    """Match each independent reference row to its nearest data sample once."""
    times = validate_time_series(data)
    reference_times = pd.DatetimeIndex(
        pd.to_datetime(table["time"], utc=True)
    ).tz_localize(None).as_unit("ns")
    if reference_times.hasnans:
        raise ValueError("Reference file contains an invalid or missing time")
    tolerance_ns = positive_tolerance(tolerance).value
    data_ns = times.asi8
    matches = []
    for ref_position, ref_ns in enumerate(reference_times.asi8):
        insertion = int(np.searchsorted(data_ns, ref_ns))
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(data_ns)]
        if not candidates:
            continue
        data_position = min(candidates, key=lambda i: abs(data_ns[i] - ref_ns))
        if abs(data_ns[data_position] - ref_ns) <= tolerance_ns:
            matches.append((ref_position, data_position))
    return matches, reference_times


def reference_table(path, variable, parameter, data, description):
    table = load_optional_csv(path, description, {"time", "variable", "value"})
    rows = matching_rows(table, variable, parameter).copy()
    for _, row in rows.iterrows():
        csv_units_match(row, data, description.lower())
    numeric = pd.to_numeric(rows["value"], errors="coerce")
    if numeric.isna().any():
        raise ValueError(f"{description}: matching rows contain missing/non-numeric values")
    rows["value"] = numeric
    return rows


def run_reference_check(variable, parameter, data, values, config):
    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)
    if not config.get("enabled", False):
        return status, summary_row(
            variable, "reference", "not_evaluated", source=config.get("file") or "",
            period_start=start, period_end=end, comment="Check disabled in L2_CHECKS.",
        )
    path = config.get("file")
    if not path:
        raise ValueError(f"{parameter} reference check is enabled but no file is set")
    if "max_abs_difference" not in config:
        raise ValueError(f"{parameter} reference check needs max_abs_difference")
    threshold = float(config["max_abs_difference"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("max_abs_difference must be finite and non-negative")
    rows = reference_table(path, variable, parameter, data, "Reference file")
    if rows.empty:
        return status, summary_row(
            variable, "reference", "not_evaluated", source=path,
            period_start=start, period_end=end, comment="No matching reference rows.",
        )
    tolerance = config.get("time_tolerance", "12h")
    matches, _ = matched_reference_rows(data, rows, tolerance)
    failed_indices, evaluated_indices = set(), set()
    reference_values = rows["value"].to_numpy(float)
    for ref_position, data_position in matches:
        if not np.isfinite(values[data_position]):
            continue
        evaluated_indices.add(data_position)
        if abs(values[data_position] - reference_values[ref_position]) > threshold:
            failed_indices.add(data_position)
    if evaluated_indices:
        status[list(evaluated_indices)] = CHECK_FLAGS["passed"]
    if failed_indices:
        status[list(failed_indices)] = CHECK_FLAGS["failed"]
    evaluated_times = times[list(evaluated_indices)] if evaluated_indices else times
    return status, summary_row(
        variable, "reference", "completed" if evaluated_indices else "not_evaluated",
        n_evaluated=len(evaluated_indices), n_failed=len(failed_indices),
        details=(f"max_abs_difference={threshold:g}; time_tolerance={tolerance}; "
                 f"matched_reference_rows={len(matches)}"), source=path,
        period_start=evaluated_times.min().isoformat(),
        period_end=evaluated_times.max().isoformat(),
        comment="" if evaluated_indices else "No reference row matched a finite data sample.",
    )


def run_drift_check(variable, parameter, data, values, config):
    """Detect residual drift; never create or apply a drift correction."""
    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)
    if not config.get("enabled", False):
        return status, summary_row(
            variable, "drift", "not_evaluated", source=config.get("reference_file") or "",
            period_start=start, period_end=end, comment="Check disabled in L2_CHECKS.",
        )
    path = config.get("reference_file")
    if not path:
        raise ValueError(f"{parameter} drift check is enabled but no reference_file is set")
    if "max_abs_slope_per_day" not in config:
        raise ValueError(f"{parameter} drift check needs max_abs_slope_per_day")
    threshold = float(config["max_abs_slope_per_day"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("max_abs_slope_per_day must be finite and non-negative")
    min_points = int(config.get("min_points", 5))
    if min_points < 2:
        raise ValueError("drift min_points must be at least 2")
    rows = reference_table(path, variable, parameter, data, "Drift reference file")
    if rows.empty:
        return status, summary_row(
            variable, "drift", "not_evaluated", source=path,
            period_start=start, period_end=end, comment="No matching reference rows.",
        )
    tolerance = config.get("time_tolerance", "12h")
    matches, reference_times = matched_reference_rows(data, rows, tolerance)
    reference_values = rows["value"].to_numpy(float)
    usable = [(ref_pos, data_pos) for ref_pos, data_pos in matches
              if np.isfinite(values[data_pos])]
    if len(usable) < min_points:
        return status, summary_row(
            variable, "drift", "not_evaluated", n_evaluated=len(usable),
            details=f"minimum_reference_points={min_points}; matched={len(usable)}",
            source=path, period_start=start, period_end=end,
            comment="Insufficient matched reference points for regression.",
        )
    ref_positions = np.array([item[0] for item in usable])
    data_positions = np.array([item[1] for item in usable])
    residuals = values[data_positions] - reference_values[ref_positions]
    regression_times = reference_times[ref_positions]
    elapsed_days = (regression_times - regression_times.min()).total_seconds().to_numpy(float) / 86400
    if np.ptp(elapsed_days) == 0:
        raise ValueError(f"{variable}: drift references must span more than one time")
    slope = float(np.polyfit(elapsed_days, residuals, 1)[0])
    interval = np.asarray((times >= regression_times.min()) & (times <= regression_times.max()))
    evaluated = interval & np.isfinite(values)
    status[evaluated] = CHECK_FLAGS["passed"]
    failed = abs(slope) > threshold
    if failed:
        status[evaluated] = CHECK_FLAGS["failed"]
    return status, summary_row(
        variable, "drift", "failed" if failed else "passed",
        n_evaluated=evaluated.sum(), n_failed=evaluated.sum() if failed else 0,
        details=(f"residual_slope_per_day={slope:.8g}; threshold={threshold:.8g}; "
                 f"reference_points={len(usable)}; no correction applied"),
        source=path, period_start=regression_times.min().isoformat(),
        period_end=regression_times.max().isoformat(),
    )


# =============================================================================
# 6. EXPLICIT EXPERT/MANUAL DECISIONS
# =============================================================================

def apply_manual_decisions(variable, parameter, data, values, qc, table, source):
    corrected = values.copy()
    corrected_qc = qc.copy()
    total_correction = np.zeros(values.shape, dtype=float)
    rows = matching_rows(table, variable, parameter)
    times = validate_time_series(data)
    if rows is None or rows.empty:
        start, end = dataset_period(times)
        return corrected, corrected_qc, total_correction, [summary_row(
            variable, "expert_manual_decision", "not_evaluated", source=source or "",
            period_start=start, period_end=end,
            comment="No expert/manual decision supplied for this variable.",
        )]
    events = []
    for row_number, row in rows.iterrows():
        action = str(row["action"]).strip().lower()
        selected = period_mask(data, row.get("start_time"), row.get("end_time"))
        before_values, before_qc = corrected.copy(), corrected_qc.copy()
        if action in {"suspect", "bad"}:
            corrected_qc = worsen_qc(corrected_qc, selected, action, corrected)
        elif action == "good":
            corrected_qc[selected & np.isfinite(corrected)] = QC_FLAGS["good"]
        elif action == "offset":
            if "value" not in row.index or pd.isna(row["value"]):
                raise ValueError(f"Manual row {row_number + 2}: offset needs value")
            csv_units_match(row, data, "manual correction")
            corrected[selected & np.isfinite(corrected)] += float(row["value"])
        elif action == "linear_drift":
            needed = {"value_start", "value_end"}
            if not needed.issubset(row.index) or pd.isna(row["value_start"]) or pd.isna(row["value_end"]):
                raise ValueError(
                    f"Manual row {row_number + 2}: linear_drift needs value_start and value_end"
                )
            csv_units_match(row, data, "manual correction")
            start_value, end_value = float(row["value_start"]), float(row["value_end"])
            idx = np.flatnonzero(selected)
            elapsed = (times[idx] - times[idx[0]]).total_seconds().to_numpy(float)
            fraction = np.zeros(len(idx)) if elapsed[-1] == 0 else elapsed / elapsed[-1]
            additions = start_value + fraction * (end_value - start_value)
            finite = np.isfinite(corrected[idx])
            corrected[idx[finite]] += additions[finite]
        else:
            raise ValueError(
                f"Manual row {row_number + 2}: action must be good, suspect, bad, offset or linear_drift"
            )
        corrected_qc[~np.isfinite(corrected)] = QC_FLAGS["missing"]
        value_changed = selected & ~np.isclose(before_values, corrected, equal_nan=True, rtol=0, atol=0)
        qc_changed = selected & (before_qc != corrected_qc)
        total_correction += np.where(value_changed, corrected - before_values, 0.0)
        events.append(summary_row(
            variable, f"expert_{action}", "applied", n_evaluated=selected.sum(),
            n_failed=qc_changed.sum() if action in {"suspect", "bad"} else 0,
            n_corrected=value_changed.sum(), details=f"qc_changed={int(qc_changed.sum())}",
            source=row.get("source", source or ""),
            period_start=times[selected].min().isoformat(),
            period_end=times[selected].max().isoformat(), comment=row.get("comment", ""),
        ))
    return corrected, corrected_qc, total_correction, events


# =============================================================================
# 7. CREATE L2 VARIABLES AND PROVENANCE
# =============================================================================

def add_l2_variables(ds_l2, source, variable, values, qc, correction, qc_source, checks):
    data_name = f"{variable}_L2"
    qc_name = f"{variable}_QC_L2"
    correction_name = f"{variable}_L2_correction"
    diagnostic_names = []
    for test_name, test_values in checks.items():
        name = f"{variable}_L2_{test_name}_check"
        diagnostic_names.append(name)
        ds_l2[name] = xr.DataArray(
            test_values.astype(np.int8), dims=source.dims, coords=source.coords,
            attrs={
                "long_name": f"L2 {test_name} check for {variable}",
                "flag_values": np.array([0, 1, 2], dtype=np.int8),
                "flag_meanings": "not_evaluated passed failed",
            },
        )
    data_attrs = dict(source.attrs)
    data_attrs["long_name"] = f"{source.attrs.get('long_name', variable)} - L2"
    data_attrs.pop("actual_range", None)
    existing_ancillary = str(data_attrs.get("ancillary_variables", "")).split()
    data_attrs["ancillary_variables"] = " ".join(dict.fromkeys(
        existing_ancillary + [qc_name, correction_name] + diagnostic_names
    ))
    ds_l2[data_name] = xr.DataArray(
        values, dims=source.dims, coords=source.coords, attrs=data_attrs,
    )
    source_qc_attrs = dict(ds_l2[qc_source].attrs) if qc_source in ds_l2 else {}
    source_qc_attrs.update({
        "long_name": f"L2 quality control flags for {variable}",
        "conventions": source_qc_attrs.get("conventions", "OceanSITES QC Flags"),
        "flag_values": np.array([0, 1, 2, 3, 4, 7, 8, 9], dtype=np.int8),
        "flag_meanings": (
            "unknown good_data probably_good_data potentially_correctable_bad_data "
            "bad_data nominal_value interpolated_value missing_value"
        ),
        "L1_qc_source": qc_source,
    })
    source_qc_attrs.pop("_FillValue", None)
    source_qc_attrs.pop("actual_range", None)
    ds_l2[qc_name] = xr.DataArray(
        qc.astype(np.int8), dims=source.dims, coords=source.coords, attrs=source_qc_attrs,
    )
    correction_attrs = {
        "long_name": f"Total numerical correction applied to create {data_name}",
        "comment": "L2 minus L1. Zero means no numerical correction.",
    }
    if source.attrs.get("units"):
        correction_attrs["units"] = source.attrs["units"]
    ds_l2[correction_name] = xr.DataArray(
        correction, dims=source.dims, coords=source.coords, attrs=correction_attrs,
    )


# =============================================================================
# 8. MAIN L2 WORKFLOW -- KEEP THIS ORDER EASY TO SEE
# =============================================================================

def run_l2_qc(l1_file, checks=None, calibration_file=None,
              manual_decisions_file=None, operator=""):
    checks = L2_CHECKS if checks is None else checks

    # LOAD L1
    with xr.open_dataset(l1_file) as opened:
        ds_l1 = opened.load()
    ds_l1 = derive_psal_from_conductivity(ds_l1)

    # INITIALISE L2 FROM L1 (the L1 variables remain untouched)
    ds_l2 = ds_l1.copy(deep=True)
    summary = []
    calibration = load_optional_csv(
        calibration_file, "Calibration file",
        {"variable", "start_time", "end_time", "correction_type"},
    )
    manual = load_optional_csv(
        manual_decisions_file, "Manual decisions file",
        {"variable", "start_time", "end_time", "action"},
    )
    variables = data_variables(ds_l1)
    if not variables:
        raise ValueError("No supported TEMP, PSAL or DOX variables were found")

    # FOR EACH SUPPORTED VARIABLE
    for variable in variables:
        source = ds_l1[variable]
        parameter = detect_parameter(variable, source.attrs)
        validate_time_series(source)
        values_l1 = np.asarray(source.values, dtype=float)
        values_l2 = values_l1.copy()
        qc_l2, qc_source = read_l1_qc(ds_l1, variable, values_l1)
        total_correction = np.zeros(values_l1.shape, dtype=float)
        variable_checks = checks.get(parameter, {})
        print(f"\n{variable} ({parameter})")
        print("-" * (len(variable) + len(parameter) + 3))

        # 1. Apply approved calibration correction, if supplied.
        values_l2, correction, rows = apply_calibration_corrections(
            variable, parameter, source, values_l2, calibration, calibration_file,
        )
        total_correction += correction
        summary.extend(rows)

        # 2. Run climatology, reference comparison and drift checks.
        climate_config = variable_checks.get("climatology", {"enabled": False})
        climate_status, row = run_climatology_check(
            variable, parameter, source, values_l2, climate_config,
        )
        summary.append(row)
        reference_config = variable_checks.get("reference", {"enabled": False})
        reference_status, row = run_reference_check(
            variable, parameter, source, values_l2, reference_config,
        )
        summary.append(row)
        drift_config = variable_checks.get("drift", {"enabled": False})
        drift_status, row = run_drift_check(
            variable, parameter, source, values_l2, drift_config,
        )
        summary.append(row)

        # 3. Combine automatic results into QC_L2. They can only worsen QC.
        for test_status, test_config in (
            (climate_status, climate_config),
            (reference_status, reference_config),
            (drift_status, drift_config),
        ):
            qc_l2 = worsen_qc(
                qc_l2, test_status == CHECK_FLAGS["failed"],
                test_config.get("qc_on_fail", "suspect"), values_l2,
            )

        # 4. Apply optional explicit expert/manual decisions.
        values_l2, qc_l2, correction, rows = apply_manual_decisions(
            variable, parameter, source, values_l2, qc_l2, manual,
            manual_decisions_file,
        )
        total_correction += correction
        summary.extend(rows)
        qc_l2[~np.isfinite(values_l2)] = QC_FLAGS["missing"]

        # 5. Create L2 data, QC, correction and diagnostic variables.
        add_l2_variables(
            ds_l2, source, variable, values_l2, qc_l2, total_correction,
            qc_source,
            {"climatology": climate_status, "reference": reference_status,
             "drift": drift_status},
        )
        ds_l2[f"{variable}_L2_climatology_check"].attrs.update({
            "source_file": str(climate_config.get("file") or "not supplied"),
            "qc_on_fail": climate_config.get("qc_on_fail", "suspect"),
        })
        ds_l2[f"{variable}_L2_reference_check"].attrs.update({
            "source_file": str(reference_config.get("file") or "not supplied"),
            "max_abs_difference": reference_config.get("max_abs_difference", "not set"),
            "qc_on_fail": reference_config.get("qc_on_fail", "suspect"),
        })
        ds_l2[f"{variable}_L2_drift_check"].attrs.update({
            "source_file": str(drift_config.get("reference_file") or "not supplied"),
            "max_abs_slope_per_day": drift_config.get("max_abs_slope_per_day", "not set"),
            "qc_on_fail": drift_config.get("qc_on_fail", "suspect"),
            "comment": "Drift diagnostic only; this variable contains no correction.",
        })
        print(
            f"corrected={np.count_nonzero(total_correction)}; "
            f"climatology_failed={np.count_nonzero(climate_status == 2)}; "
            f"reference_failed={np.count_nonzero(reference_status == 2)}; "
            f"drift_failed={np.count_nonzero(drift_status == 2)}"
        )

    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    previous_history = str(ds_l2.attrs.get("history", "")).strip()
    history_line = f"{now} EMSO L2 scientific QC by {operator or 'operator not recorded'}"
    ds_l2.attrs.update({
        "processing_level": "L2", "L2_source_file": str(l1_file),
        "L2_qc_date": now, "L2_operator": operator,
        "L2_calibration_file": str(calibration_file or "not supplied"),
        "L2_manual_decisions_file": str(manual_decisions_file or "not supplied"),
        "history": f"{previous_history}\n{history_line}".strip(),
    })
    return ds_l2, pd.DataFrame(summary, columns=SUMMARY_COLUMNS)


# =============================================================================
# 9. PLOTS AND OUTPUTS
# =============================================================================

def output_paths(l1_file):
    stem = Path(l1_file).stem
    stem = f"{stem[:-5]}L2_QC" if stem.endswith("L1_QC") else f"{stem}_L2_QC"
    return OUTDIR / f"{stem}.nc", SUMMARY_DIR / f"{stem}_summary.csv"


def create_overview_plots(ds_l2, l1_file, show=False):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure_paths = []
    for variable in data_variables(ds_l2):
        figure_path = FIGURE_DIR / f"{Path(l1_file).stem}_{variable}_L2_QC.png"
        save_l2_overview_plot(
            ds_l2, variable, Path(l1_file).stem, figure_path, show=show,
        )
        figure_paths.append(figure_path)
    return figure_paths


def save_outputs(ds_l2, summary, l1_file):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    netcdf_path, summary_path = output_paths(l1_file)
    ds_l2.attrs["L2_qc_summary"] = str(summary_path)
    ds_l2.to_netcdf(netcdf_path)
    summary.to_csv(summary_path, index=False)
    return netcdf_path, summary_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run explicit EMSO L2 scientific QC")
    parser.add_argument("--input", default=str(L1_FILE), help="L1 NetCDF file")
    parser.add_argument(
        "--validate-only", action="store_true",
        help="run all checks but write no NetCDF, CSV or figures",
    )
    parser.add_argument("--no-figures", action="store_true", help="do not create overview figures")
    parser.add_argument("--show-figures", action="store_true", help="display figures as well as saving them")
    args = parser.parse_args(argv)
    l1_file = Path(args.input)
    if not l1_file.is_file():
        raise FileNotFoundError(f"L1 file not found: {l1_file}")
    ds_l2, summary = run_l2_qc(
        l1_file, checks=L2_CHECKS, calibration_file=CALIBRATION_FILE,
        manual_decisions_file=MANUAL_DECISIONS_FILE, operator=OPERATOR,
    )
    print("\nL2 QC SUMMARY")
    print("==============")
    print(summary.to_string(index=False))
    if args.validate_only:
        print("\nValidation successful; no files were written.")
        return 0

    # Create overview plots before saving the final L2 product.
    figure_paths = [] if args.no_figures else create_overview_plots(
        ds_l2, l1_file, show=args.show_figures,
    )
    netcdf_path, summary_path = save_outputs(ds_l2, summary, l1_file)
    print("\nSaved")
    print("-----")
    print(f"L2 NetCDF: {netcdf_path}")
    print(f"QC summary: {summary_path}")
    if figure_paths:
        print(f"Figures: {FIGURE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
