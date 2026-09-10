# -*- coding: utf-8 -*-
"""L2 scientific quality control for EMSO delayed-mode time-series data.

The workflow preserves the L1 variables, creates separate L2 variables and QC
flags, and writes an anomaly-by-anomaly audit log.  Scientific decisions are
supplied explicitly in ``ANOMALIES``.  An optional external climatology table
can identify and document additional suspect periods.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# SETTINGS
# =============================================================================

L1_FILE = "Data_L1/E2M3A_CTD_2006_2023_TS_L1_QC.nc"
OUTDIR = Path("Data_L2")
LOGDIR = Path("Logs")

# These values are written into every anomaly record. Dataset attributes are
# used as a fallback for emso_site and instrument, when available.
L2_METADATA = {
    "emso_site": "",
    "instrument": "",
    "data_operator": "",
    "qc_date": "",  # ISO date, for example "2026-09-10"
}

# Each anomaly must identify one exact NetCDF variable and one sample scope.
# See README.md for a complete example and the supported correction fields.
ANOMALIES = []

# Optional external monthly climatology bounds. When enabled, ``file`` must
# point to a CSV following Data/climatology_template.csv.
CLIMATOLOGY_CONFIG = {
    "enabled": False,
    "file": None,
    "qc_action": "suspect",
}


# EMSO/OceanSITES-style flag values used by this workflow.
QC_FLAGS = {
    "no_qc": 0,
    "good": 1,
    "probably_good": 2,
    "suspect": 3,
    "bad": 4,
    "missing": 9,
}

ALLOWED_EVIDENCE = {
    "l1_flag",
    "visual_inspection",
    "calibration_or_cruise_report",
    "reference_samples",
    "independent_instrument",
    "climatology",
    "expert_knowledge",
    "other",
}
ALLOWED_CORRECTIONS = {
    "none",
    "offset",
    "linear_drift",
    "oxygen_adaptation_time",
    "time_shift",
}
ALLOWED_NO_CORRECTION_REASONS = {
    "natural_variability",
    "insufficient_or_conflicting_evidence",
    "not_applicable",
}
ALLOWED_QC_ACTIONS = {"no_update", "good", "suspect", "bad", "missing"}

LOG_COLUMNS = [
    "recorded_at_utc",
    "dataset",
    "input_file",
    "emso_site",
    "instrument",
    "data_operator",
    "qc_date",
    "anomaly_number",
    "variable",
    "parameter",
    "scope_start",
    "scope_end",
    "scope_definition",
    "source_evidence",
    "evidence_details",
    "anomaly_description",
    "decision",
    "no_correction_reason",
    "correction_type",
    "correction_parameters",
    "qc_action",
    "qc_flag_value",
    "scientific_justification",
    "supporting_documents",
    "n_selected",
    "n_corrected",
    "n_flags_changed",
    "previous_flags",
    "resulting_flags",
    "auto_generated",
]


# =============================================================================
# VALIDATION AND GENERAL HELPERS
# =============================================================================

def detect_parameter(var_name, attrs=None):
    """Infer TEMP, PSAL, DOX, or CNDC from a name and metadata."""
    attrs = attrs or {}
    searchable = " ".join(
        str(value) for value in (
            var_name,
            attrs.get("standard_name", ""),
            attrs.get("long_name", ""),
            attrs.get("sdn_parameter_urn", ""),
        )
    ).upper()

    if "TEMP" in searchable or "TEMPERATURE" in searchable:
        return "TEMP"
    if "PSAL" in searchable or "SALT" in searchable or "SALINITY" in searchable:
        return "PSAL"
    if "DOX" in searchable or "DOXY" in searchable or "OXYGEN" in searchable:
        return "DOX"
    if "CNDC" in searchable or "CONDUCTIVITY" in searchable:
        return "CNDC"
    return None


def _as_json(value):
    """Serialize audit fields consistently for safe storage in CSV cells."""
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def _flag_counts(values):
    unique, counts = np.unique(values.astype(np.int16), return_counts=True)
    return _as_json({str(int(flag)): int(count) for flag, count in zip(unique, counts)})


def _nonempty(value):
    if value is None:
        return False
    try:
        if bool(pd.isna(value)):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _first_dataset_attr(ds, names):
    for name in names:
        if _nonempty(ds.attrs.get(name)):
            return str(ds.attrs[name])
    return ""


def resolve_metadata(ds, metadata, l1_file):
    """Resolve record metadata, using dataset attributes where appropriate."""
    resolved = dict(metadata or {})
    resolved["emso_site"] = resolved.get("emso_site") or _first_dataset_attr(
        ds, ("site", "site_name", "platform_name", "platform_code")
    )
    resolved["instrument"] = resolved.get("instrument") or _first_dataset_attr(
        ds, ("instrument", "instrument_name", "instrument_model", "source")
    )
    resolved["dataset"] = _first_dataset_attr(ds, ("id", "dataset_id", "title"))
    resolved["dataset"] = resolved["dataset"] or Path(l1_file).stem
    resolved["input_file"] = str(l1_file)
    return resolved


def validate_record_metadata(metadata):
    required = ("emso_site", "instrument", "data_operator", "qc_date")
    missing = [field for field in required if not _nonempty(metadata.get(field))]
    if missing:
        raise ValueError(
            "Complete L2_METADATA before recording scientific decisions. "
            f"Missing: {', '.join(missing)}"
        )
    try:
        datetime.fromisoformat(str(metadata["qc_date"]))
    except ValueError as exc:
        raise ValueError("L2_METADATA['qc_date'] must be an ISO date") from exc


def validate_anomalies(anomalies, ds):
    """Validate anomaly completeness before any data are changed."""
    seen = set()
    for anomaly in anomalies:
        anomaly_number = str(anomaly.get("anomaly_number", "")).strip()
        if not anomaly_number:
            raise ValueError("Every anomaly requires anomaly_number")
        if anomaly_number in seen:
            raise ValueError(f"Duplicate anomaly_number: {anomaly_number}")
        seen.add(anomaly_number)

        variable = anomaly.get("variable")
        if variable not in ds.data_vars:
            raise ValueError(
                f"Anomaly {anomaly_number}: variable {variable!r} is not in the dataset"
            )

        for field in ("description", "scientific_justification"):
            if not _nonempty(anomaly.get(field)):
                raise ValueError(f"Anomaly {anomaly_number}: {field} is required")

        evidence = anomaly.get("evidence", [])
        if not evidence:
            raise ValueError(f"Anomaly {anomaly_number}: evidence is required")
        unknown_evidence = set(evidence) - ALLOWED_EVIDENCE
        if unknown_evidence:
            raise ValueError(
                f"Anomaly {anomaly_number}: unsupported evidence {sorted(unknown_evidence)}"
            )

        correction_type = anomaly.get("correction_type", "none")
        if correction_type not in ALLOWED_CORRECTIONS:
            raise ValueError(
                f"Anomaly {anomaly_number}: unsupported correction_type {correction_type!r}"
            )
        qc_action = anomaly.get("qc_action", "no_update")
        if qc_action not in ALLOWED_QC_ACTIONS:
            raise ValueError(
                f"Anomaly {anomaly_number}: unsupported qc_action {qc_action!r}"
            )

        reason = anomaly.get("no_correction_reason", "not_applicable")
        if reason not in ALLOWED_NO_CORRECTION_REASONS:
            raise ValueError(
                f"Anomaly {anomaly_number}: unsupported no_correction_reason {reason!r}"
            )
        if correction_type == "none" and reason == "not_applicable":
            raise ValueError(
                f"Anomaly {anomaly_number}: select a no_correction_reason when no "
                "numerical correction is applied"
            )

        scope_styles = sum(
            [
                _nonempty(anomaly.get("start_time")) or _nonempty(anomaly.get("end_time")),
                anomaly.get("start_index") is not None or anomaly.get("end_index") is not None,
                anomaly.get("indices") is not None,
            ]
        )
        if scope_styles != 1:
            raise ValueError(
                f"Anomaly {anomaly_number}: use exactly one scope style: time range, "
                "index range, or indices"
            )

        def require_finite_number(field):
            if field not in anomaly:
                raise ValueError(f"Anomaly {anomaly_number}: {field} is required")
            try:
                valid = np.isfinite(float(anomaly[field]))
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(
                    f"Anomaly {anomaly_number}: {field} must be a finite number"
                )

        if correction_type == "offset":
            require_finite_number("offset")
        if correction_type == "linear_drift" and not all(
            key in anomaly for key in ("drift_start", "drift_end")
        ):
            raise ValueError(
                f"Anomaly {anomaly_number}: drift_start and drift_end are required"
            )
        if correction_type == "linear_drift":
            require_finite_number("drift_start")
            require_finite_number("drift_end")
        if correction_type == "oxygen_adaptation_time":
            if detect_parameter(variable, ds[variable].attrs) != "DOX":
                raise ValueError(
                    f"Anomaly {anomaly_number}: oxygen adaptation correction is only valid for DOX"
                )
            require_finite_number("adaptation_time_seconds")
            if float(anomaly["adaptation_time_seconds"]) <= 0:
                raise ValueError(
                    f"Anomaly {anomaly_number}: adaptation_time_seconds must be positive"
                )
        if correction_type == "time_shift":
            require_finite_number("time_shift_seconds")


def _time_dimension(data_array):
    for dim in data_array.dims:
        if dim.lower() == "time":
            return dim
    for dim in data_array.dims:
        coord = data_array.coords.get(dim)
        if coord is not None and np.issubdtype(coord.dtype, np.datetime64):
            return dim
    raise ValueError(f"Variable {data_array.name!r} has no identifiable time dimension")


def _time_values(data_array, time_dim):
    if time_dim not in data_array.coords:
        raise ValueError(f"Variable {data_array.name!r} has no coordinate for {time_dim!r}")
    return pd.DatetimeIndex(pd.to_datetime(data_array[time_dim].values))


def build_scope(data_array, anomaly):
    """Build an n-dimensional selection mask for one anomaly."""
    time_dim = _time_dimension(data_array)
    axis = data_array.get_axis_num(time_dim)
    times = _time_values(data_array, time_dim)
    n_time = len(times)
    selected_time = np.zeros(n_time, dtype=bool)

    if anomaly.get("indices") is not None:
        indices = np.asarray(anomaly["indices"], dtype=int)
        if np.any(indices < 0) or np.any(indices >= n_time):
            raise IndexError(f"Anomaly {anomaly['anomaly_number']}: index outside time axis")
        selected_time[indices] = True
        definition = {"indices": indices.tolist()}
    elif anomaly.get("start_index") is not None or anomaly.get("end_index") is not None:
        start = int(anomaly.get("start_index", 0))
        end = int(anomaly.get("end_index", n_time - 1))
        if start < 0 or end >= n_time or end < start:
            raise IndexError(f"Anomaly {anomaly['anomaly_number']}: invalid index range")
        selected_time[start : end + 1] = True
        definition = {"start_index": start, "end_index": end}
    else:
        start = pd.Timestamp(anomaly.get("start_time", times.min()))
        end = pd.Timestamp(anomaly.get("end_time", times.max()))
        if end < start:
            raise ValueError(f"Anomaly {anomaly['anomaly_number']}: end_time precedes start_time")
        selected_time = np.asarray((times >= start) & (times <= end))
        definition = {"start_time": start.isoformat(), "end_time": end.isoformat()}

    if not selected_time.any():
        raise ValueError(f"Anomaly {anomaly['anomaly_number']}: scope selects no samples")

    reshape = [1] * data_array.ndim
    reshape[axis] = n_time
    scope = np.broadcast_to(selected_time.reshape(reshape), data_array.shape).copy()
    chosen_times = times[selected_time]
    return scope, axis, times, definition, chosen_times.min(), chosen_times.max()


def _coerce_input_flags(flag_values, data_values):
    """Preserve valid input flags without turning unknown flags into good data."""
    numeric = np.asarray(flag_values, dtype=float)
    flags = np.where(np.isfinite(numeric), numeric, QC_FLAGS["no_qc"]).astype(np.int16)
    flags[~np.isfinite(data_values)] = QC_FLAGS["missing"]
    return flags


def _apply_qc_action(flags, action, scope, finite_data):
    if action == "no_update":
        return flags.copy()
    result = flags.copy()
    if action == "missing":
        if np.any(scope & finite_data):
            raise ValueError(
                "qc_action 'missing' can only target samples whose data value is missing; "
                "use 'bad' for finite but scientifically invalid observations"
            )
        result[scope] = QC_FLAGS["missing"]
    else:
        # A NaN cannot be labelled good/suspect/bad; it remains missing.
        result[scope & finite_data] = QC_FLAGS[action]
        result[scope & ~finite_data] = QC_FLAGS["missing"]
    return result


# =============================================================================
# NUMERICAL CORRECTIONS
# =============================================================================

def _seconds_from_times(times):
    nanoseconds = times.asi8.astype(float)
    return (nanoseconds - nanoseconds[0]) / 1e9


def _broadcast_time_values(values_1d, shape, time_axis):
    reshape = [1] * len(shape)
    reshape[time_axis] = len(values_1d)
    return np.broadcast_to(np.asarray(values_1d).reshape(reshape), shape)


def _linear_drift(shape, time_axis, selected_time, drift_start, drift_end):
    drift_time = np.zeros(len(selected_time), dtype=float)
    drift_time[selected_time] = np.linspace(
        float(drift_start), float(drift_end), int(selected_time.sum())
    )
    return _broadcast_time_values(drift_time, shape, time_axis)


def _oxygen_adaptation_correction(values, times, time_axis, tau_seconds):
    """Approximate inverse first-order sensor lag: x = y + tau * dy/dt."""
    time_seconds = _seconds_from_times(times)
    if len(time_seconds) < 2 or np.any(np.diff(time_seconds) <= 0):
        raise ValueError("Oxygen adaptation correction requires increasing, unique times")
    moved = np.moveaxis(values, time_axis, 0)
    derivative = np.gradient(moved, time_seconds, axis=0)
    corrected = moved + float(tau_seconds) * derivative
    return np.moveaxis(corrected, 0, time_axis)


def _time_shift_correction(values, times, time_axis, shift_seconds):
    """Interpolate after adding shift_seconds to the source timestamps."""
    seconds = _seconds_from_times(times)
    shifted_seconds = seconds + float(shift_seconds)
    moved = np.moveaxis(values, time_axis, 0)
    flat = moved.reshape((moved.shape[0], -1))
    corrected = flat.copy()

    for column in range(flat.shape[1]):
        series = flat[:, column]
        valid = np.isfinite(series) & np.isfinite(shifted_seconds)
        if valid.sum() < 2:
            continue
        interpolated = np.interp(
            seconds,
            shifted_seconds[valid],
            series[valid],
            left=np.nan,
            right=np.nan,
        )
        usable = np.isfinite(interpolated)
        corrected[usable, column] = interpolated[usable]

    corrected = corrected.reshape(moved.shape)
    return np.moveaxis(corrected, 0, time_axis)


def apply_anomaly_correction(values, anomaly, scope, time_axis, times):
    """Return corrected values and the parameters written to the audit log."""
    correction_type = anomaly.get("correction_type", "none")
    result = values.copy()
    parameters = {}

    if correction_type == "none":
        return result, parameters
    if correction_type == "offset":
        offset = float(anomaly["offset"])
        candidate = values + offset
        parameters = {"offset": offset}
    elif correction_type == "linear_drift":
        selected_time = np.any(
            np.moveaxis(scope, time_axis, 0).reshape((len(times), -1)), axis=1
        )
        drift = _linear_drift(
            values.shape,
            time_axis,
            selected_time,
            anomaly["drift_start"],
            anomaly["drift_end"],
        )
        candidate = values + drift
        parameters = {
            "drift_start": float(anomaly["drift_start"]),
            "drift_end": float(anomaly["drift_end"]),
        }
    elif correction_type == "oxygen_adaptation_time":
        tau = float(anomaly["adaptation_time_seconds"])
        candidate = _oxygen_adaptation_correction(values, times, time_axis, tau)
        parameters = {"adaptation_time_seconds": tau, "method": "y + tau * dy/dt"}
    elif correction_type == "time_shift":
        shift = float(anomaly["time_shift_seconds"])
        candidate = _time_shift_correction(values, times, time_axis, shift)
        parameters = {
            "time_shift_seconds": shift,
            "sign_convention": "seconds added to source timestamps before interpolation",
        }
    else:  # Protected by validate_anomalies.
        raise ValueError(f"Unsupported correction_type: {correction_type}")

    usable = scope & np.isfinite(values) & np.isfinite(candidate)
    result[usable] = candidate[usable]
    return result, parameters


# =============================================================================
# EXTERNAL CLIMATOLOGY
# =============================================================================

def load_climatology(config):
    if not config.get("enabled", False):
        return None
    source = config.get("file")
    if not source:
        raise ValueError("CLIMATOLOGY_CONFIG['file'] is required when enabled")
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Climatology file not found: {path}")

    climatology = pd.read_csv(path)
    required = {
        "parameter",
        "variable",
        "month",
        "climatology_min",
        "climatology_max",
        "source",
        "scientific_justification",
    }
    missing = required - set(climatology.columns)
    if missing:
        raise ValueError(f"Climatology CSV is missing columns: {sorted(missing)}")
    if climatology.empty:
        raise ValueError("Climatology CSV contains no bounds")
    if climatology[["climatology_min", "climatology_max"]].isna().all(axis=None):
        raise ValueError("Climatology CSV must provide at least one lower or upper bound")
    valid_parameters = {"TEMP", "PSAL", "DOX"}
    for row_number, row in climatology.iterrows():
        display_row = row_number + 2  # Header is row 1 in the CSV file.
        parameter = "" if pd.isna(row["parameter"]) else str(row["parameter"]).strip().upper()
        variable = "" if pd.isna(row["variable"]) else str(row["variable"]).strip()
        if not variable and parameter not in valid_parameters:
            raise ValueError(
                f"Climatology row {display_row}: provide a variable or valid parameter"
            )
        if not pd.isna(row["month"]):
            month = float(row["month"])
            if not month.is_integer() or not 1 <= int(month) <= 12:
                raise ValueError(f"Climatology row {display_row}: month must be 1 through 12")
        lower = row["climatology_min"]
        upper = row["climatology_max"]
        if pd.isna(lower) and pd.isna(upper):
            raise ValueError(f"Climatology row {display_row}: provide at least one bound")
        if not pd.isna(lower) and not pd.isna(upper) and float(lower) > float(upper):
            raise ValueError(
                f"Climatology row {display_row}: climatology_min exceeds climatology_max"
            )
        for field in ("source", "scientific_justification"):
            if not _nonempty(row[field]):
                raise ValueError(f"Climatology row {display_row}: {field} is required")
    return climatology


def climatology_bounds(data_array, parameter, climatology):
    """Return per-sample bounds sourced from matching monthly CSV rows."""
    time_dim = _time_dimension(data_array)
    time_axis = data_array.get_axis_num(time_dim)
    times = _time_values(data_array, time_dim)
    lower = np.full(data_array.shape, np.nan, dtype=float)
    upper = np.full(data_array.shape, np.nan, dtype=float)
    matched_sources = set()
    matched_justifications = set()

    for _, row in climatology.iterrows():
        row_variable = "" if pd.isna(row["variable"]) else str(row["variable"]).strip()
        row_parameter = "" if pd.isna(row["parameter"]) else str(row["parameter"]).strip().upper()
        if row_variable and row_variable != data_array.name:
            continue
        if not row_variable and row_parameter != parameter:
            continue

        if pd.isna(row["month"]):
            time_match = np.ones(len(times), dtype=bool)
        else:
            month = int(row["month"])
            if month < 1 or month > 12:
                raise ValueError(f"Invalid climatology month: {month}")
            time_match = np.asarray(times.month == month)
        mask = _broadcast_time_values(time_match, data_array.shape, time_axis).astype(bool)

        if not pd.isna(row["climatology_min"]):
            lower[mask] = float(row["climatology_min"])
        if not pd.isna(row["climatology_max"]):
            upper[mask] = float(row["climatology_max"])
        if _nonempty(row["source"]):
            matched_sources.add(str(row["source"]))
        if _nonempty(row["scientific_justification"]):
            matched_justifications.add(str(row["scientific_justification"]))

    return lower, upper, sorted(matched_sources), sorted(matched_justifications)


def _contiguous_time_periods(failed, time_axis):
    by_time = np.any(
        np.moveaxis(failed, time_axis, 0).reshape((failed.shape[time_axis], -1)), axis=1
    )
    starts = np.flatnonzero(by_time & ~np.r_[False, by_time[:-1]])
    ends = np.flatnonzero(by_time & ~np.r_[by_time[1:], False])
    return list(zip(starts, ends))


def _severity_qc_update(flags, failed, action):
    """Apply an automatic check without improving existing bad/missing flags."""
    target = QC_FLAGS[action]
    result = flags.copy()
    eligible = failed & ~np.isin(result, [QC_FLAGS["bad"], QC_FLAGS["missing"]])
    result[eligible] = np.maximum(result[eligible], target)
    return result


# =============================================================================
# AUDIT RECORDS AND OUTPUT ARRAYS
# =============================================================================

def _decision_label(correction_type, qc_action, no_correction_reason):
    if correction_type != "none" and qc_action != "no_update":
        return "numerical_correction_and_qc_flag_update"
    if correction_type != "none":
        return "numerical_correction_no_qc_flag_update"
    if qc_action != "no_update":
        return "qc_flag_update_without_numerical_correction"
    return no_correction_reason


def make_audit_record(
    metadata,
    anomaly,
    variable,
    parameter,
    scope_start,
    scope_end,
    scope_definition,
    correction_parameters,
    previous_flags,
    resulting_flags,
    n_selected,
    n_corrected,
    n_flags_changed,
    auto_generated=False,
):
    correction_type = anomaly.get("correction_type", "none")
    qc_action = anomaly.get("qc_action", "no_update")
    reason = anomaly.get("no_correction_reason", "not_applicable")
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": metadata["dataset"],
        "input_file": metadata["input_file"],
        "emso_site": metadata["emso_site"],
        "instrument": metadata["instrument"],
        "data_operator": metadata["data_operator"],
        "qc_date": metadata["qc_date"],
        "anomaly_number": str(anomaly["anomaly_number"]),
        "variable": variable,
        "parameter": parameter,
        "scope_start": pd.Timestamp(scope_start).isoformat(),
        "scope_end": pd.Timestamp(scope_end).isoformat(),
        "scope_definition": _as_json(scope_definition),
        "source_evidence": _as_json(anomaly.get("evidence", [])),
        "evidence_details": str(anomaly.get("evidence_details", "")),
        "anomaly_description": str(anomaly["description"]),
        "decision": _decision_label(correction_type, qc_action, reason),
        "no_correction_reason": reason,
        "correction_type": correction_type,
        "correction_parameters": _as_json(correction_parameters),
        "qc_action": qc_action,
        "qc_flag_value": "" if qc_action == "no_update" else QC_FLAGS[qc_action],
        "scientific_justification": str(anomaly["scientific_justification"]),
        "supporting_documents": _as_json(anomaly.get("supporting_documents", [])),
        "n_selected": int(n_selected),
        "n_corrected": int(n_corrected),
        "n_flags_changed": int(n_flags_changed),
        "previous_flags": _flag_counts(previous_flags),
        "resulting_flags": _flag_counts(resulting_flags),
        "auto_generated": bool(auto_generated),
    }


def make_data_array(template, values, name, attrs=None, copy_attrs=True):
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
    return make_data_array(
        template,
        mask.astype(np.int8),
        name,
        copy_attrs=False,
        attrs={
            "long_name": description,
            "flag_values": np.array([0, 1], dtype=np.int8),
            "flag_meanings": "passed_or_not_evaluated failed_check",
        },
    )


def _data_variables(ds):
    excluded_fragments = ("_QC_L1_", "_L2_")
    return [
        name
        for name in ds.data_vars
        if not name.endswith(("_QC", "_QC_L1", "_QC_L2", "_L2"))
        and not any(fragment in name for fragment in excluded_fragments)
        and detect_parameter(name, ds[name].attrs) in {"TEMP", "PSAL", "DOX"}
    ]


# =============================================================================
# MAIN L2 WORKFLOW
# =============================================================================

def run_l2_qc(
    l1_file,
    anomalies=None,
    metadata=None,
    climatology_config=None,
):
    """Run L2 corrections and return the output dataset and complete audit log."""
    anomalies = list(anomalies or [])
    metadata = dict(metadata or {})
    climatology_config = dict(climatology_config or {"enabled": False})

    with xr.open_dataset(l1_file) as opened:
        ds = opened.load()
    ds_l2 = ds.copy(deep=True)

    resolved_metadata = resolve_metadata(ds, metadata, l1_file)
    validate_anomalies(anomalies, ds)
    climatology = load_climatology(climatology_config)
    if anomalies or climatology is not None:
        validate_record_metadata(resolved_metadata)

    log_entries = []
    variables = _data_variables(ds)
    processed_anomalies = set()

    for variable in variables:
        template = ds[variable]
        parameter = detect_parameter(variable, template.attrs)
        values_l1 = np.asarray(template.values, dtype=float)
        values_l2 = values_l1.copy()
        time_dim = _time_dimension(template)
        time_axis = template.get_axis_num(time_dim)
        times = _time_values(template, time_dim)

        qc_l1_name = f"{variable}_QC_L1"
        qc_fallback_name = f"{variable}_QC"
        if qc_l1_name in ds:
            qc_source = qc_l1_name
            qc_input = ds[qc_l1_name].values
        elif qc_fallback_name in ds:
            qc_source = qc_fallback_name
            qc_input = ds[qc_fallback_name].values
        else:
            qc_source = "generated_no_qc_flags"
            qc_input = np.full(values_l1.shape, QC_FLAGS["no_qc"])
        if np.shape(qc_input) != values_l1.shape:
            raise ValueError(f"{qc_source} shape does not match {variable}")

        qc_l2 = _coerce_input_flags(qc_input, values_l1)
        corrected = np.zeros(values_l1.shape, dtype=bool)
        anomaly_count = np.zeros(values_l1.shape, dtype=np.int16)
        climatology_failed = np.zeros(values_l1.shape, dtype=bool)

        for anomaly in [item for item in anomalies if item["variable"] == variable]:
            processed_anomalies.add(str(anomaly["anomaly_number"]))
            scope, axis, anomaly_times, definition, scope_start, scope_end = build_scope(
                template, anomaly
            )
            before_values = values_l2.copy()
            before_flags = qc_l2.copy()
            values_l2, correction_parameters = apply_anomaly_correction(
                values_l2, anomaly, scope, axis, anomaly_times
            )
            finite_l2 = np.isfinite(values_l2)
            qc_l2 = _apply_qc_action(
                qc_l2, anomaly.get("qc_action", "no_update"), scope, finite_l2
            )

            value_changed = scope & ~np.isclose(
                before_values, values_l2, equal_nan=True, rtol=0.0, atol=0.0
            )
            flag_changed = scope & (before_flags != qc_l2)
            corrected |= value_changed
            anomaly_count[scope] += 1
            log_entries.append(
                make_audit_record(
                    resolved_metadata,
                    anomaly,
                    variable,
                    parameter,
                    scope_start,
                    scope_end,
                    definition,
                    correction_parameters,
                    before_flags[scope],
                    qc_l2[scope],
                    scope.sum(),
                    value_changed.sum(),
                    flag_changed.sum(),
                )
            )

        if climatology is not None:
            lower, upper, sources, justifications = climatology_bounds(
                template, parameter, climatology
            )
            climatology_failed = np.isfinite(values_l2) & (
                (np.isfinite(lower) & (values_l2 < lower))
                | (np.isfinite(upper) & (values_l2 > upper))
            )
            periods = _contiguous_time_periods(climatology_failed, time_axis)
            action = climatology_config.get("qc_action", "suspect")
            if action not in {"suspect", "bad"}:
                raise ValueError("Climatology qc_action must be 'suspect' or 'bad'")

            for period_number, (start, end) in enumerate(periods, start=1):
                time_period = np.zeros(len(times), dtype=bool)
                time_period[start : end + 1] = True
                period_scope = climatology_failed & _broadcast_time_values(
                    time_period, values_l2.shape, time_axis
                ).astype(bool)
                before_flags = qc_l2.copy()
                qc_l2 = _severity_qc_update(qc_l2, period_scope, action)
                flag_changed = period_scope & (before_flags != qc_l2)
                anomaly_count[period_scope] += 1
                anomaly = {
                    "anomaly_number": f"CLIM-{variable}-{period_number:04d}",
                    "evidence": ["climatology"],
                    "evidence_details": f"External climatology: {climatology_config['file']}",
                    "description": "Values outside the available external climatology bounds",
                    "correction_type": "none",
                    "no_correction_reason": "insufficient_or_conflicting_evidence",
                    "qc_action": action,
                    "scientific_justification": "; ".join(justifications)
                    or "Outside externally supplied climatology bounds",
                    "supporting_documents": sources + [str(climatology_config["file"])],
                }
                log_entries.append(
                    make_audit_record(
                        resolved_metadata,
                        anomaly,
                        variable,
                        parameter,
                        times[start],
                        times[end],
                        {"climatology_period_indices": [int(start), int(end)]},
                        {},
                        before_flags[period_scope],
                        qc_l2[period_scope],
                        period_scope.sum(),
                        0,
                        flag_changed.sum(),
                        auto_generated=True,
                    )
                )

        total_correction = values_l2 - values_l1
        ds_l2[f"{variable}_L2"] = make_data_array(
            template,
            values_l2,
            f"{variable}_L2",
            attrs={
                "processing_level": "L2",
                "source_variable": variable,
                "source_qc_variable": qc_source,
                "L2_processing": "Scientifically validated; original L1 variable preserved",
            },
        )
        ds_l2[f"{variable}_QC_L2"] = make_data_array(
            template,
            qc_l2.astype(np.int16),
            f"{variable}_QC_L2",
            copy_attrs=False,
            attrs={
                "long_name": f"L2 quality flag for {variable}_L2",
                "source_qc_variable": qc_source,
                "flag_values": np.arange(10, dtype=np.int16),
                "flag_meanings": (
                    "no_qc_performed good_data probably_good_data "
                    "potentially_correctable_bad_data bad_data value_changed "
                    "not_used not_used interpolated_value missing_value"
                ),
            },
        )
        ds_l2[f"{variable}_L2_total_correction"] = make_data_array(
            template,
            total_correction,
            f"{variable}_L2_total_correction",
            attrs={
                "long_name": f"Total correction applied to create {variable}_L2",
                "source_variable": variable,
            },
        )
        ds_l2[f"{variable}_L2_was_corrected"] = make_check_array(
            template,
            corrected,
            f"{variable}_L2_was_corrected",
            f"Samples numerically corrected while creating {variable}_L2",
        )
        ds_l2[f"{variable}_L2_climatology_check"] = make_check_array(
            template,
            climatology_failed,
            f"{variable}_L2_climatology_check",
            f"External climatology check for {variable}_L2",
        )
        ds_l2[f"{variable}_L2_anomaly_count"] = make_data_array(
            template,
            anomaly_count,
            f"{variable}_L2_anomaly_count",
            copy_attrs=False,
            attrs={"long_name": "Number of documented L2 anomalies affecting each sample"},
        )

    unprocessed = {str(item["anomaly_number"]) for item in anomalies} - processed_anomalies
    if unprocessed:
        raise ValueError(
            "Anomalies target variables that are not supported L2 data variables: "
            f"{sorted(unprocessed)}"
        )

    ds_l2.attrs.update(
        {
            "processing_level": "L2",
            "L2_qc_date": resolved_metadata.get("qc_date", ""),
            "L2_data_operator": resolved_metadata.get("data_operator", ""),
            "L2_anomaly_log": "Logs/L2_correction_log.csv",
        }
    )
    return ds_l2, pd.DataFrame(log_entries, columns=LOG_COLUMNS)


def output_path_for(l1_file):
    name = Path(l1_file).name
    if name.endswith("_L1_QC.nc"):
        name = name[: -len("_L1_QC.nc")] + "_L2_QC.nc"
    else:
        name = Path(name).stem + "_L2_QC.nc"
    return OUTDIR / name


def write_audit_log(log_df, path):
    """Append records without silently mixing incompatible historical schemas."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        existing_columns = list(pd.read_csv(path, nrows=0).columns)
        if existing_columns != LOG_COLUMNS:
            raise ValueError(
                f"Existing audit log {path} uses a different schema; archive or rename it first"
            )
        log_df.to_csv(path, mode="a", header=False, index=False)
    else:
        log_df.to_csv(path, index=False)


def main():
    OUTDIR.mkdir(exist_ok=True)
    LOGDIR.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=LOGDIR / "L2_QC_log.txt",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    output_file = output_path_for(L1_FILE)
    correction_log = LOGDIR / "L2_correction_log.csv"
    ds_l2, log_df = run_l2_qc(
        L1_FILE,
        anomalies=ANOMALIES,
        metadata=L2_METADATA,
        climatology_config=CLIMATOLOGY_CONFIG,
    )
    ds_l2.to_netcdf(output_file)
    write_audit_log(log_df, correction_log)
    logger.info("Saved L2 dataset %s with %d anomaly records", output_file, len(log_df))
    print(f"Saved L2 NetCDF: {output_file}")
    print(f"Saved L2 anomaly log: {correction_log}")


if __name__ == "__main__":
    main()
