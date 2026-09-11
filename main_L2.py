# -*- coding: utf-8 -*-
"""L2 scientific quality control for EMSO delayed-mode time-series data.

The workflow preserves the L1 variables, creates separate L2 variables and QC
flags, and writes an anomaly-by-anomaly audit log.  Scientific decisions are
supplied explicitly in ``ANOMALIES``.  An optional external climatology table
can identify and document additional suspect periods.
"""

from __future__ import annotations

import argparse
import json
import logging
import hashlib
import os
import re
import uuid
from datetime import datetime, timezone
from numbers import Integral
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
    "variable_units": {},  # Optional fallback: {"TEMP_SENSOR": "degree_Celsius"}
    "variable_instruments": {},  # Optional per-variable instrument names
}

# Each anomaly must identify one exact NetCDF variable and one sample scope.
# See README.md for a complete example and the supported correction fields.
ANOMALIES = []

# Optional external monthly climatology bounds. When enabled, ``file`` must
# point to a CSV following Data/climatology_template.csv.
CLIMATOLOGY_CONFIG = {
    "enabled": False,
    "file": None,
    # Default to evidence-only review; choose suspect/bad explicitly if approved.
    "qc_action": "no_update",
}

CLIMATOLOGY_CHECK = {"not_evaluated": 0, "passed": 1, "failed": 2}

# Derivative/interpolation candidates use all samples in the same series, but
# only values inside the anomaly scope are replaced. This avoids artificial
# edges at the scope boundary and is recorded in every affected audit entry.
CORRECTION_BOUNDARY_POLICY = "full_series_context"


# EMSO/OceanSITES-style flag values used by this workflow.
QC_FLAGS = {
    "no_qc": 0,
    "good": 1,
    "probably_good": 2,
    "suspect": 3,
    "bad": 4,
    "missing": 9,
}

OCEANSITES_QC_MEANINGS = {
    0: "unknown",
    1: "good_data",
    2: "probably_good_data",
    3: "potentially_correctable_bad_data",
    4: "bad_data",
    5: "not_used",
    6: "not_used",
    7: "nominal_value",
    8: "interpolated_value",
    9: "missing_value",
}
DEFAULT_QC_VALUES = (0, 1, 2, 3, 4, 7, 8, 9)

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
    "run_id",
    "record_id",
    "decision_hash",
    "recorded_at_utc",
    "dataset",
    "input_file",
    "emso_site",
    "instrument",
    "data_operator",
    "qc_date",
    "anomaly_number",
    "variable",
    "variable_units",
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


def _split_attribute_values(value):
    if isinstance(value, str):
        separator = ";" if ";" in value else "," if "," in value else None
        return [part.strip() for part in value.split(separator) if part.strip()]
    return list(np.asarray(value).reshape(-1))


def _strict_integer(value, label):
    """Return an integer without accepting lossy or surprising coercions."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _strict_indices(values, label):
    """Validate an explicit one-dimensional collection of integer indices."""
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{label} must be a one-dimensional list of integers")
    return np.asarray(
        [_strict_integer(value, f"{label} value") for value in array], dtype=np.intp
    )


def qc_output_attributes(source_qc=None):
    """Build a declared QC convention, preserving a valid source extension."""
    meanings = {value: OCEANSITES_QC_MEANINGS[value] for value in DEFAULT_QC_VALUES}
    conventions = "OceanSITES reference table 2"

    if source_qc is not None:
        conventions = str(
            source_qc.attrs.get("conventions", source_qc.attrs.get("Conventions", conventions))
        )
        raw_values = source_qc.attrs.get("flag_values")
        raw_meanings = source_qc.attrs.get("flag_meanings")
        if raw_values is not None or raw_meanings is not None:
            if raw_values is None or raw_meanings is None:
                raise ValueError(
                    f"{source_qc.name}: flag_values and flag_meanings must be supplied together"
                )
            try:
                values = [
                    _strict_integer(value, f"{source_qc.name}: flag_values entry")
                    for value in _split_attribute_values(raw_values)
                ]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source_qc.name}: invalid flag_values attribute") from exc
            if isinstance(raw_meanings, str):
                if ";" in raw_meanings:
                    names = [item.strip().replace(" ", "_") for item in raw_meanings.split(";")]
                elif "," in raw_meanings:
                    names = [item.strip().replace(" ", "_") for item in raw_meanings.split(",")]
                else:
                    names = raw_meanings.split()
            else:
                names = [str(item) for item in np.asarray(raw_meanings).reshape(-1)]
            names = [name for name in names if name]
            if len(values) != len(names):
                raise ValueError(
                    f"{source_qc.name}: flag_values and flag_meanings have different lengths"
                )
            if any(value < 0 or value > 9 for value in values):
                raise ValueError(f"{source_qc.name}: QC flags must be between 0 and 9")
            if len(values) != len(set(values)):
                raise ValueError(f"{source_qc.name}: duplicate QC flag values are ambiguous")
            normalized_names = [name.casefold() for name in names]
            if len(normalized_names) != len(set(normalized_names)):
                raise ValueError(f"{source_qc.name}: duplicate QC flag meanings are ambiguous")
            meanings.update(dict(zip(values, names)))

    values = sorted(meanings)
    return {
        "flag_values": np.asarray(values, dtype=np.int8),
        "flag_meanings": " ".join(meanings[value] for value in values),
        "conventions": conventions,
        "valid_min": np.int8(0),
        "valid_max": np.int8(9),
    }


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


def validate_anomalies(anomalies, ds, metadata=None):
    """Validate anomaly completeness before any data are changed."""
    metadata = metadata or {}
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
        if correction_type != "none":
            unit_overrides = metadata.get("variable_units", {})
            if not isinstance(unit_overrides, dict):
                raise ValueError("L2_METADATA['variable_units'] must be a mapping")
            units = (
                anomaly.get("variable_units")
                or unit_overrides.get(variable)
                or ds[variable].attrs.get("units")
            )
            if not _nonempty(units):
                raise ValueError(
                    f"Anomaly {anomaly_number}: variable units are required for a "
                    "numerical correction"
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
            if anomaly.get("method_approved") is not True:
                raise ValueError(
                    f"Anomaly {anomaly_number}: oxygen adaptation correction is experimental; "
                    "set method_approved=True only after scientific review"
                )
            window = int(anomaly.get("smoothing_window", 1))
            if window < 1 or window % 2 == 0:
                raise ValueError(
                    f"Anomaly {anomaly_number}: smoothing_window must be a positive odd integer"
                )
            require_finite_number("max_gap_seconds")
            if float(anomaly["max_gap_seconds"]) <= 0:
                raise ValueError(
                    f"Anomaly {anomaly_number}: max_gap_seconds must be positive"
                )
        if correction_type == "time_shift":
            require_finite_number("time_shift_seconds")
            if anomaly.get("time_shift_mode") != "resample_values_to_original_time":
                raise ValueError(
                    f"Anomaly {anomaly_number}: time_shift_mode must explicitly be "
                    "'resample_values_to_original_time'; shifting the shared dataset time "
                    "coordinate is not performed by a variable-level anomaly"
                )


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
    # NetCDF datetime64 coordinates have no timezone. Treat them as UTC and
    # normalize aware inputs to the same UTC-naive representation for matching.
    times = pd.DatetimeIndex(
        pd.to_datetime(data_array[time_dim].values, utc=True)
    ).tz_localize(None)
    if times.hasnans or not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError(
            f"Variable {data_array.name!r} requires finite, increasing, unique timestamps"
        )
    return times


def _scope_timestamp(value, default, label):
    """Normalize a scope boundary to UTC-naive, matching NetCDF datetime64."""
    if value is None or not _nonempty(value):
        return default
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid timestamp") from exc
    if pd.isna(timestamp):
        raise ValueError(f"{label} must be a valid timestamp")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def build_scope(data_array, anomaly):
    """Build an n-dimensional selection mask for one anomaly."""
    time_dim = _time_dimension(data_array)
    axis = data_array.get_axis_num(time_dim)
    times = _time_values(data_array, time_dim)
    n_time = len(times)
    selected_time = np.zeros(n_time, dtype=bool)

    if anomaly.get("indices") is not None:
        indices = _strict_indices(
            anomaly["indices"], f"Anomaly {anomaly['anomaly_number']}: indices"
        )
        if np.any(indices < 0) or np.any(indices >= n_time):
            raise IndexError(f"Anomaly {anomaly['anomaly_number']}: index outside time axis")
        selected_time[indices] = True
        definition = {"indices": indices.tolist()}
    elif anomaly.get("start_index") is not None or anomaly.get("end_index") is not None:
        start = _strict_integer(
            anomaly.get("start_index", 0),
            f"Anomaly {anomaly['anomaly_number']}: start_index",
        )
        end = _strict_integer(
            anomaly.get("end_index", n_time - 1),
            f"Anomaly {anomaly['anomaly_number']}: end_index",
        )
        if start < 0 or end >= n_time or end < start:
            raise IndexError(f"Anomaly {anomaly['anomaly_number']}: invalid index range")
        selected_time[start : end + 1] = True
        definition = {"start_index": start, "end_index": end}
    else:
        start = _scope_timestamp(
            anomaly.get("start_time"), times.min(),
            f"Anomaly {anomaly['anomaly_number']}: start_time",
        )
        end = _scope_timestamp(
            anomaly.get("end_time"), times.max(),
            f"Anomaly {anomaly['anomaly_number']}: end_time",
        )
        if end < start:
            raise ValueError(f"Anomaly {anomaly['anomaly_number']}: end_time precedes start_time")
        selected_time = np.asarray((times >= start) & (times <= end))
        definition = {"start_time": start.isoformat(), "end_time": end.isoformat()}

    if not selected_time.any():
        raise ValueError(f"Anomaly {anomaly['anomaly_number']}: scope selects no samples")

    reshape = [1] * data_array.ndim
    reshape[axis] = n_time
    scope = np.broadcast_to(selected_time.reshape(reshape), data_array.shape).copy()
    selectors = anomaly.get("dimension_selectors", {})
    if not isinstance(selectors, dict):
        raise ValueError(
            f"Anomaly {anomaly['anomaly_number']}: dimension_selectors must be a mapping"
        )
    for coordinate_name, selector in selectors.items():
        if not isinstance(selector, dict):
            raise ValueError(
                f"Anomaly {anomaly['anomaly_number']}: selector for {coordinate_name} "
                "must be a mapping"
            )
        if coordinate_name in data_array.coords:
            coordinate = data_array.coords[coordinate_name]
            if coordinate.ndim != 1 or coordinate.dims[0] not in data_array.dims:
                raise ValueError(
                    f"Anomaly {anomaly['anomaly_number']}: selector coordinate "
                    f"{coordinate_name!r} must be one-dimensional"
                )
            dimension = coordinate.dims[0]
            coordinate_values = np.asarray(coordinate.values)
        elif coordinate_name in data_array.dims:
            dimension = coordinate_name
            coordinate_values = np.arange(data_array.sizes[dimension])
        else:
            raise ValueError(
                f"Anomaly {anomaly['anomaly_number']}: unknown selector coordinate "
                f"{coordinate_name!r}"
            )
        if dimension == time_dim:
            raise ValueError(
                f"Anomaly {anomaly['anomaly_number']}: use the anomaly time scope, "
                "not dimension_selectors, for the time dimension"
            )

        selector_styles = sum(
            [
                "indices" in selector,
                "values" in selector,
                "min" in selector or "max" in selector,
            ]
        )
        if selector_styles != 1:
            raise ValueError(
                f"Anomaly {anomaly['anomaly_number']}: selector for {coordinate_name} "
                "must use exactly one of indices, values, or min/max"
            )
        selected_dimension = np.zeros(len(coordinate_values), dtype=bool)
        if "indices" in selector:
            dimension_indices = _strict_indices(
                selector["indices"],
                f"Anomaly {anomaly['anomaly_number']}: {coordinate_name} selector indices",
            )
            if np.any(dimension_indices < 0) or np.any(dimension_indices >= len(coordinate_values)):
                raise IndexError(
                    f"Anomaly {anomaly['anomaly_number']}: selector index outside "
                    f"{coordinate_name}"
                )
            selected_dimension[dimension_indices] = True
        elif "values" in selector:
            selected_dimension = np.isin(coordinate_values, selector["values"])
        else:
            selected_dimension = np.ones(len(coordinate_values), dtype=bool)
            if selector.get("min") is not None:
                selected_dimension &= coordinate_values >= selector["min"]
            if selector.get("max") is not None:
                selected_dimension &= coordinate_values <= selector["max"]

        dimension_axis = data_array.get_axis_num(dimension)
        selector_shape = [1] * data_array.ndim
        selector_shape[dimension_axis] = len(selected_dimension)
        scope &= np.broadcast_to(
            selected_dimension.reshape(selector_shape), data_array.shape
        )
        definition.setdefault("dimension_selectors", {})[coordinate_name] = selector

    if not scope.any():
        raise ValueError(
            f"Anomaly {anomaly['anomaly_number']}: combined scope selects no samples"
        )
    chosen_times = times[selected_time]
    return scope, axis, times, definition, chosen_times.min(), chosen_times.max()


def _coerce_input_flags(flag_values, data_values, allowed_flags=DEFAULT_QC_VALUES):
    """Validate and preserve input flags without treating unknown flags as good."""
    numeric = np.asarray(flag_values, dtype=float)
    finite_flags = numeric[np.isfinite(numeric)]
    if np.any(finite_flags != np.floor(finite_flags)):
        raise ValueError("Input QC flags must be integer codes")
    invalid = sorted(set(finite_flags.astype(int)) - set(int(v) for v in allowed_flags))
    if invalid:
        raise ValueError(
            f"Input QC contains values not declared by its convention: {invalid}"
        )
    flags = np.where(np.isfinite(numeric), numeric, QC_FLAGS["no_qc"]).astype(np.int8)
    flags[~np.isfinite(data_values)] = QC_FLAGS["missing"]
    return flags


def _aligned_qc_values(source_qc, template):
    """Align a source QC array by named dimensions before reading its values."""
    if source_qc.dims != template.dims:
        if len(source_qc.dims) != len(template.dims) or set(source_qc.dims) != set(
            template.dims
        ):
            raise ValueError(
                f"{source_qc.name} dimensions {source_qc.dims} do not match "
                f"{template.name} dimensions {template.dims}"
            )
        source_qc = source_qc.transpose(*template.dims)
    if source_qc.shape != template.shape:
        raise ValueError(f"{source_qc.name} shape does not match {template.name}")
    return source_qc.values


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
    return np.asarray((times - times[0]).total_seconds(), dtype=float)


def _broadcast_time_values(values_1d, shape, time_axis):
    reshape = [1] * len(shape)
    reshape[time_axis] = len(values_1d)
    return np.broadcast_to(np.asarray(values_1d).reshape(reshape), shape)


def _linear_drift(shape, time_axis, times, selected_time, drift_start, drift_end):
    """Interpolate drift by elapsed time, not by sample position."""
    drift_time = np.zeros(len(selected_time), dtype=float)
    selected_indices = np.flatnonzero(selected_time)
    selected_seconds = _seconds_from_times(times)[selected_indices]
    if len(selected_seconds) == 1:
        drift_time[selected_indices] = float(drift_start)
    else:
        elapsed = selected_seconds - selected_seconds[0]
        if elapsed[-1] <= 0:
            raise ValueError("Linear drift requires increasing, unique selected times")
        fraction = elapsed / elapsed[-1]
        drift_time[selected_indices] = float(drift_start) + fraction * (
            float(drift_end) - float(drift_start)
        )
    return _broadcast_time_values(drift_time, shape, time_axis)


def _oxygen_adaptation_correction(
    values,
    times,
    time_axis,
    tau_seconds,
    smoothing_window,
    max_gap_seconds,
):
    """Apply an approved inverse first-order lag within finite, short-gap segments."""
    time_seconds = _seconds_from_times(times)
    if len(time_seconds) < 2 or np.any(np.diff(time_seconds) <= 0):
        raise ValueError("Oxygen adaptation correction requires increasing, unique times")
    moved = np.moveaxis(values, time_axis, 0)
    flat = moved.reshape((moved.shape[0], -1))
    corrected = flat.copy()

    for column in range(flat.shape[1]):
        series = flat[:, column]
        valid_indices = np.flatnonzero(np.isfinite(series))
        if len(valid_indices) < 2:
            continue
        breaks = np.flatnonzero(
            (np.diff(valid_indices) != 1)
            | (np.diff(time_seconds[valid_indices]) > float(max_gap_seconds))
        ) + 1
        for segment in np.split(valid_indices, breaks):
            if len(segment) < 2:
                continue
            observed = series[segment]
            if smoothing_window > 1:
                smoothed = (
                    pd.Series(observed)
                    .rolling(smoothing_window, center=True, min_periods=1)
                    .mean()
                    .to_numpy()
                )
            else:
                smoothed = observed
            derivative = np.gradient(smoothed, time_seconds[segment])
            corrected[segment, column] = observed + float(tau_seconds) * derivative

    corrected = corrected.reshape(moved.shape)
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
            times,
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
        smoothing_window = int(anomaly.get("smoothing_window", 1))
        max_gap_seconds = float(anomaly["max_gap_seconds"])
        candidate = _oxygen_adaptation_correction(
            values,
            times,
            time_axis,
            tau,
            smoothing_window,
            max_gap_seconds,
        )
        parameters = {
            "adaptation_time_seconds": tau,
            "method": "segment-wise y + tau * d(smoothed_y)/dt",
            "method_approved": True,
            "smoothing_window": smoothing_window,
            "smoothing_method": "centered rolling mean",
            "max_gap_seconds": max_gap_seconds,
            "boundary_policy": CORRECTION_BOUNDARY_POLICY,
            "boundary_effect": (
                "candidate uses neighboring samples outside the anomaly scope; "
                "replacement remains restricted to the scope"
            ),
        }
    elif correction_type == "time_shift":
        shift = float(anomaly["time_shift_seconds"])
        candidate = _time_shift_correction(values, times, time_axis, shift)
        parameters = {
            "time_shift_seconds": shift,
            "time_shift_mode": anomaly["time_shift_mode"],
            "sign_convention": "seconds added to source timestamps before interpolation",
            "edge_policy": "retain original value where interpolation is unavailable",
            "boundary_policy": CORRECTION_BOUNDARY_POLICY,
            "boundary_effect": (
                "candidate uses neighboring samples outside the anomaly scope; "
                "replacement remains restricted to the scope"
            ),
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
        "emso_site",
        "instrument",
        "month",
        "depth_min",
        "depth_max",
        "depth_units",
        "units",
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
        for field in ("emso_site", "units", "source", "scientific_justification"):
            if not _nonempty(row[field]):
                raise ValueError(f"Climatology row {display_row}: {field} is required")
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
        if (not pd.isna(row["depth_min"]) or not pd.isna(row["depth_max"])) and not _nonempty(
            row["depth_units"]
        ):
            raise ValueError(
                f"Climatology row {display_row}: depth_units is required with depth bounds"
            )
    return climatology


def _normalized_units(units):
    text = re.sub(r"\s+", "", str(units)).lower().replace("°", "deg")
    aliases = {
        "celsius": "degc",
        "degree_celsius": "degc",
        "degrees_celsius": "degc",
        "psu": "1",
        "pss-78": "1",
    }
    return aliases.get(text, text)


def _depth_values(data_array):
    for name, coordinate in data_array.coords.items():
        attrs = coordinate.attrs
        is_depth = (
            name.lower() in {"depth", "dep"}
            or str(attrs.get("standard_name", "")).lower() == "depth"
            or str(attrs.get("axis", "")).upper() == "Z"
        )
        if not is_depth:
            continue
        if coordinate.ndim == 0:
            return (
                np.full(data_array.shape, float(coordinate.values)),
                name,
                coordinate.attrs.get("units"),
            )
        if coordinate.ndim == 1 and coordinate.dims[0] in data_array.dims:
            dim_axis = data_array.get_axis_num(coordinate.dims[0])
            return (
                _broadcast_time_values(
                    np.asarray(coordinate.values), data_array.shape, dim_axis
                ),
                name,
                coordinate.attrs.get("units"),
            )
        raise ValueError(f"Depth coordinate {name!r} must be scalar or one-dimensional")
    return None, None, None


def climatology_bounds(data_array, parameter, climatology, metadata):
    """Return per-sample bounds sourced from matching monthly CSV rows."""
    time_dim = _time_dimension(data_array)
    time_axis = data_array.get_axis_num(time_dim)
    times = _time_values(data_array, time_dim)
    lower = np.full(data_array.shape, np.nan, dtype=float)
    upper = np.full(data_array.shape, np.nan, dtype=float)
    coverage = np.zeros(data_array.shape, dtype=bool)
    applications = []
    data_units = data_array.attrs.get("units") or metadata.get("variable_units")
    if not _nonempty(data_units):
        raise ValueError(f"{data_array.name}: units are required for climatology comparison")
    depth_values, depth_name, depth_units = _depth_values(data_array)

    for _, row in climatology.iterrows():
        row_variable = "" if pd.isna(row["variable"]) else str(row["variable"]).strip()
        row_parameter = "" if pd.isna(row["parameter"]) else str(row["parameter"]).strip().upper()
        if row_variable and row_variable != data_array.name:
            continue
        if not row_variable and row_parameter != parameter:
            continue
        if str(row["emso_site"]).strip() != str(metadata["emso_site"]).strip():
            continue
        row_instrument = "" if pd.isna(row["instrument"]) else str(row["instrument"]).strip()
        if row_instrument and row_instrument != str(metadata["instrument"]).strip():
            continue
        if _normalized_units(row["units"]) != _normalized_units(data_units):
            raise ValueError(
                f"Climatology units {row['units']!r} do not match {data_array.name} "
                f"units {data_units!r}"
            )

        if pd.isna(row["month"]):
            time_match = np.ones(len(times), dtype=bool)
        else:
            month = int(row["month"])
            if month < 1 or month > 12:
                raise ValueError(f"Invalid climatology month: {month}")
            time_match = np.asarray(times.month == month)
        mask = _broadcast_time_values(time_match, data_array.shape, time_axis).astype(bool)

        has_depth_bound = not pd.isna(row["depth_min"]) or not pd.isna(row["depth_max"])
        if has_depth_bound:
            if depth_values is None:
                raise ValueError(
                    f"{data_array.name}: climatology uses depth bounds but no depth "
                    "coordinate is available"
                )
            if not _nonempty(depth_units):
                raise ValueError(
                    f"{data_array.name}: depth coordinate units are required for "
                    "depth-specific climatology"
                )
            if _normalized_units(row["depth_units"]) != _normalized_units(depth_units):
                raise ValueError(
                    f"Climatology depth units {row['depth_units']!r} do not match "
                    f"{depth_name} units {depth_units!r}"
                )
            if not pd.isna(row["depth_min"]):
                mask &= depth_values >= float(row["depth_min"])
            if not pd.isna(row["depth_max"]):
                mask &= depth_values <= float(row["depth_max"])
        if not mask.any():
            continue

        new_lower = None if pd.isna(row["climatology_min"]) else float(row["climatology_min"])
        new_upper = None if pd.isna(row["climatology_max"]) else float(row["climatology_max"])
        if new_lower is not None:
            conflict = mask & np.isfinite(lower) & (lower != new_lower)
            if conflict.any():
                raise ValueError(f"Conflicting climatology lower bounds for {data_array.name}")
        if new_upper is not None:
            conflict = mask & np.isfinite(upper) & (upper != new_upper)
            if conflict.any():
                raise ValueError(f"Conflicting climatology upper bounds for {data_array.name}")

        if new_lower is not None:
            lower[mask] = new_lower
        if new_upper is not None:
            upper[mask] = new_upper
        coverage |= mask
        applications.append(
            {
                "mask": mask,
                "source": str(row["source"]),
                "scientific_justification": str(row["scientific_justification"]),
                "climatology_min": new_lower,
                "climatology_max": new_upper,
                "units": str(row["units"]),
                "month": None if pd.isna(row["month"]) else int(row["month"]),
                "depth_min": None if pd.isna(row["depth_min"]) else float(row["depth_min"]),
                "depth_max": None if pd.isna(row["depth_max"]) else float(row["depth_max"]),
                "depth_coordinate": depth_name,
                "depth_units": None if not _nonempty(row["depth_units"]) else str(row["depth_units"]),
            }
        )

    return lower, upper, coverage, applications


def _failure_regions(failed, time_axis):
    """Yield separate contiguous periods for every non-time data series."""
    moved = np.moveaxis(failed, time_axis, 0)
    flat = moved.reshape((moved.shape[0], -1))
    non_time_shape = moved.shape[1:]
    for series_index in range(flat.shape[1]):
        by_time = flat[:, series_index]
        starts = np.flatnonzero(by_time & ~np.r_[False, by_time[:-1]])
        ends = np.flatnonzero(by_time & ~np.r_[by_time[1:], False])
        non_time_index = (
            np.unravel_index(series_index, non_time_shape) if non_time_shape else ()
        )
        for start, end in zip(starts, ends):
            region_moved = np.zeros_like(moved, dtype=bool)
            if non_time_shape:
                region_moved[(slice(start, end + 1),) + non_time_index] = True
            else:
                region_moved[start : end + 1] = True
            yield np.moveaxis(region_moved, 0, time_axis), start, end, non_time_index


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
    decision_payload = {
        "anomaly": anomaly,
        "variable": variable,
        "scope_definition": scope_definition,
        "correction_parameters": correction_parameters,
    }
    decision_hash = hashlib.sha256(
        _as_json(decision_payload).encode("utf-8")
    ).hexdigest()
    record_key = "|".join(
        [
            str(metadata["dataset"]),
            Path(str(metadata["input_file"])).name,
            str(metadata["qc_date"]),
            str(anomaly["anomaly_number"]),
            variable,
        ]
    )
    return {
        "run_id": metadata["run_id"],
        "record_id": hashlib.sha256(record_key.encode("utf-8")).hexdigest(),
        "decision_hash": decision_hash,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": metadata["dataset"],
        "input_file": metadata["input_file"],
        "emso_site": metadata["emso_site"],
        "instrument": metadata["instrument"],
        "data_operator": metadata["data_operator"],
        "qc_date": metadata["qc_date"],
        "anomaly_number": str(anomaly["anomaly_number"]),
        "variable": variable,
        "variable_units": str(metadata["variable_units"]),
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


def make_check_array(
    template,
    mask,
    name,
    description,
    flag_meanings="not_set set",
):
    return make_data_array(
        template,
        mask.astype(np.int8),
        name,
        copy_attrs=False,
        attrs={
            "long_name": description,
            "flag_values": np.array([0, 1], dtype=np.int8),
            "flag_meanings": flag_meanings,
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
    resolved_metadata["run_id"] = str(uuid.uuid4())
    validate_anomalies(anomalies, ds, metadata)
    climatology = load_climatology(climatology_config)
    validate_record_metadata(resolved_metadata)

    log_entries = []
    variables = _data_variables(ds)
    processed_anomalies = set()

    for variable in variables:
        template = ds[variable]
        parameter = detect_parameter(variable, template.attrs)
        variable_metadata = dict(resolved_metadata)
        instrument_overrides = metadata.get("variable_instruments", {})
        unit_overrides = metadata.get("variable_units", {})
        if not isinstance(instrument_overrides, dict) or not isinstance(unit_overrides, dict):
            raise ValueError(
                "L2_METADATA variable_instruments and variable_units must be mappings"
            )
        variable_metadata["instrument"] = str(
            instrument_overrides.get(variable)
            or template.attrs.get("instrument", template.attrs.get("sensor_model", ""))
            or resolved_metadata.get("instrument", "")
        )
        variable_metadata["variable_units"] = str(
            unit_overrides.get(variable) or template.attrs.get("units", "")
        )
        if not _nonempty(variable_metadata["variable_units"]):
            raise ValueError(
                f"{variable}: units are missing; add them to the source variable or "
                "L2_METADATA['variable_units']"
            )
        values_l1 = np.asarray(template.values, dtype=float)
        values_l2 = values_l1.copy()
        time_dim = _time_dimension(template)
        time_axis = template.get_axis_num(time_dim)
        times = _time_values(template, time_dim)

        qc_l1_name = f"{variable}_QC_L1"
        qc_fallback_name = f"{variable}_QC"
        if qc_l1_name in ds:
            qc_source = qc_l1_name
            source_qc = ds[qc_l1_name]
            qc_input = _aligned_qc_values(source_qc, template)
        elif qc_fallback_name in ds:
            qc_source = qc_fallback_name
            source_qc = ds[qc_fallback_name]
            qc_input = _aligned_qc_values(source_qc, template)
        else:
            qc_source = "generated_no_qc_flags"
            source_qc = None
            qc_input = np.full(values_l1.shape, QC_FLAGS["no_qc"])
        if np.shape(qc_input) != values_l1.shape:
            raise ValueError(f"{qc_source} shape does not match {variable}")

        qc_attributes = qc_output_attributes(source_qc)
        qc_l2 = _coerce_input_flags(
            qc_input, values_l1, allowed_flags=qc_attributes["flag_values"]
        )
        corrected = np.zeros(values_l1.shape, dtype=bool)
        anomaly_count = np.zeros(values_l1.shape, dtype=np.int16)
        climatology_status = np.full(
            values_l1.shape, CLIMATOLOGY_CHECK["not_evaluated"], dtype=np.int8
        )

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
            anomaly_metadata = dict(variable_metadata)
            anomaly_metadata["instrument"] = str(
                anomaly.get("instrument") or variable_metadata["instrument"]
            )
            anomaly_metadata["variable_units"] = str(
                anomaly.get("variable_units") or variable_metadata["variable_units"]
            )
            if anomaly.get("correction_type", "none") != "none":
                correction_parameters["value_units"] = anomaly_metadata["variable_units"]
            log_entries.append(
                make_audit_record(
                    anomaly_metadata,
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
            lower, upper, climate_coverage, applications = climatology_bounds(
                template, parameter, climatology, variable_metadata
            )
            climatology_failed = np.isfinite(values_l2) & (
                (np.isfinite(lower) & (values_l2 < lower))
                | (np.isfinite(upper) & (values_l2 > upper))
            )
            evaluated = climate_coverage & np.isfinite(values_l2)
            climatology_status[evaluated] = CLIMATOLOGY_CHECK["passed"]
            climatology_status[climatology_failed] = CLIMATOLOGY_CHECK["failed"]
            action = climatology_config.get("qc_action", "no_update")
            if action not in {"no_update", "suspect", "bad"}:
                raise ValueError(
                    "Climatology qc_action must be 'no_update', 'suspect', or 'bad'"
                )

            for period_number, (period_scope, start, end, non_time_index) in enumerate(
                _failure_regions(climatology_failed, time_axis), start=1
            ):
                before_flags = qc_l2.copy()
                if action != "no_update":
                    qc_l2 = _severity_qc_update(qc_l2, period_scope, action)
                flag_changed = period_scope & (before_flags != qc_l2)
                anomaly_count[period_scope] += 1
                relevant = [
                    {key: value for key, value in application.items() if key != "mask"}
                    for application in applications
                    if np.any(application["mask"] & period_scope)
                ]
                sources = sorted({item["source"] for item in relevant})
                justifications = sorted(
                    {item["scientific_justification"] for item in relevant}
                )
                non_time_dims = [dim for dim in template.dims if dim != time_dim]
                series_selection = {
                    dimension: int(index)
                    for dimension, index in zip(non_time_dims, non_time_index)
                }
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
                        variable_metadata,
                        anomaly,
                        variable,
                        parameter,
                        times[start],
                        times[end],
                        {
                            "climatology_period_indices": [int(start), int(end)],
                            "dimension_indices": series_selection,
                        },
                        {"climatology_bounds": relevant},
                        before_flags[period_scope],
                        qc_l2[period_scope],
                        period_scope.sum(),
                        0,
                        flag_changed.sum(),
                        auto_generated=True,
                    )
                )

        total_correction = values_l2 - values_l1
        ancillary_names = [
            f"{variable}_QC_L2",
            f"{variable}_L2_total_correction",
            f"{variable}_L2_was_corrected",
            f"{variable}_L2_climatology_check",
            f"{variable}_L2_anomaly_count",
        ]
        ds_l2[f"{variable}_L2"] = make_data_array(
            template,
            values_l2,
            f"{variable}_L2",
            attrs={
                "processing_level": "L2",
                "source_variable": variable,
                "source_qc_variable": qc_source,
                "L2_processing": "Scientifically validated; original L1 variable preserved",
                "ancillary_variables": " ".join(ancillary_names),
                "units": variable_metadata["variable_units"],
            },
        )
        qc_l2_name = f"{variable}_QC_L2"
        ds_l2[qc_l2_name] = make_data_array(
            template,
            qc_l2.astype(np.int8),
            qc_l2_name,
            copy_attrs=False,
            attrs={
                "long_name": f"L2 quality flag for {variable}_L2",
                "source_qc_variable": qc_source,
                **qc_attributes,
            },
        )
        ds_l2[qc_l2_name].encoding.update(
            {"dtype": "int8", "_FillValue": np.int8(-128)}
        )
        ds_l2[f"{variable}_L2_total_correction"] = make_data_array(
            template,
            total_correction,
            f"{variable}_L2_total_correction",
            attrs={
                "long_name": f"Total correction applied to create {variable}_L2",
                "source_variable": variable,
                "units": variable_metadata["variable_units"],
            },
        )
        ds_l2[f"{variable}_L2_was_corrected"] = make_check_array(
            template,
            corrected,
            f"{variable}_L2_was_corrected",
            f"Samples numerically corrected while creating {variable}_L2",
            flag_meanings="not_corrected corrected",
        )
        ds_l2[f"{variable}_L2_climatology_check"] = make_data_array(
            template,
            climatology_status,
            f"{variable}_L2_climatology_check",
            copy_attrs=False,
            attrs={
                "long_name": f"External climatology check for {variable}_L2",
                "flag_values": np.array([0, 1, 2], dtype=np.int8),
                "flag_meanings": "not_evaluated passed failed",
                "climatology_source_file": str(climatology_config.get("file") or ""),
                "evaluated_count": int(
                    np.count_nonzero(
                        climatology_status != CLIMATOLOGY_CHECK["not_evaluated"]
                    )
                ),
                "failed_count": int(
                    np.count_nonzero(
                        climatology_status == CLIMATOLOGY_CHECK["failed"]
                    )
                ),
            },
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
            "L2_run_id": resolved_metadata["run_id"],
            "date_modified": datetime.now(timezone.utc).isoformat(),
        }
    )
    history_entry = (
        f"{datetime.now(timezone.utc).isoformat()} L2 scientific QC; "
        f"run_id={resolved_metadata['run_id']}; operator="
        f"{resolved_metadata.get('data_operator', '')}"
    )
    existing_history = str(ds.attrs.get("history", "")).strip()
    ds_l2.attrs["history"] = (
        f"{existing_history}\n{history_entry}" if existing_history else history_entry
    )
    return ds_l2, pd.DataFrame(log_entries, columns=LOG_COLUMNS)


def output_path_for(l1_file):
    name = Path(l1_file).name
    if name.endswith("_L1_QC.nc"):
        name = name[: -len("_L1_QC.nc")] + "_L2_QC.nc"
    else:
        name = Path(name).stem + "_L2_QC.nc"
    return OUTDIR / name


CONFIG_KEYS = {
    "schema_version",
    "input_file",
    "output_file",
    "correction_log",
    "metadata",
    "anomalies",
    "climatology",
}


def _read_config_document(path):
    """Read JSON or YAML without making YAML a requirement for JSON users."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "YAML configuration requires PyYAML; install required_libraries_L2.txt "
                "or use a .json configuration"
            ) from exc
        with path.open(encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    raise ValueError("L2 configuration must use a .json, .yaml, or .yml extension")


def _write_config_document(document, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        return
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "YAML configuration requires PyYAML; install required_libraries_L2.txt "
                "or generate a .json configuration"
            ) from exc
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            yaml.safe_dump(document, stream, sort_keys=False, allow_unicode=True)
        return
    raise ValueError("Starter configuration must use a .json, .yaml, or .yml extension")


def _config_relative_path(value, base_dir):
    if value is None or str(value).strip() == "":
        return None
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def load_l2_config(path):
    """Load and validate a user configuration, resolving paths beside it."""
    config_path = Path(path).resolve()
    document = _read_config_document(config_path)
    if not isinstance(document, dict):
        raise ValueError("L2 configuration must contain a mapping at its top level")
    unknown = set(document) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown L2 configuration fields: {sorted(unknown)}")
    if document.get("schema_version", 1) != 1:
        raise ValueError("Unsupported L2 configuration schema_version; expected 1")
    if not _nonempty(document.get("input_file")):
        raise ValueError("L2 configuration requires input_file")
    if not isinstance(document.get("metadata", {}), dict):
        raise ValueError("L2 configuration metadata must be a mapping")
    if not isinstance(document.get("anomalies", []), list):
        raise ValueError("L2 configuration anomalies must be a list")
    if not isinstance(document.get("climatology", {}), dict):
        raise ValueError("L2 configuration climatology must be a mapping")

    base_dir = config_path.parent
    input_file = _config_relative_path(document["input_file"], base_dir)
    output_file = _config_relative_path(document.get("output_file"), base_dir)
    if output_file is None:
        output_file = base_dir / OUTDIR / output_path_for(input_file).name
    correction_log = _config_relative_path(document.get("correction_log"), base_dir)
    if correction_log is None:
        correction_log = base_dir / LOGDIR / "L2_correction_log.csv"
    climatology = dict(document.get("climatology") or {"enabled": False})
    if climatology.get("file"):
        climatology["file"] = str(_config_relative_path(climatology["file"], base_dir))
    return {
        "input_file": input_file,
        "output_file": output_file,
        "correction_log": correction_log,
        "metadata": dict(document.get("metadata") or {}),
        "anomalies": list(document.get("anomalies") or []),
        "climatology": climatology,
    }


def generate_starter_config(l1_file, destination):
    """Create a safe starter configuration populated from dataset metadata."""
    l1_file = Path(l1_file).resolve()
    destination = Path(destination).resolve()
    if not l1_file.is_file():
        raise FileNotFoundError(f"L1 file not found: {l1_file}")
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing configuration: {destination}"
        )
    with xr.open_dataset(l1_file) as ds:
        variables = _data_variables(ds)
        metadata = resolve_metadata(ds, {}, l1_file)
        variable_units = {
            name: str(ds[name].attrs.get("units", "")) for name in variables
        }
        variable_instruments = {
            name: str(
                ds[name].attrs.get("instrument", ds[name].attrs.get("sensor_model", ""))
            )
            for name in variables
        }

    relative_input = os.path.relpath(l1_file, destination.parent)
    output_name = output_path_for(l1_file).name
    document = {
        "schema_version": 1,
        "input_file": relative_input,
        "output_file": str(Path("Data_L2") / output_name),
        "correction_log": str(Path("Logs") / "L2_correction_log.csv"),
        "metadata": {
            "emso_site": metadata.get("emso_site", ""),
            "instrument": metadata.get("instrument", ""),
            "data_operator": "",
            "qc_date": "",
            "variable_units": variable_units,
            "variable_instruments": variable_instruments,
        },
        "anomalies": [],
        "climatology": {
            "enabled": False,
            "file": None,
            "qc_action": "no_update",
        },
    }
    _write_config_document(document, destination)
    return document


def preflight_l2_run(config):
    """Fully validate and calculate an L2 run without writing output files."""
    input_file = Path(config["input_file"]).resolve()
    output_file = Path(config["output_file"]).resolve()
    correction_log = Path(config["correction_log"]).resolve()
    if len({input_file, output_file, correction_log}) != 3:
        raise ValueError("input_file, output_file, and correction_log must be different paths")
    ds_l2, log_df = run_l2_qc(
        config["input_file"],
        anomalies=config["anomalies"],
        metadata=config["metadata"],
        climatology_config=config["climatology"],
    )
    data_variables = _data_variables(ds_l2)
    decisions = []
    for _, record in log_df.iterrows():
        parameters = json.loads(record["correction_parameters"] or "{}")
        decisions.append(
            {
                "anomaly_number": record["anomaly_number"],
                "variable": record["variable"],
                "n_selected": int(record["n_selected"]),
                "scope_start": record["scope_start"],
                "scope_end": record["scope_end"],
                "correction_type": record["correction_type"],
                "boundary_policy": parameters.get("boundary_policy"),
                "auto_generated": bool(record["auto_generated"]),
            }
        )
    summary = {
        "input_file": str(config["input_file"]),
        "output_file": str(config["output_file"]),
        "correction_log": str(config["correction_log"]),
        "variables": data_variables,
        "decisions": decisions,
    }
    return ds_l2, log_df, summary


def print_preflight_summary(summary):
    print("L2 validation successful")
    print(f"Input: {summary['input_file']}")
    print(f"Variables: {', '.join(summary['variables']) or '(none)'}")
    if summary["decisions"]:
        print("Decisions:")
        for decision in summary["decisions"]:
            boundary = (
                f", boundary={decision['boundary_policy']}"
                if decision["boundary_policy"]
                else ""
            )
            print(
                f"  {decision['anomaly_number']}: {decision['variable']}, "
                f"{decision['n_selected']} samples, {decision['scope_start']} to "
                f"{decision['scope_end']}, correction={decision['correction_type']}"
                f"{boundary}"
            )
    else:
        print("Decisions: none (the L2 copy will contain no documented anomaly decisions)")
    print(f"Planned NetCDF: {summary['output_file']}")
    print(f"Planned audit log: {summary['correction_log']}")


def write_audit_log(log_df, path):
    """Append records while rejecting incompatible schemas and duplicate IDs."""
    path = Path(path)
    if log_df["record_id"].duplicated().any():
        duplicates = sorted(log_df.loc[log_df["record_id"].duplicated(), "record_id"])
        raise ValueError(f"Duplicate record IDs in current run: {duplicates}")
    if path.exists() and path.stat().st_size:
        existing = pd.read_csv(path)
        existing_columns = list(existing.columns)
        if existing_columns != LOG_COLUMNS:
            raise ValueError(
                f"Existing audit log {path} uses a different schema; archive or rename it first"
            )
        duplicates = set(existing["record_id"]) & set(log_df["record_id"])
        if duplicates:
            raise ValueError(
                "Audit records already exist for this dataset, QC date, anomaly number, "
                f"and variable: {sorted(duplicates)}. Use a new qc_date or anomaly number."
            )
        log_df.to_csv(path, mode="a", header=False, index=False)
    else:
        log_df.to_csv(path, index=False)


def write_output_bundle(ds_l2, log_df, output_file, correction_log):
    """Prepare both artifacts and roll back both destinations on replacement errors."""
    output_file = Path(output_file)
    correction_log = Path(correction_log)
    if output_file.resolve() == correction_log.resolve():
        raise ValueError("NetCDF output and correction log must use different paths")
    output_file.parent.mkdir(exist_ok=True)
    correction_log.parent.mkdir(exist_ok=True)

    if correction_log.exists() and correction_log.stat().st_size:
        existing = pd.read_csv(correction_log)
        if list(existing.columns) != LOG_COLUMNS:
            raise ValueError(
                f"Existing audit log {correction_log} uses a different schema; "
                "archive or rename it first"
            )
    else:
        existing = pd.DataFrame(columns=LOG_COLUMNS)
    if log_df["record_id"].duplicated().any():
        raise ValueError("The current run contains duplicate audit record IDs")
    duplicate_ids = set(existing["record_id"]) & set(log_df["record_id"])
    if duplicate_ids:
        raise ValueError(
            "Audit records already exist for this dataset/QC decision: "
            f"{sorted(duplicate_ids)}"
        )
    combined_log = pd.concat([existing, log_df], ignore_index=True)

    token = str(ds_l2.attrs.get("L2_run_id", uuid.uuid4())).replace("-", "")
    temporary_output = output_file.with_name(f".{output_file.name}.{token}.tmp.nc")
    temporary_log = correction_log.with_name(f".{correction_log.name}.{token}.tmp")
    backup_output = output_file.with_name(f".{output_file.name}.{token}.bak")
    backup_log = correction_log.with_name(f".{correction_log.name}.{token}.bak")
    output_installed = False
    log_installed = False
    try:
        ds_l2.to_netcdf(temporary_output)
        combined_log.to_csv(temporary_log, index=False)

        if output_file.exists():
            output_file.replace(backup_output)
        if correction_log.exists():
            correction_log.replace(backup_log)
        temporary_output.replace(output_file)
        output_installed = True
        temporary_log.replace(correction_log)
        log_installed = True
    except Exception:
        # Replacement cannot be a true cross-file transaction. Restore the
        # complete previous pair when an ordinary filesystem error occurs.
        if output_installed:
            output_file.unlink(missing_ok=True)
        if log_installed:
            correction_log.unlink(missing_ok=True)
        if backup_output.exists():
            backup_output.replace(output_file)
        if backup_log.exists():
            backup_log.replace(correction_log)
        raise
    finally:
        temporary_output.unlink(missing_ok=True)
        temporary_log.unlink(missing_ok=True)
        if output_installed and log_installed:
            backup_output.unlink(missing_ok=True)
            backup_log.unlink(missing_ok=True)


def verify_output_bundle(output_file, correction_log, run_id, expected_records):
    """Confirm that persisted artifacts contain the run that was just written."""
    output_file = Path(output_file)
    correction_log = Path(correction_log)
    with xr.open_dataset(output_file) as persisted:
        persisted_run_id = str(persisted.attrs.get("L2_run_id", ""))
    if persisted_run_id != str(run_id):
        raise RuntimeError(
            f"NetCDF run ID mismatch: expected {run_id}, found {persisted_run_id or '(missing)'}"
        )
    audit = pd.read_csv(correction_log)
    if list(audit.columns) != LOG_COLUMNS:
        raise RuntimeError("Persisted audit log schema does not match the L2 schema")

    expected_records = expected_records.copy()
    if not expected_records.empty:
        expected_ids = set(expected_records["record_id"].astype(str))
        matching_run = audit[audit["run_id"].astype(str) == str(run_id)]
        persisted_ids = set(matching_run["record_id"].astype(str))
        missing = expected_ids - persisted_ids
        if missing:
            raise RuntimeError(
                f"Audit log is missing records for NetCDF run {run_id}: {sorted(missing)}"
            )
    return {
        "run_id": str(run_id),
        "records_verified": int(len(expected_records)),
    }


def _legacy_config(input_override=None):
    l1_file = Path(input_override or L1_FILE)
    return {
        "input_file": l1_file,
        "output_file": output_path_for(l1_file),
        "correction_log": LOGDIR / "L2_correction_log.csv",
        "metadata": dict(L2_METADATA),
        "anomalies": list(ANOMALIES),
        "climatology": dict(CLIMATOLOGY_CONFIG),
    }


def _argument_parser():
    parser = argparse.ArgumentParser(
        description="Create and validate EMSO L2 scientific QC products."
    )
    parser.add_argument("--config", help="JSON or YAML L2 configuration file")
    parser.add_argument("--input", help="L1 NetCDF input (used for starter generation or legacy mode)")
    parser.add_argument(
        "--generate-config",
        metavar="PATH",
        help="create a starter .json/.yaml configuration and exit",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate and preview the complete run without writing files",
    )
    return parser


def main(argv=None):
    parser = _argument_parser()
    args = parser.parse_args(argv)
    if args.generate_config:
        if not args.input:
            parser.error("--generate-config requires --input")
        if args.config or args.validate_only:
            parser.error("--generate-config cannot be combined with --config or --validate-only")
        generate_starter_config(args.input, args.generate_config)
        print(f"Created starter L2 configuration: {Path(args.generate_config)}")
        print("Complete data_operator, qc_date, and anomalies, then run with --validate-only.")
        return 0
    if args.config and args.input:
        parser.error("--input cannot be combined with --config")

    config = load_l2_config(args.config) if args.config else _legacy_config(args.input)
    ds_l2, log_df, summary = preflight_l2_run(config)
    print_preflight_summary(summary)
    if args.validate_only:
        print("Validation only: no files were written.")
        return 0

    config["output_file"].parent.mkdir(parents=True, exist_ok=True)
    config["correction_log"].parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=config["correction_log"].parent / "L2_QC_log.txt",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    ds_l2.attrs["L2_anomaly_log"] = str(config["correction_log"])
    write_output_bundle(
        ds_l2, log_df, config["output_file"], config["correction_log"]
    )
    verification = verify_output_bundle(
        config["output_file"],
        config["correction_log"],
        ds_l2.attrs["L2_run_id"],
        log_df,
    )
    logger.info(
        "Saved and verified L2 dataset %s with %d anomaly records",
        config["output_file"],
        len(log_df),
    )
    print(f"Saved L2 NetCDF: {config['output_file']}")
    print(f"Saved L2 anomaly log: {config['correction_log']}")
    print(
        f"Verified run ID {verification['run_id']} in NetCDF and "
        f"{verification['records_verified']} audit records."
    )
    return 0


if __name__ == "__main__":
    main()
