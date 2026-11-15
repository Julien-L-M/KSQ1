### Explicit EMSO L2 scientific QC for one-dimensional time series.
### code written by Beatrice Giambenedetti, beatrice.giambenedetti@ingv.it
### code updated by Le Meur Julien, jlemeur@ogs.it

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import curve_fit

from L2_config import (CHECK_FLAGS,QC_FLAGS,SUMMARY_DIR,L1_FILE,OPERATOR,CALIBRATION_FILE,DEPLOYMENT_HISTORY_FILE,MANUAL_DECISIONS_FILE,L2_CHECKS,max_depth_difference,SUMMARY_COLUMNS,DETAIL_COLUMNS,CORRECTION_RELEVANCE,FIGURE_DIR)
from L2_plots_v2 import create_drift_plots,create_overview_plots
from Additionary_functions import load_deployment_history,load_climatology_file,load_optional_csv,validate_time_series,matching_rows,normalise_optional_time,detect_parameter,climatology_data_depth,climatology_at_depth_and_month,assign_deployments,csv_units_match,check_array,dataset_period,period_mask,worsen_qc,reference_table,summary_row,read_l1_qc,matched_reference_rows,add_l2_variables,save_outputs,derive_psal_from_conductivity,data_variables
from variable_naming import is_valid_variable_name

### AUTOMATIC SCIENTIFIC CHECKS ###
def run_reference_check(variable, parameter, data, values, config):
    """
    Direct reference comparison test with mooring data.
    """

    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)
    if not config.get("enabled", False):
        return status, summary_row(variable, "reference", "not_evaluated", source=config.get("file") or "",period_start=start, period_end=end, comment="Check disabled in L2_CHECKS.",)
    path = config.get("file")
    if not path:
        raise ValueError(f"{parameter} reference check is enabled but no file is set")
    if "max_abs_difference" not in config:
        raise ValueError(f"{parameter} reference check needs max_abs_difference")
    threshold = float(config["max_abs_difference"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("max_abs_difference must be finite and non-negative")

    rows = reference_table(path, variable, parameter, data, "Reference file")
    ###Case 1 for breaking: No matching reference rows ###
    if len(rows) == 0:
        return status, summary_row(variable, "reference", "not_evaluated", source=path,period_start=start, period_end=end, comment="No matching reference rows." )

    tolerance = config.get("time_tolerance", "12h")
    matches, _ = matched_reference_rows(data, rows, tolerance)
    failed_indices=set() ; evaluated_indices=set()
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

    Final_summary_reference=summary_row(variable, "reference", "completed" if evaluated_indices else "not_evaluated",n_evaluated=len(evaluated_indices), n_failed=len(failed_indices),
                                        details=("max_abs_difference={0:g}; time_tolerance={1}; matched_reference_rows={2}".format(threshold,tolerance,len(matches))), source=path,period_start=evaluated_times.min().isoformat(),
                                        period_end=evaluated_times.max().isoformat(),comment="" if evaluated_indices else "No reference row matched a finite data sample.")
    return status, Final_summary_reference

def run_drift_check(variable, parameter, data, values, config,deployment_id="", deployment_start=None, deployment_end=None,):
    """
    Detect deployment-specific sensor drift from independent references.
    Residual is defined as: residual = mooring - reference
    References are selected around the deployment, matched to the nearest mooring observations, obvious residual outliers are removed using MAD, and a linear trend in residuals is fitted.
    No numerical correction is applied.
    """

    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)

    path = config.get("reference_file")
    if not config.get("enabled", False):
        return status, summary_row(variable, "drift", "not_evaluated",source=path or "",period_start=start,period_end=end,comment="Check disabled in L2_CHECKS."), None
    if not path:
        raise ValueError(f"{parameter} drift check is enabled but no reference_file is set")
    if "max_abs_slope_per_day" not in config:
        raise ValueError(f"{parameter} drift check needs max_abs_slope_per_day")

    threshold = float(config["max_abs_slope_per_day"])
    min_points = int(config.get("min_points", 4))
    min_span_days = float(config.get("min_span_days", 30))
    margin = pd.Timedelta(config.get("deployment_margin", "3D"))
    tolerance = config.get("time_tolerance", "3D")
    outlier_threshold = float(config.get("outlier_threshold", 3.5))

    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("max_abs_slope_per_day must be finite and non-negative")
    if min_points < 2:
        raise ValueError("drift min_points must be at least 2")

### Reference measurements ###
    rows = reference_table(path, variable, parameter, data, "Drift reference file")
    ### Case 1 for breaking: No matching reference rows ###
    if len(rows)==0:
        return status, summary_row(variable, "drift", "not_evaluated",source=path,period_start=start,period_end=end,comment="No matching reference rows."), None

### Test references measurements within the window ###
    deployment_start = pd.Timestamp(deployment_start if deployment_start is not None else times.min())
    deployment_end = pd.Timestamp(deployment_end if deployment_end is not None else times.max())
    reference_times_all = pd.to_datetime(rows["time"],format="mixed",errors="coerce",utc=True).dt.tz_localize(None)
    mask = ((reference_times_all >= deployment_start - margin)& (reference_times_all <= deployment_end + margin))
    rows = rows.loc[mask].copy()
    ### Case 2 for breaking: No reference measurements within this deployment +/- k days###
    if len(rows)==0:
        return status, summary_row(variable, "drift", "not_evaluated",source=path,period_start=start,period_end=end,comment="No reference measurements within this deployment +/- {} days.".format(margin)), None

### Match references to mooring data ###
    matches, reference_times = matched_reference_rows(data, rows, tolerance)
    reference_values = rows["value"].to_numpy(float)
    usable = [(r, d) for r, d in matches if np.isfinite(values[d])]
    ### Case 3 for breaking: Insufficient matching reference points with mooring data for drift analysis ###
    if len(usable) < min_points:
        return status, summary_row(variable, "drift", "not_evaluated",n_evaluated=len(usable),details=("minimum_reference_points={0}; matched={1}".format(min_points,len(usable))),source=path,period_start=start,period_end=end,comment="Insufficient matching reference points with mooring data for drift analysis."), None

    ref_positions = np.array([r for r, _ in usable]) ; data_positions = np.array([d for _, d in usable])
    residuals = (values[data_positions]- reference_values[ref_positions])
    regression_times = reference_times[ref_positions]

### Outlier rejection ###
    median_residual = np.median(residuals)
    mad = np.median(np.abs(residuals - median_residual))
    values_keep = np.ones(len(residuals), dtype=bool)
    if mad > 0:
        robust_z = (0.6745* (residuals - median_residual)/ mad) #Iglewicz, B. & Hoaglin, D. C. (1993), How to detect and handle outliers, ASQ Quality Press. Z-score like with median (mean sensitive to outlier).
        values_keep = np.abs(robust_z) <= outlier_threshold
    n_total = len(residuals) ; n_used = int(values_keep.sum()) ; n_rejected = n_total-n_used
    ### Case 4 for breaking: Insufficient reference measurements after outlier rejection ###
    if n_used < min_points:
        return status, summary_row(variable, "drift", "not_evaluated",n_evaluated=n_used,details=("matched={0}; used={1}; outliers_rejected={2}".format(n_total,n_used,n_rejected)),source=path,period_start=start,period_end=end,comment="Insufficient reference measurements after outlier rejection."), None

    residuals = residuals[values_keep]
    regression_times = regression_times[values_keep]

### Reference span ###
    elapsed_days = (regression_times - regression_times.min()).total_seconds().to_numpy(float) / 86400.0
    reference_span_days = float(np.ptp(elapsed_days))
    ### Case 5 for breaking: Reference span too short for drift determination ###
    if reference_span_days < min_span_days:
        return status, summary_row(variable, "drift", "not_evaluated",n_evaluated=n_used,source=path,period_start=start,period_end=end,comment=("Reference span too short for drift determination; span={0:.1f} days; minimum={1:.1f} days.".format(reference_span_days,min_span_days))), None

### Linear drift: residual = intercept + slope * elapsed_days ###
    slope = float(np.polyfit(elapsed_days, residuals, 1)[0])
    estimated_total_drift = (slope * reference_span_days)
    evaluated = np.isfinite(values)
    status[evaluated] = CHECK_FLAGS["passed"]
    failed = abs(slope) > threshold
    if failed:
        status[evaluated] = CHECK_FLAGS["failed"]

    drift_detail = report_drift_result(variable=variable,deployment_id=deployment_id,slope=slope,threshold=threshold,n_total=n_total,n_used=n_used,n_rejected=n_rejected,drift_duration_days=reference_span_days,estimated_total_drift=estimated_total_drift,source=path)
    Final_drift_summary=summary_row(variable,"drift","failed" if failed else "passed",n_evaluated=n_used,n_failed=n_used if failed else 0,
                        details=("residual_slope_per_day={0:.8g}; estimated_total_drift={1:.8g}; reference_span_days={2:.1f}; threshold={3:.8g}; references_matched={4}; references_used={5}; outliers_rejected={6}; no correction applied".format(slope,estimated_total_drift,reference_span_days,threshold,n_total,n_used,n_rejected)),
                        source=path,period_start=regression_times.min().isoformat(),period_end=regression_times.max().isoformat())
    return status,Final_drift_summary , drift_detail

def run_climatology_check(variable, parameter, data, values, config):
    """
    Compare TEMP/PSAL observations with monthly climatology (format SeaDataCloud).
    Climatology is used only when its relative error is <= max_relerr.
    If max_abs_anomaly is None, the check is diagnostic only.
    """

    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)

### Initial checks ###
    path = config.get("file")
    if not config.get("enabled", False):
        return status, summary_row(variable, "climatology", "not_evaluated",source=path or "",period_start=start,period_end=end,comment="Check disabled in L2_CHECKS.")
    if parameter not in {"TEMP", "PSAL"}:
        return status, summary_row(variable, "climatology", "not_evaluated",source=path or "",period_start=start,period_end=end,comment="SeaDataCloud climatology contains temperature and salinity only.")
    if not path:
        raise ValueError("{} climatology check is enabled but no file is set.".format(parameter))

    max_relerr = float(config.get("max_relerr", 0.3)) ; max_abs_anomaly = config.get("max_abs_anomaly")
    if not np.isfinite(max_relerr) or max_relerr < 0:
        raise ValueError("climatology max_relerr must be finite and >= 0.")
    if max_abs_anomaly is not None:
        max_abs_anomaly = float(max_abs_anomaly)
        if not np.isfinite(max_abs_anomaly) or max_abs_anomaly <= 0:
            raise ValueError("max_abs_anomaly must be greater than zero.")

### Load climatology ###
    table = load_climatology_file(path)
    rows = table[table["variable"] == parameter]
    if len(rows) == 0:
        return status, summary_row(variable, "climatology", "not_evaluated",source=path,period_start=start,period_end=end, comment="No matching climatology data for {}.".format(parameter),)
    depth = climatology_data_depth(data, config)

    evaluated = np.zeros(values.shape, dtype=bool)
    failed = np.zeros(values.shape, dtype=bool)
    rejected_climatology = np.zeros(values.shape, dtype=bool)
    anomalies = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)

### Monthly comparison ###
    for month in range(1, 13):
        selected = finite & (times.month == month)
        if not selected.any():
            continue
        clim = climatology_at_depth_and_month(table, variable, parameter, depth, month,max_depth_difference=max_depth_difference)
        climatology_value = clim["value"]
        relative_error = clim["relative_error"]

        if relative_error > max_relerr:
            rejected_climatology[selected] = True
            continue

        anomaly = values[selected] - climatology_value
        positions = np.flatnonzero(selected)

        anomalies[positions] = anomaly
        evaluated[positions] = True

        if max_abs_anomaly is not None:
            failed[positions] = (np.abs(anomaly) > max_abs_anomaly)

    status[evaluated] = CHECK_FLAGS["passed"]
    if max_abs_anomaly is not None:
        status[failed] = CHECK_FLAGS["failed"]

### Create summary statistics ###
    finite_anomalies = anomalies[np.isfinite(anomalies)]
    if len(finite_anomalies) > 0:
        mean_anomaly = float(np.mean(finite_anomalies))
        median_anomaly = float(np.median(finite_anomalies))
        max_anomaly = float(np.max(np.abs(finite_anomalies)))
    else:
        mean_anomaly = np.nan
        median_anomaly = np.nan
        max_anomaly = np.nan

    threshold_text = ("diagnostic_only" if max_abs_anomaly is None else "{0:g}".format(max_abs_anomaly))

    Final_summary_climatology=summary_row(variable,"climatology","completed",n_evaluated=np.count_nonzero(evaluated),n_failed=np.count_nonzero(failed),
                                          details=("depth={0:g} m; max_relerr={1:g}; max_abs_anomaly={2}; mean_anomaly={3:.6g}; median_anomaly={4:.6g}; max_abs_anomaly_observed={5:.6g}; n_climatology_rejected={6}".format(depth,max_relerr,threshold_text,mean_anomaly,median_anomaly,max_anomaly,np.count_nonzero(rejected_climatology))),
                                          source=path, period_start=start, period_end=end,comment=("SeaDataCloud monthly climatology. Anomaly = observation - climatology. Relative error describes climatology quality, not temporal variability."),)

    return status, Final_summary_climatology

def run_oxygen_adaptation_check(variable, parameter, data, values, config, deployment_id=""):
    """
    Estimate oxygen sensor adaptation after deployment using a double-exponential fit. Le Meur et al., 2026
    DO(t) = A1 exp(-k1 t) + A2 exp(-k2 t) + C
    Adaptation time is based on the fastest positive decay constant: t_adapt = -log(0.1) / k_fast
    Samples before t_adapt are flagged as failed. Oxygen values are not modified.
    """

    status = check_array(values)
    times = validate_time_series(data)
    start, end = dataset_period(times)

    if parameter != "DOX":
        return status, summary_row(variable, "oxygen_adaptation", "not_evaluated",period_start=start,period_end=end,comment="Adaptation check applies only to dissolved oxygen.")
    enabled = config.get("enabled", False)
    if not enabled:
        return status, summary_row(variable, "oxygen_adaptation", "not_evaluated",period_start=start,period_end=end,comment="Check disabled in L2_CHECKS.",)

    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    ### Case 1 for breaking: Insufficient finite oxygen observations ###
    min_points = int(config.get("min_points", 10))
    n_finite = np.count_nonzero(finite)
    if n_finite < min_points:
        return status, summary_row(variable, "oxygen_adaptation", "not_evaluated",n_evaluated=n_finite,period_start=start,period_end=end,comment=("Insufficient finite oxygen observations; minimum required={}.".format(min_points)))

### Initial fitting window ###
    fit_days = float(config.get("fit_days", 7.0))
    deployment_start = times[0]
    elapsed_seconds = (times - deployment_start).total_seconds().to_numpy(float)

    fit_mask = (finite & (elapsed_seconds >= 0) & (elapsed_seconds <= fit_days * 86400.0))
    n_fit = np.count_nonzero(fit_mask)
    ### Case 2 for breaking: Insufficient observations in first k days ###
    if n_fit < min_points:
        return status, summary_row(variable, "oxygen_adaptation", "not_evaluated",n_evaluated=n_fit,period_start=start, period_end=end,comment=("Insufficient observations in first {:g} days for adaptation fit.".format(fit_days)))

    t_clean = elapsed_seconds[fit_mask]
    ox_clean = values[fit_mask]

### Normalization of dissolved oxygen ###
    ox_min = np.min(ox_clean)
    ox_range = np.max(ox_clean) - ox_min
    ### Case 3 for breaking: Insufficient variation for the normalization and fitting ###
    if not np.isfinite(ox_range) or ox_range == 0:
        return status, summary_row(variable, "oxygen_adaptation", "not_evaluated",n_evaluated=n_fit,period_start=start,period_end=end,comment="Oxygen range is zero; exponential fit cannot be performed.",)

    ox_norm = (ox_clean - ox_min) / ox_range

### Double exponential fit ###
    def exp_decay(t, A1, k1, A2, k2, C):
        return A1*np.exp(-k1*t) + A2*np.exp(-k2*t) + C
    #initial_guess=[A1,k1,A2,k2,C]. A1=A2=0.5 so two exponential components explain half of the adjustment. k1=1 hour, initial guess for a fast decay. k2=1 day, initial guess for slow decay. C=ox_norm[-1], initial guess is that the final value in the fitting window is at the equilibrum.
    initial_guess = [0.5,1 / 3600, 0.5,1 / 86400,ox_norm[-1]]

    fallback_hours = float(config.get("fallback_hours", 12.0))
    try:
        popt, _ = curve_fit(exp_decay,t_clean,ox_norm,p0=initial_guess,maxfev=20000)
        _, k1, _, k2, _ = popt
        positive_k = [k for k in (k1, k2) if np.isfinite(k) and k > 0]

        if len(positive_k) == 0:
            raise RuntimeError("No positive exponential decay constant obtained.")

        k_fast = max(positive_k)
        t_adapt_seconds = -np.log(0.1) / k_fast
        fit_success = True

    except Exception:
        t_adapt_seconds = fallback_hours * 3600.0
        fit_success = False

### Sanity Test ###
    max_adaptation_days = float(config.get("max_adaptation_days", 3.0))

    if (not np.isfinite(t_adapt_seconds) or t_adapt_seconds < 0 or t_adapt_seconds > max_adaptation_days * 86400.0):
        t_adapt_seconds = fallback_hours * 3600.0
        fit_success = False

### Flag adaptation period ###
    adaptation_end = (deployment_start+ pd.to_timedelta(t_adapt_seconds,unit="s"))
    adaptation = (finite & (times < adaptation_end))
    stable = (finite & (times >= adaptation_end))

    status[stable] = CHECK_FLAGS["passed"]
    status[adaptation] = CHECK_FLAGS["failed"]

    details = ("deployment_id={0}; adaptation_hours={1:.2f}; adaptation_end={2}; fit_success={3}; fit_window_days={4:g}".format(deployment_id,t_adapt_seconds/3600,adaptation_end.isoformat(),fit_success,fit_days))

    return status, summary_row(variable,"oxygen_adaptation","completed",n_evaluated=np.count_nonzero(finite),n_failed=np.count_nonzero(adaptation),details=details,
                               period_start=start,period_end=end,comment=("Samples before estimated adaptation end are identified diagnostically; no oxygen values are modified."))

###CREATE REPORTS###
def report_reference_comparisons(variable,parameter,data,values,config,deployment_id,):
    """
    Detailed observed/reference comparison. difference = observed - reference
    """

    report = []
    enabled=config.get("enabled",False)
    if not enabled:
        return report

    path = config.get("file")
    if not path:
        return report

    rows = reference_table(path,variable,parameter,data,"Reference file",)
    if rows.empty:
        return report

    tolerance = config.get("time_tolerance","12h",)
    matches, reference_times = (matched_reference_rows(data,rows,tolerance))
    times = validate_time_series(data)

    reference_values = (rows["value"].to_numpy(float))
    units = str(data.attrs.get("units", ""))

    for ref_position, data_position in matches:
        observed = values[data_position]
        if not np.isfinite(observed):
            continue
        reference = (reference_values[ref_position])
        difference = (observed - reference)

        report.append({"variable": variable,"deployment_id": deployment_id,"information_type": "reference","observation_time": times[data_position].isoformat(),
                       "comparison_time": reference_times[ref_position].isoformat(),"observed_value": observed,"comparison_value": reference,"difference": difference,"drift_per_day": np.nan,
                       "units": units,"source": path,"comment": ("time_tolerance={}".format(tolerance)),})
    return report

def report_near_reference_comparisons(variable,parameter,data,values,config,deployment_ids,near_tolerance="3D",):
    """
    Report every reference measurement that has a mooring observation nearby, even if it was not used by the formal QC check.
    difference = observed - reference
    time_offset_hours = observation_time - reference_time
    Positive value: mooring observation is after reference.
    Negative value: mooring observation is before reference.
    """

    report = []
    if not config.get("enabled", False):
        return report

    path = config.get("file")
    if not path:
        return report

    rows = reference_table(path,variable,parameter,data,"Reference file",)
    if rows.empty:
        return report

    times = validate_time_series(data)
    reference_times = pd.DatetimeIndex(pd.to_datetime(rows["time"],format="mixed",errors="coerce"))
    reference_values = rows["value"].to_numpy(float)

    units = str(data.attrs.get("units", ""))

    finite = np.isfinite(values)
    finite_positions = np.flatnonzero(finite)
    if len(finite_positions) == 0:
        return report
    finite_times = times[finite_positions]

    near_tolerance = pd.Timedelta(near_tolerance)
    formal_tolerance = pd.Timedelta(config.get("time_tolerance", "12h"))

    for ref_position, ref_time in enumerate(reference_times):
        if pd.isna(ref_time):
            continue
        time_differences = np.abs(finite_times - ref_time)
        nearest_local_position = int(np.argmin(time_differences))
        nearest_position = finite_positions[nearest_local_position]

        observation_time = times[nearest_position]
        time_offset = (observation_time - ref_time)
        absolute_time_offset = abs(time_offset)

        if absolute_time_offset > near_tolerance:
            continue

        observed = values[nearest_position]
        reference = reference_values[ref_position]
        difference = observed - reference

        deployment_id = ""
        if deployment_ids is not None:
            deployment_id = str(deployment_ids[nearest_position])
        nearest_deployment_id = ""
        if deployment_ids is not None:
            nearest_deployment_id = str(deployment_ids[nearest_position])

        #Reference is considered acceptable for L2 only if:
        #1. It is within the formal time tolerance
        #2. The nearest observation belongs to a deployment

        #Avoid duplicates in the references values used
        if (absolute_time_offset <= formal_tolerance and nearest_deployment_id != ""):
            continue

        match_type = "near_unmatched"
        deployment_id = nearest_deployment_id
        reference_source = path
        if "source" in rows.columns:
            source_value = rows.iloc[ref_position].get("source")
            if pd.notna(source_value):
                reference_source = str(source_value)

        reference_comment = ""
        if "comment" in rows.columns:
            comment_value = rows.iloc[ref_position].get("comment")
            if pd.notna(comment_value):
                reference_comment = str(comment_value)

        report.append({"variable": variable,"deployment_id": deployment_id,"information_type": "reference_near","observation_time": observation_time.isoformat(),"comparison_time": ref_time.isoformat(),
                       "observed_value": observed,"comparison_value": reference,"difference": difference,"absolute_difference": abs(difference),"time_offset_hours": (time_offset.total_seconds()/3600.0),
                       "reference_match_type": match_type,"climatology_min": np.nan,"climatology_max": np.nan,"difference_from_min": np.nan,"difference_from_max": np.nan,"within_climatology": np.nan,"offset": np.nan,
                       "drift_per_day": np.nan,"units": units,"source": reference_source,"comment": reference_comment})
    return report

def report_calibration_information(variable,parameter,data,values,table,deployment_id,source_file=""):
    """
    Report calibration information for one deployment.
    """

    report = []
    rows = matching_rows(table,variable,parameter)
    if rows is None or rows.empty:
        return report

    times = validate_time_series(data)
    deployment_start = times.min()
    deployment_end = times.max()

    units = str(data.attrs.get("units", ""))

    for _, row in rows.iterrows():
        start_time = normalise_optional_time(row.get("start_time"),deployment_start)
        end_time = normalise_optional_time(row.get("end_time"),deployment_end)

        # Calibration period does not overlap this deployment
        if (end_time < deployment_start or start_time > deployment_end):
            continue

        csv_units_match(row,data,"calibration")

        offset = row.get("offset",np.nan)
        drift_per_day = row.get("drift_per_day",np.nan)
        offset = (np.nan if pd.isna(offset) else float(offset))
        drift_per_day = (np.nan if pd.isna(drift_per_day) else float(drift_per_day))

        report.append({"variable": variable,"deployment_id": deployment_id,"information_type": "calibration","observation_time": "","comparison_time": "","observed_value": np.nan,
                       "comparison_value": np.nan,"difference": np.nan,"absolute_difference": np.nan,"offset": offset,"drift_per_day": drift_per_day,"units": units,
                       "source": row.get("source",source_file),"comment": row.get("comment","")})
    return report

def report_climatology_summary(variable,parameter,data,values,config,deployment_id):

    report = []
    if not config.get("enabled", False):
        return report
    if parameter not in {"TEMP", "PSAL"}:
        return report
    path = config.get("file")
    if not path:
        return report

    table = load_climatology_file(path)
    rows = table[table["variable"] == parameter]
    if rows.empty:
        return report

    times = validate_time_series(data)
    units = str(data.attrs.get("units", ""))
    depth = climatology_data_depth(data,config)

    max_relerr = float(config.get("max_relerr", 0.3))
    max_abs_anomaly = config.get("max_abs_anomaly",None)
    if max_abs_anomaly is not None:
        max_abs_anomaly = float(max_abs_anomaly)

    for month in range(1, 13):
        selected = (np.isfinite(values)& (times.month == month))
        if not selected.any():
            continue

        clim = climatology_at_depth_and_month(table,variable,parameter,depth,month,max_depth_difference=max_depth_difference)
        climatology_value = clim["value"]
        relative_error = clim["relative_error"]

        usable = (relative_error <= max_relerr)
        quality = ("usable" if usable else "rejected_relerr")

        observed = values[selected]
        anomalies = (observed- climatology_value)
        absolute_anomalies = np.abs(anomalies)

### Monthly statistics ###
        mean_observed = float(np.nanmean(observed))
        median_observed = float(np.nanmedian(observed))
        mean_anomaly = float(np.nanmean(anomalies))
        median_anomaly = float(np.nanmedian(anomalies))
        max_abs_anomaly_observed = float(np.nanmax(absolute_anomalies))
        p95_abs_anomaly = float(np.nanpercentile(absolute_anomalies,95))

        ### Values outside climatology, only meaningful if a threshold has been supplied
        if (max_abs_anomaly is not None and usable):
            outside = (absolute_anomalies> max_abs_anomaly)
            n_outside = int( np.count_nonzero(outside))
            fraction_outside = (n_outside/ len(observed))
            within = (n_outside == 0)
        else:
            n_outside = np.nan
            fraction_outside = np.nan
            within = np.nan

        report.append({"variable": variable,"deployment_id":deployment_id,"information_type":"climatology","observation_time":times[selected][0].strftime("%Y-%m"),
                       "comparison_time": "","observed_value":mean_observed,"comparison_value":climatology_value,"difference":mean_anomaly,"absolute_difference":abs(mean_anomaly),
                       "climatology_value":climatology_value,"climatology_relerr":relative_error,"climatology_quality":quality,"climatology_depth":clim["depth"],
                       "climatology_latitude":clim["latitude"],"climatology_longitude":clim["longitude"],"within_climatology":within,"offset": np.nan,"drift_per_day":np.nan,
                       "units": units,"source": path,
                       "comment": ("month={0}; n={1}; mean_observed={2:.6g}; median_observed={3:.6g}; mean_anomaly={4:.6g}; median_anomaly={5:.6g}; max_abs_anomaly={6:.6g}; p95_abs_anomaly={7:.6g}; n_outside={8}; fraction_outside={9}".format(month,len(observed),mean_observed,median_observed,mean_anomaly,median_anomaly,max_abs_anomaly_observed,p95_abs_anomaly,n_outside,fraction_outside)),
                       "time_offset_hours":np.nan,"reference_match_type":""})
    return report

def report_climatology_comparisons(variable,parameter,data,values,config,deployment_id,):
    """
    Exhaustive climatology diagnostic, one row is produced for every finite observation.
    difference = observed - monthly climatology
    """

    report = []
    if not config.get("enabled", False):
        return report
    if parameter not in {"TEMP", "PSAL"}:
        return report
    path = config.get("file")
    if not path:
        return report

    table = load_climatology_file(path)
    rows = table[table["variable"] == parameter]
    if rows.empty:
        return report

    times = validate_time_series(data)
    units = str(data.attrs.get("units", ""))
    depth = climatology_data_depth(data,config)

    max_relerr = float(config.get("max_relerr", 0.3))
    max_abs_anomaly = config.get("max_abs_anomaly",None)
    if max_abs_anomaly is not None:
        max_abs_anomaly = float(max_abs_anomaly)

    for month in range(1, 13):
        selected = (np.isfinite(values) & (times.month == month))
        if not selected.any():
            continue

        clim = climatology_at_depth_and_month(table,variable,parameter,depth,month,max_depth_difference=max_depth_difference)
        climatology_value = clim["value"]
        relative_error = clim["relative_error"]

        usable = (relative_error <= max_relerr)
        quality = ("usable" if usable else "rejected_relerr")

        for position in np.flatnonzero(selected):
            observed = float(values[position])
            difference = (observed- climatology_value)
            absolute_difference = abs(difference)
            if max_abs_anomaly is None:
                within = np.nan
            elif not usable:
                within = np.nan
            else:
                within = (absolute_difference<= max_abs_anomaly)
            report.append({"variable": variable, "deployment_id":deployment_id,"information_type":"climatology","observation_time":times[position].isoformat(),
                           "comparison_time": "","observed_value":observed,"comparison_value":climatology_value,"difference":difference,"absolute_difference":absolute_difference,
                           "within_climatology":within,"climatology_value":climatology_value,"climatology_relerr":relative_error,"climatology_quality":quality,"climatology_depth":clim["depth"],
                           "climatology_latitude":clim["latitude"],"climatology_longitude":clim["longitude"],"offset": np.nan, "drift_per_day":np.nan,"units": units,"source": path,
                           "comment": ("month={0}; max_relerr={1:g}; max_abs_anomaly={2}".format(month,max_relerr,max_abs_anomaly)),"time_offset_hours":np.nan,"reference_match_type":""})
    return report

def report_drift_result(variable,deployment_id,slope,threshold,n_total,n_used,n_rejected,drift_duration_days,estimated_total_drift,source=""):
    return {"variable": variable,"deployment_id": deployment_id,"information_type": "drift","observation_time": "","comparison_time": "","observed_value": np.nan,"comparison_value": np.nan,
            "difference": np.nan,"absolute_difference": np.nan,"climatology_min": np.nan,"climatology_max": np.nan,"difference_from_min": np.nan,"difference_from_max": np.nan,"within_climatology": np.nan,
            "offset": np.nan,"drift_per_day": slope,"drift_duration_days":drift_duration_days,"estimated_total_drift":estimated_total_drift,"units": "","source": source,
            "comment": ("threshold={0}; references_total={1}; references_used={2}; outliers_rejected={3}; duration_days={4:.1f}; estimated_total_drift={5:.6g}".format(threshold,n_total,n_used,n_rejected,drift_duration_days,estimated_total_drift)),
            "time_offset_hours": np.nan,"reference_match_type": ""}

### RECOMMENDATIONS ###
def build_correction_recommendations(details,thresholds):
    """
    Build a compact usable summary from the detailed diagnostic table which constiture recommendations for corrections.
    """

    columns = ["variable","deployment_id","evidence_type","n_comparisons","mean_difference","median_difference","max_abs_difference","recommended_offset","acceptance_threshold","recommendation","comment"]
    if details is None or len(details) == 0:
        return pd.DataFrame(columns=columns)

    recommendations = []

### References ###
    references = details[details["information_type"].isin(["reference", "reference_near"])].copy()
    references["difference"] = pd.to_numeric(references["difference"],errors="coerce")
    references["absolute_difference"] = pd.to_numeric(references["absolute_difference"],errors="coerce")
    references = references.dropna(subset=["difference"])

    references_grouped=references.groupby(["variable", "deployment_id"],dropna=False)
    for (variable,deployment_id,), group in references_grouped:
        parameter = detect_parameter(variable)
        if parameter not in thresholds:
            continue
        threshold = float(thresholds[parameter])

        differences = group["difference"].to_numpy(float)
        mean_difference = float(np.nanmean(differences))
        median_difference = float(np.nanmedian(differences))
        max_abs_difference = float(np.nanmax(np.abs(differences)))

        n_exceeding = int(np.count_nonzero(np.abs(differences) > threshold))
        fraction_exceeding = (n_exceeding / len(differences))

### Recommendations for references ###
        if max_abs_difference <= threshold:
            recommendation = "NO_ACTION_NEEDED"
            recommended_offset = 0.0
            comment = ("All available reference differences are within the accepted uncertainty.")

        elif abs(median_difference) > threshold:
            recommendation = "REVIEW_OFFSET"
            recommended_offset = -median_difference
            comment = ("The median observed-reference difference exceeds the accepted uncertainty, suggesting a systematic bias. The negative median difference is reported as a possible offset for expert review; no correction is applied automatically.")
        else:
            recommendation = "REVIEW_REFERENCE_DIFFERENCES"
            recommended_offset = np.nan
            comment = ("At least one reference comparison exceeds the accepted uncertainty, but the median difference remains within it. The evidence does not indicate a clear systematic offset; individual reference comparisons should be reviewed.")

        recommendations.append({"variable": variable,"deployment_id": deployment_id,"evidence_type": "reference","n_comparisons": len(group),"mean_difference": mean_difference,"median_difference": median_difference,
                                "max_abs_difference": max_abs_difference,"n_exceeding": n_exceeding,"fraction_exceeding": fraction_exceeding,"recommended_offset": recommended_offset,"acceptance_threshold": threshold,"recommendation": recommendation,"comment": comment})
### Drift ###
    drift = details[details["information_type"] == "drift"].copy()
    for _, row in drift.iterrows():
        variable = row["variable"]
        deployment_id = row["deployment_id"]
        parameter = detect_parameter(variable)

        if parameter is None:
            continue

        slope = pd.to_numeric(row.get("drift_per_day"),errors="coerce")
        duration = pd.to_numeric(row.get("drift_duration_days"),errors="coerce")
        total_drift = pd.to_numeric(row.get("estimated_total_drift"),errors="coerce")

        if pd.isna(slope):
            continue

        drift_threshold = (L2_CHECKS.get(parameter, {}).get("drift", {}).get("max_abs_slope_per_day"))
        if drift_threshold is None:
            continue

### Recommendations for drift ###
        drift_threshold = float(drift_threshold)
        if abs(slope) <= drift_threshold:
            recommendation = "NO_ACTION_NEEDED"
            comment = ("Estimated drift rate is within the accepted drift threshold.")
        else:
            recommendation = "REVIEW_LINEAR_DRIFT"
            comment = ("Estimated drift rate exceeds the accepted threshold. A time-dependent correction should be reviewed; no correction is applied automatically.")

        recommendations.append({"variable": variable,"deployment_id": deployment_id,"evidence_type": "drift","n_comparisons": np.nan,"mean_difference": np.nan,"median_difference": np.nan,"max_abs_difference": np.nan,
                                "recommended_offset": np.nan,"drift_per_day": slope,"drift_duration_days": duration,"estimated_total_drift": total_drift,"acceptance_threshold": drift_threshold,"recommendation": recommendation,"comment": comment})

### Calibrations ###
    calibration = details[details["information_type"]== "calibration"].copy()
    for _, row in calibration.iterrows():
        offset = pd.to_numeric(row.get("offset"),errors="coerce")
        drift = pd.to_numeric(row.get("drift_per_day"),errors="coerce")
        if (pd.isna(offset) and pd.isna(drift)):
            continue

### Recommendations for calibration ###
        recommendations.append({"variable": row["variable"],"deployment_id": row["deployment_id"],"evidence_type": "calibration","n_comparisons": np.nan,"mean_difference": np.nan,"median_difference": np.nan,
                                "max_abs_difference": np.nan,"recommended_offset": offset,"acceptance_threshold": np.nan,"recommendation": "KNOWN_CALIBRATION_AVAILABLE",
                                "comment": ("Calibration metadata available; offset={0}; drift_per_day={1}. Review before numerical application.".format(offset,drift))})
    return pd.DataFrame(recommendations,columns=columns)

### MANUAL DECISIONS ###
# def apply_manual_decisions(variable, parameter, data, values, qc, table, source):
#     corrected = values.copy()
#     corrected_qc = qc.copy()
#     total_correction = np.zeros(values.shape, dtype=float)
#     rows = matching_rows(table, variable, parameter)
#     times = validate_time_series(data)
#     if rows is None or rows.empty:
#         start, end = dataset_period(times)
#         return corrected, corrected_qc, total_correction, [summary_row(
#             variable, "expert_manual_decision", "not_evaluated", source=source or "",
#             period_start=start, period_end=end,
#             comment="No expert/manual decision supplied for this variable.",
#         )]
#     events = []
#     for row_number, row in rows.iterrows():
#         action = str(row["action"]).strip().lower()
#         selected = period_mask(data, row.get("start_time"), row.get("end_time"))
#         before_values, before_qc = corrected.copy(), corrected_qc.copy()
#         if action in {"suspect", "bad"}:
#             corrected_qc = worsen_qc(corrected_qc, selected, action, corrected)
#         elif action == "good":
#             corrected_qc[selected & np.isfinite(corrected)] = QC_FLAGS["good"]
#         elif action == "offset":
#             if "value" not in row.index or pd.isna(row["value"]):
#                 raise ValueError(f"Manual row {row_number + 2}: offset needs value")
#             csv_units_match(row, data, "manual correction")
#             corrected[selected & np.isfinite(corrected)] += float(row["value"])
#         elif action == "linear_drift":
#             needed = {"value_start", "value_end"}
#             if not needed.issubset(row.index) or pd.isna(row["value_start"]) or pd.isna(row["value_end"]):
#                 raise ValueError(
#                     f"Manual row {row_number + 2}: linear_drift needs value_start and value_end"
#                 )
#             csv_units_match(row, data, "manual correction")
#             start_value, end_value = float(row["value_start"]), float(row["value_end"])
#             idx = np.flatnonzero(selected)
#             elapsed = (times[idx] - times[idx[0]]).total_seconds().to_numpy(float)
#             fraction = np.zeros(len(idx)) if elapsed[-1] == 0 else elapsed / elapsed[-1]
#             additions = start_value + fraction * (end_value - start_value)
#             finite = np.isfinite(corrected[idx])
#             corrected[idx[finite]] += additions[finite]
#         else:
#             raise ValueError(
#                 f"Manual row {row_number + 2}: action must be good, suspect, bad, offset or linear_drift"
#             )
#         corrected_qc[~np.isfinite(corrected)] = QC_FLAGS["missing"]
#         value_changed = selected & ~np.isclose(before_values, corrected, equal_nan=True, rtol=0, atol=0)
#         qc_changed = selected & (before_qc != corrected_qc)
#         total_correction += np.where(value_changed, corrected - before_values, 0.0)
#         events.append(summary_row(
#             variable, f"expert_{action}", "applied", n_evaluated=selected.sum(),
#             n_failed=qc_changed.sum() if action in {"suspect", "bad"} else 0,
#             n_corrected=value_changed.sum(), details=f"qc_changed={int(qc_changed.sum())}",
#             source=row.get("source", source or ""),
#             period_start=times[selected].min().isoformat(),
#             period_end=times[selected].max().isoformat(), comment=row.get("comment", ""),
#         ))
#     return corrected, corrected_qc, total_correction, events

###MAIN L2 WORKFLOW###

def run_l2_qc(l1_file, checks=None, calibration_file=None,manual_decisions_file=None, operator=""):
    checks = L2_CHECKS if checks is None else checks

### Deployment history ###
    deployment_history = load_deployment_history(DEPLOYMENT_HISTORY_FILE)

### Loading of L1 dataset ###
    with xr.open_dataset(l1_file) as L1:
        ds_l1 = L1.load()
    ds_l1 = derive_psal_from_conductivity(ds_l1)

### L2 from L1 (the L1 variables remain untouched) ###
    ds_l2 = ds_l1.copy(deep=True)
    summary = [] ; details = [] ; climatology_summary = []

    calibration = load_optional_csv(calibration_file,"Calibration file",{"variable","start_time","end_time","offset","drift_per_day"})
    manual = load_optional_csv(manual_decisions_file, "Manual decisions file",{"variable", "start_time", "end_time", "action"})

    variables = data_variables(ds_l1)
    if not variables:
        raise ValueError("No supported TEMP, PSAL or DOX variables were found")

### For each supported variable ###
    for variable in variables:
        source = ds_l1[variable]
        deployment_ids = assign_deployments(source,deployment_history)

        parameter = detect_parameter(variable, source.attrs)
        validate_time_series(source)
        values_l1 = np.asarray(source.values, dtype=float)
        values_l2 = values_l1.copy()

        qc_l2, qc_source = read_l1_qc(ds_l1, variable, values_l1)
        total_correction = np.zeros(values_l1.shape, dtype=float)
        variable_checks = checks.get(parameter, {})
        print("\n{0} ({1})".format(variable, parameter))
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

        climate_config = variable_checks.get("climatology", {"enabled": False})
        reference_config = variable_checks.get("reference", {"enabled": False})
        drift_config = variable_checks.get("drift", {"enabled": False})
        adaptation_config = variable_checks.get("adaptation", {"enabled": False})

        # Full-length diagnostic arrays
        climate_status = check_array(values_l2)
        reference_status = check_array(values_l2)
        drift_status = check_array(values_l2)
        adaptation_status = check_array(values_l2)

        for deployment_id in np.unique(deployment_ids):
            if deployment_id == "":
                continue
            deployment_mask = deployment_ids == deployment_id
            source_deployment = source.isel(time=np.flatnonzero(deployment_mask))
            values_deployment = values_l2[deployment_mask]
            print("Deployment: {}".format(deployment_id))

            ### Calibration ###
            calibration_details = report_calibration_information(variable,parameter,source_deployment,values_deployment,calibration,deployment_id,calibration_file)
            details.extend(calibration_details)

            ### Climatology ###
            climate_dep, row = run_climatology_check(variable,parameter,source_deployment,values_deployment,climate_config)
            climate_status[deployment_mask] = climate_dep
            row["deployment_id"] = deployment_id
            summary.append(row)
            details.extend(report_climatology_comparisons(variable, parameter, source_deployment, values_deployment,climate_config, deployment_id))
            climatology_summary.extend(report_climatology_summary(variable,parameter,source_deployment,values_deployment,climate_config,deployment_id))

            ### References (offset) ###
            reference_dep, row = run_reference_check(variable,parameter,source_deployment,values_deployment,reference_config)
            reference_status[deployment_mask] = reference_dep
            row["deployment_id"] = deployment_id
            summary.append(row)
            details.extend(report_reference_comparisons(variable,parameter,source_deployment,values_deployment,reference_config,deployment_id))
            deployment_row = deployment_history.loc[deployment_history["deployment_id"].astype(str)== str(deployment_id)].iloc[0]

            ### Drift ###
            drift_dep, row, drift_detail = run_drift_check(variable,parameter,source_deployment,values_deployment,drift_config,deployment_id=deployment_id,
                                                           deployment_start=deployment_row["start_time"],deployment_end=deployment_row["end_time"])
            drift_status[deployment_mask] = drift_dep
            row["deployment_id"] = deployment_id
            summary.append(row)
            if drift_detail is not None:
                details.append(drift_detail)

            ### Dissolved oxygen adaptation time ###
            adaptation_dep, row = run_oxygen_adaptation_check(variable,parameter,source_deployment,values_deployment,adaptation_config,deployment_id=deployment_id)
            adaptation_status[deployment_mask] = adaptation_dep
            row["deployment_id"] = deployment_id
            summary.append(row)

        details.extend(report_near_reference_comparisons(variable,parameter,source,values_l2,reference_config,deployment_ids,near_tolerance="3D"))

        for test_status, test_config in ((climate_status, climate_config),(reference_status, reference_config),(drift_status, drift_config),(adaptation_status, adaptation_config)):
            qc_l2 = worsen_qc(qc_l2, test_status == CHECK_FLAGS["failed"],test_config.get("qc_on_fail", "suspect"), values_l2)

        add_l2_variables(ds_l2,source,variable,values_l2,qc_l2,total_correction,qc_source,
                         {"climatology": climate_status,"reference": reference_status,"drift": drift_status,"adaptation": adaptation_status},)

        ### Update attributes ###
        ds_l2["{}_L2_climatology_check".format(variable)].attrs.update({"source_file": str(climate_config.get("file") or "not supplied"),"qc_on_fail": climate_config.get("qc_on_fail", "suspect")})
        ds_l2["{}_L2_reference_check".format(variable)].attrs.update({"source_file": str(reference_config.get("file") or "not supplied"),"max_abs_difference": reference_config.get("max_abs_difference", "not set"),"qc_on_fail": reference_config.get("qc_on_fail", "suspect"),})
        ds_l2["{}_L2_drift_check".format(variable)].attrs.update({"source_file": str(drift_config.get("reference_file") or "not supplied"),"max_abs_slope_per_day": drift_config.get("max_abs_slope_per_day", "not set"),"qc_on_fail": drift_config.get("qc_on_fail", "suspect"),"comment": "Drift diagnostic only; this variable contains no correction."})
        ds_l2["{}_L2_adaptation_check".format(variable)].attrs.update({"fit_days": adaptation_config.get("fit_days", "not set"),"max_adaptation_days": adaptation_config.get("max_adaptation_days", "not set"),
                                                                       "fallback_hours": adaptation_config.get("fallback_hours", "not set"),"qc_on_fail": adaptation_config.get("qc_on_fail", "suspect"),
                                                                       "comment": ("Deployment-specific oxygen sensor adaptation diagnostic.")})

        print("corrected={}; climatology_failed={}; reference_failed={}; drift_failed={}; adaptation_failed={}".format(np.count_nonzero(total_correction),np.count_nonzero(climate_status == 2),np.count_nonzero(reference_status == 2),np.count_nonzero(drift_status == 2),np.count_nonzero(adaptation_status == 2)))
        ds_l2["{}_deployment_id".format(variable)] = xr.DataArray(deployment_ids.astype(str),dims=source.dims,coords=source.coords,attrs={"long_name": "Deployment identifier for {}".format(variable),"source_file": str(DEPLOYMENT_HISTORY_FILE)})

    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    previous_history = str(ds_l2.attrs.get("history", "")).strip()
    history_line = f"{now} EMSO L2 scientific QC by {operator or 'operator not recorded'}"
    ds_l2.attrs.update({"processing_level": "L2", "L2_source_file": str(l1_file),"L2_qc_date": now, "L2_operator": operator,"L2_calibration_file": str(calibration_file or "not supplied"),"L2_manual_decisions_file": str(manual_decisions_file or "not supplied"),"history": f"{previous_history}\n{history_line}".strip(),})

    summary_df = pd.DataFrame(summary,columns=SUMMARY_COLUMNS)
    details_df = pd.DataFrame(details,columns=DETAIL_COLUMNS)
    climatology_summary_df = pd.DataFrame(climatology_summary)

    return (ds_l2,summary_df,details_df,climatology_summary_df)

### PLOTS AND OUTPUTS ###
def main(argv=None):
    parser = argparse.ArgumentParser(description="Run explicit EMSO L2 scientific QC")
    parser.add_argument("--input", default=str(L1_FILE), help="L1 NetCDF file")
    parser.add_argument("--validate-only", action="store_true",help="run all checks but write no NetCDF, CSV or figures")
    parser.add_argument("--no-figures", action="store_true", help="do not create overview figures")
    parser.add_argument("--show-figures", action="store_true", help="display figures as well as saving them")
    args = parser.parse_args(argv)
    l1_file = Path(args.input)
    if not l1_file.is_file():
        raise FileNotFoundError("L1 file not found: {}".format(l1_file))

    ds_l2, summary, details, climatology_summary = run_l2_qc(l1_file,checks=L2_CHECKS,calibration_file=CALIBRATION_FILE,manual_decisions_file=MANUAL_DECISIONS_FILE,operator=OPERATOR)
    print("\nL2 QC SUMMARY")
    print("~~~~~~~~~~~~~~~")
    print(summary.to_string(index=False))
    if args.validate_only:
        print("\nValidation successful; no files were written.")
        return 0

    #### Overview plots before saving the final L2 product ###
    figure_paths = [] if args.no_figures else create_overview_plots(ds_l2,details,l1_file,show=args.show_figures)
    drift_figure_paths = []
    if not args.no_figures:
        drift_figure_paths = (create_drift_plots(ds_l2,details,l1_file,show=args.show_figures))
        figure_paths.extend(drift_figure_paths)

    ### Files saving ###
    netcdf_path, summary_path = save_outputs(ds_l2, summary, l1_file)

    details_path = (SUMMARY_DIR/ f"{l1_file.stem}_diagnostic_details.csv")
    details.to_csv(details_path,index=False)

    climatology_summary_path = (SUMMARY_DIR/ "{}_climatology_summary.csv".format(l1_file.stem))
    climatology_summary.to_csv(climatology_summary_path,index=False)

    correction_summary = build_correction_recommendations(details,CORRECTION_RELEVANCE)
    correction_summary_path = (SUMMARY_DIR/ "{}_correction_recommendations.csv".format(l1_file.stem))
    correction_summary.to_csv(correction_summary_path,index=False)

    print("\nSaved")
    print("~~~~~~~~~~~~~~~~~~~~")
    print(f"L2 NetCDF: {netcdf_path}")
    print(f"QC summary: {summary_path}")
    if figure_paths:
        print(f"Figures: {FIGURE_DIR}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())