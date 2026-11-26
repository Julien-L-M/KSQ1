### Explicit EMSO L2 scientific QC for one-dimensional time series. Plots code.
### code witten by Le Meur Julien, jlemeur@ogs.it

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from Additionary_functions import (validate_time_series,matched_reference_rows,load_deployment_history,detect_parameter,assign_deployments)

from L2_config import DEPLOYMENT_HISTORY_FILE,L2_CHECKS,FIGURE_DIR
from Additionary_functions import data_variables, reference_table


def _count_label(label, count, denominator):
    percentage = 100.0 * count / denominator if denominator else 0.0
    return "{} ({}) [{:.1f}%]".format(label, count, percentage)


def create_l2_overview_plot(dataset, variable, dataset_name, details=None):
    """
    Create one overview figure for an L2 variable.
    Shows: L1 and L2 time series, individual automatic QC checks, independent reference observations, final QC_L2 flags, changes from QC_L1 to QC_L2
    """

    time = pd.to_datetime(dataset[variable]["time"].values)

    l1 = np.asarray(dataset[variable].values, dtype=float)
    l2 = np.asarray(dataset["{}_L2".format(variable)].values, dtype=float)
    qc_l2 = np.asarray(dataset["{}_QC_L2".format(variable)].values)
    parameter = detect_parameter(variable, dataset[variable].attrs)

### L1 QC ###
    qc_source = dataset["{}_QC_L2".format(variable)].attrs["L1_qc_source"]
    if qc_source in dataset:
        qc_l1 = np.asarray(dataset[qc_source].values)
    else:
        qc_l1 = np.where(np.isfinite(l1), 0, 9)

### Individual L2 checks ###
    checks = {}
    check_variables = {
        "Climatology": "{}_L2_climatology_check".format(variable),
        "Reference comparison": "{}_L2_reference_check".format(variable),
        "Drift": "{}_L2_drift_check".format(variable),
    }
    if parameter == "DOX":
        check_variables["Adaptation"] = "{}_L2_adaptation_check".format(variable)

    for label, name in check_variables.items():
        if name in dataset:
            checks[label] = np.asarray(dataset[name].values)

### L1/L2 differences ###
    corrected = (np.isfinite(l1) & np.isfinite(l2) & ~np.isclose(l1, l2, rtol=0, atol=0))
    qc_changed = qc_l1 != qc_l2

### Deployment information ###
    deployment_name = "{}_deployment_id".format(variable)
    if deployment_name in dataset:
        deployment_ids = np.asarray(dataset[deployment_name].values).astype(str)
    else:
        deployment_ids = np.full(len(time), "", dtype=str)
    deployment_list = [deployment for deployment in pd.unique(deployment_ids) if str(deployment).strip() != ""]
    deployment_palette = ["red","green","blue","black","pink","cyan","magenta"]
    deployment_colors = {deployment: deployment_palette[i % len(deployment_palette)] for i, deployment in enumerate(deployment_list)}

### Reference information already calculated by L2 ###
    matched_references = pd.DataFrame()
    near_references = pd.DataFrame()
    if details is not None and not details.empty:
        selected_details = details[details["variable"] == variable].copy()
        matched_references = selected_details[selected_details["information_type"] == "reference"].copy()
        near_references = selected_details[selected_details["information_type"] == "reference_near"].copy()

        for table in (matched_references, near_references):
            if table.empty:
                continue
            table["comparison_time"] = pd.to_datetime(table["comparison_time"],errors="coerce")
            table["comparison_value"] = pd.to_numeric(table["comparison_value"],errors="coerce")
            table.dropna(subset=["comparison_time", "comparison_value"],inplace=True)

### Create figure ###
    n_panels = 1 + len(checks) + 2
    figure, axes = plt.subplots(n_panels,1,figsize=(16, 3 + 2.2 * n_panels),sharex=True,)

    ### 1. Main L1/L2 time series ###
    axes[0].plot(time,l1,linewidth=1.2,color="0.75",label="L1")

    if deployment_list:
        for deployment in deployment_list:
            selected = deployment_ids == deployment
            axes[0].plot(time[selected],l2[selected],linewidth=1.4,color=deployment_colors[deployment])
    else:
        axes[0].plot(time,l2,linewidth=1.4,label="L2")

    if corrected.any():
        axes[0].plot(
            time[corrected],
            l2[corrected],
            ".",
            markersize=7,
            color="black",
            label=_count_label("Corrected", int(corrected.sum()), len(time)),
        )

### Matched independent references ###
    if not matched_references.empty:
        axes[0].scatter(matched_references["comparison_time"],matched_references["comparison_value"],marker="X",s=120,color="orange",edgecolors="black",
                        linewidths=1.2,zorder=10,label="Matched references ({})".format(len(matched_references)))

    ### Nearby but unmatched references ###
    if not near_references.empty:
        axes[0].scatter(near_references["comparison_time"],near_references["comparison_value"],marker="D",s=75,facecolors="none",edgecolors="blue",
                        linewidths=1.6,zorder=9,label="Nearby unmatched references ({})".format(len(near_references)))

    axes[0].set_title("{} — {} — L2 scientific QC".format(dataset_name,variable))
    axes[0].legend(loc="best")

### 2. Individual QC checks ###
    first_check_axis = 1
    for i, (label, check) in enumerate(checks.items()):
        axis = axes[first_check_axis + i]

        not_evaluated = check == 0
        passed = check == 1
        failed = check == 2

        ### Background time series ###
        axis.plot(time,l2,linewidth=1.0,color="0.80")
        tested_count = int(np.count_nonzero(passed | failed))

        ### Not evaluated ###
        if not_evaluated.any():
            count = int(not_evaluated.sum())
            axis.plot(
                time[not_evaluated],
                l2[not_evaluated],
                ".",
                markersize=4,
                color="0.60",
                label=_count_label("Not evaluated", count, len(time)),
            )

        ### Passed ###
        if passed.any():
            count = int(passed.sum())
            axis.plot(
                time[passed],
                l2[passed],
                ".",
                markersize=4,
                color="tab:green",
                label=_count_label("Passed", count, tested_count),
            )

        ### Failed ###
        if failed.any():
            count = int(failed.sum())
            axis.plot(
                time[failed],
                l2[failed],
                ".",
                markersize=6,
                color="tab:red",
                label=_count_label("Failed", count, tested_count),
            )

        ### References on reference-comparison panel ###
        if label == "Reference comparison":
            if not near_references.empty:
                axis.scatter(near_references["comparison_time"],near_references["comparison_value"],marker="D",s=75,facecolors="none",edgecolors="blue",
                             linewidths=1.6,zorder=8,label="Nearby unmatched references ({})".format(len(near_references)))

            if not matched_references.empty:
                axis.scatter(matched_references["comparison_time"],matched_references["comparison_value"],marker="X",s=120,color="orange",edgecolors="black",
                             linewidths=1.2,zorder=10,label="Matched references ({})".format(len(matched_references)))

        axis.set_title("{} check".format(label))
        axis.legend(loc="best", ncol=3)

    ### Final QC panel ###
    final_qc_axis = axes[1 + len(checks)]

    qc_styles = {
        9: ("missing", "0.2", "x"),
        0: ("no QC", "0.5", "."),
        1: ("good", "tab:green", "."),
        2: ("probably good", "tab:blue", "."),
        3: ("suspect", "tab:orange", "."),
        4: ("bad", "tab:red", "x"),
        5: ("changed", "tab:olive", "."),
        7: ("nominal", "tab:cyan", "."),
        8: ("interpolated", "tab:purple", "."),
    }

    final_qc_axis.plot(time,l2,linewidth=0.8,color="0.75")

    for flag, (label, color, marker) in qc_styles.items():
        selected = ((qc_l2 == flag)& np.isfinite(l2))
        if not selected.any():
            continue
        final_qc_axis.plot(
            time[selected],
            l2[selected],
            marker,
            markersize=6,
            color=color,
            label=_count_label(
                "QC {}: {}".format(flag, label),
                int(selected.sum()),
                len(time),
            ),
        )

    final_qc_axis.set_title("Final QC_L2 flags")
    final_qc_axis.legend(loc="best", ncol=2)

    ### QC changes panel ###
    qc_change_axis = axes[2 + len(checks)]
    qc_change_axis.plot(time,qc_l1,".",markersize=5,label="QC_L1")
    qc_change_axis.plot(time,qc_l2,".",markersize=5,label="QC_L2")

    if qc_changed.any():
        qc_change_axis.plot(
            time[qc_changed],
            qc_l2[qc_changed],
            "o",
            fillstyle="none",
            markersize=8,
            label=_count_label("Changed", int(qc_changed.sum()), len(time)),
        )

    qc_change_axis.set_title("Changes from QC_L1 to QC_L2")
    qc_change_axis.set_ylabel("QC flag")
    qc_change_axis.set_yticks([0, 1, 2, 3, 4, 5, 7, 8, 9])
    qc_change_axis.set_xlabel("Time")
    qc_change_axis.legend(loc="best")

    ### Common labels ###
    units = dataset[variable].attrs.get("units", "")
    if units:
        value_label = "{} ({})".format(variable, units)
    else:
        value_label = variable

    for axis in axes[:-1]:
        axis.set_ylabel(value_label)
        axis.grid(alpha=0.2)

    qc_change_axis.grid(alpha=0.2)
    figure.tight_layout()

    return figure

# def create_overview_plots(ds_l2, details, l1_file, show=False):
#
#     FIGURE_DIR.mkdir(parents=True, exist_ok=True)
#     figure_paths = []
#
#     for variable in data_variables(ds_l2):
#
#         figure_path = (
#             FIGURE_DIR
#             / "{}_{}_L2_QC.png".format(
#                 Path(l1_file).stem,
#                 variable,
#             )
#         )
#
#         parameter = detect_parameter(
#             variable,
#             ds_l2[variable].attrs,
#         )
#
#         reference_file = (
#             L2_CHECKS
#             .get(parameter, {})
#             .get("reference", {})
#             .get("file")
#         )
#
#         figure = create_l2_overview_plot(
#             ds_l2,
#             variable,
#             Path(l1_file).stem,
#             details=details,
#             reference_file=reference_file,
#         )
#
#         figure.savefig(
#             figure_path,
#             dpi=180,
#             bbox_inches="tight",
#         )
#
#         if show:
#             plt.show()
#
#         plt.close(figure)
#
#         figure_paths.append(figure_path)
#
#     return figure_paths

def create_overview_plots(ds_l2, details, l1_file, show=False):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure_paths = []
    for variable in data_variables(ds_l2):
        figure_path = (FIGURE_DIR/ "{}_{}_L2_QC.png".format(Path(l1_file).stem,variable))
        figure = create_l2_overview_plot(ds_l2,variable,Path(l1_file).stem,details=details)
        figure.savefig(figure_path,dpi=180,bbox_inches="tight")

        if show:
            plt.show()

        plt.close(figure)
        figure_paths.append(figure_path)
    return figure_paths

def save_drift_deployment_plot(variable,parameter,data,values,config,deployment_id,deployment_start,deployment_end,output_path,show=False):
    """
    Plot mooring-reference residuals used for the drift analysis for one deployment.
    """

    if not config.get("enabled", False):
        return False
    path = config.get("reference_file")
    if not path:
        return False

    rows = reference_table(path,variable,parameter,data,"Drift reference file")
    if rows.empty:
        return False

    times = validate_time_series(data)

### The references considered are the one close from +/- margin of the deployment period ###
    margin = pd.Timedelta(config.get("deployment_margin","3D"))
    deployment_start = pd.Timestamp(deployment_start)
    deployment_end = pd.Timestamp(deployment_end)

    reference_times_all = pd.to_datetime(rows["time"],format="mixed",errors="coerce",utc=True).dt.tz_localize(None)
    selected_reference = ((reference_times_all >= deployment_start - margin)& (reference_times_all <= deployment_end + margin))

    rows = rows.loc[selected_reference].copy()
    if rows.empty:
        return False

    tolerance = config.get("time_tolerance","3D",)
    matches, reference_times = (matched_reference_rows(data,rows,tolerance))
    reference_values = (rows["value"].to_numpy(float))

    usable = [(ref_position, data_position) for ref_position, data_position in matches if np.isfinite(values[data_position])]
    min_points = int(config.get("min_points", 4))
    if len(usable) < min_points:
        return False

    ref_positions = np.array([item[0] for item in usable])
    data_positions = np.array([item[1] for item in usable])
    residuals_all = (values[data_positions]- reference_values[ref_positions])
    regression_times_all = (reference_times[ref_positions])

### MAD filter (same as run_drift_check())
    median_residual = np.median(residuals_all)
    mad = np.median(np.abs(residuals_all- median_residual))
    keep = np.ones(len(residuals_all),dtype=bool)
    outlier_threshold = float(config.get("outlier_threshold",3.5))

    if mad > 0:
        robust_z = (0.6745* (residuals_all- median_residual)/ mad)
        keep = (np.abs(robust_z)<= outlier_threshold)

    if np.count_nonzero(keep) < min_points:
        return False

### Accpetable opions ###
    residuals = residuals_all[keep]
    regression_times = (regression_times_all[keep])
    elapsed_days = (regression_times- regression_times.min()).total_seconds().to_numpy(float) / 86400.0
    if np.ptp(elapsed_days) == 0:
        return False

### Regression ###
    coefficients = np.polyfit(elapsed_days,residuals,1)
    slope = float(coefficients[0])
    intercept = float(coefficients[1])
    drift_duration_days = float(elapsed_days.max()- elapsed_days.min())
    estimated_total_drift = (slope* drift_duration_days)

    fit_x = np.linspace(elapsed_days.min(),elapsed_days.max(),100)
    fit_y = (intercept+ slope * fit_x)

    all_elapsed_days = (regression_times_all- regression_times.min()).total_seconds().to_numpy(float) / 86400.0

### Figure ###
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(all_elapsed_days[keep],residuals_all[keep],s=85,label="Accepted references",zorder=3)
    if np.any(~keep):
        ax.scatter(all_elapsed_days[~keep],residuals_all[~keep],marker="x",s=95,label="Rejected outliers",zorder=4)
    ax.plot(fit_x,fit_y,linewidth=2.5,label="Linear drift fit",zorder=2)
    ax.axhline(0,linewidth=1.4,linestyle="--")

    units = str(data.attrs.get("units", ""))
    ax.set_xlabel("Days from first accepted reference")
    ax.set_ylabel("Mooring - reference - "+ ("[{}]".format(units) if units else ""))
    ax.set_title("{0} - {1}\n drift = {2:.3g}/day; estimated change = {3:+.3g} over {4:.0f} days".format(variable,deployment_id,slope,estimated_total_drift,drift_duration_days))
    ax.legend()
    ax.grid(True,alpha=0.3)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output_path,dpi=200,bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return True

def drift_deployment_needs_plot(drift_row,parameter):
    """
    Decide whether a deployment deserves a detailed drift figure.
    """

    total_drift = pd.to_numeric(drift_row.get("estimated_total_drift"),errors="coerce")
    if pd.isna(total_drift):
        return False

    review_thresholds = {"TEMP": 0.01,"PSAL": 0.005,"DOX": 0.05}

    threshold = (review_thresholds.get(parameter))
    if threshold is None:
        return False

    return (abs(total_drift)>= threshold)

def create_drift_plots(ds_l2,details,l1_file,show=False):
    figure_paths = []
    deployment_history = (load_deployment_history(DEPLOYMENT_HISTORY_FILE))

    for variable in data_variables(ds_l2):
        source = ds_l2[variable]
        parameter = detect_parameter(variable,source.attrs)

        if parameter is None:
            continue

        drift_config = (L2_CHECKS.get(parameter, {}).get("drift",{"enabled": False}))
        if not drift_config.get("enabled",False):
            continue

### Overview drift plot ###
        overview_path = (FIGURE_DIR/ "{0}_{1}_drift_overview.png".format(Path(l1_file).stem,variable))
        created = save_drift_overview_plot(details,variable,overview_path,show=show)
        if created:
            figure_paths.append(overview_path)

### Drift plots ###
        drift_rows = details[(details["variable"] == variable)& (details["information_type"]== "drift")]
        for _, drift_row in (drift_rows.iterrows()):
            deployment_id = str(drift_row["deployment_id"])
            span_days = pd.to_numeric(drift_row.get("drift_duration_days"),errors="coerce")
            if (pd.isna(span_days) or span_days < 30):
                continue
            if not drift_deployment_needs_plot(drift_row,parameter):
                continue
            deployment_rows = (deployment_history[deployment_history["deployment_id"].astype(str)== deployment_id])
            if deployment_rows.empty:
                continue
            deployment_row = (deployment_rows.iloc[0])

            deployment_ids = (assign_deployments(source,deployment_history))
            mask = (deployment_ids== deployment_id)

            if not np.any(mask):
                continue

            source_deployment = (source.isel(time=np.flatnonzero(mask)))
            values_deployment = (np.asarray(source_deployment.values,dtype=float))

            output_path = (FIGURE_DIR/ "{0}_{1}_{2}_drift_detail.png".format(Path(l1_file).stem,variable,deployment_id))

            created = (save_drift_deployment_plot(variable=variable,parameter=parameter,data=source_deployment,values=values_deployment,config=drift_config,deployment_id=deployment_id,
                                                  deployment_start=deployment_row["start_time"],deployment_end=deployment_row["end_time"],output_path=output_path,show=show))

            if created:
                figure_paths.append(output_path)
    return figure_paths

def save_drift_overview_plot(details,variable,output_path,show=False):
    drift = details[(details["variable"] == variable)& (details["information_type"]== "drift")].copy()
    if drift.empty:
        return False
    drift["estimated_total_drift"] = (pd.to_numeric(drift["estimated_total_drift"],errors="coerce"))
    drift = drift.dropna(subset=["estimated_total_drift"])
    if drift.empty:
        return False

### Natural deployment ordering ###
    def deployment_number(value):
        try:
            return int(str(value).split("_")[-1])
        except Exception:
            return 99

    drift["_order"] = (drift["deployment_id"].map(deployment_number))
    drift = drift.sort_values("_order")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(drift))
    ax.scatter(x,drift["estimated_total_drift"],s=85,zorder=3)
    ax.axhline(0,linestyle="--",linewidth=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(drift["deployment_id"],rotation=45,ha="right")
    ax.set_ylabel("Estimated total drift")
    ax.set_title("{} - estimated drift by deployment".format(variable))
    ax.grid(True,axis="y",alpha=0.3)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output_path,dpi=200,bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)
    return True