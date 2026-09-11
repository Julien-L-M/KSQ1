"""Readable overview figures for the EMSO L2 QC workflow."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def create_l2_overview_plot(dataset, variable, dataset_name):
    """Show L1/L2 values, each L2 check, final flags and flag changes."""
    time = pd.to_datetime(dataset[variable]["time"].values)
    l1 = np.asarray(dataset[variable].values, dtype=float)
    l2 = np.asarray(dataset[f"{variable}_L2"].values, dtype=float)
    qc_l2 = np.asarray(dataset[f"{variable}_QC_L2"].values)

    qc_source = dataset[f"{variable}_QC_L2"].attrs["L1_qc_source"]
    if qc_source in dataset:
        qc_l1 = np.asarray(dataset[qc_source].values)
    else:
        qc_l1 = np.where(np.isfinite(l1), 0, 9)

    checks = {
        "Climatology": np.asarray(dataset[f"{variable}_L2_climatology_check"].values),
        "Reference comparison": np.asarray(dataset[f"{variable}_L2_reference_check"].values),
        "Drift": np.asarray(dataset[f"{variable}_L2_drift_check"].values),
    }
    corrected = np.isfinite(l1) & np.isfinite(l2) & ~np.isclose(l1, l2, rtol=0, atol=0)
    qc_changed = qc_l1 != qc_l2

    figure, axes = plt.subplots(6, 1, figsize=(16, 13), sharex=True)
    axes[0].plot(time, l1, linewidth=0.6, label="L1")
    axes[0].plot(time, l2, linewidth=0.7, label="L2")
    axes[0].plot(time[corrected], l2[corrected], ".", markersize=4,
                 label=f"Corrected ({corrected.sum()})")
    axes[0].set_title(f"{dataset_name} — {variable} — L2 scientific QC")
    axes[0].legend(loc="best")

    for axis, (label, check) in zip(axes[1:4], checks.items()):
        failed = check == 2
        axis.plot(time, l2, linewidth=0.5, color="0.45")
        axis.plot(time[failed], l2[failed], ".", markersize=4,
                  color="tab:red", label=f"Failed ({failed.sum()})")
        axis.set_title(f"{label} check")
        axis.legend(loc="best")

    qc_styles = {
        0: ("no QC", "0.5", "."),
        1: ("good", "tab:green", "."),
        2: ("probably good", "tab:blue", "."),
        3: ("suspect", "tab:orange", "."),
        4: ("bad", "tab:red", "x"),
        7: ("nominal", "tab:cyan", "."),
        8: ("interpolated", "tab:purple", "."),
        9: ("missing", "0.2", "x"),
    }
    axes[4].plot(time, l2, linewidth=0.4, color="0.75")
    for flag, (label, color, marker) in qc_styles.items():
        selected = (qc_l2 == flag) & np.isfinite(l2)
        if selected.any():
            axes[4].plot(time[selected], l2[selected], marker, markersize=4,
                         color=color, label=f"QC {flag}: {label} ({selected.sum()})")
    axes[4].set_title("Final QC_L2 flags")
    axes[4].legend(loc="best", ncol=2)

    axes[5].plot(time, qc_l1, ".", markersize=3, label="QC_L1")
    axes[5].plot(time, qc_l2, ".", markersize=3, label="QC_L2")
    axes[5].plot(time[qc_changed], qc_l2[qc_changed], "o", fillstyle="none",
                 markersize=6, label=f"Changed ({qc_changed.sum()})")
    axes[5].set_title("Changes from QC_L1 to QC_L2")
    axes[5].set_ylabel("QC flag")
    axes[5].set_yticks([0, 1, 2, 3, 4, 7, 8, 9])
    axes[5].set_xlabel("Time")
    axes[5].legend(loc="best")

    units = dataset[variable].attrs.get("units", "")
    value_label = f"{variable} ({units})" if units else variable
    for axis in axes[:5]:
        axis.set_ylabel(value_label)
        axis.grid(alpha=0.2)
    axes[5].grid(alpha=0.2)
    figure.tight_layout()
    return figure


def save_l2_overview_plot(dataset, variable, dataset_name, output_path, show=False):
    """Create and save one overview figure, optionally displaying it."""
    figure = create_l2_overview_plot(dataset, variable, dataset_name)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
