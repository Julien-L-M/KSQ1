### Explicit EMSO L2 scientific QC for one-dimensional time series. Configuration code.
### code written by Beatrice Giambenedetti, beatrice.giambenedetti@ingv.it
### code updated by Le Meur Julien, jlemeur@ogs.it

from pathlib import Path

OUTDIR = Path("Data_L2")
SUMMARY_DIR = Path("Logs")
FIGURE_DIR = Path("Figures_L2")

### SETTINGS ###

# Change this to the L1 NetCDF that you want to process.
L1_FILE = Path("Data_L1/W1M3A_emso_6m_L1_QC.nc")

# Optional provenance and scientific input CSVs. See README.md.
OPERATOR = ""
CALIBRATION_FILE = "Data/calibration_template.csv"
DEPLOYMENT_HISTORY_FILE = "Data/deployment_history.csv"
MANUAL_DECISIONS_FILE = None

### QC CONVENTIONS ###
QC_FLAGS = {"no_qc": 0, "good": 1, "probably_good": 2, "suspect": 3, "bad": 4,"changed_values": 5,"nominal": 7, "interpolated": 8, "missing": 9,}
VALID_QC_FLAGS = set(QC_FLAGS.values())
CHECK_FLAGS = {"not_evaluated": 0, "passed": 1, "failed": 2}
SUPPORTED_PARAMETERS = ("TEMP", "PSAL", "DOX")
SUMMARY_COLUMNS = ["variable", "test_or_action", "status", "n_evaluated", "n_failed","n_corrected", "details", "source", "period_start", "period_end", "comment","deployment_id"]
DETAIL_COLUMNS = [
    "variable",
    "deployment_id",
    "information_type",
    "observation_time",
    "comparison_time",
    "observed_value",
    "comparison_value",
    "difference",
    "absolute_difference",

    "within_climatology",
    "climatology_value",
    "climatology_relerr",
    "climatology_quality",
    "climatology_depth",
    "climatology_latitude",
    "climatology_longitude",

    "offset",

    "drift_per_day",
    "drift_duration_days",
    "estimated_total_drift",

    "units",
    "source",
    "comment",
    "time_offset_hours",
    "reference_match_type",
]
CORRECTION_RELEVANCE = {"TEMP": 0.05,"PSAL": 0.02,"DOX": 0.10}#0.10 ml/l ≈ 4.461 umol/kg
max_depth_difference=50 ### Maximum depth difference between mooring level and and nearest climatological level

# Main configuration. A failure can set QC=3 (suspect), QC=4 (bad), or be diagnostic only (no_update). Thresholds below are examples: set them for thesite, instrument and units before enabling a check.
L2_CHECKS = {"TEMP": {"climatology": {"enabled": True, "depth": 5.0,"file": "Data/climatology_template.csv", "max_relerr": 0.3,"max_abs_anomaly": 0.5,"qc_on_fail": "probably_good"},
                      "reference": {"enabled": True, "file": 'Data/reference_template.csv', "time_tolerance": "12h","max_abs_difference": 0.05, "qc_on_fail": "suspect"},
                      "drift": {"enabled": True, "reference_file":"Data/reference_template.csv" , "deployment_margin": "3D","time_tolerance": "3D","min_points": 2, "outlier_threshold": 3.5, "max_abs_slope_per_day": 0.001,"qc_on_fail": "suspect"}},

            "PSAL": {"climatology": {"enabled": True, "depth": 5.0,"file": "Data/climatology_template.csv", "max_relerr": 0.3,"max_abs_anomaly": 0.15,"qc_on_fail": "probably_good"},
                     "reference": {"enabled": True, "file": 'Data/reference_template.csv', "time_tolerance": "12h","max_abs_difference": 0.02, "qc_on_fail": "suspect"},
                     "drift": {"enabled": True, "reference_file":"Data/reference_template.csv" , "deployment_margin": "3D","time_tolerance": "3D","min_points": 2, "outlier_threshold": 3.5, "max_abs_slope_per_day": 0.001,"qc_on_fail": "suspect"}},

            "DOX": {"climatology": {"enabled": False, "depth": 5.0,"file": "Data/climatology_template.csv", "max_relerr": 0.3,"max_abs_anomaly": None,"qc_on_fail": "probably_good"},
                    "reference": {"enabled": False, "file": 'Data/reference_template.csv', "time_tolerance": "12h","max_abs_difference": 10.0, "qc_on_fail": "suspect"},
                    "drift": {"enabled": False, "reference_file":"Data/reference_template.csv" , "deployment_margin": "3D","time_tolerance": "3D","min_points": 2, "outlier_threshold": 3.5, "max_abs_slope_per_day": 0.001,"qc_on_fail": "suspect"},
                    "adaptation": {"enabled": False,"fit_days": 7,"min_points": 10,"max_adaptation_days": 3,"fallback_hours": 12,"qc_on_fail": "bad"}}}