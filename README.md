# EMSO quality control: L1 and L2

This repository contains two direct, sequential workflows for EMSO moored time-series data. It is intended to be editable by scientists; it is not a general QC framework.

## A. What L1 and L2 mean

- **L1** applies basic automatic checks to downloaded or local NetCDF data: gross range, spike, rate of change, flat line and rolling outlier checks. It writes the final L1 flags as `*_QC_L1` and keeps each test result.
- **L2** starts from the L1 values and flags. It can apply an approved calibration correction, compare the corrected values with climatology and independent reference measurements, diagnose drift, and finally apply explicit expert decisions.

L2 never overwrites an L1 variable. Automatic L2 tests can make a flag worse but cannot improve an L1 flag. Only a row in the expert/manual decision CSV can improve a flag. Missing values always have QC flag 9.

The L2 workflow currently supports one-dimensional `time` series for temperature (`TEMP`), practical salinity (`PSAL`) and dissolved oxygen (`DOX` or `DOXY`). It deliberately stops on multidimensional/profile variables because matching one reference value across depth would require a scientific rule that is not defined here.

## B. What the L2 script does

For each supported variable, [main_L2.py](main_L2.py) performs these steps in order:

1. Load the L1 NetCDF and copy it in memory.
2. Initialise the L2 values from L1 and `QC_L2` from `QC_L1`.
3. Apply an approved calibration correction, if supplied.
4. Run the enabled climatology, reference-comparison and drift checks.
5. Combine automatic failures into `QC_L2` using the configured action.
6. Apply optional explicit expert/manual decisions.
7. Create the L2 values, QC flags, correction values and diagnostic variables.
8. Create overview figures.
9. Save the L2 NetCDF and one concise per-dataset QC summary CSV.

A disabled check and a check without usable evidence are recorded as `not_evaluated`, never as passed.

## C. Files and folders

- `main_L1.py`: sequential L1 workflow and its main settings.
- `QC_L1_functions.py`: L1 tests, figure and NetCDF helpers.
- `main_L2.py`: sequential L2 workflow and all user-facing L2 settings.
- `L2_plots.py`: L2 overview plotting only.
- `Data/`: local raw data while working; NetCDF contents are ignored by Git.
- `Data_L1/`: L1 NetCDF inputs to L2; NetCDF contents are ignored by Git.
- `Data_L2/`: generated L2 NetCDF files; ignored by Git.
- `Figures_L2/`: generated L2 figures; ignored by Git.
- `Logs/`: generated logs and L2 summary CSVs; ignored by Git.
- `Data/*_template.csv`: blank input templates that may be copied and completed locally.

Install the requirements in a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## D. Minimal steps to run L2

1. Put the L1 NetCDF in `Data_L1/`.
2. Open `main_L2.py` and set `L1_FILE`, or pass the file with `--input`.
3. In the `L2_CHECKS` section, enable only the approved checks. Set their file paths, thresholds, time tolerances and `qc_on_fail` actions.
4. If needed, set `CALIBRATION_FILE` and `MANUAL_DECISIONS_FILE` to completed local CSV files.
5. Validate everything without writing outputs:

```powershell
python main_L2.py --input Data_L1/your_dataset_L1_QC.nc --validate-only
```

6. Read the printed summary. When it is correct, create the product:

```powershell
python main_L2.py --input Data_L1/your_dataset_L1_QC.nc
```

7. Inspect every figure in `Figures_L2/` and the dataset summary in `Logs/` before using the NetCDF in `Data_L2/`.

Use `--no-figures` only when figures are intentionally unnecessary. Use `--show-figures` to display figures while also saving them.

## E. L2 checks and decisions

### Calibration correction

This changes the numerical L2 values only when a correction has been explicitly supplied. It is not a diagnostic test and does not by itself improve a QC flag.

Copy `Data/calibration_template.csv`. Each row targets an exact NetCDF variable such as `DOXY`, or the parameter name `TEMP`, `PSAL` or `DOX`.

- `offset`: adds `value` throughout the inclusive period.
- `linear_drift`: adds a correction varying linearly in elapsed time from `value_start` to `value_end`.

The correction values must use the same units as the NetCDF variable. `source` and `comment` should identify the calibration evidence.

### Climatology

This compares each finite L2 value with an external lower and/or upper bound for its calendar month. A blank month applies all year. The CSV units must exactly match the NetCDF units when the `units` cell is filled.

This is a bounds check, not proof that an unusual value is wrong. Set `qc_on_fail` to `no_update` when the result should remain diagnostic evidence only.

### Reference comparison

This matches each independent reference row to the nearest L2 sample within `time_tolerance`, then compares their absolute difference with `max_abs_difference`. One reference measurement does not cause every nearby instrument sample to be evaluated.

The reference CSV needs `time`, `variable` and `value`; `units`, `source` and `comment` are optional. Values must already be in the same units and represent a scientifically comparable measurement.

### Drift

This uses repeated independent reference measurements. It fits the trend of `instrument minus reference` residuals in elapsed days. If the absolute residual slope exceeds `max_abs_slope_per_day`, finite samples between the first and last matched references fail the drift diagnostic.

Drift detection never invents a correction. If a correction is scientifically approved later, record it explicitly in the calibration or manual-decision CSV.

### Expert/manual decision

Copy `Data/manual_decisions_template.csv`. Supported actions are:

- `suspect` or `bad`: worsen flags in the inclusive period;
- `good`: explicitly set finite samples to QC 1, including an expert-approved improvement of an L1 flag;
- `offset` or `linear_drift`: apply an explicitly approved numerical correction.

Every manual row should contain a clear `comment`. Numerical decisions should also identify their source and units. Corrections and diagnostic failures remain separately visible in the output.

## F. Outputs

For an input variable such as `TEMP`, L2 creates:

- `TEMP_L2`: the L2 values; `TEMP` is unchanged;
- `TEMP_QC_L2`: final L2 flags, initially copied from `TEMP_QC_L1`;
- `TEMP_L2_correction`: total numerical correction, equal to L2 minus L1;
- `TEMP_L2_climatology_check`: 0 not evaluated, 1 passed, 2 failed;
- `TEMP_L2_reference_check`: 0 not evaluated, 1 passed, 2 failed;
- `TEMP_L2_drift_check`: 0 not evaluated, 1 passed, 2 failed.

The NetCDF also records processing time, operator, source L1 file, input correction/decision files and processing history. The human-readable summary CSV has one row per variable and check/action with evaluated, failed and corrected counts. Figures show L1 versus L2, corrected samples, each automatic failure, final L2 flags, and every change from L1 to L2 QC.

## G. Small configuration example

This example enables a diagnostic-only January climatology check and a reference comparison for temperature. The thresholds are examples, not repository recommendations.

```python
L1_FILE = Path("Data_L1/site_2025_L1_QC.nc")
CALIBRATION_FILE = Path("Data/calibration_site_2025.csv")
MANUAL_DECISIONS_FILE = None

L2_CHECKS["TEMP"]["climatology"] = {
    "enabled": True,
    "file": Path("Data/climatology_site.csv"),
    "qc_on_fail": "no_update",
}

L2_CHECKS["TEMP"]["reference"] = {
    "enabled": True,
    "file": Path("Data/reference_site_2025.csv"),
    "time_tolerance": "6h",
    "max_abs_difference": 0.05,
    "qc_on_fail": "suspect",
}
```

Run the automated checks with:

```powershell
python -m unittest discover -s tests -v
```
