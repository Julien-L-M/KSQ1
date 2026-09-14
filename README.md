# EMSO quality control: L1 and L2

This repository contains two direct, sequential workflows for EMSO time-series data.

## What L1 and L2 mean

- **L1** applies basic automatic checks to downloaded or local NetCDF data: gross range, spike, rate of change, flat line and rolling outlier checks. It writes the final L1 flags as `*_QC_L1` and keeps each test result.
- **L2** starts from the L1 values and flags. It can apply an approved calibration correction, compare the corrected values with climatology and independent reference measurements, diagnose drift, and finally apply explicit expert decisions.

L2 never overwrites an L1 variable. Automatic L2 tests can make a flag worse but cannot improve an L1 flag. Only a row in the expert/manual decision CSV can improve a flag. Missing values always have QC flag 9.

The L2 workflow currently supports one-dimensional `time` series for temperature (`TEMP`), practical salinity (`PSAL`) and dissolved oxygen (`DOX` or `DOXY`). It deliberately stops on multidimensional/profile variables because matching one reference value across depth would require a scientific rule that is not defined here.

## Files and folders

- `main_L1.py`: sequential L1 workflow and its main settings.
- `QC_L1_functions.py`: L1 tests, figure and NetCDF helpers.
- `main_L2.py`: sequential L2 workflow and all user-facing L2 settings.
- `L2_plots.py`: L2 overview plotting only.
- `L2 Scientific quality control template.docx`: scientific review template retained from master; it can guide expert decisions but is not read by the Python workflow.
- `Data/`: local raw data while working; NetCDF contents are ignored by Git.
- `Data_L1/`: L1 NetCDF inputs to L2; NetCDF contents are ignored by Git.
- `Data_L2/`: generated L2 NetCDF files; ignored by Git.
- `Figures_L2/`: generated L2 figures; ignored by Git.
- `Figures_L1/`: generated L1 overview figures; ignored by Git.
- `Logs/`: generated logs and L2 summary CSVs; ignored by Git.
- `Data/*_template.csv`: blank input templates that may be copied and completed locally.

Install the requirements in a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

L2 uses the `gsw` TEOS-10 package. When PSAL is absent but CNDC and TEMP are
available, it derives practical salinity with `gsw.SP_from_C`, using measured
pressure or fixed-station depth and latitude metadata.

## Running the L1 workflow

L1 can download a dataset from EMSO ERDDAP or process a NetCDF file already present in `Data/`.

### 1. Choose the dataset and thresholds

Open `main_L1.py` and review the settings near the top:

- `DEFAULT_DATASET_ID` is the ERDDAP dataset to download;
- `DEFAULT_ERDDAP_URL` is the ERDDAP tabledap address;
- `GROSS_RANGE_LIMITS` contains the accepted minimum and maximum for each parameter;
- `OUTLIER_CONFIG` contains the rolling-window settings for the outlier test.

The limits in the script must be checked for the site, instrument and units before processing a new dataset.

You can change `DEFAULT_DATASET_ID` in the script or supply the dataset ID on the command line:

```powershell
python main_L1.py --dataset-id YOUR_ERDDAP_DATASET_ID
```

The script downloads:

```text
https://erddap.emso.eu/erddap/tabledap/YOUR_ERDDAP_DATASET_ID.nc
```

If the download fails, L1 stops with an error and does not process another local dataset by accident. Use `--no-figures` when interactive L1 figures are not wanted.

Both L1 and L2 operate on one-dimensional, single time series. If a NetCDF
file contains multiple instruments or depths, select one L1 series with
`--sensor-id SENSOR_ID` and/or `--depth DEPTH_IN_METRES`. L1 accepts the
standard `DEPTH` variable name and the legacy `DEPH` spelling; likely depth
name typos are reported when filtering.

### 2. L1 variables and checks

L1 identifies the following seawater variables from their NetCDF names and metadata:

- temperature (`TEMP`);
- conductivity (`CNDC`);
- practical salinity (`PSAL`);
- dissolved oxygen (`DOX` or `DOXY`).

It excludes unrelated variables such as temperature-of-analysis fields. Before running the checks, L1 removes rows with no supported seawater observations and consolidates exact duplicate timestamps. It stops if duplicate timestamps contain conflicting values rather than choosing one silently.

L1 prints basic statistics and then runs these QC steps for each supported variable:

1. gross range test;
2. spike test;
3. rate-of-change test;
4. flat-line test;
5. rolling outlier test;
6. overview figure;
7. L1 NetCDF output.

If the source variable has no matching QC variable, the current L1 workflow starts it with QC flag 1 before applying the tests.

### 3. L1 outputs

The L1 NetCDF is saved as:

```text
Data_L1/YOUR_ERDDAP_DATASET_ID_L1_QC.nc
```

It contains the supported seawater variables and their source QC flags, the final `*_QC_L1` flags, and the flag state after each individual L1 test. Source dataset and variable metadata are retained where possible. The single-run text log is written to `Logs/L1_QC_log.txt`.

## What the L2 script does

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

A disabled check and a check without usable evidence are recorded as `not_evaluated`.


### 1. Minimal steps to run L2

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

### 2. L2 checks and decisions

#### Calibration correction

This changes the numerical L2 values only when a correction has been explicitly supplied. It is not a diagnostic test and does not by itself improve a QC flag.

Copy `Data/calibration_template.csv`. Each row targets an exact NetCDF variable such as `DOXY`, or the parameter name `TEMP`, `PSAL` or `DOX`.

- `offset`: adds `value` throughout the inclusive period.
- `linear_drift`: adds a correction varying linearly in elapsed time from `value_start` to `value_end`.

The correction values must use the same units as the NetCDF variable. `source` and `comment` should identify the calibration evidence.

#### Climatology

This compares each finite L2 value with an external lower and/or upper bound for its calendar month. A blank month applies all year. The CSV units must exactly match the NetCDF units when the `units` cell is filled.

This is a bounds check, not proof that an unusual value is wrong. Set `qc_on_fail` to `no_update` when the result should remain diagnostic evidence only.

#### Reference comparison

This matches each independent reference row to the nearest L2 sample within `time_tolerance`, then compares their absolute difference with `max_abs_difference`. One reference measurement does not cause every nearby instrument sample to be evaluated.

The reference CSV needs `time`, `variable` and `value`; `units`, `source` and `comment` are optional. Values must already be in the same units and represent a scientifically comparable measurement.

#### Drift

This uses repeated independent reference measurements. It fits the trend of `instrument minus reference` residuals in elapsed days. If the absolute residual slope exceeds `max_abs_slope_per_day`, finite samples between the first and last matched references fail the drift diagnostic.

Drift detection never invents a correction. If a correction is scientifically approved later, record it explicitly in the calibration or manual-decision CSV.

#### Expert/manual decision

Copy `Data/manual_decisions_template.csv`. Supported actions are:

- `suspect` or `bad`: worsen flags in the inclusive period;
- `good`: explicitly set finite samples to QC 1, including an expert-approved improvement of an L1 flag;
- `offset` or `linear_drift`: apply an explicitly approved numerical correction.

Every manual row should contain a clear `comment`. Numerical decisions should also identify their source and units. Corrections and diagnostic failures remain separately visible in the output.

### 4. Outputs

For an input variable such as `TEMP`, L2 creates:

- `TEMP_L2`: the L2 values; `TEMP` is unchanged;
- `TEMP_QC_L2`: final L2 flags, initially copied from `TEMP_QC_L1`;
- `TEMP_L2_correction`: total numerical correction, equal to L2 minus L1;
- `TEMP_L2_climatology_check`: 0 not evaluated, 1 passed, 2 failed;
- `TEMP_L2_reference_check`: 0 not evaluated, 1 passed, 2 failed;
- `TEMP_L2_drift_check`: 0 not evaluated, 1 passed, 2 failed.

The NetCDF also records processing time, operator, source L1 file, input correction/decision files and processing history. The human-readable summary CSV has one row per variable and check/action with evaluated, failed and corrected counts. Figures show L1 versus L2, corrected samples, each automatic failure, final L2 flags, and every change from L1 to L2 QC.

### 5. Small configuration example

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
