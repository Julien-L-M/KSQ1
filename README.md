# EMSO quality control: L1 and L2

This repository contains two direct, sequential workflows for EMSO time-series data.

## What L1 and L2 mean

- **L1** applies basic automatic checks to downloaded or local NetCDF data: gross range, spike, rate of change, flat line and rolling outlier checks. It writes the final L1 flags as `*_QC_L1` and keeps each test result.
- **L2** starts from the L1 values and flags. It performs delayed-mode scientific quality control using deployment information, climatology, independent reference measurements, drift diagnostics and, for dissolved oxygen, an adaptation diagnostic. Calibration information and the results of the scientific checks are also used to generate expert-review recommendations.

L2 never overwrites an L1 variable. Automatic L2 tests can make a flag worse but cannot improve an L1 flag. Missing values always have QC flag 9.

The L2 workflow currently supports one-dimensional `time` series for temperature (`TEMP`), practical salinity (`PSAL`) and dissolved oxygen (`DOX` or `DOXY`). It deliberately stops on multi-depths variables because matching one reference value across depth would require a scientific rule that is not defined here.

The automatic L2 workflow is primarily diagnostic: it identifies and documents potential issues but does not modify measured values. Calibration information and possible corrections are reported for expert review rather than being silently applied.

## Files and folders

- `main_L1.py`: sequential L1 workflow and its main settings.
- `QC_L1_functions.py`: L1 tests, figure and NetCDF helpers.
- `main_L2.py`: sequential L2 workflow.
- `L2_config.py`: user-filled configuration for L2 checks, thresholds, input files and output settings.
- `Additionary_functions.py`: supporting functions used by the L2 workflow, including deployment handling, reference matching, climatology access, practical-salinity derivation and output helpers.
- `L2_plots.py`: L2 overview and drift plotting.
- `L2 Scientific quality control template.docx`: scientific review template retained from master; it can guide expert decisions but is not read by the Python workflow.
- `data/input/`: raw NetCDF data and completed deployment/calibration/reference input files.
- `data/templates/`: blank CSV templates to copy and complete; originals are kept unchanged.
- `data/examples/`: optional synthetic input examples; they are not used automatically.
- `outputs/L1/netcdf/`: generated L1 NetCDF files, used as inputs to L2.
- `outputs/L1/figures/` and `outputs/L1/logs/`: generated L1 figures and logs.
- `outputs/L2/netcdf/`: generated L2 NetCDF files.
- `outputs/L2/figures/` and `outputs/L2/logs/`: generated L2 figures, summaries and diagnostic reports.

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

L1 downloads the selected dataset from EMSO ERDDAP into `data/input/`.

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

To process a local NetCDF file instead of downloading from ERDDAP, use `--input`:

```powershell
python main_L1.py --input data/examples/synthetic_data_example/synthetic_mooring.nc
```

The local source file is read without modification. L1 outputs use its filename stem and are saved under `outputs/L1/`. `--input` and `--dataset-id` cannot be used together. Local NetCDF time coordinates are decoded from their CF `units` and optional `calendar` attributes; if units are absent, values are interpreted as Unix seconds.

The script downloads:

```text
https://erddap.emso.eu/erddap/tabledap/YOUR_ERDDAP_DATASET_ID.nc
```

In ERDDAP mode, a failed download stops with an error; L1 does not fall back to a local file. Use `--no-figures` when interactive L1 figures are not wanted.

Each L1 run processes one time series from one sensor at one depth. A file that
already contains a single fixed-depth series can be used directly, including
when its depth is stored as one scalar value; `--depth` is not needed in that
case. If a file contains multiple sensors, select one with `--sensor-id
SENSOR_ID`. If it contains multiple depths, select one with `--depth
DEPTH_IN_METRES`. Use both options when the file contains multiple sensors and
multiple depths. For example:

```powershell
python main_L1.py --input fixed_depth.nc
python main_L1.py --input profile.nc --depth 50
python main_L1.py --input multi_sensor.nc --sensor-id SENSOR_1
python main_L1.py --input combined.nc --sensor-id SENSOR_1 --depth 50
```

`--depth` uses metres. L1 accepts the standard `DEPTH` variable name and the
legacy `DEPH` spelling; likely depth-name typos are reported. L1 checks the
selected input before combining repeated timestamps. If more than one depth
remains, it stops and asks you to select one with `--depth`.

### 2. L1 variables and checks

L1 identifies the following seawater variables from their NetCDF names and metadata:

- temperature (`TEMP`);
- conductivity (`CNDC`);
- practical salinity (`PSAL`);
- dissolved oxygen (`DOX` or `DOXY`).

It excludes unrelated variables such as temperature-of-analysis fields.
Before running the checks, L1 confirms that no more than one depth remains,
removes rows with no supported seawater observations and consolidates exact
duplicate timestamps. It stops if duplicate timestamps contain conflicting
values rather than choosing one silently.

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
outputs/L1/netcdf/YOUR_ERDDAP_DATASET_ID_L1_QC.nc
```

It contains the supported seawater variables and their source QC flags, the final `*_QC_L1` flags, and the flag state after each individual L1 test. Depth, pressure, latitude and longitude variables are retained as metadata when present; time-varying metadata follows the same sensor/depth filtering, observation filtering and duplicate handling as the seawater data. Source dataset and variable metadata are retained where possible. The single-run text log is written to `outputs/L1/logs/L1_QC_log.txt`.

## What the L2 script does

The analysis is performed deployment by deployment when deployment information is available. This avoids mixing reference comparisons or drift estimates from different instrument deployments.

For each supported variable, [main_L2.py](main_L2.py) performs these steps in order:

1. Load the L1 NetCDF and copy it in memory.
2. Initialise the L2 values from L1 and `QC_L2` from `QC_L1`.
3. Assign observations to deployments using the deployment-history file.
4. Report available calibration information for each deployment.
5. Run the enabled climatology, reference-comparison, drift and oxygen-adaptation diagnostics.
6. Combine automatic diagnostic failures into `QC_L2` using the configured `qc_on_fail` action.
7. Store individual diagnostic arrays in the L2 NetCDF.
8. Produce a concise QC summary and a detailed diagnostic-evidence table.
9. Build expert-review correction recommendations from independent reference, drift and calibration evidence.
10. Create overview and drift diagnostic figures.
11. Save the final L2 NetCDF and associated CSV outputs.

A disabled check and a check without usable evidence are recorded as `not_evaluated`.


### 1. Minimal steps to run L2

The checked-in `L2_config.py` is currently set up for the synthetic example under `data/examples/synthetic_data_example/`. Before processing real observations, update `L1_FILE`, `DEPLOYMENT_HISTORY_FILE`, `CALIBRATION_FILE`, and the input file paths in `L2_CHECKS`; review all thresholds for the relevant site and instrument.

1. Put the L1 NetCDF in `outputs/L1/netcdf/`, or provide its path with `--input`.
2. Open `L2_config.py` and set `L1_FILE`, or pass the file with `--input`.
3. Check `DEPLOYMENT_HISTORY_FILE` and the deployment information.
4. In `L2_CHECKS`, enable only the scientific checks that are appropriate for the parameter and site. Review their input files, thresholds and time tolerances.
5. If available, provide calibration, climatology and independent-reference CSV files.
6. Validate everything without writing outputs:

```powershell
python main_L2.py --input outputs/L1/netcdf/your_dataset_L1_QC.nc --validate-only
```

7. Read the printed summary. When it is correct, create the product:

```powershell
python main_L2.py --input outputs/L1/netcdf/your_dataset_L1_QC.nc
```

8. Inspect every figure in `outputs/L2/figures/` and the dataset summary in `outputs/L2/logs/` before using the NetCDF in `outputs/L2/netcdf/`.

Use `--no-figures` only when figures are intentionally unnecessary. Use `--show-figures` to display figures while also saving them.

### 2. Deployment information

L2 performs the main scientific diagnostics separately for each deployment.

`data/input/deployment_history.csv` identifies the periods associated with individual deployments. This separation is particularly important for drift and reference comparisons because different deployments may involve different sensors, calibrations or instrument behaviour.

The deployment identifier is retained in the detailed diagnostic outputs so that scientific evidence and recommendations can be traced back to the corresponding deployment.

### 3. L2 checks and decisions

#### Calibration correction

Calibration information can be supplied through a completed CSV in `data/input/`. Each row targets an exact NetCDF variable such as `DOXY`, or the parameter name `TEMP`, `PSAL` or `DOX`. Blank templates are in `data/templates/`.

The current workflow treats these values as `scientific evidence for expert review`. Calibration offsets and drift information are reported in the detailed diagnostic table and correction recommendations but are not automatically applied to the observations. 

Calibration rows should identify the relevant variable and period and, when available, provide:

-offset;
-drift_per_day;
-units;
-source;
-comment.

The units must be compatible with those of the corresponding NetCDF variable. The `source` and `comment` fields should make the origin and interpretation of the calibration information clear.

#### Climatology

The climatology diagnostic is currently used for TEMP and PSAL. It considers structure of SeaDataNet climatology files.

For each observation, the workflow selects climatological information for the corresponding calendar month and the nearest available climatological depth. A maximum permitted difference between the instrument depth and climatological depth is imposed.

The comparison records:
-observed value;
-climatological value;
-observed-minus-climatology anomaly;
-absolute anomaly;
-climatological relative error or quality information;
-climatological depth and location.

Climatology with unacceptable relative uncertainty is not used for the automatic comparison.

When `max_abs_anomaly` is configured, an observation fails the climatology diagnostic when its absolute anomaly exceeds that threshold.

Climatology should be interpreted as contextual scientific evidence rather than as proof that an unusual observation is erroneous. Real water-mass variability, long-term trends and extreme events can produce genuine departures from climatological conditions.

#### Reference comparison

Independent reference observations are compared with the mooring measurements.

The formal automatic reference check matches a reference observation to the nearest instrument sample within the configured `time_tolerance` and evaluates:

$$
\Delta_{\mathrm{abs}} = \left| x_{\mathrm{instrument}} - x_{\mathrm{reference}} \right|
$$

against `max_abs_difference`.

Only instrument samples with a valid matched reference are formally evaluated by this check; the remainder stay `not_evaluated`.

The reference file should contain scientifically comparable observations with consistent units and sufficient provenance information.

The detailed diagnostic table distinguishes between:

-`reference`: observations satisfying the formal matching criteria;
-`reference_near`: additional nearby independent measurements that may not satisfy the strict automatic match but remain useful for expert interpretation.

This distinction is useful for fixed moorings because ship-based reference casts cannot always be performed exactly at the mooring position or exactly at deployment/recovery time. `reference_near` observations therefore provide complementary evidence without being treated as equivalent to the formal automatic reference test.

Both types of evidence can be retained when producing expert correction recommendations.

#### Drift

The drift diagnostic uses repeated independent reference observations within a deployment.

For matched observations it calculates residuals as:

$$
r(t) = x_{\mathrm{instrument}}(t) - x_{\mathrm{reference}}(t)
$$

Potential residual outliers are identified using a robust median/MAD criterion before the linear trend is estimated.

A linear regression is then fitted against elapsed time in days:

$$
r(t) = a + b\,t
$$

where `a` is the intercept and `b` is the estimated drift rate per day.


The resulting `drift_per_day` is compared with the configurable `max_abs_slope_per_day`.

The workflow also reports:

-the duration covered by the usable reference observations;
-the number of available and retained reference comparisons;
-the number of rejected residual outliers;
-the estimated total drift over the reference period.

The slope threshold is an expert-configurable acceptance limit and should be selected according to the sensor type, expected stability, available calibration information, deployment duration and scientific requirements.

Drift detection does not automatically apply a correction. A statistically detectable trend may reflect sensor drift, environmental mismatch between the mooring and reference observations, or limited reference sampling. The result therefore remains evidence for expert review.

#### Dissolved-oxygen adaptation

For dissolved oxygen (DOX or DOXY), an optional adaptation diagnostic evaluates the initial part of each deployment.

The early oxygen record is fitted with a double-exponential response model to estimate the duration of the fastest adaptation component. Samples within the estimated adaptation interval are flagged according to the configured `qc_on_fail` action.

If a reliable fit cannot be obtained, the configured fallback duration is used.

This diagnostic is intended to identify the initial sensor-adjustment period after deployment. It does not numerically correct the oxygen observations.

### 4. Expert correction recommendations
In addition to the automatic QC flags, L2 generates a compact correction-recommendation table for expert review.

The recommendations are derived from the available scientific evidence and `do not modify the L2 measurements automatically`.

Reference evidence can be summarized by deployment using quantities such as:
-number of comparisons;
-mean observed-minus-reference difference;
-median difference;
-maximum absolute difference;
-configured acceptance threshold;
-possible offset requiring expert review.

A positive observed-minus-reference bias corresponds to a possible correction of the opposite sign. For example:

`observed - reference = +0.05
possible reviewed offset = -0.05`

A numerical offset should only be considered when the reference evidence suggests a coherent systematic bias. An isolated large difference does not necessarily demonstrate a sensor offset and should be inspected together with the other available evidence.

Drift evidence is reported separately because drift is time-dependent and should not be represented as a single constant offset. The recommendation table therefore reports the estimated slope, duration and total drift for expert assessment when relevant.

Known calibration information is also retained as independent evidence.

**Expert review and approved changes:** L2 produces an automated assessment and recommendations; it does not apply expert decisions. After reviewing the QC summary, diagnostic evidence, recommendations, and figures, a qualified reviewer records approved changes with their scope, rationale, units, reviewer, and date.

Climatology is not used to propose a numerical correction because a climatological anomaly may represent genuine oceanographic variability.

### 5 Diagnostic details

L2 writes a detailed diagnostic table in addition to the concise QC summary.

The diagnostic table is designed to preserve the evidence used during delayed-mode QC and can include:

-individual reference and nearby-reference comparisons;
-observation and comparison times;
-observed and reference values;
-differences and absolute differences;
-reference-matching information;
-climatological values and anomalies;
-climatological quality and location information;
-calibration information;
-drift rate, duration and estimated total drift;
source and comments.

This table is intentionally more detailed than the QC summary. It allows the final QC decisions and expert recommendations to be traced back to the underlying scientific evidence.

### 6. Outputs

For an input variable such as `TEMP`, L2 creates:

- `TEMP_L2`: the L2 values; `TEMP` is unchanged;
- `TEMP_QC_L2`: final L2 flags, initially copied from `TEMP_QC_L1`;
- `TEMP_L2_correction`: total numerical correction, equal to L2 minus L1;
- `TEMP_L2_climatology_check`: 0 not evaluated, 1 passed, 2 failed;
- `TEMP_L2_reference_check`: 0 not evaluated, 1 passed, 2 failed;
- `TEMP_L2_drift_check`: 0 not evaluated, 1 passed, 2 failed.

For dissolved oxygen, when the adaptation diagnostic is present, the corresponding L2 adaptation diagnostic variable is also stored.

The NetCDF records processing information including the source L1 file, processing date, operator and processing history.

Several complementary outputs are written:

### QC summary

A concise table with one row per variable, deployment and test/action, including the number of evaluated and failed observations and the main test configuration.

### Diagnostic details

`outputs/L2/logs/<L1_FILE_STEM>_diagnostic_details.csv`

Contains the individual scientific evidence used by the L2 analysis.

### Correction recommendations

`outputs/L2/logs/<L1_FILE_STEM>_correction_recommendations.csv`

Provides a compact expert-review summary based on reference comparisons, drift diagnostics and available calibration information.

Recommendations are advisory and do not imply that a numerical correction has been applied.

### L2 NetCDF

The processed product is written to `outputs/L2/netcdf/`.

### Figures

Overview figures are written to `outputs/L2/figures/`.

They show the L1 and L2 series, final QC information and the results of the individual scientific diagnostics. Independent reference measurements and nearby reference evidence can also be displayed to support expert interpretation.

Additional drift figures summarize estimated drift by deployment and, where appropriate, provide more detailed inspection of the reference residuals.

### 7. Small configuration example

This example enables a diagnostic-only January climatology check and a reference comparison for temperature. The thresholds are examples, not repository recommendations.

```python
L1_FILE = Path("outputs/L1/netcdf/site_2025_L1_QC.nc")
CALIBRATION_FILE = "data/input/calibration_site_2025.csv"

L2_CHECKS["TEMP"]["climatology"] = {
    "enabled": True,
    "depth": 350.0,
    "file": "data/input/climatology_site.csv",
    "max_relerr": 0.3,
    "max_abs_anomaly": 0.5,
    "qc_on_fail": "suspect",
}

L2_CHECKS["TEMP"]["reference"] = {
    "enabled": True,
    "file": "data/input/reference_site_2025.csv",
    "time_tolerance": "12h",
    "max_abs_difference": 0.05,
    "qc_on_fail": "suspect",
}

L2_CHECKS["TEMP"]["drift"] = {
    "enabled": True,
    "reference_file": "data/input/reference_site_2025.csv",
    "deployment_margin": "3D",
    "time_tolerance": "3D",
    "min_points": 2,
    "outlier_threshold": 3.5,
    "max_abs_slope_per_day": 0.001,
    "qc_on_fail": "suspect",
}

```
These numerical thresholds are configuration examples, not general recommendations. They should be justified for the specific sensor, deployment and application.

### Scientific interpretation and limitations

The L2 workflow is intended to support delayed-mode scientific quality control, not to replace expert assessment.

In particular:

-a climatological anomaly may represent real oceanographic variability;
-a difference from a ship-based reference may include spatial and temporal ocean variability as well as sensor bias;
-a fitted drift depends on the number, timing and quality of the available reference observations;
-nearby reference observations provide useful context but are not identical to formal time-matched comparisons;
-automatic diagnostics should not be interpreted as sufficient evidence for applying a numerical correction;
-configuration thresholds should be selected according to sensor specifications, deployment characteristics, local oceanography and the intended scientific use of the data.

The generated summaries, diagnostic tables, recommendations and figures should therefore be reviewed together before an L2 dataset is considered final.

Run the automated checks with:

```powershell
python -m unittest discover -s tests -v
```
