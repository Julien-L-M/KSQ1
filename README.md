# KSQ1

This repository contains Python scripts used for L1 quality control and L2 scientific validation of EMSO ERDDAP NetCDF time-series files.

## Repository Structure

- `main_L1.py`: L1 QC workflow script.
- `main_L2.py`: L2 scientific validation workflow script.
- `QC_L1_functions.py`: helper functions for download, variable extraction, QC tests, plotting, and NetCDF output.
- `required_libraries_L1.txt`: Python package dependencies for the L1 workflow.
- `required_libraries_L2.txt`: Python package dependencies for the L2 workflow.
- `Data/`: input folder for NetCDF files. The script saves downloaded ERDDAP files here and can also process local `.nc` files placed here manually.
- `Data_L1/`: output folder for L1 QC NetCDF files.
- `Data_L2/`: output folder for L2 scientifically validated NetCDF files.
- `Logs/`: output folder for run logs.

## Installation

From the repository folder, create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r required_libraries_L1.txt
pip install -r required_libraries_L2.txt
```

## L1 QC Workflow

1. Open `main_L1.py`.
2. Set `file_name` to the ERDDAP dataset ID to process, for example:

```python
file_name = "E2M3A_CTD_2006_2023_TS"
```

3. Adjust `GROSS_RANGE_LIMITS` and `OUTLIER_CONFIG` in `main_L1.py` if needed.
4. Run:

```powershell
python main_L1.py
```

The script first tries to download:

```text
https://erddap.emso.eu/erddap/tabledap/{file_name}.nc
```

If ERDDAP is unavailable, the script continues with any local `.nc` files already present in `Data/`. If the download fails and `Data/` contains no `.nc` files, the script stops with a clear error message.

The L1 workflow extracts variables identified by `sdn_parameter_urn` for:

- temperature (`TEMP`)
- conductivity (`CNDC`)
- salinity (`PSAL`)
- dissolved oxygen (`DOX`)

It then applies:

- basic statistics
- gross range test
- spike test
- rate of change test
- flat line test
- rolling outlier test

If an input variable has no matching ERDDAP QC variable, the script creates a default QC series with flag `1` before applying the L1 tests.

L1 output is saved in `Data_L1/` with a name like:

```text
E2M3A_CTD_2006_2023_TS_L1_QC.nc
```

The L1 run log is saved as `Logs/L1_QC_log.txt`.

## L2 Validation Workflow

1. Run the L1 workflow first, or place an existing L1 NetCDF file in `Data_L1/`.
2. Open `main_L2.py`.
3. Set `L1_FILE` to the L1 NetCDF file to validate, for example:

```python
L1_FILE = "Data_L1/E2M3A_CTD_2006_2023_TS_L1_QC.nc"
```

4. Complete `L2_METADATA` with the site, instrument, operator, and QC date.
5. Add one entry to `ANOMALIES` for every scientific decision. Each entry must
   use the exact NetCDF variable name and exactly one sample scope.
6. Run:

```powershell
python main_L2.py
```

The L2 workflow processes:

- temperature (`TEMP`)
- salinity (`PSAL`)
- dissolved oxygen (`DOX`)

Conductivity (`CNDC`) is intentionally not processed at L2 because salinity
validation uses `PSAL`.

### Individual anomaly records

The following example corrects and re-flags one anomaly over an inclusive time
range:

```python
ANOMALIES = [
    {
        "anomaly_number": "A-001",
        "variable": "TEMP_SENSOR_01",
        "start_time": "2021-06-01T00:00:00",
        "end_time": "2021-06-30T23:59:59",
        "evidence": ["calibration_or_cruise_report", "visual_inspection"],
        "evidence_details": "Post-deployment calibration report CR-2021-04",
        "description": "Stable positive sensor bias during deployment",
        "correction_type": "offset",
        "offset": -0.12,
        "no_correction_reason": "not_applicable",
        "qc_action": "good",
        "scientific_justification": "The reference calibration quantified a +0.12 bias.",
        "supporting_documents": ["CR-2021-04.pdf"],
    }
]
```

A scope can be an inclusive `start_time`/`end_time`, an inclusive
`start_index`/`end_index`, or an explicit `indices` list. Do not combine scope
styles in one anomaly.

Supported evidence values are `l1_flag`, `visual_inspection`,
`calibration_or_cruise_report`, `reference_samples`, `independent_instrument`,
`climatology`, `expert_knowledge`, and `other`.

Supported corrections are:

- `none`: requires `no_correction_reason` set to `natural_variability` or
  `insufficient_or_conflicting_evidence`.
- `offset`: requires `offset`.
- `linear_drift`: requires `drift_start` and `drift_end`.
- `oxygen_adaptation_time`: only for dissolved oxygen; requires
  `adaptation_time_seconds` and uses the first-order inverse response
  approximation `x = y + tau * dy/dt`.
- `time_shift`: requires `time_shift_seconds`. Positive values are added to the
  source timestamps before interpolation onto the original time coordinate.

The `qc_action` is one of `no_update`, `good`, `suspect`, `bad`, or `missing`.
Deliberate operator decisions assign flags 1, 3, 4, or 9 exactly, so a
scientifically justified L2 decision can improve an L1 flag. NaN observations
always retain missing flag 9. If no input QC variable exists, the code uses flag
0 (`no_qc_performed`) rather than assuming the observations are good. The
`missing` action is accepted only for samples whose L2 value is already NaN;
finite but scientifically invalid observations should use `bad`.

### Optional external climatology

Set `CLIMATOLOGY_CONFIG["enabled"]` to `True` and set `file` to a completed copy
of `Data/climatology_template.csv`. Bounds can target an exact `variable`, or a
parameter (`TEMP`, `PSAL`, or `DOX`) when `variable` is blank. Use one row per
month; leave `month` blank for a bound that applies throughout the year. At least
one of `climatology_min` and `climatology_max` is required.

The climatology check is never enabled without the external file. Every
contiguous failing period becomes an individually numbered `CLIM-*` audit
record. The automatic check can assign `suspect` or `bad`, but it never improves
an existing bad or missing flag.

### Outputs and audit trail

The L2 workflow:

- preserves all L1 variables and L1 QC flags unchanged
- creates new L2 variables such as `{variable}_L2`
- creates L2 QC flags such as `{variable}_QC_L2`
- records total applied corrections in `{variable}_L2_total_correction`
- records correction, climatology, and anomaly-count arrays
- writes one complete CSV row per explicit anomaly or contiguous climatology
  failure, including evidence, description, decision, justification, scope,
  correction parameters, flag counts, operator metadata, and supporting files

L2 output is saved in `Data_L2/` with a name like:

```text
E2M3A_CTD_2006_2023_TS_L2_QC.nc
```

The run log is appended to `Logs/L2_QC_log.txt`. Anomaly records are appended to
`Logs/L2_correction_log.csv`, preserving compatible earlier runs. The scientific
record fields mirror `L2 Scientific quality control template.docx`.
