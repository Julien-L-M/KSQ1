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

4. Adjust `L2_CONFIG` in `main_L2.py` if scientific corrections or checks are needed.
5. Run:

```powershell
python main_L2.py
```

The L2 workflow currently processes:

- temperature (`TEMP`)
- salinity (`PSAL`)
- dissolved oxygen (`DOX`)

Conductivity (`CNDC`) is intentionally not processed at L2 because salinity validation uses `PSAL`.

The L2 workflow:

- preserves all L1 variables and L1 QC flags unchanged
- creates new L2 variables such as `{variable}_L2`
- creates L2 QC flags such as `{variable}_QC_L2`
- records total applied corrections in `{variable}_L2_total_correction`
- records correction and check masks in variables such as `{variable}_L2_was_corrected`, `{variable}_L2_climatology_check`, and `{variable}_L2_correction_limit_check`
- writes a CSV correction log

L2 output is saved in `Data_L2/` with a name like:

```text
E2M3A_CTD_2006_2023_TS_L2_QC.nc
```

The L2 run log is saved as `Logs/L2_QC_log.txt`, and the correction log is saved as `Logs/L2_correction_log.csv`.
