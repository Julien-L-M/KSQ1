# KSQ1

This repository contains Python scripts used for L1 quality control of EMSO ERDDAP NetCDF time-series files.

## Repository Structure

- `main.py`: main workflow script.
- `QC_L1_functions.py`: helper functions for download, variable extraction, QC tests, plotting, and NetCDF output.
- `required_libraries.txt`: Python package dependencies.
- `Data/`: input folder for NetCDF files. The script saves downloaded ERDDAP files here and can also process local `.nc` files placed here manually.
- `Data_L1/`: output folder for L1 QC NetCDF files.
- `Logs/`: output folder for run logs.

## Installation

From the repository folder, create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r required_libraries.txt
```

## How To Use

1. Open `main.py`.
2. Set `file_name` to the ERDDAP dataset ID to process, for example:

```python
file_name = "E2M3A_CTD_2006_2023_TS"
```

3. Adjust `GROSS_RANGE_LIMITS` and `OUTLIER_CONFIG` in `main.py` if needed.
4. Run:

```powershell
python main.py
```

The script first tries to download:

```text
https://erddap.emso.eu/erddap/tabledap/{file_name}.nc
```

If ERDDAP is unavailable, the script continues with any local `.nc` files already present in `Data/`. If the download fails and `Data/` contains no `.nc` files, the script stops with a clear error message.

## Outputs

- L1 QC NetCDF output is saved in `Data_L1/`.
- The run log is saved as `Logs/L1_QC_log.txt`.

## QC Workflow

The current workflow extracts variables identified by `sdn_parameter_urn` for:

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
