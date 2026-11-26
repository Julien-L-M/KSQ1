### Explicit EMSO L2 scientific QC for one-dimensional time series. Additionnary functions
### code written by Le Meur Julien, jlemeur@ogs.it

from pathlib import Path
import pandas as pd
import numpy as np
import xarray as xr
import gsw

from variable_naming import is_valid_variable_name
from L2_config import (
    SUPPORTED_PARAMETERS,
    CHECK_FLAGS,
    VALID_QC_FLAGS,
    QC_FLAGS,
    OUTDIR,
    SUMMARY_DIR,
)

###Loading of files###
def load_optional_csv(path, description, required):
    if path in (None, "", False):
        return None
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    table = pd.read_csv(path)
    if table.empty:
        raise ValueError(f"{description} is empty: {path}")
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"{description} is missing columns: {sorted(missing)}")
    return table

def load_deployment_history(path):
    """
    Load and validate deployment history.
    Required columns: deployment_id, start_time, end_time, source, comment
    """

    table = load_optional_csv(path,"Deployment history",{"deployment_id", "start_time", "end_time", "source", "comment"},)
    if table is None:
        return None
    table = table.copy()

### Parse times
    table["start_time"] = pd.to_datetime(table["start_time"],format="%d-%m-%Y",utc=True,errors="coerce").dt.tz_localize(None)
    table["end_time"] = pd.to_datetime(table["end_time"],format="%d-%m-%Y",utc=True,errors="coerce").dt.tz_localize(None)

### First table validation
    if table["start_time"].isna().any():
        raise ValueError("Deployment history contains invalid start_time values")
    if table["end_time"].isna().any():
        raise ValueError("Deployment history contains invalid end_time values")
    if (table["end_time"] <= table["start_time"]).any():
        bad = table.loc[table["end_time"] <= table["start_time"],["deployment_id", "start_time", "end_time"]]
        raise ValueError("Deployment end_time must be after start_time:\n{}".format(bad))
    if table["deployment_id"].isna().any():
        raise ValueError("Deployment history contains missing deployment_id values")
    if table["deployment_id"].duplicated().any():
        duplicated = table.loc[table["deployment_id"].duplicated(),"deployment_id"].tolist()
        raise ValueError("Duplicate deployment_id values: {}".format(duplicated))

### Chronological sorting of values
    table = table.sort_values("start_time").reset_index(drop=True)
    for i in range(1, len(table)):
        previous_end = table.loc[i - 1, "end_time"]
        current_start = table.loc[i, "start_time"]
        if current_start <= previous_end:
            raise ValueError("Deployment periods overlap: {0} and {1}".format(table.loc[i - 1, 'deployment_id'],table.loc[i, 'deployment_id']))

    return table

def load_climatology_file(path):
    """
    Load a SeaDataCloud monthly T/S climatology.
    Columns: time, depth, latitude, longitude, Temperature, Temperature_relerr, Salinity, Salinity_relerr
    If Temperature_L1/L2 and Salinity_L1/L2 are present, they are ignored.
    Returns a normalized table with: variable, depth, month, climatology, relative_error, latitude, longitude
    """

### Basic issues ###
    ### File not found ###
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Climatology file not found: {}".format(path))
    ### File empty ###
    clim_file = pd.read_csv(path)
    if len(clim_file) == 0:
        raise ValueError("Climatology file is empty: {}".format(path))
    ### File missing columns ###
    required = {"time","depth","latitude","longitude","Temperature","Temperature_relerr","Salinity","Salinity_relerr"}
    missing = set(required) - set(clim_file.columns)
    description="SeaDataCloud climatology file"
    if missing:
        raise ValueError("{0} is missing columns: {1}".format(description,sorted(missing)))

    clim_file = clim_file.copy()

    #If the ERDDAP CSV files contain a second row with units, like "UTC,m,degrees_north,degrees_east,degree_C,...", it has to be removed
    parsed_time = pd.to_datetime(clim_file["time"],errors="coerce",utc=True)
    units_row = (parsed_time.isna() & clim_file["time"].astype(str).str.strip().str.upper().eq("UTC"))
    if units_row.any():
        clim_file = clim_file.loc[~units_row].copy()
        parsed_time = pd.to_datetime(clim_file["time"],errors="coerce",utc=True)

    ### Concerning invalid dates.
    if parsed_time.isna().any():
        bad = clim_file.loc[parsed_time.isna(),"time"]
        raise ValueError("Climatology contains invalid time values: {}".format(bad.tolist()))
    clim_file["time"] = parsed_time

### Validation ###
    numeric_columns = ["depth","latitude","longitude","Temperature","Temperature_relerr","Salinity","Salinity_relerr"]
    for column in numeric_columns:
        clim_file[column] = pd.to_numeric(clim_file[column],errors="coerce")
        if clim_file[column].isna().any():
            raise ValueError("Climatology contains invalid {} values.".format(column))

### Issues concerning depth, latitude or longitude ###
    if (clim_file["depth"] < 0).any():
        raise ValueError("Climatology depth must be positive downward.")
    if ((clim_file["latitude"] < -90)| (clim_file["latitude"] > 90)).any():
        raise ValueError("Invalid climatology latitude.")
    if ((clim_file["longitude"] < -180) | (clim_file["longitude"] > 180)).any():
        raise ValueError("Invalid climatology longitude.")

### Issue concerning relative errors or T and S ###
    for column in ("Temperature_relerr","Salinity_relerr"):
        if ((~np.isfinite(clim_file[column]))| (clim_file[column] < 0)).any():
            raise ValueError("{} must contain finite non-negative values.".format(column))

### Climatology file, convert time as Month ###
    clim_file["month"] = (clim_file["time"].dt.month.astype(int))

### Convert to the format used by the L2 code ###
    temperature = pd.DataFrame({"variable": "TEMP","depth": clim_file["depth"],"month": clim_file["month"],"climatology": clim_file["Temperature"],"relative_error": clim_file["Temperature_relerr"],"latitude": clim_file["latitude"],"longitude": clim_file["longitude"],"climatology_time": clim_file["time"]})
    salinity = pd.DataFrame({"variable": "PSAL","depth": clim_file["depth"],"month": clim_file["month"],"climatology": clim_file["Salinity"],"relative_error": clim_file["Salinity_relerr"],"latitude": clim_file["latitude"],"longitude": clim_file["longitude"],"climatology_time": clim_file["time"]})
    table = pd.concat([temperature, salinity],ignore_index=True,)

    ### Handle duplicates ###
    duplicated = table.duplicated(subset=["variable","depth","month","latitude","longitude"])
    if duplicated.any():
        bad = table.loc[duplicated,["variable","depth","month","latitude","longitude"]]
        raise ValueError("Duplicate climatology entries:\n{}".format(bad))

### All 12 months should be present in the climatology file for every variable/depth/location ###
    expected_months = set(range(1, 13))
    groups = table.groupby(["variable","depth","latitude","longitude"])
    for key, group in groups:
        months = set(group["month"].astype(int))
        if months != expected_months:
            missing = sorted(expected_months - months)
            raise ValueError("Climatology {key} is missing months {missing}.".format(key,missing))

    return table

def read_l1_qc(ds, variable, values):
    """Initialise QC_L2 from QC_L1, preserving missing values as QC=9."""

    for name in ("{}_QC_L1".format(variable), "{}_QC".format(variable)):
        if name not in ds:
            continue
        qc_data = ds[name]
        ### Dimensions error ###
        if qc_data.dims != ds[variable].dims:
            raise ValueError("{0}: dimensions {1} do not match {2} dimensions {3}".format(name,qc_data.dims,variable,ds[variable].dims))

        raw = np.asarray(qc_data.values, dtype=float)
        finite_flags = raw[np.isfinite(raw)]
        ### Type error ###
        if np.any(finite_flags != np.floor(finite_flags)):
            raise ValueError("{}: QC values must be integers".format(name))

        unknown = set(finite_flags.astype(int)) - VALID_QC_FLAGS
        ### Unknown value for QC flag ###
        if unknown:
            raise ValueError("{0}: unsupported QC flags {1}".format(name,sorted(unknown)))

        qc = np.where(np.isfinite(raw), raw, QC_FLAGS["no_qc"]).astype(np.int8)
        qc[~np.isfinite(values)] = QC_FLAGS["missing"]
        return qc, name

    qc = np.full(values.shape, QC_FLAGS["no_qc"], dtype=np.int8)
    qc[~np.isfinite(values)] = QC_FLAGS["missing"]
    return qc, "generated: no L1 QC variable"

def reference_table(path, variable, parameter, data, description):
    table = load_optional_csv(path, description, {"time", "variable", "value"})
    rows = matching_rows(table, variable, parameter).copy()
    for _, row in rows.iterrows():
        csv_units_match(row, data, description.lower())
    numeric = pd.to_numeric(rows["value"], errors="coerce")
    if numeric.isna().any():
        raise ValueError("{}: matching rows contain missing/non-numeric values".format(description))
    rows["value"] = numeric
    return rows

def summary_row(variable, action, status, n_evaluated=0, n_failed=0, n_corrected=0, details="", source="", period_start="",period_end="", comment=""):
    def clean(value):
        return "" if value is None or pd.isna(value) else str(value)
    return {"variable": variable, "test_or_action": action, "status": status,"n_evaluated": int(n_evaluated), "n_failed": int(n_failed),"n_corrected": int(n_corrected),
            "details": clean(details),"source": clean(source), "period_start": clean(period_start),"period_end": clean(period_end), "comment": clean(comment)}

def detect_parameter(name, attrs=None):
    """Identify only the TEMP, PSAL and dissolved oxygen variables used here."""

    if not is_valid_variable_name(name):
        return None

    attrs = attrs or {}
    upper_name = name.upper()
    standard_name = str(attrs.get("standard_name", "")).lower()
    urn = str(attrs.get("sdn_parameter_urn", "")).upper()

    if ("_QC" in upper_name or "_L2" in upper_name or "_DEPLOYMENT_ID" in upper_name):
        return None
    if (upper_name == "TEMP" or upper_name.startswith("TEMP_") or standard_name == "sea_water_temperature" or urn.startswith("SDN:P01::TEMPPR")):
        return "TEMP"
    if (upper_name == "PSAL" or upper_name.startswith("PSAL_") or standard_name == "sea_water_salinity" or urn.startswith("SDN:P01::PSLT")):
        return "PSAL"
    if (upper_name.startswith(("DOX", "DOXY")) or "oxygen_in_sea_water" in standard_name or urn.startswith("SDN:P01::DOX")):
        return "DOX"
    if (upper_name == "CNDC" or upper_name.startswith("CNDC_") or standard_name == "sea_water_electrical_conductivity"
            or urn.startswith("SDN:P01::CNDC")):
        return "CNDC"
    return None

def data_variables(ds):
    return [name for name, data in ds.data_vars.items()
            if detect_parameter(name, data.attrs) in SUPPORTED_PARAMETERS]

def derive_psal_from_conductivity(ds):
    """Add TEOS-10 practical salinity when L1 contains conductivity only."""

    matches_PSAL = [name for name, data in ds.data_vars.items() if detect_parameter(name, data.attrs) == "PSAL"]
    if matches_PSAL:
        return ds
    matches_CNDC= [name for name, data in ds.data_vars.items() if detect_parameter(name, data.attrs) == "CNDC"]
    if matches_CNDC[0] is not None:
        conductivity_name=matches_CNDC[0]
    matches_TEMP = [name for name, data in ds.data_vars.items() if detect_parameter(name, data.attrs) == "TEMP"]
    if matches_TEMP[0] is not None:
        temperature_name = matches_TEMP[0]
    if conductivity_name is None or temperature_name is None:
        return ds

    conductivity = ds[conductivity_name] ; temperature = ds[temperature_name]
    validate_time_series(conductivity) ; validate_time_series(temperature)
    if conductivity.dims != temperature.dims:
        raise ValueError("Conductivity and temperature dimensions must match for PSAL derival")

### Check for pressure availability ###
    pressure=None
    for name in ("PRES", "pressure"):
        if name in ds:
            pressure = ds[name]
            break

    pressure_source = "PRES"
    if pressure is not None:
        if pressure.dims != conductivity.dims:
            raise ValueError("Pressure dimensions must match conductivity for PSAL derivation")
        pressure_values = np.asarray(pressure.values, dtype=float)
        pressure_units = str(pressure.attrs.get("units", "")).lower()
        if "pa" in pressure_units and "dbar" not in pressure_units:
            pressure_values = pressure_values / 10000.0
    else:
        depth=None
        for name in ("DEPTH", "depth"):
            if name in ds:
                depth = ds[name]
                break
        latitude = None
        for name in ("latitude", "LATITUDE", "lat", "LAT"):
            if name in ds:
                latitude = ds[name]
                break

        if depth is None:
            vertical_min = ds.attrs.get("geospatial_vertical_min") ; vertical_max = ds.attrs.get("geospatial_vertical_max")
            if vertical_min is not None and vertical_max is not None and float(vertical_min) == float(vertical_max):
                depth = xr.DataArray(float(vertical_min), name="geospatial_vertical")

        if latitude is None:
            latitude_value = ds.attrs.get("geospatial_lat_min", ds.attrs.get("geospatial_lat_max"))
            if latitude_value is not None:
                latitude = xr.DataArray(float(latitude_value), name="geospatial_latitude")

        ### Errors, no pressure field can be derived ###
        if depth is None or latitude is None:
            raise ValueError("PSAL derivation needs PRES or both depth and latitude")
        if depth.ndim > 0 and depth.dims != conductivity.dims:
            raise ValueError("Depth dimensions must match conductivity for PSAL derivation")

        ### Pressure can be derived ###
        depth_values = np.asarray(depth.values, dtype=float) ; latitude_values = np.asarray(latitude.values, dtype=float)
        if latitude_values.ndim == 0:
            latitude_values = np.full(depth_values.shape, float(latitude_values))
        elif latitude.dims != conductivity.dims:
            raise ValueError("Latitude dimensions must match conductivity for PSAL derivation")
        pressure_values = gsw.p_from_z(-depth_values, latitude_values)
        pressure_source = "TEOS-10 pressure from depth and latitude"

### Units check ###
    units = str(conductivity.attrs.get("units", "")).strip().lower().replace(" ", "")
    if units in {"s/m", "s.m-1", "sm-1", "siemenspermeter"}:
        C=conductivity * 10
    elif units in {"ms/cm", "ms.cm-1", "mscm-1", "millisiemenspercentimeter","millisiemenspercentimetre", "millisiemens/centimeter","millisiemens/centimetre"}:
        C=conductivity
    else:
        raise ValueError("{0}: unsupported conductivity units {1!r}; expected S/m or mS/cm".format(conductivity.name,conductivity.attrs.get('units')))

### Salinity derival ###
    salinity = gsw.SP_from_C(np.asarray(C.values, dtype=float),np.asarray(temperature.values, dtype=float),pressure_values)
    ds["PSAL"] = xr.DataArray(salinity, dims=conductivity.dims, coords=conductivity.coords,name="PSAL",
                              attrs={"standard_name": "sea_water_practical_salinity","long_name": "TEOS-10 practical salinity derived from conductivity","units": "1",
                                     "comment": "Derived with TEOS-10 gsw.SP_from_C.","conductivity_source": conductivity_name,"temperature_source": temperature_name,"pressure_source": pressure_source})

    qc_name = "{}_QC_L1".format(conductivity_name)
    if qc_name in ds and "PSAL_QC_L1" not in ds:
        ds["PSAL_QC_L1"] = ds[qc_name].copy(deep=True)
        ds["PSAL_QC_L1"].attrs.update({"long_name": "QC flags inherited from conductivity for derived salinity","source": qc_name})
    return ds

def validate_time_series(data):
    """Return the time index; this function handles 1-D data."""

    ### Sanity check ###
    if data.ndim != 1 or data.dims[0].lower() != "time":
        raise ValueError("{0}: L2 expects one-dimensional data with dimensions ('time',), found {1}. Profile/multidimensional reference matching needs an explicit scientific method and is not guessed.".format(data.name,data.dims))
    if data.dims[0] not in data.coords:
        raise ValueError("{0}: the time coordinate is missing".format(data.name))

    times = pd.DatetimeIndex(pd.to_datetime(data[data.dims[0]].values, utc=True))
    times = times.tz_localize(None).as_unit("ns")

    ### Inconsistent time checks ###
    if times.hasnans:
        raise ValueError(f"{data.name}: the time coordinate contains missing times")
    if not times.is_monotonic_increasing:
        raise ValueError(f"{data.name}: time must be increasing")
    if times.has_duplicates:
        raise ValueError(f"{data.name}: duplicate times are not supported at L2")
    return times

def normalise_optional_time(value, default):
    if value is None or pd.isna(value) or str(value).strip() == "":
        return default
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp

def period_mask(data, start_time, end_time):
    times = validate_time_series(data)
    start = normalise_optional_time(start_time, times.min())
    end = normalise_optional_time(end_time, times.max())
    if end < start:
        raise ValueError("{}: end_time precedes start_time".format(data.name))
    selected = np.asarray((times >= start) & (times <= end))
    if not selected.any():
        raise ValueError("{0}: period {1} to {2} selects no samples".format(data.name,start.isoformat(),end.isoformat()))
    return selected

def matching_rows(table, variable, parameter):
    """Select CSV rows matching the exact variable name or the parameter."""

    if table is None:
        return None

    target = table["variable"].fillna("")
    target = target.astype(str).str.strip()
    target = target.str.upper()

    exact_variable = variable.upper()
    generic_parameter = parameter.upper()

    matches_variable = target == exact_variable
    matches_parameter = target == generic_parameter

    selected = matches_variable | matches_parameter
    return table[selected]

def dataset_period(times):
    return times.min().isoformat(), times.max().isoformat()

def climatology_data_depth(data,config):
    """
    Determine the nominal depth for a mooring variable.
    """

### Coordinates ###
    for name in ("DEPH","DEPTH","depth"):
        if name in data.coords:
            values = np.asarray(data.coords[name].values,dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                continue

            ### Scalar depth ###
            if finite.size == 1:
                return float(finite[0])

            ### Time-varying depth ###
            median_depth = float(np.nanmedian(finite))
            if np.nanmax(np.abs(finite- median_depth)) > 5.0:
                raise ValueError("{}: depth varies by more than 5 m; a single-depth climatology cannot be applied without an explicit method.".format(data.name))

            return median_depth

### Attributes ###
    for name in ("depth", "sensor_depth", "nominal_depth"):
        if name not in data.attrs:
            continue
        value = data.attrs[name]
        try:
            depth = float(value)
        except (TypeError, ValueError):
            continue
        return depth

### Configuration ###
    if config.get("depth") is not None:
        return float(config["depth"])

    raise ValueError("{}: unable to determine depth for climatology comparison. Provide a depth coordinate/attribute or 'depth' in the climatology configuration.".format(data.name))

def climatology_at_depth_and_month(table, variable, parameter, depth, month, max_depth_difference=50):
    """
    Return climatology from the nearest available depth. No vertical interpolation or extrapolation is performed.
    """

    target = parameter.upper()
    rows = table[(table["variable"] == target) & (table["month"] == int(month))].copy()
    if rows.empty:
        raise ValueError("No climatology available for {0}, month={1}.".format(target, month))

### Nearest climatology depth ###
    depth_difference = np.abs(rows["depth"].to_numpy(float) - depth)
    nearest_position = np.argmin(depth_difference)
    nearest_depth_difference = depth_difference[nearest_position]

    if nearest_depth_difference > max_depth_difference:
        raise ValueError("{0}: nearest climatology depth is {1:.1f} m away from sensor depth; maximum allowed difference is {2:g} m.".format(target,nearest_depth_difference,max_depth_difference,))

    clim = rows.iloc[nearest_position]

    return {"value": float(clim["climatology"]),"relative_error": float(clim["relative_error"]),"depth": float(clim["depth"]),"latitude": float(clim["latitude"]),"longitude": float(clim["longitude"])}

def assign_deployments(data, deployment_history):
    """
    Assign each sample of a time series to a deployment.
    """

    times = validate_time_series(data)
    deployment_ids = np.full(len(times),"",dtype=object)

    if deployment_history is None:
        return deployment_ids

    for _, row in deployment_history.iterrows():
        selected = ((times >= row["start_time"]) & (times <= row["end_time"]))
        deployment_ids[selected] = str(row["deployment_id"])

    return deployment_ids

def worsen_qc(qc, failed, action, values):
    if action == "no_update":
        return qc.copy()
    if action not in {"probably_good", "suspect", "bad"}:
        raise ValueError("qc_on_fail must be 'no_update', 'probably_good', 'suspect' or 'bad'")

    result = qc.copy()
    eligible = (failed& np.isfinite(values)& (result != QC_FLAGS["missing"]))

    target = QC_FLAGS[action]
    if action == "probably_good":
        eligible &= result == QC_FLAGS["good"]
    elif action == "suspect":
        eligible &= result != QC_FLAGS["bad"]
    result[eligible] = target
    result[~np.isfinite(values)] = QC_FLAGS["missing"]

    return result

def check_array(values):
    return np.full(values.shape, CHECK_FLAGS["not_evaluated"], dtype=np.int8)

def csv_units_match(row, data, description):
    if "units" not in row.index or pd.isna(row["units"]) or not str(row["units"]).strip():
        return None

    file_units = str(row["units"]).strip()
    data_units = str(data.attrs.get("units", "")).strip()
    if not data_units:
        raise ValueError("{0}: cannot verify {1} units; NetCDF units are missing".format(data.name,description))

    if file_units != data_units:
        raise ValueError("{0}: {1} units {2!r} do not match NetCDF units {3!r}".format(data.name,description,file_units,data_units))

def matched_reference_rows(data, table, tolerance):
    """Match each independent reference row to its nearest data sample"""

    times = validate_time_series(data)
    reference_times = pd.DatetimeIndex(pd.to_datetime(table["time"],format="mixed",utc=True,errors="coerce")).tz_localize(None).as_unit("ns")
    if reference_times.hasnans:
        raise ValueError("Reference file contains an invalid or missing time")

    tolerance = pd.Timedelta(tolerance)
    if tolerance <= pd.Timedelta(0):
        raise ValueError("time_tolerance must be greater than zero")
    else:
        tolerance_ns=tolerance.value

    data_ns = times.asi8
    matches = []
    for ref_position, ref_ns in enumerate(reference_times.asi8):
        insertion = int(np.searchsorted(data_ns, ref_ns))

        candidate_positions = []
        before = insertion - 1 ; after = insertion
        if before >= 0:
            candidate_positions.append(before)
        if after < len(data_ns):
            candidate_positions.append(after)
        if len(candidate_positions) == 0:
            continue

        time_differences = [abs(data_ns[position] - ref_ns) for position in candidate_positions]

        nearest_index = np.argmin(time_differences)
        data_position = candidate_positions[nearest_index]
        if abs(data_ns[data_position] - ref_ns) <= tolerance_ns:
            matches.append((ref_position, data_position))

    return matches, reference_times

def add_l2_variables(ds_l2, source, variable, values, qc, correction, qc_source, checks):
    data_name = "{}_L2".format(variable)
    qc_name = "{}_QC_L2".format(variable)
    correction_name = "{}_L2_correction".format(variable)

    diagnostic_names = []
    for test_name, test_values in checks.items():
        name = "{0}_L2_{1}_check".format(variable,test_name)
        diagnostic_names.append(name)
        ds_l2[name] = xr.DataArray(test_values.astype(np.int8), dims=source.dims, coords=source.coords,
                                   attrs={"long_name": "L2 {0} check for {1}".format(test_name,variable),"flag_values": np.array([0, 1, 2], dtype=np.int8),"flag_meanings": "not_evaluated passed failed"})
    data_attrs = dict(source.attrs)
    data_attrs["long_name"] = "{} - L2".format(source.attrs.get('long_name', variable))
    data_attrs.pop("actual_range", None)
    existing_ancillary = str(data_attrs.get("ancillary_variables", "")).split()
    data_attrs["ancillary_variables"] = " ".join(dict.fromkeys(existing_ancillary + [qc_name, correction_name] + diagnostic_names))

    ds_l2[data_name] = xr.DataArray(values, dims=source.dims, coords=source.coords, attrs=data_attrs)

    source_qc_attrs = dict(ds_l2[qc_source].attrs) if qc_source in ds_l2 else {}
    source_qc_attrs.update({"long_name": "L2 quality control flags for {}".format(variable),"conventions": source_qc_attrs.get("conventions", "OceanSITES QC Flags"),
                            "flag_values": np.array([0, 1, 2, 3, 4, 7, 8, 9], dtype=np.int8),"flag_meanings": ("unknown good_data probably_good_data potentially_correctable_bad_data bad_data nominal_value interpolated_value missing_value"),"L1_qc_source": qc_source})
    source_qc_attrs.pop("_FillValue", None)
    source_qc_attrs.pop("actual_range", None)

    ds_l2[qc_name] = xr.DataArray(qc.astype(np.int8), dims=source.dims, coords=source.coords, attrs=source_qc_attrs)
    correction_attrs = {"long_name": "Total numerical correction applied to create {}".format(data_name),"comment": "L2 minus L1. Zero means no numerical correction."}

    if source.attrs.get("units"):
        correction_attrs["units"] = source.attrs["units"]
    ds_l2[correction_name] = xr.DataArray(correction, dims=source.dims, coords=source.coords, attrs=correction_attrs)

def save_outputs(ds_l2, summary, l1_file):
    stem = Path(l1_file).stem
    stem = "{}L2_QC".format(stem[:-5]) if stem.endswith("L1_QC") else "{}_L2_QC".format(stem)
    netcdf_path=OUTDIR / "{}.nc".format(stem);summary_path=SUMMARY_DIR / "{}_summary.csv".format(stem)

    OUTDIR.mkdir(parents=True, exist_ok=True);SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    ds_l2.attrs["L2_qc_summary"] = str(summary_path)

    ds_l2.to_netcdf(netcdf_path)
    summary.to_csv(summary_path, index=False)
    return netcdf_path, summary_path
