###code written by Julien Le Meur, jlemeur@ogs.it
###edited by Beatrice Giambenedetti on June 2026, beatrice.giambenedetti@ingv.it


#Libraries import
import numpy as np
import os
import glob
import pandas as pd
from matplotlib import pyplot as plt
import requests
from pathlib import Path
import xarray as xr
from variable_naming import is_valid_variable_name

def _series_from_nc_variable(var, name, row_mask=None):
    data = var[:]
    if hasattr(data, "filled"):
        data = data.astype(float).filled(np.nan)
    if row_mask is not None:
        data = data[row_mask]
    series = pd.Series(data, name=name)
    series.attrs = dict(var.__dict__)
    return series


def numeric_values_for_time(
    variable, time_count, label, time_dimensions=("time",)
):
    values = variable[:]
    if hasattr(values, "filled"):
        values = values.astype(float).filled(np.nan)
    values = np.asarray(values, dtype=float)
    if values.ndim == 0:
        return np.full(time_count, values.item(), dtype=float)
    dimensions = tuple(variable.dimensions)
    if (
        values.ndim != 1
        or dimensions != tuple(time_dimensions)
        or len(values) != time_count
    ):
        raise ValueError(
            "{} must be a scalar or a one-dimensional variable indexed like time"
            .format(label)
        )
    return values


def extract_l1_metadata(file, time_count, row_mask=None, depth_name=None):
    metadata_names = [
        ("PRES", "pressure"),
        ("latitude", "LATITUDE", "lat", "LAT"),
        ("longitude", "LONGITUDE", "lon", "LON"),
    ]
    if depth_name is not None:
        metadata_names.insert(0, (depth_name,))
    else:
        metadata_names.insert(0, ("DEPTH", "depth", "DEPH"))

    metadata = {}
    seen = set()
    for names in metadata_names:
        name = next((candidate for candidate in names if candidate in file.variables), None)
        if name is None or name in seen:
            continue
        seen.add(name)
        variable = file.variables[name]
        values = numeric_values_for_time(
            variable, time_count, name, file.variables["time"].dimensions
        )
        attrs = dict(variable.__dict__)
        if variable.ndim == 0:
            metadata[name] = (float(values[0]) if time_count else np.nan, attrs)
        else:
            if row_mask is not None:
                values = values[row_mask]
            series = pd.Series(values, name=name)
            metadata[name] = (series, attrs)
    return metadata


def _format_test_count(label, count, denominator):
    percentage = 100.0 * count / denominator if denominator else 0.0
    percentage_text = (
        "{:.2f}".format(percentage)
        if 0 < percentage < 0.1
        else "{:.1f}".format(percentage)
    )
    return "{}: {} ({}%)".format(label, count, percentage_text)


def sensor_ids_from_nc(file):
    if "sensor_id" not in file.variables:
        raise ValueError("The NetCDF file has no sensor_id variable")
    raw_values = np.asarray(file.variables["sensor_id"][:])
    if raw_values.ndim == 1:
        return np.asarray([str(value).strip() for value in raw_values])
    return np.asarray([
        "".join(
            value.decode() if isinstance(value, bytes) else str(value)
            for value in row
        ).strip()
        for row in raw_values
    ])

def ERDDAP_download(ERDDAP_url,file_name, logger):
    url=ERDDAP_url+file_name+'.nc'
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    print(response)
    logger.info(response)

    input_dir = Path("data/input")
    input_dir.mkdir(parents=True, exist_ok=True)
    output_path = input_dir / "{}.nc".format(file_name)

    with open(output_path, "wb") as f:
        f.write(response.content)

    print("Download complete.")
    logger.info("Download complete.")
    return output_path

def search_nc(path):
    files_nc=[]
    for (root, dirs, files) in os.walk(path+'/'):
        if files:
            for num_files in files:
                if os.path.splitext(num_files)[1]=='.nc':
                    files_nc.append(glob.glob(root + '/{}'.format(num_files))[0])
    files_nc.sort()
    return files_nc


def _detect_water_parameter(var_name, var):
    """Classify only the seawater variables supported by the L1 workflow."""
    if not is_valid_variable_name(var_name):
        return None
    name = var_name.upper()
    if "_QC" in name:
        return None
    standard_name = str(getattr(var, "standard_name", "")).lower()
    urn = str(getattr(var, "sdn_parameter_urn", "")).upper()
    if (
        name == "TEMP"
        or name.startswith("TEMP_")
        or standard_name == "sea_water_temperature"
        or urn.startswith("SDN:P01::TEMPPR")
    ):
        return "TEMP"
    if (
        name == "PSAL"
        or name.startswith("PSAL_")
        or standard_name == "sea_water_salinity"
        or urn.startswith("SDN:P01::PSLT")
    ):
        return "PSAL"
    if (
        name.startswith(("DOX", "DOXY"))
        or "oxygen_in_sea_water" in standard_name
        or urn.startswith("SDN:P01::DOX")
    ):
        return "DOX"
    if (
        name == "CNDC"
        or name.startswith("CNDC_")
        or standard_name == "sea_water_electrical_conductivity"
        or urn.startswith("SDN:P01::CNDC")
    ):
        return "CNDC"
    return None

def variables_extraction(file, logger, row_mask=None):
    Dict_DOx = {}
    Dict_Temp={}
    Dict_Cnd={}
    Dict_Sal = {}

    variable_types = {
        'DOX': ('Oxygen', Dict_DOx),
        'TEMP': ('Temperature', Dict_Temp),
        'CNDC': ('Conductivity', Dict_Cnd),
        'PSAL': ('Salinity', Dict_Sal),
    }
    for var_name, var in file.variables.items():
        parameter = _detect_water_parameter(var_name, var)
        if parameter is None:
            continue
        label, target_dict = variable_types[parameter]
        print('{0} data present in variable: {1}'.format(label,var_name))
        logger.info("{0} data present in variable: {1}".format(label,var_name))
        target_dict[var_name] = _series_from_nc_variable(var, var_name, row_mask)
        if 'sensor_id' in file.variables:
            finite = np.isfinite(np.asarray(target_dict[var_name], dtype=float))
            sensor_values = sensor_ids_from_nc(file)
            if row_mask is not None:
                sensor_values = sensor_values[row_mask]
            instruments = sorted(
                {value.strip() for value in sensor_values[finite] if value.strip()}
            )
            if instruments:
                target_dict[var_name].attrs['instrument'] = ', '.join(instruments)
        qc_name = var_name + '_QC'
        if qc_name in file.variables:
            target_dict[qc_name] = _series_from_nc_variable(
                file.variables[qc_name], qc_name, row_mask
            )
        else:
            target_dict[qc_name] = pd.Series(
                np.ones(len(target_dict[var_name]), dtype=int),
                name=qc_name
            )
    return Dict_DOx, Dict_Temp, Dict_Cnd, Dict_Sal

def consolidate_time_axis(Time, dictionaries, metadata=None):
    """
    Keep rows containing at least one finite supported seawater value and consolidate duplicate timestamps only when necessary.

    For each variable:
    - if a timestamp occurs only once, keep the value directly;
    - if a timestamp occurs multiple times, allow only identical finite values;
    - if conflicting finite values exist at the same timestamp, raise an error.

    """

    times = pd.DatetimeIndex(pd.to_datetime(Time))

    data_series = [series for dictionary in dictionaries for name, series in dictionary.items() if "_QC" not in name]
    if not data_series:
        raise ValueError("No supported seawater variables were found")

    relevant = np.zeros(len(times),dtype=bool)
    for series in data_series:
        relevant |= np.isfinite(np.asarray(series, dtype=float))
    if not relevant.any():
        raise ValueError("Supported seawater variables contain no finite observations")
    selected_times = times[relevant]

    if not selected_times.duplicated().any():
        for dictionary in dictionaries:
            for name, series in list(dictionary.items()):
                attrs = dict(getattr(series, "attrs", {}))
                selected_values = np.asarray(series)[relevant]
                new_series = pd.Series(selected_values,name=name)
                new_series.attrs = attrs
                dictionary[name] = new_series

        # Time-dependent metadata
        for name, (series,attrs) in (metadata or {}).items():
            if not isinstance(series,pd.Series):
                continue
            selected_values = np.asarray(series)[relevant]
            new_series = pd.Series(selected_values,name=name)
            new_series.attrs = dict(attrs)
            metadata[name] = (new_series,attrs)
        return selected_times

    for dictionary in dictionaries:
        for name, series in list(dictionary.items()):
            attrs = dict(getattr(series, "attrs", {}))
            selected = pd.Series(np.asarray(series)[relevant],index=selected_times,name=name)
            grouped = selected.groupby(level=0,sort=True,)

            # Number of distinct finite values at each timestamp
            n_unique = grouped.nunique(dropna=True)

            conflicts = n_unique > 1
            if conflicts.any():
                bad_timestamp = (conflicts[conflicts].index[0])
                bad_values = (selected.loc[bad_timestamp])
                if not isinstance(bad_values,pd.Series,):
                    bad_values = pd.Series([bad_values])

                finite_values = pd.unique(bad_values.dropna())

                raise ValueError(f"Conflicting {name} values "
                    f"at timestamp {bad_timestamp}\n"
                    f"Values: {finite_values}\n"
                    "The source dataset contains "
                    "multiple different finite values "
                    "for the same timestamp. "
                    "Check the original ERDDAP records, "
                    "sensor IDs and sampling configuration.")

            # Since all finite values are identical,
            # first() is sufficient.
            consolidated = grouped.first()
            new_series = consolidated.reset_index(drop=True)

            new_series.name = name
            new_series.attrs = attrs
            dictionary[name] = new_series

    for name, (series,attrs) in (metadata or {}).items():
        if not isinstance(series,pd.Series):
            continue
        selected = pd.Series(np.asarray(series)[relevant],index=selected_times,name=name)
        grouped = selected.groupby(level=0,sort=True)
        n_unique = grouped.nunique(dropna=True)
        conflicts = n_unique > 1
        if conflicts.any():
            bad_timestamp = (conflicts[conflicts].index[0])
            bad_values = (selected.loc[bad_timestamp])
            if not isinstance(bad_values,pd.Series):
                bad_values = pd.Series([bad_values])
            finite_values = pd.unique(bad_values.dropna())

            raise ValueError(f"Conflicting {name} metadata "
                f"at timestamp {bad_timestamp}\n"
                f"Values: {finite_values}\n"
                "Select one sensor or check "
                "the source file.")

        consolidated = grouped.first()
        new_series = consolidated.reset_index(drop=True)
        new_series.name = name
        new_series.attrs = dict(attrs)

        metadata[name] = (new_series,attrs)
    return (selected_times.unique().sort_values())


def remove_duplicate_qc9(
    Time, dictionaries, file, logger, row_mask=None, depth_name=None
):
    """
    Resolve issue concerning duplicate QC=1 / QC=9 conflicts independently for each parameter.
    Discarded measurements are replaced with NaN rather than deleting entire rows.
    """

    Time = pd.DatetimeIndex(Time)
    n = len(Time)

### Extract depth

    if depth_name is None:
        depth_name = next(
            (name for name in ("DEPTH", "depth", "DEPH") if name in file.variables),
            None,
        )

    if depth_name is not None:
        depth = numeric_values_for_time(
            file.variables[depth_name], len(file.variables["time"]), depth_name,
            file.variables["time"].dimensions,
        )
    else:
        depth = np.zeros(len(file.variables["time"]))

    if row_mask is not None:
        depth = depth[row_mask]

    if depth.size != n:
        raise ValueError(f"Time/depth length mismatch: "f"Time={n}, depth={len(depth)}")

    groups = pd.DataFrame({"time": Time,"depth": depth}).groupby(["time", "depth"],sort=False,dropna=False).groups

    total_discarded = 0

###Prccessing
    for dictionary in dictionaries:
        qc_names = [ name for name in dictionary if name.endswith("_QC")]
        for qc_name in qc_names:
            variable_name = qc_name[:-3]
            if variable_name not in dictionary:
                continue
            qc = np.asarray(dictionary[qc_name], dtype=float)
            values = np.asarray(dictionary[variable_name], dtype=float).copy()

            if len(qc) != n or len(values) != n:
                raise ValueError(f"Length mismatch for {variable_name}: "f"Time={n}, values={len(values)}, QC={len(qc)}")

            keep = np.ones(n, dtype=bool)
            discarded = []
            for key, positions in groups.items():
                positions = np.asarray(list(positions))
                if len(positions) < 2:
                    continue
                group_qc = qc[positions]
                has_qc1 = np.any(group_qc == 1)
                has_qc9 = np.any(group_qc == 9)
                if has_qc1 and has_qc9:
                    # Discard only QC=9 observations
                    bad_positions = positions[group_qc == 9]
                    keep[bad_positions] = False
                    discarded.extend(bad_positions.tolist())
            values[~keep] = np.nan
            qc = qc.copy()
            qc[~keep] = np.nan
            # Preserve original attributes
            value_attrs = dict(dictionary[variable_name].attrs)
            qc_attrs = dict(dictionary[qc_name].attrs)

            dictionary[variable_name] = pd.Series( values,name=variable_name)
            dictionary[qc_name] = pd.Series(qc,name=qc_name)

            dictionary[variable_name].attrs = value_attrs
            dictionary[qc_name].attrs = qc_attrs

            # Report
            count = len(discarded)
            total_discarded += count

            if count:
                percentage = 100 * count / n if n else 0
                message = ("{0}: discarded {1} QC=9 observations ({2:.2f}%) because a QC=1 duplicate existed at the same timestamp and depth.".format(variable_name,count,percentage))
                print(message)
                logger.warning(message)

### Report
    message = ("\n====================================================\n"
        "DUPLICATE QC CLEANING REPORT\n"
        "====================================================\n"
        f"Original observations: {n}\n"
        f"Total discarded parameter measurements: "
        f"{total_discarded}\n"
        "QC=1 measurements were preferred over QC=9.\n"
        "Cleaning was performed independently for each parameter.\n"
        "The common time axis and row alignment were preserved.\n"
        "====================================================")
    print(message)
    logger.info(message)
    return Time


def inspect_oxygen(Dict_DOx, label):
    print("\n========== {} ==========".format(label))
    for name, series in Dict_DOx.items():
        values = np.asarray(series)
        if name.endswith("_QC"):
            print("{}:".format(name),pd.Series(values).value_counts(dropna=False).to_dict())
        else:
            print("{}:".format(name),"Total =", len(values),"| Finite =", np.isfinite(pd.to_numeric(pd.Series(values), errors="coerce")).sum())
    print("==============================")


def Basic_stats(Var, logger):
    Mean = np.nanmean(Var)
    Std = np.nanstd(Var)
    Range=[np.nanmin(Var), np.nanmax(Var)]
    Quartile_1=Var.quantile(0.25)
    Median = Var.quantile(0.5)
    Quartile_2 = Var.quantile(0.75)
    Skewness = Var.skew()
    Kurtosis = Var.kurtosis()

    print('Mean: ',Mean, '\n'
          'Standard deviation: ', Std, '\n'
          'Range: ', Range, '\n'
          'First quartile (25%): ', Quartile_1, '\n'
          'Median (50%): ', Median, '\n'
          'Second quartile (75%): ', Quartile_2, '\n'
          'Skewness: ', Skewness, '\n'
          'Kurtosis: ', Kurtosis, '\n')
    logger.info(
        "Mean: %s\nStandard deviation: %s\nRange: %s\nFirst quartile (25%%): %s\n"
        "Median (50%%): %s\nSecond quartile (75%%): %s\nSkewness: %s\nKurtosis: %s",
        Mean, Std, Range, Quartile_1, Median, Quartile_2, Skewness, Kurtosis
    )

def Gross_Range_test(Var, Var_QC, Type, limits, logger):
    GR = Var_QC.copy()

    vmin = limits[Type]["min"]
    vmax = limits[Type]["max"]

    probably_bad = (Var.values < vmin) | (Var.values > vmax)
    GR[probably_bad] = np.maximum(GR[probably_bad].fillna(1), 3)

    Changes = (Var_QC != GR).sum()
    print("Number of QC changes after Gross Range test: {}".format(Changes))
    logger.info("Number of QC changes after Gross Range test: {}".format(Changes))

    return GR, probably_bad

def Spike_test(Var,Var_QC,Type, logger):
    TS_flags_copy=Var_QC.copy()

    Previous_value = Var.shift(1)   # previous
    Tested_value = Var            # current
    Next_value = Var.shift(-1)  # next

    SP = np.abs(Tested_value - (Next_value + Previous_value) / 2) - np.abs((Next_value - Previous_value) / 2)

    ###Quartiles are recalculated o account for the improvement due to the gross range test###
    Quartile_1=Var.quantile(0.25)
    Quartile_2 = Var.quantile(0.75)
    IQR_Hald=Quartile_2-Quartile_1
    Threshold=3*IQR_Hald

    Check = SP > Threshold

    TS_flags_copy[Check]=np.maximum(TS_flags_copy[Check].fillna(1), 3)

    Changes = (Var_QC != TS_flags_copy).sum()
    print("Number of QC changes after Spike test: {}".format(Changes))
    logger.info("Number of QC changes after Spike test: {}".format(Changes))
    return TS_flags_copy,Check

def Rate_of_Change_test(Var, Var_QC, Type, logger, Time_STD=24*7):
    ###Quartod Version, using one week to compute standard deviation

    TS_flags_copy = Var_QC.copy()

    Previous_value = Var.shift(1)
    Tested_value = Var

    ROC = np.abs(Tested_value - Previous_value)

    min_periods = min(Time_STD, max(6, int(Time_STD / 2)))
    Rolling_STD = Var.shift(1).rolling(window=Time_STD,min_periods=min_periods).std()

    Threshold = 3*Rolling_STD
    Check = ROC > Threshold

    Check = Check & Threshold.notna()
    TS_flags_copy[Check] = np.maximum(TS_flags_copy[Check].fillna(1), 3)

    Changes = (Var_QC != TS_flags_copy).sum()
    print("Number of QC changes after Rate of Change test: {0} / {1}".format(Changes,len(Var_QC)))
    logger.info("Number of QC changes after Rate of Change test: {0} / {1}".format(Changes,len(Var_QC)))

    return TS_flags_copy,Check

def Flat_Line_test(Var,Var_QC,Type, logger, n_same=5,epsilon=1e-6):
    ###Quartod adapted version of flat line test, epsilon can be adjusted
    ### The version presented here differs from the QARTOD manual, as ERDDAP time series are assumed to be of generally good quality.
    # Values may also have been rounded by the operator during post-processing, which can result in numerous false positives when applying the flat line test.
    # Consequently, detected values were flagged as “2 - probably good”.

    TS_flags_copy = Var_QC.copy()

    FL = pd.Series(True, index=Var.index)

    for i in range(1, n_same + 1):
        Previous_value = Var.shift(i)
        Equal_Check = np.abs(Var - Previous_value) < epsilon
        FL = FL & Equal_Check

    FL = FL & Var.shift(n_same).notna()

    TS_flags_copy[FL] = np.maximum(TS_flags_copy[FL].fillna(1), 2)

    Changes = (Var_QC != TS_flags_copy).sum()

    print("Number of QC changes after Flat_Line test: {0} / {1}: ".format(Changes, len(Var_QC)))
    logger.info("Number of QC changes after Flat_Line test: {0} / {1}: ".format(Changes, len(Var_QC)))
    return TS_flags_copy,FL

def Outlier_test(Time, Var, Var_QC, Type, config, logger):
    window = config[Type]["window"]
    n_STD = config[Type]["n_std"]
    min_periods = config[Type]["min_periods"]

    df = pd.DataFrame({
        'Time': Time,
        'Var': Var.values,
        'QC': Var_QC.values,
        '_original_order': np.arange(len(Var)),
    })
    df = df.set_index('Time').sort_index()

    rolling_mean = df.Var.rolling(window, center=True, min_periods=min_periods).mean()
    rolling_std = df.Var.rolling(window, center=True, min_periods=min_periods).std()

    df["Check"] = (np.abs(df.Var - rolling_mean) > n_STD * rolling_std).fillna(False)

    df.loc[df["Check"], "QC"] = np.maximum(df.loc[df["Check"], "QC"].fillna(1), 3)
    df = df.sort_values("_original_order")

    Changes = (Var_QC.values != df.QC.values).sum()
    print("Number of QC changes after Outlier test: {}".format(Changes))
    logger.info("Number of QC changes after Outlier test: {}".format(Changes))

    result = pd.Series(df.QC.values, index=Var.index, name=Var_QC.name)
    result.attrs = dict(Var_QC.attrs)
    return result, pd.Series(df.Check.values, index=Var.index)

def Final_Figure(file_name,Time,Var,Check_GR,Check_SP,Check_ROC,Check_FL,Check_OU,Type, logger, output_path=None):
    variable_name = getattr(Var, "name", None) or Type
    units = getattr(Var, "attrs", {}).get("units", "")
    y_label = "{} ({})".format(variable_name, units) if units else variable_name

    df_non_nan = pd.DataFrame({
        'Time': np.asarray(Time),
        'Var': np.asarray(Var),
        'Check_GR': np.asarray(Check_GR),
        'Check_SP': np.asarray(Check_SP),
        'Check_ROC': np.asarray(Check_ROC),
        'Check_FL': np.asarray(Check_FL),
        'Check_OU': np.asarray(Check_OU)
    })

    df_non_nan = df_non_nan.set_index('Time').dropna(subset=['Var'])
    df_non_nan=df_non_nan.reset_index(drop=False)
    print(df_non_nan)
    logger.info(df_non_nan)

    ###GR###
    Time_GR_check=df_non_nan.Time[df_non_nan.Check_GR]
    Var_GR_check=df_non_nan.Var[df_non_nan.Check_GR]

    ###SP###
    Time_SP_check = df_non_nan.Time[df_non_nan.Check_SP]
    Var_SP_check = df_non_nan.Var[df_non_nan.Check_SP]

    ###ROC###
    Time_ROC_check = df_non_nan.Time[df_non_nan.Check_ROC]
    Var_ROC_check = df_non_nan.Var[df_non_nan.Check_ROC]

    ###FL###
    Time_FL_check = df_non_nan.Time[df_non_nan.Check_FL]
    Var_FL_check = df_non_nan.Var[df_non_nan.Check_FL]

    ###OU###
    Var = pd.Series(df_non_nan.Var)
    Check_OU = np.nan_to_num(df_non_nan.Check_OU, nan=False).astype(bool)
    Time_OU_check = df_non_nan.Time[df_non_nan.Check_OU]
    Var_OU_check = df_non_nan.Var[df_non_nan.Check_OU]

    nb_changes = ["Initial data: {}".format(len(df_non_nan)),
        _format_test_count("Gross range", int(np.count_nonzero(df_non_nan.Check_GR)), len(df_non_nan)),
        _format_test_count("Spike", int(np.count_nonzero(df_non_nan.Check_SP)), len(df_non_nan)),
        _format_test_count("ROC", int(np.count_nonzero(df_non_nan.Check_ROC)), len(df_non_nan)),
        _format_test_count("Flat line", int(np.count_nonzero(df_non_nan.Check_FL)), len(df_non_nan)),
        _format_test_count("Outlier", int(np.count_nonzero(Check_OU)), len(df_non_nan))]

    fig,ax=plt.subplots(6,1,figsize=(20,10),sharex=True)
    ax[0].plot(df_non_nan.Time,df_non_nan.Var,color='blue',label='Original Time series',linewidth=0.3)
    ax[0].text(0.02, 0.9, nb_changes[0], transform=ax[0].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[1].plot(df_non_nan.Time, df_non_nan.Var,color='blue',linewidth=0.3)
    ax[1].plot(Time_GR_check, Var_GR_check, '.', color='red',label='Gross Range test detected values')
    ax[1].text(0.02, 0.9,nb_changes[1],transform=ax[1].transAxes,verticalalignment='top',bbox=dict(facecolor='white',alpha=0.8))

    ax[2].plot(df_non_nan.Time, df_non_nan.Var, color='blue',linewidth=0.3)
    ax[2].plot(Time_SP_check, Var_SP_check, '.', color='green',label='Spike test detected values')
    ax[2].text(0.02, 0.9, nb_changes[2], transform=ax[2].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[3].plot(df_non_nan.Time, df_non_nan.Var,  color='blue',linewidth=0.3)
    ax[3].plot(Time_ROC_check, Var_ROC_check, '.', color='black',label='Rate Of Change test detected values')
    ax[3].text(0.02, 0.9, nb_changes[3], transform=ax[3].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[4].plot(df_non_nan.Time, df_non_nan.Var, color='blue',linewidth=0.3)
    ax[4].plot(Time_FL_check, Var_FL_check, '.', color='orange',label='Flat Line test detected values')
    ax[4].text(0.02, 0.9, nb_changes[4], transform=ax[4].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[5].plot(df_non_nan.Time, df_non_nan.Var, color='blue',linewidth=0.3)
    ax[5].plot(Time_OU_check, Var_OU_check, '.', color='grey',label='Outlier test detected values')
    ax[5].text(0.02, 0.9, nb_changes[5], transform=ax[5].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    for i in range(6):
        ax[i].set_ylabel(y_label)
        if i==5:
            ax[i].set_xlabel('Time')

    ax[0].set_title('{0} - {1}'.format(file_name,Type))
    if output_path is not None:
        fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.show()

def QC_L1_netcdf(
    Time, Dict_Temp, Dict_Cnd, Dict_DOx, Dict_Sal, output_name, logger,
    source_attrs=None, metadata=None,
):

    output_dir = Path("outputs/L1/netcdf")
    output_dir.mkdir(parents=True, exist_ok=True)

    data_vars = {}
    for Dict in [Dict_Temp, Dict_Cnd, Dict_DOx, Dict_Sal]:
        for Var in Dict:
            if "Check" in Var:
                continue
            values = Dict[Var].values
            if "_QC" in Var:
                numeric = np.asarray(values, dtype=float)
                values = np.where(np.isfinite(numeric), numeric, 9).astype(np.int8)
            data_vars[Var] = ("time", values)

    ds_out = xr.Dataset(data_vars=data_vars,coords={"time": Time})
    for Dict in [Dict_Temp, Dict_Cnd, Dict_DOx, Dict_Sal]:
        for Var, series in Dict.items():
            if Var in ds_out and getattr(series, "attrs", None):
                ds_out[Var].attrs.update(series.attrs)
                if "_QC" in Var:
                    ds_out[Var].attrs.pop("_Unsigned", None)
                    ds_out[Var].attrs.pop("_FillValue", None)
    for name, (values, attrs) in (metadata or {}).items():
        if isinstance(values, pd.Series):
            values = np.asarray(values)
            if len(values) != len(Time):
                raise ValueError(
                    "{} metadata length {} does not match output time length {}"
                    .format(name, len(values), len(Time))
                )
            ds_out = ds_out.assign_coords({name: ("time", values)})
        else:
            ds_out = ds_out.assign_coords({name: values})
        coordinate_attrs = dict(attrs)
        coordinate_attrs.pop("_FillValue", None)
        coordinate_attrs.pop("scale_factor", None)
        coordinate_attrs.pop("add_offset", None)
        ds_out[name].attrs.update(coordinate_attrs)
    ds_out.attrs.update(dict(source_attrs or {}))

    output_path = output_dir / "{}.nc".format(output_name)
    ds_out.to_netcdf(output_path)

    print("Saved L1 NetCDF file")
    logger.info("Saved L1 NetCDF file")
