### This code is the main part of the L1 QC for EMSO ERRDAP files
###code written by Julien Le Meur, jlemeur@ogs.it
###edited by Beatrice Giambenedetti, beatrice.giambenedetti@ingv.it

#Libraries import
import argparse
import numpy as np
import pandas as pd
import netCDF4 as nc
import logging
import re
from pathlib import Path

#Log file settings
L1_LOG_DIR = Path("outputs/L1/logs")
L1_LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(L1_LOG_DIR / "L1_QC_log.txt"),
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger()


#Functions import
from QC_L1_functions import ERDDAP_download, variables_extraction, sensor_ids_from_nc, numeric_values_for_time, extract_l1_metadata, consolidate_time_axis,Basic_stats,Gross_Range_test,Spike_test,Rate_of_Change_test,Flat_Line_test,Outlier_test,Final_Figure,QC_L1_netcdf,remove_duplicate_qc9,inspect_oxygen

#Settings
GROSS_RANGE_LIMITS = {
    "TEMP": {"min": 0, "max": 35},
    "CNDC": {"min": 1, "max": 6.5},
    "PSAL": {"min": 30, "max": 40},
    "DOX": {"min": 0, "max": 500},
}

OUTLIER_CONFIG = {
    "TEMP": {"window": "30D", "n_std": 3, "min_periods": 20},
    "CNDC": {"window": "30D", "n_std": 3, "min_periods": 20},
    "PSAL": {"window": "30D", "n_std": 3, "min_periods": 20},
    "DOX": {"window": "30D", "n_std": 3, "min_periods": 20},
}

DEFAULT_ERDDAP_URL = "https://erddap.emso.eu/erddap/tabledap/"

DEFAULT_DATASET_ID = "E2M3A_2022"
FIGURE_DIR = Path("outputs/L1/figures")
# Accept common omissions, transpositions and repeated letters around DEPTH.
DEPTH_TYPO_PATTERN = re.compile(r"^DEP(?:H|T|HT|T{1,2}H{1,2})$", re.IGNORECASE)


def find_depth_variable(file):
    for name in ("DEPTH", "depth", "DEPH"):
        if name in file.variables:
            return name

    near_matches = [
        name for name in file.variables
        if DEPTH_TYPO_PATTERN.fullmatch(name)
        and not name.upper().endswith("_QC")
    ]
    if near_matches:
        logger.warning("Using likely depth variable name: %s", near_matches[0])
        return near_matches[0]
    return None


def decode_time_axis(time_variable):
    values = time_variable[:]
    if np.issubdtype(np.asarray(values).dtype, np.datetime64):
        return pd.to_datetime(values)

    units = getattr(time_variable, "units", None)
    if units:
        decoded = nc.num2date(
            values,
            units=units,
            calendar=getattr(time_variable, "calendar", "standard"),
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )
        return pd.to_datetime(decoded)

    return pd.to_datetime(values, unit="s")


def distinct_depth_values(values):
    unique = []
    for value in np.asarray(values, dtype=float):
        if not np.isfinite(value):
            continue
        if not any(np.isclose(value, existing, rtol=0, atol=1e-6) for existing in unique):
            unique.append(float(value))
    return unique


def ensure_single_depth(values):
    depths = distinct_depth_values(values)
    if len(depths) > 1:
        raise ValueError(
            "This file still contains multiple depths after filtering: {}. "
            "L1 processes one depth per run. Rerun with --depth VALUE (in metres) "
            "to select one depth."
            .format(depths)
        )


###Opening of the NetCDF file###
if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description=(
            "Run L1 QC on one time series from one sensor at one depth. "
            "A fixed-depth file, including scalar depth metadata, can be used directly."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--input",
        type=Path,
        help="local NetCDF file to process instead of downloading",
    )
    source_group.add_argument(
        "--dataset-id",
        help="EMSO ERDDAP tabledap dataset ID",
    )
    parser.add_argument(
        "--erddap-url", default=DEFAULT_ERDDAP_URL,
        help="base EMSO ERDDAP tabledap URL",
    )
    parser.add_argument(
        "--no-figures", action="store_true",
        help="skip interactive diagnostic figures",
    )
    parser.add_argument(
        "--sensor-id", default=None,
        help="select one sensor when the file contains multiple sensor_id values",
    )
    parser.add_argument(
        "--depth", type=float, default=None,
        help="select one depth in metres from a file containing multiple depths",
    )
    parser.epilog = (
        "Examples:\n"
        "  python main_L1.py --input fixed_depth.nc\n"
        "  python main_L1.py --input multi_depth.nc --depth 50\n"
        "  python main_L1.py --input multi_sensor.nc --sensor-id SENSOR_1"
    )
    args = parser.parse_args()

    ERDDAP_url=args.erddap_url
    if args.input is not None:
        input_file = args.input.expanduser()
        if not input_file.is_file():
            parser.error("local NetCDF input file not found: {}".format(input_file))
        file_name = input_file.stem
        logger.info("Local NetCDF input: %s", input_file)
    else:
        file_name = args.dataset_id or DEFAULT_DATASET_ID
        try:
            input_file = ERDDAP_download(ERDDAP_url, file_name, logger)
            logger.info("Downloaded file: %s", input_file)
        except Exception as exc:
            logger.error("Download failed for %s: %s", file_name, exc)
            raise SystemExit(
                "ERROR: download failed for {}: {}".format(file_name, exc)
            ) from exc

    product_name = file_name
    if args.sensor_id:
        product_name += f"_{args.sensor_id}"
    if args.depth is not None:
        product_name += f"_{args.depth:g}m"
    logger.info("Dataset: %s", file_name)
    files_nc = [str(input_file)]

    for file in files_nc:
        input_dataset = nc.Dataset(file)
        row_mask = None

        def input_error(message):
            input_dataset.close()
            parser.error(message)

        Time = decode_time_axis(input_dataset.variables["time"])
        if args.sensor_id:
            try:
                sensor_values = sensor_ids_from_nc(input_dataset)
            except ValueError as exc:
                input_error(
                    "{} Use --sensor-id only when sensor_id is present in the file."
                    .format(exc)
                )
            row_mask = sensor_values == args.sensor_id
            if not row_mask.any():
                available = sorted(set(sensor_values))
                input_error(
                    "Sensor ID '{}' was not found. Available sensor IDs: {}"
                    .format(args.sensor_id, available)
                )
            print(f"Filtering to sensor_id: {args.sensor_id}")

        depth_name = find_depth_variable(input_dataset)
        depth_values = None
        if depth_name is not None:
            try:
                depth_values = numeric_values_for_time(
                    input_dataset.variables[depth_name], len(Time), "Depth",
                    input_dataset.variables["time"].dimensions,
                )
            except ValueError as exc:
                input_error(str(exc))

        if args.depth is not None:
            if depth_name is None:
                available = sorted(input_dataset.variables)
                input_error(
                    "Cannot use --depth because no DEPTH variable was found. "
                    "Check the file's depth variable name. Available variables: {}"
                    .format(available)
                )
            depth_mask = np.isclose(depth_values, args.depth, rtol=0, atol=1e-6)
            available_values = depth_values if row_mask is None else depth_values[row_mask]
            if not np.any(np.isclose(available_values, args.depth, rtol=0, atol=1e-6)):
                available_depths = distinct_depth_values(available_values)
                input_error(
                    "No observations match depth {} m. Available depths for the "
                    "selected sensor: {}"
                    .format(args.depth, available_depths)
                )
            row_mask = depth_mask if row_mask is None else row_mask & depth_mask
            if not row_mask.any():
                input_error("No observations remain after selecting the requested sensor and depth.")
            print(f"Filtering to depth: {args.depth:g} m")

        remaining_depths = (
            depth_values if row_mask is None else depth_values[row_mask]
        ) if depth_values is not None else np.asarray([])
        try:
            ensure_single_depth(remaining_depths)
        except ValueError as exc:
            input_error(str(exc))

        metadata = extract_l1_metadata(
            input_dataset, len(Time), row_mask=row_mask, depth_name=depth_name
        )
        if row_mask is not None:
            Time = Time[row_mask]
        Dict_DOx, Dict_Temp, Dict_Cnd, Dict_Sal=variables_extraction(
            input_dataset, logger, row_mask=row_mask
        )

        dictionaries = [Dict_DOx,Dict_Temp,Dict_Cnd,Dict_Sal]
        inspect_oxygen(Dict_DOx, "BEFORE DUPLICATE CLEANING")
        Time = remove_duplicate_qc9(
            Time, dictionaries, input_dataset, logger,
            row_mask=row_mask, depth_name=depth_name,
        )
        inspect_oxygen(Dict_DOx, "AFTER DUPLICATE CLEANING")
        Time = consolidate_time_axis(Time,dictionaries,metadata=metadata)

        ###Basic statistics###
        for Var in Dict_DOx:
            if Var.endswith('_QC'):
                continue
            print('Variable: {}'.format(Var))
            if np.isnan(Dict_DOx[Var].values).all():
                print('Only NaN values')
            else:
                Basic_stats(Dict_DOx[Var], logger)
            print('-----------------')

        ###Gross range test###
        def apply_GR(Dict, Type):
            logger.info("Gross range limits: %s", GROSS_RANGE_LIMITS)
            for Var in list(Dict.keys()):
                if Var.endswith('_QC') or Var.endswith('_QC_L1'):
                    continue
                print('Variable: {}'.format(Var))
                QC_var='{}_QC'.format(Var)
                Dict[Var + "_QC_L1"],Check_GR = Gross_Range_test(
                    Dict[Var], Dict[QC_var], Type, GROSS_RANGE_LIMITS, logger)
                Dict[Var + "_QC_L1"].name = Var + "_QC_L1"

                Dict[Var + "_QC_L1_GR"]=Dict[Var + "_QC_L1"].copy()
                Dict[Var + "_QC_L1_GR"].name = Var + "_QC_L1_GR"

                Dict[Var + "_Check_GR"] = Check_GR
        apply_GR(Dict_Temp, "TEMP")
        apply_GR(Dict_Cnd, "CNDC")
        apply_GR(Dict_DOx, "DOX")
        apply_GR(Dict_Sal, "PSAL")

        print('------------------------------------------')

        ###Spike test###
        def apply_SP(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var = '{}_QC_L1'.format(Var)
                Dict[QC_var],Check_SP=Spike_test(Dict[Var],Dict[QC_var],Type, logger)

                Dict[Var + "_QC_L1_SP"]=Dict[QC_var].copy()
                Dict[Var + "_QC_L1_SP"].name = Var + "_QC_L1_SP"

                Dict[Var + "_Check_SP"] = Check_SP
        apply_SP(Dict_Temp, "TEMP")
        apply_SP(Dict_Cnd, "CNDC")
        apply_SP(Dict_DOx, "DOX")
        apply_SP(Dict_Sal, "PSAL")

        print('------------------------------------------')

        ###Rate of change test###
        def apply_ROC(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var='{}_QC_L1'.format(Var)
                Dict[QC_var],Check_ROC=Rate_of_Change_test(Dict[Var],Dict[QC_var],Type,logger,Time_STD=24*7)

                Dict[Var + "_QC_L1_ROC"]=Dict[QC_var].copy()
                Dict[Var + "_QC_L1_ROC"].name = Var + "_QC_L1_ROC"

                Dict[Var + "_Check_ROC"] = Check_ROC
        apply_ROC(Dict_Temp, "TEMP")
        apply_ROC(Dict_Cnd, "CNDC")
        apply_ROC(Dict_DOx, "DOX")
        apply_ROC(Dict_Sal, "PSAL")

        print('------------------------------------------')

        ###Flat line test###
        def apply_FL(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var = '{}_QC_L1'.format(Var)
                Dict[QC_var],Check_FL=Flat_Line_test(Dict[Var],Dict[QC_var],Type,logger,n_same=5,epsilon=1e-6)

                Dict[Var + "_QC_L1_FL"]=Dict[QC_var].copy()
                Dict[Var + "_QC_L1_FL"].name = Var + "_QC_L1_FL"

                Dict[Var + "_Check_FL"] = Check_FL
                # if Var=='TEMP_1200':
                #     plt.figure()
                #     plt.plot(Time, Dict[Var],'.',color='blue')
                #     plt.plot(Time[FL],Dict[Var][FL],'.',color='red')
                #     plt.show()
        apply_FL(Dict_Temp, "TEMP")
        apply_FL(Dict_Cnd, "CNDC")
        apply_FL(Dict_DOx, "DOX")
        apply_FL(Dict_Sal, "PSAL")

        print('------------------------------------------')

        def apply_OU(Dict,Type):
            logger.info("Outlier config: %s", OUTLIER_CONFIG)
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var = '{}_QC_L1'.format(Var)
                Dict[QC_var],Check_OU = Outlier_test(Time,Dict[Var], Dict[QC_var], Type, OUTLIER_CONFIG, logger)

                Dict[Var + "_QC_L1_OU"]=Dict[QC_var].copy()
                Dict[Var + "_QC_L1_OU"].name = Var + "_QC_L1_OU"

                Dict[Var + "_Check_OU"] = Check_OU
        apply_OU(Dict_Temp, "TEMP")
        apply_OU(Dict_Cnd, "CNDC")
        apply_OU(Dict_DOx, "DOX")
        apply_OU(Dict_Sal, "PSAL")

        print('------------------------------------------')

        def apply_Figure(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                print(Dict)
                FIGURE_DIR.mkdir(parents=True, exist_ok=True)
                figure_path = FIGURE_DIR / f"{product_name}_{Var}_L1_QC.png"
                Final_Figure(product_name,Time,Dict[Var],Dict[Var + "_Check_GR"],Dict[Var + "_Check_SP"],Dict[Var + "_Check_ROC"],Dict[Var + "_Check_FL"],Dict[Var + "_Check_OU"],Type, logger, figure_path)
        if not args.no_figures:
            apply_Figure(Dict_Temp, "TEMP")
            apply_Figure(Dict_Cnd, "CNDC")
            apply_Figure(Dict_DOx, "DOX")
            apply_Figure(Dict_Sal, "PSAL")

        output_name = "{}_L1_QC".format(product_name)
        logger.info("Saved output: %s", output_name)
        QC_L1_netcdf(
            Time, Dict_Temp, Dict_Cnd, Dict_DOx, Dict_Sal, output_name, logger,
            source_attrs=input_dataset.__dict__, metadata=metadata,
        )
        input_dataset.close()
