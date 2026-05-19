###code written by Julien Le Meur, jlemeur@ogs.it

#Libraries import
import numpy as np
import os
import glob
import pandas as pd
from matplotlib import pyplot as plt
import requests
from pathlib import Path
import xarray as xr

def ERDDAP_download(ERDDAP_url,file_name):
    url=ERDDAP_url+file_name+'.nc'
    response = requests.get(url)
    response.raise_for_status()
    print(response)

    Path('Data').mkdir(exist_ok=True)

    with open("Data/{}.nc".format(file_name), "wb") as f:
        f.write(response.content)

    print("Download complete.")

def search_nc(path):
    files_nc=[]
    for (root, dirs, files) in os.walk(path+'/'):
        if files:
            for num_files in files:
                if os.path.splitext(num_files)[1]=='.nc':
                    files_nc.append(glob.glob(root + '/{}'.format(num_files))[0])
    files_nc.sort()
    return files_nc

def variables_extraction(file):
    Dict_DOx = {};Dict_Temp={};Dict_Cnd={}
    variable_types = {
        'SDN:P01::DOX': ('Oxygen', Dict_DOx),
        'SDN:P01::TEMP': ('Temperature', Dict_Temp),
        'SDN:P01::CNDC': ('Conductivity', Dict_Cnd)
    }
    for var_name, var in file.variables.items():
        if not hasattr(var, 'sdn_parameter_urn'):
            continue
        urn = var.sdn_parameter_urn
        for var_id, (label, target_dict) in variable_types.items():
            if urn.startswith(var_id):
                print('{0} data present in variable: {1}'.format(label,var_name))
                data = var[:]
                if hasattr(data, "filled"):
                    data = data.filled(np.nan)
                target_dict[var_name] = pd.Series(data, name=var_name)
                if var_name + '_QC' in file.variables:
                    qc_data = file.variables[var_name + '_QC'][:]
                    if hasattr(qc_data, "filled"):
                        qc_data = qc_data.filled(np.nan)
                    target_dict[var_name + '_QC'] = pd.Series(qc_data, name=var_name + '_QC')
                break
    return Dict_DOx, Dict_Temp, Dict_Cnd

def Basic_stats(Var):
    Mean = np.nanmean(Var)
    Std = np.nanstd(Var)
    Range=[np.min(Var), np.max(Var)]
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

def Gross_Range_test(Var,Var_QC,Type):
    GR = Var_QC.copy()
    if Type == "TEMP":
        probably_bad = (Var.values < 0) | (Var.values > 35)
    elif Type == "CNDC":
        probably_bad = (Var.values < 1) | (Var.values > 6.5)
    elif Type == "DOX":
        probably_bad = (Var.values < 0) | (Var.values > 8)
    else:
        raise ValueError("Unknown variable type: {}".format(Type))
    GR[probably_bad] = 3

    Changes = (Var_QC != GR).sum()
    print("Number of QC changes after Gross Range test: {}".format(Changes))

    return GR,probably_bad

def Spike_test(Var,Var_QC,Type):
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

    TS_flags_copy[Check]=np.maximum(TS_flags_copy[Check], 3)

    Changes = (Var_QC != TS_flags_copy).sum()
    print("Number of QC changes after Spike test: {}".format(Changes))

    return TS_flags_copy,Check

def Rate_of_Change_test(Var, Var_QC, Type, Time_STD=24*7):
    ###Quartod Version, using one week to compute standard deviation

    TS_flags_copy = Var_QC.copy()

    Previous_value = Var.shift(1)
    Tested_value = Var

    ROC = np.abs(Tested_value - Previous_value)

    Rolling_STD = Var.shift(1).rolling(window=Time_STD,min_periods=max(6, int(Time_STD / 2))).std()

    Threshold = 3*Rolling_STD
    Check = ROC > Threshold

    Check = Check & Threshold.notna()
    TS_flags_copy[Check] = np.maximum(TS_flags_copy[Check], 3)

    Changes = (Var_QC != TS_flags_copy).sum()
    print("Number of QC changes after Rate of Change test: {0} / {1}".format(Changes,len(Var_QC)))

    return TS_flags_copy,Check

def Flat_Line_test(Var,Var_QC,Type,n_same=5,epsilon=1e-6):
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

    TS_flags_copy[FL] = np.maximum(TS_flags_copy[FL], 2)

    Changes = (Var_QC != TS_flags_copy).sum()

    print("Number of QC changes after Flat_Line test: {0} / {1}: ".format(Changes, len(Var_QC)))

    return TS_flags_copy,FL

def Outlier_test(Time,Var,Var_QC,Type,n_STD):

    df_outlier_test=pd.DataFrame({'Time':Time,'Var':Var,"QC": Var_QC})
    df_outlier_test.set_index('Time',inplace=True)

    Rolling_mean=df_outlier_test.Var.rolling("7D",center=True).mean()
    Rolling_STD=df_outlier_test.Var.rolling("7D",center=True).std()

    Check = (np.abs(df_outlier_test.Var - Rolling_mean) > n_STD * Rolling_STD).fillna(False)

    df_outlier_test.loc[Check, "QC"] = np.maximum(df_outlier_test.loc[Check, "QC"], 3)

    Var_QC_df=pd.DataFrame({'Time':Time,"QC": Var_QC})
    Var_QC_df.set_index('Time', inplace=True)

    Changes = (Var_QC_df.QC != df_outlier_test.QC).sum()
    print("Number of QC changes after Outlier test: {}".format(Changes))

    return df_outlier_test.QC,Check

def Final_Figure(Time,Var,Check_GR,Check_SP,Check_ROC,Check_FL,Check_OU,Type):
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

    nb_changes = ["Gross range: {}".format(np.sum(Check_GR)),
        "Spike: {}".format(np.sum(Check_SP)),
        "ROC: {}".format(np.sum(Check_ROC)),
        "Flat line: {}".format(np.sum(Check_FL)),
        "Outlier: {}".format(np.sum(Check_OU))]

    fig,ax=plt.subplots(6,1,figsize=(20,10),sharex=True)
    ax[0].plot(df_non_nan.Time,df_non_nan.Var,color='blue',label='Original Time series',linewidth=0.3)

    ax[1].plot(df_non_nan.Time, df_non_nan.Var,color='blue',linewidth=0.3)
    ax[1].plot(Time_GR_check, Var_GR_check, '.', color='red',label='Gross Range test detected values')
    ax[1].text(0.02, 0.9,nb_changes[0],transform=ax[1].transAxes,verticalalignment='top',bbox=dict(facecolor='white',alpha=0.8))

    ax[2].plot(df_non_nan.Time, df_non_nan.Var, color='blue',linewidth=0.3)
    ax[2].plot(Time_SP_check, Var_SP_check, '.', color='green',label='Spike test detected values')
    ax[2].text(0.02, 0.9, nb_changes[1], transform=ax[2].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[3].plot(df_non_nan.Time, df_non_nan.Var,  color='blue',linewidth=0.3)
    ax[3].plot(Time_ROC_check, Var_ROC_check, '.', color='black',label='Rate Of Change test detected values')
    ax[3].text(0.02, 0.9, nb_changes[2], transform=ax[3].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[4].plot(df_non_nan.Time, df_non_nan.Var, color='blue',linewidth=0.3)
    ax[4].plot(Time_FL_check, Var_FL_check, '.', color='orange',label='Flat Line test detected values')
    ax[4].text(0.02, 0.9, nb_changes[3], transform=ax[4].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))

    ax[5].plot(df_non_nan.Time, df_non_nan.Var, color='blue',linewidth=0.3)
    ax[5].plot(Time_OU_check, Var_OU_check, '.', color='grey',label='Outlier test detected values')
    ax[5].text(0.02, 0.9, nb_changes[4], transform=ax[5].transAxes, verticalalignment='top',bbox=dict(facecolor='white', alpha=0.8))
    plt.show()

def QC_L1_netcdf(Time, Dict_Temp, Dict_Cnd, Dict_DOx, output_name):

    Path("Data_L1").mkdir(exist_ok=True)

    data_vars = {}
    for Dict in [Dict_Temp, Dict_Cnd, Dict_DOx]:
        for Var in Dict:
            if "Check" in Var:
                continue
            data_vars[Var] = ("time", Dict[Var].values)

    ds_out = xr.Dataset(data_vars=data_vars,coords={"time": Time})

    output_path = "Data_L1/{}.nc".format(output_name)
    ds_out.to_netcdf(output_path)

    print("Saved L1 NetCDF file")
