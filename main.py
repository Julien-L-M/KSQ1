### This code is the main part of the L1 QC for EMSO ERRDAP files
###code written by Julien Le Meur, jlemeur@ogs.it

#Libraries import
import numpy as np
import pandas as pd
import netCDF4 as nc

#Functions import
from QC_L1_functions import ERDDAP_download,search_nc, variables_extraction,Basic_stats,Gross_Range_test,Spike_test,Rate_of_Change_test,Flat_Line_test,Outlier_test,Final_Figure,QC_L1_netcdf

###Opening of the NetCDF file###
if __name__ == '__main__':

    ERDDAP_url="https://erddap.emso.eu/erddap/tabledap/"
    file_name="E2M3A_CTD_2006_2023_TS"
    Dowloaded_file=ERDDAP_download(ERDDAP_url,file_name)

    path = "Data"
    files_nc=search_nc(path)

    for file in files_nc:
        ERRDAP_file=nc.Dataset(file)
        Time=pd.to_datetime(ERRDAP_file['time'][:],unit='s')
        Dict_DOx, Dict_Temp, Dict_Cnd=variables_extraction(ERRDAP_file)

        ###Basic statistics###
        for Var in Dict_DOx:
            if Var.endswith('_QC'):
                continue
            print('Variable: {}'.format(Var))
            if np.isnan(Dict_DOx[Var].values).all():
                print('Only NaN values')
            else:
                Basic_stats(Dict_DOx[Var])
            print('-----------------')

        ###Gross range test###
        def apply_GR(Dict, Type):
            for Var in list(Dict.keys()):
                if Var.endswith('_QC') or Var.endswith('_QC_L1'):
                    continue
                print('Variable: {}'.format(Var))
                QC_var='{}_QC'.format(Var)
                Dict[Var + "_QC_L1"],Check_GR = Gross_Range_test(Dict[Var],Dict[QC_var], Type)
                Dict[Var + "_QC_L1"].name = Var + "_QC_L1"

                Dict[Var + "_QC_L1_GR"]=Dict[Var + "_QC_L1"]
                Dict[Var + "_QC_L1_GR"].name = Var + "_QC_L1_GR"

                Dict[Var + "_Check_GR"] = Check_GR
        apply_GR(Dict_Temp, "TEMP")
        apply_GR(Dict_Cnd, "CNDC")
        apply_GR(Dict_DOx, "DOX")

        print('------------------------------------------')

        ###Spike test###
        def apply_SP(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var = '{}_QC_L1'.format(Var)
                Dict[QC_var],Check_SP=Spike_test(Dict[Var],Dict[QC_var],Type)

                Dict[Var + "_QC_L1_SP"]=Dict[QC_var]
                Dict[Var + "_QC_L1_SP"].name = Var + "_QC_L1_SP"

                Dict[Var + "_Check_SP"] = Check_SP
        apply_SP(Dict_Temp, "TEMP")
        apply_SP(Dict_Cnd, "CNDC")
        apply_SP(Dict_DOx, "DOX")

        print('------------------------------------------')

        ###Rate of change test###
        def apply_ROC(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var='{}_QC_L1'.format(Var)
                Dict[QC_var],Check_ROC=Rate_of_Change_test(Dict[Var],Dict[QC_var],Type,Time_STD=24*7)

                Dict[Var + "_QC_L1_ROC"]=Dict[QC_var]
                Dict[Var + "_QC_L1_ROC"].name = Var + "_QC_L1_ROC"

                Dict[Var + "_Check_ROC"] = Check_ROC
        apply_ROC(Dict_Temp, "TEMP")
        apply_ROC(Dict_Cnd, "CNDC")
        apply_ROC(Dict_DOx, "DOX")

        print('------------------------------------------')

        ###Flat line test###
        def apply_FL(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var = '{}_QC_L1'.format(Var)
                Dict[QC_var],Check_FL=Flat_Line_test(Dict[Var],Dict[QC_var],Type,n_same=5,epsilon=1e-6)

                Dict[Var + "_QC_L1_FL"]=Dict[QC_var]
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

        print('------------------------------------------')

        def apply_OU(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                QC_var = '{}_QC_L1'.format(Var)
                Dict[QC_var],Check_OU = Outlier_test(Time,Dict[Var], Dict[QC_var], Type, n_STD=3)

                Dict[Var + "_QC_L1_OU"]=Dict[QC_var]
                Dict[Var + "_QC_L1_OU"].name = Var + "_QC_L1_OU"

                Dict[Var + "_Check_OU"] = Check_OU
        apply_OU(Dict_Temp, "TEMP")
        apply_OU(Dict_Cnd, "CNDC")
        apply_OU(Dict_DOx, "DOX")

        print('------------------------------------------')

        def apply_Figure(Dict,Type):
            for Var in list(Dict.keys()):
                if "_QC" in Var or "Check" in Var:
                    continue
                print('Variable: {}'.format(Var))
                print(Dict)
                Final_Figure(Time,Dict[Var],Dict[Var + "_Check_GR"],Dict[Var + "_Check_SP"],Dict[Var + "_Check_ROC"],Dict[Var + "_Check_FL"],Dict[Var + "_Check_OU"],Type)
        # apply_Figure(Dict_Temp, "TEMP")
        # apply_Figure(Dict_Cnd, "CNDC")
        # apply_Figure(Dict_DOx, "DOX")

        output_name = "{}_L1_QC".format(file_name)
        QC_L1_netcdf(Time, Dict_Temp, Dict_Cnd, Dict_DOx, output_name)