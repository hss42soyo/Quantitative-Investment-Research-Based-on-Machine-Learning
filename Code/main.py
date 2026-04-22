import DataProcessing
import MambaCall
import StrategyConstruct
import pandas as pd
import numpy as np
import StrategyCheck
import torch
import torch.nn as nn
from LSTM import LSTMModel
import RandomForest


path = 'E:/MyEssay/Data/factor'
#path = './Data/factor'
riskfree,timeseries,factor = DataProcessing.DataProcessing(path)

'''
print(riskfree[0].head())
print(timeseries[0].head())
print(factor)
'''

firmtimeseries = DataProcessing.FirmTimeSeries(timeseries)

# Window Company
conbine_df = pd.concat(firmtimeseries, ignore_index=True)

conbine_df["Mamba"] = np.nan
conbine_df["LSTM"] = np.nan
conbine_df["RandomForest"] = np.nan
startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months=11)

Mambares = []
while enddate <= pd.to_datetime('2008-11'):
    res = MambaCall.MambaCallFuncWindow(conbine_df, startdate, enddate, 12)
    Mambares.append(res)

    Mamba_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_top = len(res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_bottom = len(res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
    Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
    Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom
    print(startdate, enddate)
    print("Mamba Long-Short, Long, Short")
    print(Mamba_Long_Short, Mamba_Long, Mamba_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

Mambares_df = pd.concat(Mambares, ignore_index=True)
Mambares_df.to_csv('MambaResult_Window_Company_Up.csv', index=False)


Mambares = []
enddate = pd.to_datetime('2008-12')
startdate = enddate + pd.DateOffset(months = -11)
while enddate <= pd.to_datetime('2018-11'):
    res = MambaCall.MambaCallFuncWindow(conbine_df, startdate, enddate, 12)
    Mambares.append(res)

    Mamba_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_top = len(res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_bottom = len(res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
    Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
    Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom
    print(startdate, enddate)
    print("Mamba Long-Short, Long, Short")
    print(Mamba_Long_Short, Mamba_Long, Mamba_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

Mambares_df = pd.concat(Mambares, ignore_index=True)
Mambares_df.to_csv('MambaResult_Window_Company_Down.csv', index=False)


Mamba_Up = pd.read_csv('MambaResult_Window_Company_Up.csv')
Mamba_Down = pd.read_csv('MambaResult_Window_Company_Down.csv')
Mamba_Res = pd.concat([Mamba_Up, Mamba_Down], ignore_index=True)
Mamba_Res['date'] = pd.to_datetime(Mamba_Res['date']) 
grouped = Mamba_Res.groupby('stock')
dflist = [group.reset_index(drop=True) for _, group in grouped]
MambaStrategy = StrategyConstruct.StategyConstructionFunc2(dflist, 'Mamba', is_weighted=False)
print(MambaStrategy)
MambaStrategy.to_csv('MambaStrategy.csv', index=False)
MambaStrategyCheck = StrategyCheck.check(MambaStrategy, 12, 'Mamba_Long')
print(MambaStrategyCheck)

# LSTM

startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months = 11)
hidden_size = 256
num_layers = 2 
learning_rate = 0.0001
num_epochs = 200
LSTMres = []
while enddate <= pd.to_datetime('2000-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up1.csv', index=False)

enddate = pd.to_datetime('2000-11') + pd.DateOffset(months = 1)
startdate = enddate + pd.DateOffset(months = -11)
LSTMres = []
while enddate <= pd.to_datetime('2003-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up2.csv', index=False)

enddate = pd.to_datetime('2003-11') + pd.DateOffset(months = 1)
startdate = enddate + pd.DateOffset(months = -11)
LSTMres = []
while enddate <= pd.to_datetime('2006-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up3.csv', index=False)

enddate = pd.to_datetime('2006-11') + pd.DateOffset(months = 1)
startdate = enddate + pd.DateOffset(months = -11)
LSTMres = []
while enddate <= pd.to_datetime('2009-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up4.csv', index=False)

enddate = pd.to_datetime('2009-11') + pd.DateOffset(months = 1)
startdate = enddate + pd.DateOffset(months = -11)
LSTMres = []
while enddate <= pd.to_datetime('2012-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up4.csv', index=False)

enddate = pd.to_datetime('2015-1') + pd.DateOffset(months = 1)
startdate = enddate + pd.DateOffset(months = -11)
print(startdate, enddate)
LSTMres = []
while enddate <= pd.to_datetime('2015-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)
    LSTMres_df = pd.concat(LSTMres, ignore_index=True)
    LSTMres_df.to_csv('LSTMResult_Window_Company_Up7.csv', index=False)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up7.csv', index=False)

enddate = pd.to_datetime('2015-11') + pd.DateOffset(months = 1)
startdate = enddate + pd.DateOffset(months = -11)
LSTMres = []
while enddate <= pd.to_datetime('2018-11'):
    res = LSTMModel.LSTMTrainWithWindowInd(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)
    LSTMres_df = pd.concat(LSTMres, ignore_index=True)
    LSTMres_df.to_csv('LSTMResult_Window_Company_Up8.csv', index=False)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Company_Up8.csv', index=False)


# RandomForest
startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months = 11)

RFres = []
while enddate <= pd.to_datetime('2008-11'):
    res = RandomForest.RFTrainWithWindowInd(conbine_df, startdate, enddate)
    RFres.append(res)
    print(res)
    RF_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_top = len(res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_bottom = len(res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_Long_Short = (RF_top_10_percent_ret_sum - RF_bottom_10_percent_ret_sum)/(len_RF_top + len_RF_bottom)
    RF_Long = RF_top_10_percent_ret_sum/len_RF_top
    RF_Short = RF_bottom_10_percent_ret_sum/len_RF_bottom
    print(startdate, enddate)
    print("RF Long-Short, Long, Short")
    print(RF_Long_Short, RF_Long, RF_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)
RFres_df = pd.concat(RFres, ignore_index=True)
RFres_df.to_csv('RFResult_Window_Company_Up.csv', index=False)

RFres = []
while enddate <= pd.to_datetime('2018-11'):
    res = RandomForest.RFTrainWithWindowInd(conbine_df, startdate, enddate)
    RFres.append(res)
    print(res)
    RF_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_top = len(res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_bottom = len(res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_Long_Short = (RF_top_10_percent_ret_sum - RF_bottom_10_percent_ret_sum)/(len_RF_top + len_RF_bottom)
    RF_Long = RF_top_10_percent_ret_sum/len_RF_top
    RF_Short = RF_bottom_10_percent_ret_sum/len_RF_bottom
    print(startdate, enddate)
    print("RF Long-Short, Long, Short")
    print(RF_Long_Short, RF_Long, RF_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)
RFres_df = pd.concat(RFres, ignore_index=True)
RFres_df.to_csv('RFResult_Window_Company_Down.csv', index=False)

# Window Share
# Mamba

conbine_df = pd.concat(firmtimeseries, ignore_index=True)

conbine_df["Mamba"] = np.nan
conbine_df["LSTM"] = np.nan
conbine_df["RandomForest"] = np.nan
startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months=11)
Mambares = []

while enddate <= pd.to_datetime('2008-11'):
    res = MambaCall.MambaCallFuncWindowShare(conbine_df, startdate, enddate, 12)
    Mambares.append(res)

    Mamba_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_top = len(res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_bottom = len(res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
    Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
    Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom
    print(startdate, enddate)
    print("Mamba Long-Short, Long, Short")
    print(Mamba_Long_Short, Mamba_Long, Mamba_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

Mambares_df = pd.concat(Mambares, ignore_index=True)
Mambares_df.to_csv('MambaResult_Window_Share_Up.csv', index=False)

Mambares = []
while enddate <= pd.to_datetime('2018-11'):
    res = MambaCall.MambaCallFuncWindowShare(conbine_df, startdate, enddate, 12)
    Mambares.append(res)

    Mamba_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_top = len(res.nlargest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'].sum()
    len_Mamba_bottom = len(res.nsmallest(int(len(res) * 0.1), 'Mamba')['ret'])
    Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
    Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
    Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom
    print(startdate, enddate)
    print("Mamba Long-Short, Long, Short")
    print(Mamba_Long_Short, Mamba_Long, Mamba_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)
Mambares_df = pd.concat(Mambares, ignore_index=True)
Mambares_df.to_csv('MambaResult_Window_Share_Down.csv', index=False)

# LSTM
startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months = 11)
hidden_size = 256
num_layers = 2
learning_rate = 0.0001
num_epochs = 200
LSTMres = []

while enddate <= pd.to_datetime('2008-11'):
    res = LSTMModel.LSTMTrainWithWindowShare(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Share_Up.csv', index=False)

while enddate <= pd.to_datetime('2018-11'):
    res = LSTMModel.LSTMTrainWithWindowShare(conbine_df, hidden_size, num_layers, learning_rate, num_epochs,startdate, enddate)
    LSTMres.append(res)
    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult_Window_Share_Down.csv', index=False)

# RandomForest
startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months=11)

RFres = []
while enddate <= pd.to_datetime('2008-11'):
    res = RandomForest.RFTrainWithWindowShare(conbine_df, startdate, enddate)
    RFres.append(res)
    RF_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_top = len(res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_bottom = len(res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_Long_Short = (RF_top_10_percent_ret_sum - RF_bottom_10_percent_ret_sum)/(len_RF_top + len_RF_bottom)
    RF_Long = RF_top_10_percent_ret_sum/len_RF_top
    RF_Short = RF_bottom_10_percent_ret_sum/len_RF_bottom
    print(startdate, enddate)
    print("RF Long-Short, Long, Short")
    print(RF_Long_Short, RF_Long, RF_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)
    

RFres_df = pd.concat(RFres, ignore_index=True)
RFres_df.to_csv('RFResult_Window_Share_Up.csv', index=False)

while enddate <= pd.to_datetime('2018-11'):
    res = RandomForest.RFTrainWithWindowShare(conbine_df, startdate, enddate)
    RFres.append(res)
    RF_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_top = len(res.nlargest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'].sum()
    len_RF_bottom = len(res.nsmallest(int(len(res) * 0.1), 'RandomForest')['ret'])
    RF_Long_Short = (RF_top_10_percent_ret_sum - RF_bottom_10_percent_ret_sum)/(len_RF_top + len_RF_bottom)
    RF_Long = RF_top_10_percent_ret_sum/len_RF_top
    RF_Short = RF_bottom_10_percent_ret_sum/len_RF_bottom
    print(startdate, enddate)
    print("RF Long-Short, Long, Short")
    print(RF_Long_Short, RF_Long, RF_Short)
    
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

RFres_df = pd.concat(RFres, ignore_index=True)
RFres_df.to_csv('RFResult_Window_Share_Down.csv', index=False)


startdate = pd.to_datetime('1997-01')
enddate = startdate + pd.DateOffset(months=5)
hidden_size = 50
num_layers = 2
learning_rate = 0.01
num_epochs = 200
LSTMres = []
while enddate <= pd.to_datetime('2008-11'):
    res = LSTMModel.LSTMApply(conbine_df, hidden_size, num_layers, learning_rate, num_epochs, startdate, enddate)
    LSTMres.append(res)

    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom

    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult3up.csv', index=False)

LSTMres = []
while enddate <= pd.to_datetime('2018-11'):
    res = LSTMModel.LSTMApply(conbine_df, hidden_size, num_layers, learning_rate, num_epochs, startdate, enddate)
    LSTMres.append(res)

    LSTM_top_10_percent_ret_sum = res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_top = len(res.nlargest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_bottom_10_percent_ret_sum = res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'].sum()
    len_LSTM_bottom = len(res.nsmallest(int(len(res) * 0.1), 'LSTM')['ret'])
    LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
    LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
    LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom

    print(startdate, enddate)
    print("LSTM Long-Short, Long, Short")
    print(LSTM_Long_Short, LSTM_Long, LSTM_Short)
    startdate = startdate + pd.DateOffset(months=1)
    enddate = enddate + pd.DateOffset(months=1)

LSTMres_df = pd.concat(LSTMres, ignore_index=True)
LSTMres_df.to_csv('LSTMResult3down.csv', index=False)



# Individual Company
# Mamba
MambaCall.args.n_test = round(len(firmtimeseries[0])*0.4)
MambaCall.MambaCallFunc(firmtimeseries[0])

predictresult = []
i = 0
for df in firmtimeseries:
    if i == 50:
        break
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult.append(newdata)
    i = i + 1


predictresult0_499 = []
for i in range(0, 500):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult0_499.append(newdata)
    
combined_df = pd.concat(predictresult0_499, ignore_index=True)
combined_df.to_csv('predictresult0_499.csv', index=False)



predictresult500_999 = []
for i in range(500, 1000):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult500_999.append(newdata)

combined_df = pd.concat(predictresult500_999, ignore_index=True)
combined_df.to_csv('predictresult500_999.csv', index=False)



predictresult1000_1499 = []
for i in range(1000, 1500):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult1000_1499.append(newdata)

combined_df = pd.concat(predictresult1000_1499, ignore_index=True)
combined_df.to_csv('predictresult1000_1499.csv', index=False) 



predictresult1500_1999 = []
for i in range(1500, 2000):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult1500_1999.append(newdata)

combined_df = pd.concat(predictresult1500_1999, ignore_index=True)
combined_df.to_csv('predictresult1500_1999.csv', index=False)



predictresult2000_2499 = []
for i in range(2000, 2500):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult2000_2499.append(newdata)

combined_df = pd.concat(predictresult2000_2499, ignore_index=True)
combined_df.to_csv('predictresult2000_2499.csv', index=False)

result = StrategyConstruct.StategyConstructionFunc(predictresult2000_2499)
print(result)



predictresult2500_2999 = []
for i in range(2500, 3000):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult2500_2999.append(newdata)

combined_df = pd.concat(predictresult2500_2999, ignore_index=True)
combined_df.to_csv('predictresult2500_2999.csv', index=False)

result = StrategyConstruct.StategyConstructionFunc(predictresult2500_2999)
print(result)



predictresult3000_3500 = []
for i in range(3000, len(firmtimeseries)):
    df = firmtimeseries[i]
    if len(df) < 12:
        continue
    MambaCall.args.n_test = round(len(df)*0.4)
    newdata = MambaCall.MambaCallFunc(df)
    predictresult3000_3500.append(newdata)

combined_df = pd.concat(predictresult3000_3500, ignore_index=True)
combined_df.to_csv('predictresult3000_3500.csv', index=False)

result = StrategyConstruct.StategyConstructionFunc(predictresult3000_3500)
print(result)



predictresult0_499 = pd.read_csv('predictresult0_499.csv')
predictresult500_999 = pd.read_csv('predictresult500_999.csv')
predictresult1000_1499 = pd.read_csv('predictresult1000_1499.csv')
predictresult1500_1999 = pd.read_csv('predictresult1500_1999.csv')
predictresult2000_2499 = pd.read_csv('predictresult2000_2499.csv')
predictresult2500_2999 = pd.read_csv('predictresult2500_2999.csv')
predictresult3000_3500 = pd.read_csv('predictresult3000_3500.csv')


# Results from Mamba for all companies are combined into one DataFrame and saved as a CSV file.
combined_df = pd.concat([predictresult0_499, predictresult500_999, 
                         predictresult1000_1499, predictresult1500_1999, 
                         predictresult2000_2499, predictresult2500_2999, 
                         predictresult3000_3500], ignore_index=True)

combined_df.to_csv('MambaResult_Company.csv', index=False)



# LSTM

# Hyperparameters
input_size = 96
hidden_size = 50
num_layers = 2
output_size = 1

combined_df = pd.concat(firmtimeseries, ignore_index=True)
combined_df["LSTM"] = np.nan
grouped = combined_df.groupby('stock')
dflist = [group.reset_index(drop=True) for _, group in grouped]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

model = LSTMModel(input_size, hidden_size, num_layers, output_size).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

batch_size = 32

LSTMres = []
for i in range(0, len(dflist)):
    df = dflist[i]
    df.fillna(0, inplace=True)
    #print(df)
    if len(df) < 12:
        continue
    trainX = df.iloc[:round(len(df) * 0.6), :96].values
    trainy = df['ret'].values.astype(float)
    testX = df.iloc[round(len(df) * 0.6):, :96].values
    trainX = torch.from_numpy(trainX).float().unsqueeze(0).to(device)
    trainy = torch.from_numpy(trainy).float().unsqueeze(0).to(device)
    testX = torch.from_numpy(testX).float().unsqueeze(0).to(device)

    for e in range(200):
        model.train()
        z = model(trainX)
        loss = criterion(z, trainy)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    train_mat = model(trainX)
    test_mat = model(testX)
    train_yhat = train_mat.detach().cpu().numpy().flatten()
    test_yhat = test_mat.detach().cpu().numpy().flatten()
    pred_y = list(train_yhat) + list(test_yhat)
    df['LSTM'] = pd.Series(pred_y, index=df.index)
    print(pred_y)
    LSTMres.append(df)

   # Clear gradients for the next iteration
    model.zero_grad()

    # Reinitialize the model for the next iteration
    model = LSTMModel(input_size, hidden_size, num_layers, output_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

combined_df = pd.concat(LSTMres, ignore_index=True)
combined_df.to_csv('LSTMResult_Company.csv', index=False)



# RandomForest
conbined_df = pd.concat(firmtimeseries, ignore_index=True)
conbined_df["RandomForest"] = np.nan
grouped = combined_df.groupby('stock')
dflist = [group.reset_index(drop=True) for _, group in grouped]
RFres = []
for df in dflist:
    if len(df) < 12:
        continue
    df.fillna(0, inplace=True)
    RForest = RandomForest.RFTrain(df)
    print(RForest)
    df['RandomForest'] = RForest
    RFres.append(df)

combined_df = pd.concat(RFres, ignore_index=True)
combined_df.to_csv('RFResult_Company.csv', index=False)
print(combined_df)



combined_df = pd.read_csv('predictresult_Mamba_LSTM_RF.csv')
grouped = combined_df.groupby('stock')
dflist = [group.reset_index(drop=True) for _, group in grouped]
strategyret_df = StrategyConstruct.StategyConstructionFunc(dflist)
print(strategyret_df)
print("Mamba Long-Short t, p")
t,p = StrategyCheck.nwttest_1samp(strategyret_df['Mamba_Long_Short'], 0)
print(t, p)
print("LSTM Long-Short t, p")
t, p = StrategyCheck.nwttest_1samp(strategyret_df['LSTM_Long_Short'], 0)
print(t, p)
print("RandomForest Long-Short t, p")
t, p = StrategyCheck.nwttest_1samp(strategyret_df['RandomForest_Long_Short'], 0)
print(t, p)
riskfree_df = pd.DataFrame(riskfree[0]).reset_index(drop=True)
riskfree_df.columns = ['date', 'riskfree']
print(riskfree_df)
riskfree_df['date'] = pd.to_datetime(riskfree_df['date']) 
strategyret_df['date'] = pd.to_datetime(strategyret_df['date']) 
strategyret_df = strategyret_df.merge(riskfree_df, on='date', how='left')
print(strategyret_df)
strategyret_df.to_csv('result_Mamba_LSTM_RandomForest.csv', index=False)
