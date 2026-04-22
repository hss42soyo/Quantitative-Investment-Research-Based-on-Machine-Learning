import glob,os
import pandas as pd 
import warnings

warnings.filterwarnings("ignore")

def DataProcessing(datapath):
    # Read all the files in the folder3
    path = datapath
    file = glob.glob(os.path.join(path, '*.csv'))
    # Create an empty list to store the data
    data = []
    # Loop through all the files
    for i in range(len(file)):
        # Read the data from the file
        data.append(pd.read_csv(file[i]))

    # Read ret from Data\final_return.csv
    ret = pd.read_csv('E:/MyEssay/Data/final_return.csv')
    #ret = pd.read_csv('./Data/final_return.csv')

    # Read the risk-free rate from Data\RF.csv
    rf = pd.read_csv('E:/MyEssay/Data/RF.csv')
    #rf = pd.read_csv('./Data/RF.csv')
    # Extract the risk-free rate for 3, 12, 24, and 36 months 
    rf3=rf.iloc[3:-1,:] 
    rf12=rf.iloc[12:-1,:] 
    rf24=rf.iloc[24:-1,:] 
    rf36=rf.iloc[36:-1,:] 
    riskfree = [rf3, rf12, rf24, rf36]

    # Set factors' names
    factor=[]
    # Extract the factors' names from the file names
    for i in range(len(file)):
        factor.append(file[i][25:-4])
    factor.append('stock')

    timeseries=[] 
    for i in range(len(ret.columns)-1):
        # Extract the factors' values for each stock
        kl = pd.concat([data[j].iloc[:, i + 1] for j in range(len(file))], axis=1)
        kl['stock'] = ret.iloc[:, 0]
        kl.columns = factor
        kl = kl.iloc[:-2, :]
        # Extract the date
        kl['date'] = ret.columns[i + 1]
        timeseries.append(kl) 
    # Add the return to the factors' values and remove the missing values of the return
    for i in range(len(timeseries)): 
        timeseries[i]['ret']=ret.iloc[:,i+1] 
        timeseries[i]['ret']=timeseries[i]['ret'].fillna('null') 
        timeseries[i]=timeseries[i][~timeseries[i]['ret'].isin(['null'])] 
    return riskfree,timeseries,factor

def FirmTimeSeries(data):
    # Combine all the data into one
    combined_timeseries = pd.concat(data, ignore_index=True)
    # Reset
    combined_timeseries.reset_index(drop=True, inplace=True)
    # Group by stock
    grouped = combined_timeseries.groupby('stock')
    # Create a list to store the data for each stock
    firmtimeseries = [group.reset_index(drop=True) for _, group in grouped]
    return firmtimeseries

# Example
# path = 'E:/MyEssay/Data/factor'
# riskfree,timeseries,factor = DataProcessing(path)
# print(riskfree[0].head())
# print(timeseries[0].head())
# print(factor)

# firmtimeseries = FirmTimeSeries(timeseries)
# print(firmtimeseries[1000].head())
# print(len(firmtimeseries))


