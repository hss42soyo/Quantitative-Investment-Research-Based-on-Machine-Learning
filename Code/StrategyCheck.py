# -*- coding:utf-8 -*-
'''
@description:
NW-test
'''

import numpy as np
from collections import namedtuple
from scipy.stats import distributions
import pandas as pd
import statsmodels.formula.api as smf


def _ttest_finish(df, t):
    prob = distributions.t.sf(np.abs(t), df) * 2  # use np.abs to get upper tail
    if t.ndim == 0:
        t = t[()]
    return t, prob

NWt_1sampleResult = namedtuple('NWT_1sampResult', ('statistic', 'pvalue'))
def nwttest_1samp(a, popmean, axis=0,L=1):
    a = np.array(a)
    N = len(a)
    df = N-1
    e = a - np.mean(a)
    residuals = np.sum(e**2)
    Q = 0
    for i in range(L):
        w_l = 1 - (i+1)/(1+L)
        for j in range(1,N):
            Q += w_l*e[j]*e[j-(i+1)]
    S = residuals + 2*Q
    nw_var = S/N
    d = np.mean(a,axis) - popmean
    nw_sd = np.sqrt(nw_var / float(df))
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.divide(d, nw_sd)
    t,prob = _ttest_finish(df,t)

    return NWt_1sampleResult(t,prob)

def check(data, window, name):
    RF = pd.read_csv('E:/MyEssay/Data/RF.csv')
    rf = RF.iloc[window:, 1:]
    #print(rf)

    FF5 = pd.read_csv('E:/MyEssay/Data/ff5.csv')
    ff5 = FF5.iloc[window:-1, 1:]

    checkresult = pd.DataFrame(columns=['name', 'mean', 'STD', 'sharpe', 't', 'p','ff5alpha','ff5t'])


    checkdata = data[[name]]
    #print(checkdata.mean().tolist()[0])
    mean = checkdata.mean().tolist()[0] * 12- rf.mean().tolist()[0] * 12 / 100
    STD = checkdata.std().tolist()[0] * np.sqrt(12)
    sharpe = mean / STD
    t_test = nwttest_1samp(checkdata, 0, L=1)
    t = t_test.statistic
    p = t_test.pvalue
    Y = []
    for i in range(len(checkdata)):
        Y.append(checkdata.iloc[i, 0] - rf.iloc[i, 0] / 100)
    Y = pd.DataFrame(Y)
    dataset = pd.concat([ff5.reset_index(drop=True), Y.reset_index(drop=True)], axis=1)
    dataset.columns = list(ff5.columns) + ['Y']

    #formula = 'Y ~ ' + ' + '.join(ff5.columns) + ' + 1'
    #reg = smf.ols(formula, data=dataset).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    reg = smf.ols('Y ~ 1 + RiskPremium1 + SMB1 + HML1 + RMW1 + CMA1', data=dataset).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    ff5alpha = reg.params[0]
    ff5t = reg.tvalues[0]
    checkresult = pd.DataFrame([{'name': name, 'mean': mean, 'STD': STD, 'sharpe': sharpe, 't': t, 
                         'p': p, 'ff5alpha': ff5alpha, 'ff5t': ff5t}])
    return checkresult

def checkwithcost(data, window, name, cost):
    RF = pd.read_csv('E:/MyEssay/Data/RF.csv')
    rf = RF.iloc[window:, 1:]
    #print(rf)

    FF5 = pd.read_csv('E:/MyEssay/Data/ff5.csv')
    ff5 = FF5.iloc[window:-1, 1:]

    checkresult = pd.DataFrame(columns=['name', 'mean', 'STD', 'sharpe', 't', 'p','ff5alpha','ff5t'])

    checkdata = data[[name]] - 2 * cost
    mean = checkdata.mean().tolist()[0] * 12- rf.mean().tolist()[0] * 12 / 100
    STD = checkdata.std().tolist()[0] * np.sqrt(12)
    sharpe = mean / STD
    t_test = nwttest_1samp(checkdata, 0, L=1)
    t = t_test.statistic
    p = t_test.pvalue
    Y = []
    for i in range(len(checkdata)):
        Y.append(checkdata.iloc[i, 0] - rf.iloc[i, 0] / 100)
    Y = pd.DataFrame(Y)
    dataset = pd.concat([ff5.reset_index(drop=True), Y.reset_index(drop=True)], axis=1)
    dataset.columns = list(ff5.columns) + ['Y']

    #formula = 'Y ~ ' + ' + '.join(ff5.columns) + ' + 1'
    #reg = smf.ols(formula, data=dataset).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    reg = smf.ols('Y ~ 1 + RiskPremium1 + SMB1 + HML1 + RMW1 + CMA1', data=dataset).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    ff5alpha = reg.params[0]
    ff5t = reg.tvalues[0]
    checkresult = pd.DataFrame([{'name': name, 'mean': mean, 'STD': STD, 'sharpe': sharpe, 't': t, 
                         'p': p, 'ff5alpha': ff5alpha, 'ff5t': ff5t}])
    return checkresult


def check2(data, window, name):
    RF = pd.read_csv('E:/MyEssay/Data/RF.csv')
    rf = RF.iloc[window:, 1:]
    rf2 =RF.iloc[window:, :]
    rf2.rename(columns={'Unnamed: 0': 'date'}, inplace=True)
    #print(rf2)
    rf2['date'] = pd.to_datetime(rf2['date'])
    #print(rf)

    FF5 = pd.read_csv('E:/MyEssay/Data3/ff5.csv')
    ff5 = FF5.loc[FF5['Portfolios'] == 1]
    ff5 = ff5.loc[ff5['MarkettypeID'] == 'P9701']
    ff5 = ff5.drop(columns=['Portfolios'])
    ff5 = ff5.rename(columns={'TradingDate': 'date'})
    ff5 = ff5.iloc[:,1:]
    ff5['date'] = pd.to_datetime(ff5['date'])
    data['date'] = pd.to_datetime(data['date'])
    ff5 = ff5[ff5['date'].isin(data['date'])]
    ff5.reset_index(drop=True, inplace=True)

    checkresult = pd.DataFrame(columns=['name', 'mean', 'STD', 'sharpe', 't', 'p','ff5alpha','ff5t'])


    checkdata = data[[name]]
    print(checkdata.mean().tolist()[0])
    print(checkdata.mean().tolist()[0]*250)
    print(rf.mean().tolist()[0] * 12 / 100)
    mean = checkdata.mean().tolist()[0] * 360- rf.mean().tolist()[0] * 12 / 100
    STD = checkdata.std().tolist()[0] * np.sqrt(360)
    sharpe = mean / STD
    t_test = nwttest_1samp(checkdata, 0, L=1)
    t = t_test.statistic
    p = t_test.pvalue
    Y = []

    for i in range(len(checkdata)):
        current_date = pd.to_datetime(data.iloc[i]['date'])
        pre_month_date = current_date - pd.DateOffset(months=1)
        rf_filtered = rf2[(rf2['date'] <= current_date) & (rf2['date'] > pre_month_date)]
        if not rf_filtered.empty:
            rf_use = rf_filtered.iloc[0, 1]  # 假设 rf2 的第 0 列是需要的值
        else:
            rf_use = None
        Y.append(checkdata.iloc[i, 0] - rf_use / 2100)
    Y = pd.DataFrame(Y)
    dataset = pd.concat([ff5.reset_index(drop=True), Y.reset_index(drop=True)], axis=1)
    dataset.columns = list(ff5.columns) + ['Y']

    #formula = 'Y ~ ' + ' + '.join(ff5.columns) + ' + 1'
    #reg = smf.ols(formula, data=dataset).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    reg = smf.ols('Y ~ 1 + RiskPremium1 + SMB1 + HML1 + RMW1 + CMA1', data=dataset).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    ff5alpha = reg.params[0]
    ff5t = reg.tvalues[0]
    checkresult = pd.DataFrame([{'name': name, 'mean': mean, 'STD': STD, 'sharpe': sharpe, 't': t, 
                         'p': p, 'ff5alpha': ff5alpha, 'ff5t': ff5t}])
    return checkresult

