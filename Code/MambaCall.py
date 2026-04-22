import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from Mamba import Mamba, MambaConfig
import argparse
from sklearn import preprocessing

def SetArgs(use_cuda = False, 
            seed = 1, 
            epochs = 100, 
            lr = 0.001, 
            wd = 1e-5, 
            hidden = 128, 
            layer = 2, 
            n_test = 36, 
            ts_code = '601988'):
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-cuda', default = use_cuda,
                        help='CUDA training.')
    parser.add_argument('--seed', type=int, default = seed, help='Random seed.')
    parser.add_argument('--epochs', type=int, default = epochs,
                        help='Number of epochs to train.')
    parser.add_argument('--lr', type=float, default = lr,
                        help='Learning rate.')
    parser.add_argument('--wd', type=float, default = wd,
                        help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--hidden', type=int, default = hidden,
                        help='Dimension of representations')
    parser.add_argument('--layer', type=int, default = layer,
                        help='Num of layers')
    parser.add_argument('--n-test', type=int, default = n_test,
                        help='Size of test set')
    parser.add_argument('--ts-code', type=str, default = ts_code,
                        help='Stock code')                    

    args = parser.parse_args()
    args.cuda = args.use_cuda and torch.cuda.is_available()

    return args

args = SetArgs()

def evaluation_metric(y_test,y_hat):
    MSE = mean_squared_error(y_test, y_hat)
    RMSE = MSE**0.5
    MAE = mean_absolute_error(y_test,y_hat)
    non_zero_indices = y_test != 0
    y_test_non_zero = y_test[non_zero_indices]
    y_hat_non_zero = y_hat[non_zero_indices]
    MAPE = np.mean(np.abs((y_test_non_zero - y_hat_non_zero) / y_test_non_zero))
    R2 = r2_score(y_test,y_hat)
    print('%.4f %.4f %.4f %.4f %.4f' % (MSE,RMSE,MAE,MAPE,R2))

def set_seed(seed,cuda):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)

def dateinf(series, n_test):
    lt = len(series)
    print('Training start',series[0])
    print('Training end',series[lt-n_test-1])
    print('Testing start',series[lt-n_test])
    print('Testing end',series[lt-1])

set_seed(args.seed,args.cuda)

class Net(nn.Module):
    def __init__(self,in_dim,out_dim):
        super().__init__()
        self.config = MambaConfig(d_model=args.hidden, n_layers=args.layer)
        self.mamba = nn.Sequential(
            nn.Linear(in_dim,args.hidden),
            Mamba(self.config),
            nn.Linear(args.hidden,out_dim),
            nn.Tanh()
        )
    
    def forward(self,x):
        x = self.mamba(x)
        return x.flatten()

def PredictWithData(trainX, trainy, testX):

    trainX = np.nan_to_num(trainX, nan=0.0)
    testX = np.nan_to_num(testX, nan=0.0)

    print(args.n_test)

    clf = Net(len(trainX[0]),1)
    opt = torch.optim.Adam(clf.parameters(),lr=args.lr,weight_decay=args.wd)
    xt = torch.from_numpy(trainX).float().unsqueeze(0)
    xv = torch.from_numpy(testX).float().unsqueeze(0)
    yt = torch.from_numpy(trainy).float()
    if args.cuda:
        clf = clf.cuda()
        xt = xt.cuda()
        xv = xv.cuda()
        yt = yt.cuda()
    
    for e in range(args.epochs):
        clf.train()
        z = clf(xt)
        loss = F.mse_loss(z,yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        #if e%10 == 0 and e!=0:
            #print('Epoch %d | Lossp: %.4f' % (e, loss.item()))
    '''
    params = {name: param.detach().cpu().numpy() for name, param in clf.named_parameters()}
    print("params")
    print(params)
    '''
    clf.eval()
    train_mat = clf(xt)
    test_mat = clf(xv)
    if args.cuda: 
        train_mat = train_mat.cpu()
        test_mat = test_mat.cpu()

    train_yhat = train_mat.detach().numpy().flatten()
    test_yhat = test_mat.detach().numpy().flatten()
    return train_yhat, test_yhat

def PredictWithWindow(DataList, window_size, enddate):
    clf = Net(96,1)
    opt = torch.optim.Adam(clf.parameters(),lr=args.lr,weight_decay=args.wd)
    '''
    for i in range(len(DataList)):
        df = DataList[i]
        if len(df) <= 1:
            continue
        df.fillna(0, inplace=True)
        #print(df)
        trainX = df.iloc[:-1,:96].values
        trainy = df['ret'][:-1].values.astype(float)
        xt = torch.from_numpy(trainX).float().unsqueeze(0)
        yt = torch.from_numpy(trainy).float()
        if args.cuda:
            clf = clf.cuda()
            xt = xt.cuda()
            yt = yt.cuda()
        for e in range(args.epochs):
            clf.train()
            z = clf(xt)
            loss = F.mse_loss(z,yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        opt.zero_grad()
    '''
    '''
    X_sequences = []
    y_sequences = []
    for i in range(len(DataList)):
        df = DataList[i]
        if len(df) <= window_size-1:
            continue
        df.fillna(0, inplace=True)
        X = df.iloc[:-1,:96].values
        y = df['ret'].values.astype(float)
        X_sequences.append(X[0:window_size-1])
        y_sequences.append(y[window_size-2])
    
    X_sequences = torch.tensor(X_sequences).float()
    y_sequences = torch.tensor(y_sequences).float()
    if args.cuda:
        clf = clf.cuda()
        X_sequences = X_sequences.cuda()
        y_sequences = y_sequences.cuda()
    for e in range(args.epochs):
        clf.train()
        z = clf(X_sequences)[-1]
        r = z.cpu().detach().numpy().flatten()

        loss = F.mse_loss(z,y_sequences)
        opt.zero_grad()
        loss.backward()
        opt.step()
        #if e%10 == 0 and e!=0:
            #print('Epoch %d | Lossp: %.4f' % (e, loss.item()))
    '''

    '''
    results = []
    for df in DataList:
        if df['date'].iloc[-1] != enddate:
            continue
        # if len(df) <= window_size:
        #     continue
        df.fillna(0, inplace=True)
        clf.eval()
        X = df.iloc[:,:96].values
        X = torch.from_numpy(X).float().unsqueeze(0)
        if args.cuda:
            clf = clf.cuda()
            X = X.cuda()
        yhat = clf(X)
        if args.cuda:
            yhat = yhat.cpu()
        yhat = yhat.detach().numpy().flatten()
        #print(len(yhat))
        df.at[df.index[-1], 'Mamba'] = yhat[-1]
        add = pd.DataFrame([df.iloc[-1,:]])
        results.append(add)
    '''
    
    results = []
    for i in range(len(DataList)):
        #print(i)
        clf = Net(96,1)
        opt = torch.optim.Adam(clf.parameters(),lr=args.lr,weight_decay=args.wd)
        df = DataList[i]
        if len(df) <= 1:
            continue
        if df['date'].iloc[-1] != enddate:
            continue
        df.fillna(0, inplace=True)
        #print(df)
        trainX = df.iloc[:-1,:96].values
        trainy = df['ret'][:-1].values.astype(float)
        xt = torch.from_numpy(trainX).float().unsqueeze(0)
        yt = torch.from_numpy(trainy).float()
        if args.cuda:
            clf = clf.cuda()
            xt = xt.cuda()
            yt = yt.cuda()
        for e in range(args.epochs):
            clf.train()
            z = clf(xt)
            loss = F.mse_loss(z,yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            # if e%10 == 0 and e!=0:
            #     print('Epoch %d | Lossp: %.4f' % (e, loss.item()))
        clf.eval()
        X = df.iloc[:,:96].values
        X = torch.from_numpy(X).float().unsqueeze(0)
        if args.cuda:
            clf = clf.cuda()
            X = X.cuda()
        yhat = clf(X)
        if args.cuda:
            yhat = yhat.cpu()
        yhat = yhat.detach().numpy().flatten()
        df.at[df.index[-1], 'Mamba'] = yhat[-1]
        add = pd.DataFrame([df.iloc[-1,:]])
        results.append(add)
        #print(yhat[-1])
        

    print('results')
    results = pd.concat(results, ignore_index=True)
    print(results)
    return results
    




    






def MambaCallFunc(data):
    newdata = data.copy()
    #data['date'] = pd.to_datetime(data['date'], format='%Y%m')
    ret = data['ret'].values.astype(float)
    data.drop(columns=['ret'],inplace=True)
    dat = data.iloc[:,:-2].values
    data1 = ret[-args.n_test:]
    trainX, testX = dat[:-args.n_test, :], dat[-args.n_test:, :]
    trainy = ret[:-args.n_test]

    '''
    print("trainX\n")
    print(trainX.shape)
    print("trainy\n")
    print(trainy.shape)
    print("testX\n")
    print(testX.shape)
    '''
    train_predictions, test_predictions = PredictWithData(trainX, trainy, testX)
    time = data['date'][-args.n_test:]
    test_finalpredicted_stock_price = []
    for i in range(args.n_test):
        test_finalpredicted_stock_price.append(test_predictions[i])
        
    dateinf(data['date'],args.n_test)
    print('MSE RMSE MAE R2')
    evaluation_metric(data1, test_predictions)

    final_predictions = list(train_predictions) + list(test_predictions)
    newdata['Mamba'] = pd.Series(final_predictions, index=newdata.index)

    '''
    plt.figure(figsize=(10, 6))
    plt.plot(time, data1, label='Stock Price')
    plt.plot(time, test_finalpredicted_stock_price, label='Predicted Stock Price')
    plt.title('Stock Price Prediction')
    plt.xlabel('Time', fontsize=12, verticalalignment='top')
    plt.ylabel('Close', fontsize=14, horizontalalignment='center')
    plt.legend()
    plt.show()
    '''
    return newdata


def MambaCallFuncWindow(data, startdate, enddate, windowsize):
    data['date'] = pd.to_datetime(data['date'])
    newdata = data[(data['date'] >= startdate) & (data['date'] <= enddate)]
    newdata.reset_index(drop=True, inplace=True)
    newdata = newdata.fillna(0)
    columns_to_normalize = newdata.columns[:96]
    newdata[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
    newdata.reset_index(drop=True, inplace=True)
    #print(newdata)
    grouped = newdata.groupby('stock')
    dflist = [group.reset_index(drop=True) for _, group in grouped]
    
    results = PredictWithWindow(dflist, windowsize, enddate)
    print('MSE RMSE MAE MAPE R2')
    evaluation_metric(results['ret'], results['Mamba'])
    
    return results

    
    
def MambaCallFuncWindowShare(data, startdate, enddate, windowsize):
    data['date'] = pd.to_datetime(data['date'])
    newdata = data[(data['date'] >= startdate) & (data['date'] <= enddate)]
    newdata.reset_index(drop=True, inplace=True)
    newdata = newdata.fillna(0)
    columns_to_normalize = newdata.columns[:96]
    newdata[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
    newdata.reset_index(drop=True, inplace=True)
    #print(newdata)
    grouped = newdata.groupby('stock')
    dflist = [group.reset_index(drop=True) for _, group in grouped]
    
    results = PredictWithWindowShare(dflist, windowsize, enddate)
    print('results')
    results = pd.concat(results, ignore_index=True)
    print(results)
    print('MSE RMSE MAE MAPE R2')
    evaluation_metric(results['ret'], results['Mamba'])
    
    return results

def PredictWithWindowShare(DataList, window_size, enddate):
    clf = Net(95,1)
    opt = torch.optim.Adam(clf.parameters(),lr=args.lr,weight_decay=args.wd)
    X_sequences = []
    y_sequences = []
    for i in range(len(DataList)):
        df = DataList[i]
        if len(df) <= window_size-1:
            continue
        df.fillna(0, inplace=True)
        X = df.iloc[:-1,1:96].values
        y = df['ret'].values.astype(float)
        X_sequences.append(X[0:window_size-1])
        #y_sequences.append(y[window_size-2])
        y_sequences.append(y[0:window_size-1])
        
    y_sequences2 = torch.tensor(y_sequences).float().flatten()
    X_sequences = torch.tensor(X_sequences).float()
    y_sequences = torch.tensor(y_sequences).float()
    
    if args.cuda:
        clf = clf.cuda()
        X_sequences = X_sequences.cuda()
        y_sequences = y_sequences.cuda()
        y_sequences2 = y_sequences2.cuda()
    for e in range(args.epochs):
        clf.train()
        #z = clf(X_sequences)[-1]
        z = clf(X_sequences)
        loss = F.mse_loss(z,y_sequences2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        #if e%10 == 0 and e!=0:
            #print('Epoch %d | Lossp: %.4f' % (e, loss.item()))
    results = []
    for df in DataList:
        if df['date'].iloc[-1] != enddate:
            continue
        # if len(df) <= window_size:
        #     continue
        df.fillna(0, inplace=True)
        clf.eval()
        X = df.iloc[:,1:96].values
        X = torch.from_numpy(X).float().unsqueeze(0)
        if args.cuda:
            clf = clf.cuda()
            X = X.cuda()
        yhat = clf(X)
        if args.cuda:
            yhat = yhat.cpu()
        yhat = yhat.detach().numpy().flatten()
        df.at[df.index[-1], 'Mamba'] = yhat[-1]
        #print(yhat[-1])
        add = pd.DataFrame([df.iloc[-1,:]])
        results.append(add)
    return results