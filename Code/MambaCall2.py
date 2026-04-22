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

parser = argparse.ArgumentParser()
parser.add_argument('--use-cuda', default=True,
                    help='CUDA training.')
parser.add_argument('--seed', type=int, default=1, help='Random seed.')
parser.add_argument('--epochs', type=int, default=200,
                    help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.001,
                    help='Learning rate.')
parser.add_argument('--wd', type=float, default=1e-5,
                    help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden', type=int, default=16,
                    help='Dimension of representations')
parser.add_argument('--layer', type=int, default=2,
                    help='Num of layers')
parser.add_argument('--n-test', type=int, default=300,
                    help='Size of test set')
parser.add_argument('--ts-code', type=str, default='601988',
                    help='Stock code')                    

args = parser.parse_args()
args.cuda = args.use_cuda and torch.cuda.is_available()

def evaluation_metric(y_test,y_hat):
    MSE = mean_squared_error(y_test, y_hat)
    RMSE = MSE**0.5
    MAE = mean_absolute_error(y_test,y_hat)
    R2 = r2_score(y_test,y_hat)
    print('%.4f %.4f %.4f %.4f' % (MSE,RMSE,MAE,R2))
    return MSE,RMSE,MAE,R2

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
    clf = Net(10,1)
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
        '''
        if e%10 == 0 and e!=0:
            print('Epoch %d | Lossp: %.4f' % (e, loss.item()))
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


def MambaCallFunc2(data):
    newdata = data.copy()
    newdata = newdata.fillna(0)
    data = data.fillna(0)

    columns_to_normalize = data.columns[4:-1]
    data[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
    data.reset_index(drop=True, inplace=True)

    trainX = data.iloc[:-args.n_test, 4:-1].values
    testX = data.iloc[-args.n_test:, 4:-1].values
    trainy = data.iloc[:-args.n_test, -1].values
    testy = data.iloc[-args.n_test:, -1].values
    train_predictions, test_predictions = PredictWithData(trainX, trainy, testX)
    #print(trainy)
    print('MSE RMSE MAE MAE')
    MSE, RMSE, MAE, R2= evaluation_metric(testy, test_predictions)
    final_predictions = list(train_predictions) + list(test_predictions)
    newdata['Mamba'] = pd.Series(final_predictions, index=newdata.index)
    

    return newdata, MSE, RMSE, MAE, R2
