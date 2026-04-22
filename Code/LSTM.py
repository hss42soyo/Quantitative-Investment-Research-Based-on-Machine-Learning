import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import MambaCall
from sklearn import preprocessing

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of each time step
        out = self.fc(out)
        return out


    def LSTMApply(data, hidden_size, num_layers, learning_rate, num_epochs, startdate, enddate):
        data['date'] = pd.to_datetime(data['date'])
        newdata = data[(data['date'] >= startdate) & (data['date'] <= enddate)]
        newdata = newdata.fillna(0)
        # Normalize the first 96 columns
        columns_to_normalize = newdata.columns[:96]
        newdata[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
        newdata.reset_index(drop=True, inplace=True)
        grouped = newdata.groupby('stock')
        dflist = [group.reset_index(drop=True) for _, group in grouped]

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        clf = LSTMModel(96, hidden_size, num_layers, 1).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(clf.parameters(), lr=learning_rate)


        '''
        for df in dflist:
            if len(df) <=1 :
                continue
            df.fillna(0, inplace=True) 
            X = df.iloc[:-1, :96].values
            y = df['ret'].iloc[:-1].values.astype(float)
            xt = torch.from_numpy(X).float().unsqueeze(0).to(device)
            yt = torch.from_numpy(y).float().to(device)

            for epoch in range(num_epochs):
                clf.train()
                outputs = clf(xt)
                loss = criterion(outputs, yt)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            optimizer.zero_grad()


        results = []
        for df in dflist:
            if df['date'].iloc[-1] != enddate:
                continue
            df.fillna(0, inplace=True)
            X = df.iloc[:,:96].values
            xt = torch.from_numpy(X).float().unsqueeze(0).to(device)
            clf.eval()
            mat = clf(xt)
            if device.type == 'cuda':
                mat = mat.cpu()
            yhat = mat.detach().numpy().flatten()
            df.at[df.index[-1], 'LSTM'] = yhat[-1]
            print(yhat[-1])
            add = pd.DataFrame([df.iloc[-1,:]])
            results.append(add)
        '''
        sequence_length = 5
        X_sequences = []
        y_sequences = []

        for df in dflist:
            if len(df) <= sequence_length:
                continue
            X = df.iloc[:-1, :96].values
            y = df['ret'].values.astype(float)

            X_sequences.append(X[0:sequence_length])
            y_sequences.append(y[sequence_length - 1])

        # Convert to PyTorch tensors
        X_sequences = torch.tensor(X_sequences).float().to(device)
        y_sequences = torch.tensor(y_sequences).float().to(device)

        # Train the model
        batch_size = 32
        for epoch in range(num_epochs):
            for i in range(0, len(X_sequences), batch_size):
                X_batch = X_sequences[i:i + batch_size]
                y_batch = y_sequences[i:i + batch_size]
                clf.train()
                outputs = clf(X_batch)
                loss = criterion(outputs, y_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        results = []
        for df in dflist:
            if df['date'].iloc[-1] != enddate:
                continue
            df.fillna(0, inplace=True)
            X = df.iloc[:,:96].values
            xt = torch.from_numpy(X).float().unsqueeze(0).to(device)
            clf.eval()
            mat = clf(xt)
            if device.type == 'cuda':
                mat = mat.cpu()
            yhat = mat.detach().numpy().flatten()
            df.at[df.index[-1], 'LSTM'] = yhat[-1]
            #print(yhat[-1])
            add = pd.DataFrame([df.iloc[-1,:]])
            results.append(add)  
        results = pd.concat(results, ignore_index=True)
        print(startdate, enddate)
        print(results)
        print('MSE RMSE MAE MAPE R2')
        MambaCall.evaluation_metric(results['ret'], results['LSTM'])
        return results
    
    def LSTMTrain(data, hidden_size, num_layers, learning_rate, num_epochs):
        data['date'] = pd.to_datetime(data['date'])
        newdata = data.fillna(0)
        grouped = newdata.groupby('date')
        dflist = [group.reset_index(drop=True) for _, group in grouped]
        for df in dflist:
            columns_to_normalize = df.columns[:96]
            df[columns_to_normalize] = preprocessing.scale(df[columns_to_normalize])
        
        data2 = pd.concat(dflist, ignore_index=True)
        grouped = data2.groupby('stock')
        dflist = [group.reset_index(drop=True) for _, group in grouped]
        results = []
        for df in dflist:
            if len(df) <=1 :
                continue
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            clf = LSTMModel(96, hidden_size, num_layers, 1).to(device)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(clf.parameters(), lr=learning_rate)
            df.fillna(0, inplace=True) 

            X = df.iloc[:round(len(df)*0.6), :96].values
            y = df['ret'].iloc[:round(len(df)*0.6)].values.astype(float)
            xt = torch.from_numpy(X).float().unsqueeze(0).to(device)
            yt = torch.from_numpy(y).float().to(device)

            for epoch in range(num_epochs):
                clf.train()
                outputs = clf(xt)
                loss = criterion(outputs, yt)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            Xtest = torch.from_numpy(df.iloc[:,:96].values).float().unsqueeze(0).to(device)
            clf.eval()
            mat = clf(Xtest)
            if device.type == 'cuda':
                mat = mat.cpu()
            yhat = mat.detach().numpy().flatten()
            df['LSTM'] = yhat
            results.append(df)





    def LSTMTrainWithWindowInd(data, hidden_size, num_layers, learning_rate, num_epochs, startdate, enddate):
        data['date'] = pd.to_datetime(data['date'])
        newdata = data[(data['date'] >= startdate) & (data['date'] <= enddate)]
        newdata = newdata.fillna(0)
        # Normalize the first 96 columns
        columns_to_normalize = newdata.columns[:96]
        newdata[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
        newdata.reset_index(drop=True, inplace=True)
        grouped = newdata.groupby('stock')
        dflist = [group.reset_index(drop=True) for _, group in grouped]


        results = []
        for df in dflist:
            if len(df) <=11 :
                continue
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            clf = LSTMModel(96, hidden_size, num_layers, 1).to(device)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(clf.parameters(), lr=learning_rate)
            df.fillna(0, inplace=True) 

            X = df.iloc[:-1, :96].values
            y = df['ret'].iloc[:-1].values.astype(float)
            xt = torch.from_numpy(X).float().unsqueeze(0).to(device)
            yt = torch.from_numpy(y).float().to(device)

            for epoch in range(num_epochs):
                clf.train()
                outputs = clf(xt)
                loss = criterion(outputs, yt)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            xt = torch.from_numpy(df.iloc[:,:96].values).float().unsqueeze(0).to(device)
            clf.eval()
            mat = clf(xt)
            if device.type == 'cuda':
                mat = mat.cpu()
            yhat = mat.detach().numpy().flatten()
            df['LSTM'] = yhat
            add = pd.DataFrame([df.iloc[-1,:]])
            results.append(add)

        results = pd.concat(results, ignore_index=True)
        print(startdate, enddate)
        print(results)
        print('MSE RMSE MAE MAPE R2')
        MambaCall.evaluation_metric(results['ret'], results['LSTM'])
        return results
    
    def LSTMTrainWithWindowShare(data, hidden_size, num_layers, learning_rate, num_epochs, startdate, enddate):
        data['date'] = pd.to_datetime(data['date'])
        newdata = data[(data['date'] >= startdate) & (data['date'] <= enddate)]
        newdata = newdata.fillna(0)
        # Normalize the first 96 columns
        columns_to_normalize = newdata.columns[:96]
        newdata[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
        newdata.reset_index(drop=True, inplace=True)

        group = newdata.groupby('stock')
        dflist = [group.reset_index(drop=True) for _, group in group]
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        clf = LSTMModel(95, hidden_size, num_layers, 1).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(clf.parameters(), lr=learning_rate)

        sequence_length = 11
        X_sequences = []
        y_sequences = []

        for df in dflist:
            if len(df) <= sequence_length:
                continue
            X = df.iloc[:-1, 1:96].values
            y = df['ret'].iloc[:-1].values.astype(float)

            X_sequences.append(X[0:sequence_length])
            #y_sequences.append(y[sequence_length - 1])
            y_sequences.append(y[0:sequence_length])

        # Convert to PyTorch tensors
        y_sequences2 = torch.tensor(y_sequences).float().flatten().to(device)
        X_sequences = torch.tensor(X_sequences).float().to(device)
        y_sequences = torch.tensor(y_sequences).float().to(device)

        for epoch in range(num_epochs):
            clf.train()
            outputs = clf(X_sequences)
            loss = criterion(outputs, y_sequences2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        results = []
        for df in dflist:
            if df['date'].iloc[-1] != enddate:
                continue
            df.fillna(0, inplace=True)
            X = df.iloc[:,1:96].values
            xt = torch.from_numpy(X).float().unsqueeze(0).to(device)
            clf.eval()
            mat = clf(xt)
            if device.type == 'cuda':
                mat = mat.cpu()
            yhat = mat.detach().numpy().flatten()
            df.at[df.index[-1], 'LSTM'] = yhat[-1]
            #print(yhat[-1])
            add = pd.DataFrame([df.iloc[-1,:]])
            results.append(add)  
        results = pd.concat(results, ignore_index=True)
        print(startdate, enddate)
        print(results)
        print('MSE RMSE MAE MAPE R2')
        MambaCall.evaluation_metric(results['ret'], results['LSTM'])
        return results
