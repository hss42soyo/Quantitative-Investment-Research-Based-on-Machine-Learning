from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn import preprocessing
import pandas as pd
import MambaCall2

def RFTrain(df, n_estimators1=100, random_state1 = 42):
    df.fillna(0, inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Normalize the feature columns (assuming the first 96 columns are features)
    columns_to_normalize = df.columns[4:-2]
    df[columns_to_normalize] = preprocessing.scale(df[columns_to_normalize])
    df.reset_index(drop=True, inplace=True)

    # Split the data into training and testing sets
    trainX = df.iloc[:round(len(df) * 0.7), 4:-1].values
    testX = df.iloc[round(len(df) * 0.7):, 4:-1].values
    trainy = df.iloc[:round(len(df) * 0.7), -1].values
    testy = df.iloc[round(len(df) * 0.7):, -1].values
    X = df.iloc[:, 4:-1].values

    # Create the Random Forest model
    model = RandomForestRegressor(n_estimators = n_estimators1, random_state = random_state1)

    # Train the model
    model.fit(trainX, trainy)

    # Make predictions on the test set
    y_pred_test = model.predict(testX)


    # Evaluate the model
    MSE, RMSE, MAE, R2 = MambaCall2.evaluation_metric(testy, y_pred_test)

    # Make predictions on the entire dataset
    y_pred = model.predict(X)

    '''
    # 保存模型
    joblib.dump(model, 'random_forest_model.pkl')
    print("Model saved to random_forest_model.pkl")
    '''

    return y_pred, MSE, RMSE, MAE, R2

def RFTrainWithWindowInd(data,startdate, enddate,n_estimators1 = 100, random_state1 = 42):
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
    results = []
    for df in dflist:
        if len(df) <=11 :
            continue
        trainX = df.iloc[:-1, :96].values
        trainy = df['ret'].iloc[:-1].values.astype(float)
        testX = df.iloc[-1, :96].values
        y_test = df['ret'].iloc[-1].astype(float)
        X = df.iloc[:, :96].values
        model = RandomForestRegressor(n_estimators = n_estimators1, random_state = random_state1)
        model.fit(trainX, trainy)
        y_pred_test = model.predict(testX.reshape(1, -1))
        y_pred = model.predict(X)
        #mse = mean_squared_error([y_test], y_pred_test)
        #print(f'Mean Squared Error: {mse:.4f}')
        df['RandomForest'] = y_pred
        add = pd.DataFrame([df.iloc[-1,:]]) 
        results.append(add)

    results = pd.concat(results, ignore_index=True)

    return results

def RFTrainWithWindowShare(data,startdate, enddate,n_estimators1 = 100, random_state1 = 42):
    data['date'] = pd.to_datetime(data['date'])
    newdata = data[(data['date'] >= startdate) & (data['date'] <= enddate)]
    newdata.reset_index(drop=True, inplace=True)
    newdata = newdata.fillna(0)
    columns_to_normalize = newdata.columns[:96]
    newdata[columns_to_normalize] = preprocessing.scale(newdata[columns_to_normalize]) 
    newdata.reset_index(drop=True, inplace=True)
    #print(newdata)
    traindata =  newdata[(newdata['date'] >= startdate) & (newdata['date'] < enddate)]
    traindata.reset_index(drop=True, inplace=True)
    trainX = traindata.iloc[:, :96].values
    trainy = traindata['ret'].values.astype(float)
    testdata = newdata[newdata['date'] == enddate]
    testdata.reset_index(drop=True, inplace=True)
    testX = testdata.iloc[:, :96].values
    y_test = testdata['ret'].values.astype(float)
    model = RandomForestRegressor(n_estimators = n_estimators1, random_state = random_state1)
    model.fit(trainX, trainy)
    y_pred_test = model.predict(testX)
    mse = mean_squared_error(y_test, y_pred_test)
    testdata['RandomForest'] = y_pred_test
    print("results")
    print(testdata)
    print(f'Mean Squared Error: {mse:.4f}')
    return testdata