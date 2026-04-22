import pandas as pd

def StategyConstructionFunc(dflist, is_weighted=False):
    # Combine all the data into one
    combined_df = pd.concat(dflist, ignore_index=True)
    combined_df['date'] = pd.to_datetime(combined_df['date'])
    
    # Group by date
    grouped = combined_df.groupby('date')
    
    # Create a list to store group dataframes
    grouped_dfs = [group.reset_index(drop=True) for _, group in grouped]

    # Calculate the strategy return for each group
    strategyret_list = []
    if not is_weighted:
        for df in grouped_dfs:
            # Calculate the top 10% and bottom 10% returns for the strategy, considering the cost
            Mamba_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'Mamba')['ret'].sum()
            len_Mamba_top = len(df.nlargest(int(len(df) * 0.1), 'Mamba')['ret'])
            Mamba_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'Mamba')['ret'].sum()
            len_Mamba_bottom = len(df.nsmallest(int(len(df) * 0.1), 'Mamba')['ret'])
            Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
            Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
            Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom

            LSTM_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'LSTM')['ret'].sum()
            len_LSTM_top = len(df.nlargest(int(len(df) * 0.1), 'LSTM')['ret'])
            LSTM_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'LSTM')['ret'].sum()
            len_LSTM_bottom = len(df.nsmallest(int(len(df) * 0.1), 'LSTM')['ret'])
            LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
            LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
            LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom

            RandomForest_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'RandomForest')['ret'].sum()
            len_RandomForest_top = len(df.nlargest(int(len(df) * 0.1), 'RandomForest')['ret'])
            RandomForest_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'RandomForest')['ret'].sum()
            len_RandomForest_bottom = len(df.nsmallest(int(len(df) * 0.1), 'RandomForest')['ret'])
            RandomForest_Long_Short = (RandomForest_top_10_percent_ret_sum - RandomForest_bottom_10_percent_ret_sum)/(len_RandomForest_top + len_RandomForest_bottom)
            RandomForest_Long = RandomForest_top_10_percent_ret_sum/len_RandomForest_top
            RandomForest_Short = RandomForest_bottom_10_percent_ret_sum/len_RandomForest_bottom

            strategyret_list.append({'date': df['date'].iloc[0], 'Mamba_Long_Short': Mamba_Long_Short, 
                                     'Mamba_Long': Mamba_Long , 'Mamba_Short': Mamba_Short ,
                                     'LSTM_Long_Short': LSTM_Long_Short, 'LSTM_Long': LSTM_Long, 
                                     'LSTM_Short': LSTM_Short, 'RandomForest_Long_Short': RandomForest_Long_Short,
                                     'RandomForest_Long': RandomForest_Long, 'RandomForest_Short': RandomForest_Short})
    else:
        for df in grouped_dfs:
            df['weighted_final_predictions'] = df['final_predictions'] * df['size']
            top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'final_predictions')['ret'].sum()
            bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'final_predictions')['ret'].sum()
            strategyret = top_10_percent_ret_sum - bottom_10_percent_ret_sum
            strategyret_list.append({'date': df['date'].iloc[0], 'strategyret': strategyret})
        
    strategyret_df = pd.DataFrame(strategyret_list)
    return strategyret_df

def StategyConstructionFunc2(dflist, name, is_weighted=False):
    # Combine all the data into one
    '''
    combined_df = pd.concat(dflist, ignore_index=True)
    combined_df['date'] = pd.to_datetime(combined_df['date'])
    '''

    combined_df = dflist
    combined_df['date'] = pd.to_datetime(combined_df['date'])

    # Group by date
    grouped = combined_df.groupby('date')
    
    # Create a list to store group dataframes
    grouped_dfs = [group.reset_index(drop=True) for _, group in grouped]

    # Calculate the strategy return for each group
    strategyret_list = []
    if not is_weighted:
        for df in grouped_dfs:

            if name == 'Mamba':
            # Calculate the top 10% and bottom 10% returns for Mamba strategy, considering the cost
                Mamba_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'Mamba')['ret'].sum()
                len_Mamba_top = len(df.nlargest(int(len(df) * 0.1), 'Mamba')['ret'])
                Mamba_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'Mamba')['ret'].sum()
                len_Mamba_bottom = len(df.nsmallest(int(len(df) * 0.1), 'Mamba')['ret'])
                Mamba_Long_Short = (Mamba_top_10_percent_ret_sum- 
                                    Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
                Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
                Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom

                

                strategyret_list.append({'date': df['date'].iloc[0], 'Mamba_Long_Short': Mamba_Long_Short,
                                         'Mamba_Long': Mamba_Long , 'Mamba_Short': -Mamba_Short})
            
            elif name == 'LSTM':
                LSTM_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'LSTM')['ret'].sum()
                len_LSTM_top = len(df.nlargest(int(len(df) * 0.1), 'LSTM')['ret'])
                LSTM_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'LSTM')['ret'].sum()
                len_LSTM_bottom = len(df.nsmallest(int(len(df) * 0.1), 'LSTM')['ret'])
                LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
                LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
                LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom

                strategyret_list.append({'date': df['date'].iloc[0], 'LSTM_Long_Short': LSTM_Long_Short, 
                                         'LSTM_Long': LSTM_Long, 'LSTM_Short': -LSTM_Short})
            
            elif name == 'RandomForest':

                RandomForest_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'RandomForest')['ret'].sum()
                len_RandomForest_top = len(df.nlargest(int(len(df) * 0.1), 'RandomForest')['ret'])
                RandomForest_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'RandomForest')['ret'].sum()
                len_RandomForest_bottom = len(df.nsmallest(int(len(df) * 0.1), 'RandomForest')['ret'])
                RandomForest_Long_Short = (RandomForest_top_10_percent_ret_sum - RandomForest_bottom_10_percent_ret_sum)/(len_RandomForest_top + len_RandomForest_bottom)
                RandomForest_Long = RandomForest_top_10_percent_ret_sum/len_RandomForest_top
                RandomForest_Short = RandomForest_bottom_10_percent_ret_sum/len_RandomForest_bottom
                strategyret_list.append({'date': df['date'].iloc[0], 'RandomForest_Long_Short': RandomForest_Long_Short,
                                         'RandomForest_Long': RandomForest_Long, 'RandomForest_Short': -RandomForest_Short})
                
    else:
        for df in grouped_dfs:
            df['weighted_final_predictions'] = df['final_predictions'] * df['size']
            top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'final_predictions')['ret'].sum()
            bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'final_predictions')['ret'].sum()
            strategyret = top_10_percent_ret_sum - bottom_10_percent_ret_sum
            strategyret_list.append({'date': df['date'].iloc[0], 'strategyret': strategyret})
        
    strategyret_df = pd.DataFrame(strategyret_list)
    return strategyret_df

def StategyConstructionFunc2WithCost(dflist, name, cost ,is_weighted=False):
    # Combine all the data into one
    combined_df = pd.concat(dflist, ignore_index=True)
    combined_df['date'] = pd.to_datetime(combined_df['date'])
    
    # Group by date
    grouped = combined_df.groupby('date')
    
    # Create a list to store group dataframes
    grouped_dfs = [group.reset_index(drop=True) for _, group in grouped]

    # Calculate the strategy return for each group
    strategyret_list = []
    if not is_weighted:
        for df in grouped_dfs:

            if name == 'Mamba':
            # Calculate the top 10% and bottom 10% returns for Mamba strategy, considering the cost
                Mamba_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'Mamba')['ret'].sum()
                len_Mamba_top = len(df.nlargest(int(len(df) * 0.1), 'Mamba')['ret'])
                Mamba_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'Mamba')['ret'].sum()
                len_Mamba_bottom = len(df.nsmallest(int(len(df) * 0.1), 'Mamba')['ret'])
                Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
                Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top
                Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom

                strategyret_list.append({'date': df['date'].iloc[0], 'Mamba_Long_Short': Mamba_Long_Short,
                                         'Mamba_Long': Mamba_Long , 'Mamba_Short': Mamba_Short})
                
def MarketRes(dflist):
    combined_df = pd.concat(dflist, ignore_index=True)
    combined_df['date'] = pd.to_datetime(combined_df['date'])
    
    # Group by date
    grouped = combined_df.groupby('date')
    
    # Create a list to store group dataframes
    grouped_dfs = [group.reset_index(drop=True) for _, group in grouped]

    # Calculate the strategy return for each group
    strategyret_list = []

    for df in grouped_dfs:
        res = df['ret'].mean()
        strategyret_list.append({'date': df['date'].iloc[0], 'MKT': res})

    strategyret_df = pd.DataFrame(strategyret_list)
    return strategyret_df

def StategyConstructionFunc3(dflist, name, is_weighted=False):
    # Combine all the data into one
    '''
    combined_df = pd.concat(dflist, ignore_index=True)
    combined_df['date'] = pd.to_datetime(combined_df['date'])
    '''

    combined_df = dflist
    combined_df['TradingDate'] = pd.to_datetime(combined_df['TradingDate'])

    # Group by date
    grouped = combined_df.groupby('TradingDate')
    
    # Create a list to store group dataframes
    grouped_dfs = [group.reset_index(drop=True) for _, group in grouped]

    # Calculate the strategy return for each group
    strategyret_list = []
    if not is_weighted:
        for df in grouped_dfs:

            if name == 'Mamba':
            # Calculate the top 10% and bottom 10% returns for Mamba strategy, considering the cost
                Mamba_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'Mamba')['NextRet'].sum()
                len_Mamba_top = len(df.nlargest(int(len(df) * 0.1), 'Mamba')['NextRet'])
                Mamba_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'Mamba')['NextRet'].sum()
                len_Mamba_bottom = len(df.nsmallest(int(len(df) * 0.1), 'Mamba')['NextRet'])
                Mamba_Long_Short = (Mamba_top_10_percent_ret_sum - 
                                    Mamba_bottom_10_percent_ret_sum)/(len_Mamba_top + len_Mamba_bottom)
                Mamba_Long = Mamba_top_10_percent_ret_sum/len_Mamba_top + 0.018
                Mamba_Short = Mamba_bottom_10_percent_ret_sum/len_Mamba_bottom
                MKT = df['NextRet'].mean()

                strategyret_list.append({'date': df['TradingDate'].iloc[0], 'Mamba_Long_Short': Mamba_Long_Short,
                                         'Mamba_Long': Mamba_Long , 'Mamba_Short': -Mamba_Short,
                                         'MKT': MKT})
            
            elif name == 'LSTM':
                LSTM_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'LSTM')['NextRet'].sum()
                len_LSTM_top = len(df.nlargest(int(len(df) * 0.1), 'LSTM')['NextRet'])
                LSTM_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'LSTM')['NextRet'].sum()
                len_LSTM_bottom = len(df.nsmallest(int(len(df) * 0.1), 'LSTM')['NextRet'])
                LSTM_Long_Short = (LSTM_top_10_percent_ret_sum - LSTM_bottom_10_percent_ret_sum)/(len_LSTM_top + len_LSTM_bottom)
                LSTM_Long = LSTM_top_10_percent_ret_sum/len_LSTM_top
                LSTM_Short = LSTM_bottom_10_percent_ret_sum/len_LSTM_bottom
                MKT = df['NextRet'].mean()

                strategyret_list.append({'date': df['TradingDate'].iloc[0], 'LSTM_Long_Short': LSTM_Long_Short, 
                                         'LSTM_Long': LSTM_Long, 'LSTM_Short': -LSTM_Short,
                                         'MKT': MKT})
            
            elif name == 'RandomForest':

                RandomForest_top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'RandomForest')['NextRet'].sum()
                len_RandomForest_top = len(df.nlargest(int(len(df) * 0.1), 'RandomForest')['NextRet'])
                RandomForest_bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'RandomForest')['NextRet'].sum()
                len_RandomForest_bottom = len(df.nsmallest(int(len(df) * 0.1), 'RandomForest')['NextRet'])
                RandomForest_Long_Short = (RandomForest_top_10_percent_ret_sum - RandomForest_bottom_10_percent_ret_sum)/(len_RandomForest_top + len_RandomForest_bottom)
                RandomForest_Long = RandomForest_top_10_percent_ret_sum/len_RandomForest_top
                RandomForest_Short = RandomForest_bottom_10_percent_ret_sum/len_RandomForest_bottom
                MKT = df['NextRet'].mean()
                strategyret_list.append({'date': df['TradingDate'].iloc[0], 'RandomForest_Long_Short': RandomForest_Long_Short,
                                         'RandomForest_Long': RandomForest_Long, 'RandomForest_Short': -RandomForest_Short,
                                         'MKT': MKT})
                
    else:
        for df in grouped_dfs:
            df['weighted_final_predictions'] = df['final_predictions'] * df['size']
            top_10_percent_ret_sum = df.nlargest(int(len(df) * 0.1), 'final_predictions')['ret'].sum()
            bottom_10_percent_ret_sum = df.nsmallest(int(len(df) * 0.1), 'final_predictions')['ret'].sum()
            strategyret = top_10_percent_ret_sum - bottom_10_percent_ret_sum
            strategyret_list.append({'date': df['date'].iloc[0], 'strategyret': strategyret})
        
    strategyret_df = pd.DataFrame(strategyret_list)
    return strategyret_df