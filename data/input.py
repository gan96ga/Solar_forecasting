import pandas as pd
import numpy as np 
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data\datset')

def load_data():
    gen_df = pd.read_csv(os.path.join(DATA_DIR, 'Plant_1_Generation_Data.csv'))
    weather_df = pd.read_csv(os.path.join(DATA_DIR, 'Plant_1_Weather_Sensor_Data.csv'))
    gen_df['DATE_TIME'] = pd.to_datetime(gen_df['DATE_TIME'])
    weather_df['DATE_TIME'] = pd.to_datetime(weather_df['DATE_TIME'])
    return pd.merge(gen_df, weather_df, on=['DATE_TIME'], how='inner')

def feature_engineering(df):
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
    df = df.sort_values('DATE_TIME')
    
    df.drop(columns=['PLANT_ID_y','SOURCE_KEY_y','PLANT_ID_x','SOURCE_KEY_x'], inplace=True, errors='ignore')
    df['power_lag_24h'] = df['AC_POWER'].shift(96)
    df['target_24h_ahead'] = df['AC_POWER'].shift(-96)
    
    df['hour'] = df['DATE_TIME'].dt.hour
    df.dropna(inplace=True)
    df.loc[df['IRRADIATION'] == 0, ['AC_POWER', 'DC_POWER']] = 0
    df['AC_POWER'] = df['AC_POWER'].clip(lower=0)
    df['temp_diff'] = df['MODULE_TEMPERATURE'] - df['AMBIENT_TEMPERATURE']
    df['efficiency'] = df['AC_POWER'] / (df['DC_POWER'] + 1e-6)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour']/24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour']/24)
    return df
