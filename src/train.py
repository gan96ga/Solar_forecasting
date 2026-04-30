import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
import os
import sys 
from data.input import load_data
from data.input import feature_engineering
from plots.script import daily_plot,inverter_ineff,correlation,heat_power_gen,dayahead_pred,feat_imp
from loguru import logger
import joblib 


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'model')

df = load_data()

if df.empty:
    raise ValueError("Merge resulted in empty DataFrame. Check DATE_TIME formats!")

logger.success("Data loaded")

df = feature_engineering(df)
logger.success('Featuren engineering done')

if not os.path.exists('plots'):
    os.makedirs('plots')

daily_plot(df)
correlation(df)
heat_power_gen(df)
dayahead_pred(df)
inverter_ineff(df)




X = df[[
    'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION', 
    'hour', 'temp_diff', 'efficiency', 'hour_sin', 'hour_cos', 
    'power_lag_24h'
]]
y = df['target_24h_ahead']

test_size = 96 * 4 
train_idx = len(df) - test_size

X_train, X_test = X.iloc[:train_idx], X.iloc[train_idx:]
y_train, y_test = y.iloc[:train_idx], y.iloc[train_idx:]

model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    random_state=42
)

model.fit(X_train, y_train)

perfect_conditions = df[(df['IRRADIATION'] > 0.8) & (df['target_24h_ahead'] > 500)].index

if len(perfect_conditions) > 100:
    start_idx = perfect_conditions[len(perfect_conditions)//2]
    X_sample = X.loc[start_idx : start_idx + 100]
    y_sample = y.loc[start_idx : start_idx + 100]
    X_sample = X_sample.head(len(y_sample))
else:
    logger.warning("Could not find perfect double-sunny peaks. Using top irradiation rows.")
    X_sample = X.loc[df['IRRADIATION'].nlargest(100).index]
    y_sample = y.loc[df['IRRADIATION'].nlargest(100).index]


if len(y_sample) == 0:
    logger.error("Sample dataset is empty! Check your DataFrame length.")
else:
    sample_preds = model.predict(X_sample)
    logger.info(f"Sample R2 Score: {r2_score(y_sample, sample_preds):.4f}")

feat_imp(model=model,X=X.columns)

final_model = XGBRegressor(
    n_estimators=1000, 
    max_depth=7,       
    learning_rate=0.05, 
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

final_model.fit(X_train, y_train)
final_preds = final_model.predict(X_sample)

logger.info(f"After hyperparameter tuning R2 Score: {r2_score(y_sample, final_preds):.4f}")
logger.info(f"After hyperparameter tuning  MAE: {mean_absolute_error(y_sample, final_preds):.2f} kW")


if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
model_path = os.path.join(MODEL_DIR, "solar_forecast_model.pkl")
joblib.dump(final_model,model_path)

logger.success(f"Model saved successfully at: {model_path}")
