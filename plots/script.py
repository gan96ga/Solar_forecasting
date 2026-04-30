import matplotlib.pyplot as plt
import  seaborn as sns 
import numpy as np 
import pandas as pd 


def daily_plot(df):
    one_day = df[(df['DATE_TIME'] >= '2020-05-20') & (df['DATE_TIME'] < '2020-05-21')]
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax1.plot(one_day['DATE_TIME'], one_day['AC_POWER'], color='orange', label='AC Power (kW)', lw=2)
    ax1.set_ylabel('Power (kW)', color='orange')
    ax2 = ax1.twinx()
    ax2.plot(one_day['DATE_TIME'], one_day['IRRADIATION'], color='blue', label='Irradiation', alpha=0.6)
    ax2.set_ylabel('Irradiation', color='blue')
    plt.legend()
    plt.title('Daily Profile: Power vs. Irradiation (May 20th)')
    plt.savefig('plots/Daily_profile.png')
    plt.close() 
    return None

def heat_power_gen(df):
    plt.scatter(df['MODULE_TEMPERATURE'], df['AC_POWER'], c=df['IRRADIATION'], cmap='viridis', alpha=0.4)
    plt.colorbar(label='Irradiation')
    plt.xlabel('Module Temperature (°C)')
    plt.ylabel('AC Power (kW)')
    plt.title('Heat vs. Power Generation')
    plt.savefig('plots/Heat_vs_power_gen.png')
    plt.close() 
    return None

def correlation(df):
    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
    numeric_df = numeric_df.loc[:, numeric_df.std() > 0] 
    
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='RdYlGn', fmt=".2f")
    plt.title('Feature Correlation Matrix')
    plt.savefig('plots/Correlation_matrix.png')
    plt.close()

def dayahead_pred(df):
    plt.figure(figsize=(8, 8))
    plt.scatter(df['AC_POWER'], df['target_24h_ahead'], alpha=0.1, color='purple')
    plt.plot([0, 1400], [0, 1400], 'r--') # Reference line
    plt.xlabel('Current Power (kW)')
    plt.ylabel('Power 24h Ahead (kW)')
    plt.title('Day-Ahead Predictability Check')
    plt.savefig('plots/dayahead_predictability_check.png')
    plt.close() 
    return None

def inverter_ineff(df):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='DC_POWER', y='AC_POWER', data=df, alpha=0.3, color='teal')
    plt.plot([0, 14000], [0, 1400], 'r--', label='Standard Conversion')
    plt.title('AC vs DC Power: Spotting Inverter Inefficiency')
    plt.legend()
    plt.savefig('plots/inverter_inefficiency.png')
    plt.close() 
    return None

def feat_imp(model,X):
    feat_importances = pd.Series(model.feature_importances_, index=X)
    feat_importances.nlargest(10).sort_values().plot(kind='barh', color='gold', edgecolor='black')
    plt.title('What Drives the Forecast?')
    plt.xlabel('Relative Importance Score')
    plt.savefig('plots/Feature_importance.png')
    plt.close() 
    return None
    
