#  Day-Ahead Solar Power Forecasting
[![ML - XGBoost](https://shields.io)](https://readthedocs.io)
[![Python - 3.12](https://shields.io)](https://python.org)

## Project Overview
This project delivers a high-precision Machine Learning pipeline to predict solar power generation 24 hours in advance. Using 15-minute interval data from a solar power plant, the model captures the non-linear relationships between atmospheric conditions (weather parameters like Irradiation, cloud, Temperature, Humidity and so on) and photovoltaic output.

### Key Results
*   **Accuracy (R² Score):** 0.8356
*   **Mean Absolute Error (MAE):** 55.04 kW
*   **Forecast Horizon:** 24 Hours Ahead

## Data & Feature Engineering
*   **Recursive Lags:** Implemented 24-hour power lags to capture environmental persistence.
*   **Cyclical Time Features:** Transformed hourly data into Sine/Cosine components to model solar geometry accurately.
*   **Thermal Deltas:** Calculated the difference between Ambient and Module temperatures to account for PV efficiency degradation.
*   **Data Cleaning:** Handled sensor noise and night-time zero-variance issues to ensure robust training.

## Model Architecture
The core engine is an **XGBoost Regressor** optimized for time-series forecasting:
- **Max Depth:** 7 (optimized to capture peak generation variance)
- **N-Estimators:** 1000
- **Learning Rate:** 0.05
- **Validation:** Chronological split (Training on past, Testing on future) to prevent data leakage.

## Visualizations
### Actual vs. Predicted (24-Hour Window)
The model demonstrates exceptional alignment during peak generation hours, effectively handling cloud-induced fluctuations.

## How to Use
1. Clone the repo: `git clone https://github.com`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the test.py in `src/` to get the output.
4. Run the train.py in `src/` to see the complete EDA and training .

## Dataset Credits
Data provided by [Ani Kannal via Kaggle](https://kaggle.com), featuring 34 days of generation and weather sensor data from a solar plant in India.
