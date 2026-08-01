# Weather Data Analysis & Prediction

A complete beginner/intermediate ML project: analyze historical daily temperature data and predict future trends using regression.

# Project structure
weather_prediction/
├── weather_analysis.py   # full pipeline: EDA -> features -> models -> forecast
├── eda_trend.png          # 30-day & 365-day rolling average trend chart
├── eda_seasonality.png    # average temp by month (seasonal pattern)
├── model_evaluation.png   # actual vs predicted temps on held-out test data
├── future_forecast.png    # 30-day forward forecast
└── README.md
# How the pipeline works (6 steps)
1. Load data — Uses synthetic realistic data by default (annual seasonal cycle + slight warming trend + daily noise). To use real data, replace csv_path=None in load_or_generate_data() with a path to a CSV that has a date column and a temp column.
Good free sources: NOAA Climate Data Online, Open-Meteo historical API, Kaggle "Daily Temperature of Major Cities".

2. EDA (Exploratory Data Analysis) — Plots the raw series with 30-day and 365-day rolling averages to reveal short-term noise vs the long-term trend, plus a bar chart of average temperature per month to show seasonality.
   
3. Feature engineering — Turns dates into model-usable numbers:
day_index: days since the start of the dataset → captures long-term trend
sin_doy / cos_doy: sine/cosine of day-of-year → captures yearly seasonality smoothly (no Dec 31 → Jan 1 discontinuity)
lag_1, lag_7: yesterday's and last week's temperature → captures short-term persistence ("today is usually close to yesterday").

4. Chronological train/test split — Unlike typical ML problems, time series must be split by time, not randomly, so the model is tested on data that comes after what it trained on (mimicking real forecasting).
   
5. Model training & evaluation — Trains both a Linear Regression (fast, interpretable baseline) and a Random Forest (captures non-linear patterns), then reports MAE, RMSE, and R² on the test period.
   
6. Forecasting — Recursively predicts day by day into the future, feeding each new prediction back in as the next day's lag feature.

# Running it

pip install pandas numpy matplotlib scikit-learn
python3 weather_analysis.py

# Ideas to extend this project
Swap in real data from your city/region for a genuine result.
Add more features: humidity, pressure, wind speed, holiday/weekend flags.
Try proper time-series models: ARIMA/SARIMA (statsmodels) or Facebook Prophet, which explicitly model trend + seasonality + noise.
Multi-step forecasting: predict 7/30/90 days at once rather than recursively (train separate models per horizon).
Cross-validation for time series: use TimeSeriesSplit from scikit-learn instead of a single train/test split for more robust metrics.
Deploy it: wrap the trained model in a small Flask/FastAPI app that returns a forecast for a given date.# Weather_Analysis_Project
