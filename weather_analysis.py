"""
Weather Data Analysis and Prediction
=====================================
A beginner-to-intermediate project that demonstrates:
  1. Loading / generating time series weather data
  2. Exploratory Data Analysis (trend, seasonality)
  3. Feature engineering for regression on time series
  4. Training regression models (Linear Regression + Random Forest)
  5. Evaluating models (MAE, RMSE, R2)
  6. Forecasting future temperatures

HOW TO USE WITH YOUR OWN DATA
------------------------------
Replace the `load_or_generate_data()` function's synthetic branch with:
    df = pd.read_csv("your_file.csv", parse_dates=["date"])
Your CSV just needs a date column and a temperature column (rename to
'date' and 'temp' or adjust the COLUMN NAMES below). Good free real-world
sources: NOAA Climate Data Online, Kaggle "Daily Temperature of Cities",
Open-Meteo historical API.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
 
np.random.seed(42)
OUTPUT_DIR = "."  # where plots get saved
 
 
# ---------------------------------------------------------------------------
# 1. LOAD OR GENERATE DATA
# ---------------------------------------------------------------------------
def load_or_generate_data(csv_path=None, years=5):
    """Load a real CSV if given, otherwise generate realistic synthetic
    daily temperature data with yearly seasonality + slow warming trend + noise."""
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=["date"])
        return df
 
    n_days = years * 365
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")
    day_of_year = dates.dayofyear.values
 
    seasonal = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)  # annual cycle
    warming_trend = np.linspace(0, 1.2, n_days)                   # slight long-term warming
    noise = np.random.normal(0, 2.5, n_days)                      # daily variability
    base_temp = 20                                                # mean temp (°C)
 
    temp = base_temp + seasonal + warming_trend + noise
    df = pd.DataFrame({"date": dates, "temp": temp.round(2)})
    return df
 
 
# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
def run_eda(df):
    df = df.copy()
    df["rolling_30"] = df["temp"].rolling(30).mean()
    df["rolling_365"] = df["temp"].rolling(365).mean()
 
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["date"], df["temp"], color="lightsteelblue", linewidth=0.6, label="Daily temp")
    ax.plot(df["date"], df["rolling_30"], color="tab:blue", linewidth=1.5, label="30-day avg")
    ax.plot(df["date"], df["rolling_365"], color="tab:red", linewidth=2, label="365-day avg (trend)")
    ax.set_title("Historical Daily Temperature with Rolling Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/eda_trend.png", dpi=130)
    plt.show()
    plt.close(fig)
 
    # Seasonality: average temp by month
    monthly = df.assign(month=df["date"].dt.month).groupby("month")["temp"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(monthly.index, monthly.values, color="tab:orange")
    ax.set_title("Average Temperature by Month (Seasonality)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Temperature (°C)")
    ax.set_xticks(range(1, 13))
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/eda_seasonality.png", dpi=130)
    plt.show()
    plt.close(fig)
 
    print("EDA plots saved: eda_trend.png, eda_seasonality.png")
 
 
# ---------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def build_features(df):
    df = df.copy().sort_values("date").reset_index(drop=True)
    df["day_of_year"] = df["date"].dt.dayofyear
    df["year"] = df["date"].dt.year
    df["day_index"] = (df["date"] - df["date"].min()).dt.days  # captures long-term trend
 
    # Encode seasonality smoothly with sine/cosine (avoids Dec->Jan discontinuity)
    df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
 
    # Lag features: yesterday's and last week's temperature help short-term prediction
    df["lag_1"] = df["temp"].shift(1)
    df["lag_7"] = df["temp"].shift(7)
    df = df.dropna().reset_index(drop=True)
    return df
 
 
FEATURE_COLS = ["day_index", "sin_doy", "cos_doy", "lag_1", "lag_7"]
 
 
# ---------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT (chronological, not random, for time series!)
# ---------------------------------------------------------------------------
def time_split(df, test_fraction=0.15):
    split_idx = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]
    return train, test
 
 
# ---------------------------------------------------------------------------
# 5. TRAIN MODELS + EVALUATE
# ---------------------------------------------------------------------------
def train_and_evaluate(train, test):
    X_train, y_train = train[FEATURE_COLS], train["temp"]
    X_test, y_test = test[FEATURE_COLS], test["temp"]
 
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
    }
 
    results = {}
    preds = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        preds[name] = pred
        results[name] = {
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R2": r2_score(y_test, pred),
        }
 
    print("\nModel performance on held-out test period:")
    for name, metrics in results.items():
        print(f"  {name:18s} MAE={metrics['MAE']:.2f}  RMSE={metrics['RMSE']:.2f}  R2={metrics['R2']:.3f}")
 
    # Plot actual vs predicted for both models
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(test["date"], y_test.values, label="Actual", color="black", linewidth=1.2)
    for name, pred in preds.items():
        ax.plot(test["date"], pred, label=f"Predicted ({name})", linewidth=1.2, alpha=0.8)
    ax.set_title("Actual vs Predicted Temperature (Test Period)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/model_evaluation.png", dpi=130)
    plt.show()
    plt.close(fig)
    print("Evaluation plot saved: model_evaluation.png")
 
    return models, results
 
 
# ---------------------------------------------------------------------------
# 6. FORECAST FUTURE TEMPERATURES
# ---------------------------------------------------------------------------
def forecast_future(df, model, days_ahead=30):
    """Iteratively forecasts forward, feeding each prediction back in as the
    next day's lag feature (a simple recursive forecasting approach)."""
    history = df.copy()
    future_rows = []
 
    for _ in range(days_ahead):
        last_date = history["date"].iloc[-1]
        next_date = last_date + pd.Timedelta(days=1)
        day_of_year = next_date.dayofyear
        day_index = (next_date - df["date"].min()).days
 
        row = {
            "date": next_date,
            "day_index": day_index,
            "sin_doy": np.sin(2 * np.pi * day_of_year / 365),
            "cos_doy": np.cos(2 * np.pi * day_of_year / 365),
            "lag_1": history["temp"].iloc[-1],
            "lag_7": history["temp"].iloc[-7],
        }
        pred_temp = model.predict(pd.DataFrame([row])[FEATURE_COLS])[0]
        row["temp"] = pred_temp
        future_rows.append(row)
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
 
    future_df = pd.DataFrame(future_rows)
 
    fig, ax = plt.subplots(figsize=(12, 5))
    recent = df.tail(90)
    ax.plot(recent["date"], recent["temp"], label="Recent history", color="tab:blue")
    ax.plot(future_df["date"], future_df["temp"], label=f"{days_ahead}-day forecast",
            color="tab:red", linestyle="--", marker="o", markersize=3)
    ax.set_title(f"Temperature Forecast - Next {days_ahead} Days")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/future_forecast.png", dpi=130)
    plt.show()
    plt.close(fig)
    print("Forecast plot saved: future_forecast.png")
 
    return future_df
 
 
# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Step 1: Loading data...")
    # Points at a real CSV (date,temp) instead of generating synthetic data.
    # Real data source: Mumbai daily temperatures, IMD via opencity.in (public domain).
    raw_df = load_or_generate_data(csv_path="mumbai_temp.csv")
    print(f"  Loaded {len(raw_df)} daily records from {raw_df['date'].min().date()} to {raw_df['date'].max().date()}")
 
    print("\nStep 2: Running EDA...")
    run_eda(raw_df)
 
    print("\nStep 3: Building features...")
    feat_df = build_features(raw_df)
 
    print("\nStep 4: Splitting train/test (chronological)...")
    train_df, test_df = time_split(feat_df, test_fraction=0.15)
    print(f"  Train: {len(train_df)} rows | Test: {len(test_df)} rows")
 
    print("\nStep 5: Training and evaluating models...")
    trained_models, metrics = train_and_evaluate(train_df, test_df)
 
    print("\nStep 6: Forecasting the next 30 days using Random Forest...")
    best_model = trained_models["Random Forest"]
    future = forecast_future(feat_df, best_model, days_ahead=30)
    print(future[["date", "temp"]].to_string(index=False))
 
    print("\nDone. All plots saved in the current directory.")
