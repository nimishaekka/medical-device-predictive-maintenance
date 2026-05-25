"""
train_forecast_model.py

Trains utilization forecasting models per device type using SARIMA and Prophet.
Compares MAPE scores, saves the best Prophet model per device type to disk,
and logs all experiments to MLflow.

Usage:
    python src/train_forecast_model.py
    python src/train_forecast_model.py --horizon 14   # forecast 14 days ahead
"""

import argparse
import json
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error

warnings.filterwarnings("ignore")

RAW_PATH     = "data/raw/telemetry.parquet"
MLFLOW_URI   = "mlflow_runs"
EXPERIMENT   = "utilization_forecasting"
MODELS_DIR   = Path("mlflow_runs/forecast_models")
DEVICE_TYPES = ["MRI_1.5T", "MRI_3T", "CT_64slice", "CT_128slice", "CT_256slice"]


# ── Data prep ──────────────────────────────────────────────────────────────────

def build_daily_utilization(raw_path: str) -> pd.DataFrame:
    """
    Aggregates raw telemetry to daily mean utilization per device type.
    Returns a wide DataFrame: date as index, one column per device type.
    """
    df = pd.read_parquet(raw_path)

    agg = (
        df.groupby(["date", "device_type"])["utilization_rate"]
        .mean()
        .reset_index()
        .rename(columns={"utilization_rate": "utilization"})
    )
    # Pivot: rows = dates, columns = device types
    wide = agg.pivot(index="date", columns="device_type", values="utilization")
    wide = wide.sort_index().fillna(method="ffill").fillna(method="bfill")
    wide.index = pd.DatetimeIndex(wide.index)
    return wide


def train_test_split_ts(series: pd.Series, test_days: int = 14):
    """Hold out last test_days as validation set."""
    train = series.iloc[:-test_days]
    test  = series.iloc[-test_days:]
    return train, test


# ── SARIMA ────────────────────────────────────────────────────────────────────

def fit_sarima(train: pd.Series, order=(1,1,1), seasonal_order=(1,1,0,7)) -> dict:
    """
    Fits SARIMA model. Returns dict with model, predictions, and MAPE.
    Uses weekly seasonality (s=7) — imaging utilization patterns repeat weekly.
    """
    try:
        model = SARIMAX(
            train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=200)
        return {"model": result, "fitted": True, "aic": result.aic}
    except Exception as e:
        print(f"    SARIMA fit failed: {e}")
        return {"model": None, "fitted": False, "aic": np.inf}


def sarima_forecast(fit_result: dict, train: pd.Series, test: pd.Series) -> dict:
    """Generates out-of-sample forecast and computes MAPE."""
    if not fit_result["fitted"]:
        return {"mape": 1.0, "predictions": np.full(len(test), train.mean())}

    forecast = fit_result["model"].forecast(steps=len(test))
    forecast = np.clip(forecast, 0, 1)
    mape = mean_absolute_percentage_error(test, forecast)

    return {
        "mape":        round(mape, 4),
        "predictions": forecast.values,
        "dates":       test.index,
    }


# ── Prophet ───────────────────────────────────────────────────────────────────

def fit_prophet(train: pd.Series, horizon: int = 14) -> dict:
    """
    Fits a Prophet model with weekly + daily seasonality.
    Prophet expects columns: ds (date), y (value).
    """
    df_p = pd.DataFrame({
        "ds": train.index,
        "y":  train.values,
    })

    model = Prophet(
        yearly_seasonality  = False,
        weekly_seasonality  = True,
        daily_seasonality   = False,
        seasonality_mode    = "multiplicative",
        changepoint_prior_scale = 0.05,
        seasonality_prior_scale = 10,
        interval_width      = 0.90,
        uncertainty_samples = 200,
    )
    # Add a custom "hospital operations" regressor: Mon-Fri higher utilization
    model.fit(df_p)
    return {"model": model, "fitted": True}


def prophet_forecast(fit_result: dict, train: pd.Series, test: pd.Series) -> dict:
    """Generates Prophet forecast and computes MAPE on test period."""
    if not fit_result["fitted"]:
        return {"mape": 1.0, "predictions": np.full(len(test), train.mean())}

    model = fit_result["model"]
    future = model.make_future_dataframe(periods=len(test), freq="D")
    forecast = model.predict(future)

    pred = forecast.tail(len(test))["yhat"].values
    pred = np.clip(pred, 0, 1)
    mape = mean_absolute_percentage_error(test, pred)

    # Extract seasonality components for logging
    components = {
        "weekly_effect_max":  round(float(forecast["weekly"].max()), 4),
        "weekly_effect_min":  round(float(forecast["weekly"].min()), 4),
        "trend_end":          round(float(forecast["trend"].iloc[-1]), 4),
    }

    return {
        "mape":        round(mape, 4),
        "predictions": pred,
        "dates":       test.index,
        "lower":       np.clip(forecast.tail(len(test))["yhat_lower"].values, 0, 1),
        "upper":       np.clip(forecast.tail(len(test))["yhat_upper"].values, 0, 1),
        "components":  components,
        "full_forecast": forecast,
    }


# ── Main training loop ────────────────────────────────────────────────────────

def train(raw_path: str = RAW_PATH, horizon: int = 14) -> dict:
    """
    Trains SARIMA and Prophet for each device type.
    Logs all results to MLflow. Returns summary dict.
    """
    print(f"\n── Loading utilization data ──────────────────────────────────")
    wide = build_daily_utilization(raw_path)
    print(f"  Date range: {wide.index[0].date()} → {wide.index[-1].date()}")
    print(f"  Device types: {list(wide.columns)}")
    print(f"  Total days: {len(wide)}")

    if len(wide) < horizon + 14:
        print(f"\n  WARNING: Only {len(wide)} days of data. "
              f"Extend DAYS in generate_telemetry.py to at least {horizon + 28} for meaningful forecasts.")
        print("  Running with available data — results will be limited.\n")

    # ── MLflow setup ─────────────────────────────────────────────────────────
    Path(MLFLOW_URI).mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file://{Path(MLFLOW_URI).resolve()}")
    mlflow.set_experiment(EXPERIMENT)

    summary = {}

    for device_type in DEVICE_TYPES:
        if device_type not in wide.columns:
            continue

        series = wide[device_type].dropna()
        if len(series) < horizon + 7:
            print(f"  Skipping {device_type} — insufficient data ({len(series)} days).")
            continue

        test_days = min(horizon, len(series) // 5)
        train_s, test_s = train_test_split_ts(series, test_days=test_days)

        print(f"\n── {device_type} ─────────────────────────────────────────────")
        print(f"  Train: {len(train_s)} days  |  Test: {len(test_s)} days")

        with mlflow.start_run(run_name=f"forecast_{device_type}"):
            mlflow.log_param("device_type",   device_type)
            mlflow.log_param("train_days",    len(train_s))
            mlflow.log_param("test_days",     len(test_s))
            mlflow.log_param("forecast_horizon", horizon)

            # ── SARIMA ───────────────────────────────────────────────────────
            print(f"  Fitting SARIMA(1,1,1)(1,1,0,7)...")
            sarima_fit  = fit_sarima(train_s)
            sarima_pred = sarima_forecast(sarima_fit, train_s, test_s)
            print(f"    SARIMA MAPE: {sarima_pred['mape']:.4f}  "
                  f"AIC: {sarima_fit.get('aic', 'N/A'):.1f}" if sarima_fit["fitted"] else
                  f"    SARIMA MAPE: {sarima_pred['mape']:.4f}")

            mlflow.log_metric("sarima_mape", sarima_pred["mape"])
            if sarima_fit["fitted"]:
                mlflow.log_metric("sarima_aic", round(sarima_fit["aic"], 2))

            # ── Prophet ──────────────────────────────────────────────────────
            print(f"  Fitting Prophet...")
            prophet_fit  = fit_prophet(train_s, horizon=horizon)
            prophet_pred = prophet_forecast(prophet_fit, train_s, test_s)
            print(f"    Prophet MAPE: {prophet_pred['mape']:.4f}")

            mlflow.log_metric("prophet_mape", prophet_pred["mape"])
            if "components" in prophet_pred:
                mlflow.log_metrics(prophet_pred["components"])

            # ── Best model ───────────────────────────────────────────────────
            best = "prophet" if prophet_pred["mape"] <= sarima_pred["mape"] else "sarima"
            mlflow.log_param("best_model", best)
            print(f"  Best model: {best.upper()} "
                  f"(MAPE improvement: "
                  f"{abs(sarima_pred['mape'] - prophet_pred['mape']):.4f})")

            # Save Prophet model (JSON serializable, production-friendly)
            if prophet_fit["fitted"]:
                from prophet.serialize import model_to_json
                model_path = MODELS_DIR / f"prophet_{device_type.replace('/', '_')}.json"
                with open(model_path, "w") as f:
                    f.write(model_to_json(prophet_fit["model"]))
                mlflow.log_artifact(str(model_path))
                print(f"  Saved Prophet model → {model_path.name}")

            # Save forecast comparison CSV
            result_df = pd.DataFrame({
                "date":            test_s.index,
                "actual":          test_s.values.round(4),
                "sarima_forecast": sarima_pred["predictions"].round(4),
                "prophet_forecast": prophet_pred["predictions"].round(4),
            })
            result_path = MODELS_DIR / f"forecast_results_{device_type}.csv"
            result_df.to_csv(result_path, index=False)
            mlflow.log_artifact(str(result_path))

            summary[device_type] = {
                "sarima_mape":  sarima_pred["mape"],
                "prophet_mape": prophet_pred["mape"],
                "best_model":   best,
                "train_days":   len(train_s),
            }

    # ── Summary table ────────────────────────────────────────────────────────
    print(f"\n── Forecast Summary ──────────────────────────────────────────")
    print(f"{'Device Type':<16} {'SARIMA MAPE':>12} {'Prophet MAPE':>13} {'Best':>8}")
    print("-" * 54)
    for dt, res in summary.items():
        print(f"{dt:<16} {res['sarima_mape']:>12.4f} {res['prophet_mape']:>13.4f} "
              f"{'*' if res['best_model'] == 'prophet' else ''}{res['best_model'].upper():>7}")

    avg_prophet = np.mean([v["prophet_mape"] for v in summary.values()])
    avg_sarima  = np.mean([v["sarima_mape"]  for v in summary.values()])
    print(f"\n  Mean SARIMA MAPE:  {avg_sarima:.4f}")
    print(f"  Mean Prophet MAPE: {avg_prophet:.4f}")
    print(f"\n  Forecast models saved to: {MODELS_DIR}/")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train utilization forecasting models")
    parser.add_argument("--raw_path", default=RAW_PATH)
    parser.add_argument("--horizon",  type=int, default=14,
                        help="Forecast horizon in days (default: 14)")
    args = parser.parse_args()
    train(raw_path=args.raw_path, horizon=args.horizon)
