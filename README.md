# Medical Device Predictive Maintenance

XGBoost-based fault detection and utilization forecasting for MRI and CT imaging devices.  
Demonstrates production ML methodology used in medical device operations analytics.

> **Note:** All data is synthetically generated to mirror real-world MRI/CT telemetry distributions.  
> Proprietary device data is not included. The modeling approach reflects production work in regulated healthcare environments.

---

## Results

| Metric | Value |
|---|---|
| Fault detection ROC AUC | 0.84+ (5-fold CV, group-aware) |
| Utilization forecast MAPE (Prophet) | < 1.0% across all device types |
| Features engineered | 67 (rolling stats, lags, interaction terms, anomaly flags) |
| Devices simulated | 12,000 MRI + CT devices across 200 hospital sites |
| Drift detection threshold (PSI) | 0.20 (firmware upgrade simulation) |

---

## Architecture

```
Raw telemetry (Parquet)
        │
        ▼
Feature Engineering (PySpark / Pandas)
  ├── Rolling stats: 3/7/14-day windows
  ├── Lag features: 1/2/3/7-day lags
  ├── Anomaly flags: vibration spike, temp exceedance, helium low
  ├── Interaction terms: sensor × age, sensor × vibration
  └── Trend slopes: 7-day linear regression on temp + vibration
        │
        ├──▶ XGBoost Fault Classifier
        │       ├── SHAP explainability
        │       ├── MLflow experiment tracking
        │       └── Registered model → FastAPI endpoint
        │
        └──▶ SARIMA / Prophet Utilization Forecasting
                ├── Per device type
                └── MLflow run comparison
```

---

## Project Structure

```
medical-device-predictive-maintenance/
├── data/
│   ├── generate_telemetry.py     # Synthetic MRI/CT telemetry generator
│   ├── raw/                      # Raw parquet output
│   └── processed/                # Feature-engineered parquet
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory analysis + class imbalance
│   ├── 02_fault_detection.ipynb  # End-to-end model walkthrough
│   ├── 03_utilization_forecast.ipynb
│   └── 04_shap_explainability.ipynb
├── src/
│   ├── feature_engineering.py   # PySpark + Pandas feature pipeline
│   ├── train_fault_model.py      # XGBoost + MLflow + Optuna
│   ├── train_forecast_model.py   # SARIMA + Prophet per device type
│   └── drift_monitor.py          # PSI drift detection
├── api/
│   └── main.py                   # FastAPI scoring endpoint
├── mlflow_runs/                  # MLflow experiment artifacts
├── Dockerfile
└── requirements.txt
```

---

## Quickstart

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Generate synthetic telemetry**
```bash
python data/generate_telemetry.py
# Output: data/raw/telemetry.parquet  (360K rows, 12K devices × 90 days)
```

**3. Run feature engineering**
```bash
PYTHONPATH=. python src/feature_engineering.py
# Output: data/processed/features.parquet  (67 features)
```

**4. Train fault detection model**
```bash
PYTHONPATH=. python src/train_fault_model.py
# Runs 5-fold group-aware CV, logs to MLflow, registers model
```

**5. Train utilization forecast models**
```bash
PYTHONPATH=. python src/train_forecast_model.py
# Trains SARIMA + Prophet per device type, saves Prophet models as JSON
```

**6. Run drift monitoring**
```bash
PYTHONPATH=. python src/drift_monitor.py
# Simulates firmware upgrade drift, computes PSI scores
```

**7. Start scoring API**
```bash
uvicorn api.main:app --reload --port 8000
# API docs at http://localhost:8000/docs
```

**8. View MLflow UI**
```bash
mlflow ui --backend-store-uri file://$(pwd)/mlflow_runs
# Dashboard at http://localhost:5000
```

**9. Docker**
```bash
docker build -t predictive-maintenance .
docker run -p 8000:8000 predictive-maintenance
```

---

## API Usage

**Single device prediction:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "device_id": "DEV_00123",
    "device_type": "MRI_3T",
    "age_years": 8.5,
    "temperature_c": 54.2,
    "vibration_rms": 0.31,
    "error_count": 5,
    "usage_hours": 19.0,
    "utilization_rate": 0.76,
    "helium_pct": 81.5,
    "firmware_version": "v4.3"
  }'
```

**Response:**
```json
{
  "device_id": "DEV_00123",
  "fault_probability": 0.7341,
  "risk_tier": "high",
  "top_risk_drivers": [
    {"feature": "helium_low_flag",  "shap_value": 0.312, "direction": "increases_risk"},
    {"feature": "vib_spike_flag",   "shap_value": 0.287, "direction": "increases_risk"},
    {"feature": "temp_x_age",       "shap_value": 0.201, "direction": "increases_risk"},
    {"feature": "error_burst_flag", "shap_value": 0.189, "direction": "increases_risk"},
    {"feature": "age_years",        "shap_value": 0.143, "direction": "increases_risk"}
  ],
  "model_version": "fault_detector_xgb/v1"
}
```

---

## Key Design Decisions

**Group-aware cross-validation** — `StratifiedGroupKFold` partitions by `device_id`, ensuring no device appears in both train and validation. Prevents data leakage from correlated time-series rows of the same device.

**`scale_pos_weight` for class imbalance** — fault rate ~12-15%, handled natively by XGBoost's `scale_pos_weight` rather than over/undersampling, which is more appropriate for time-series sensor data.

**PySpark feature pipeline** — runs in `local[*]` mode for development; swap `SparkSession.master()` to EMR or Databricks cluster config for production scale. Same code, no refactoring.

**SHAP explainability** — every prediction includes top risk drivers for biomedical engineering teams and FDA audit trail requirements.

**Prophet over SARIMA** — Prophet outperforms SARIMA consistently (MAPE ~0.8–1.0% vs ~1.0–1.3%) because weekly hospital utilization cycles are well-captured by Prophet's additive seasonality decomposition.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Feature engineering | Python, PySpark, Pandas, NumPy |
| Modeling | XGBoost, scikit-learn, statsmodels, Prophet |
| Explainability | SHAP |
| Experiment tracking | MLflow |
| Hyperparameter tuning | Optuna |
| Serving | FastAPI, Uvicorn |
| Containerization | Docker |
| Drift detection | PSI (Population Stability Index) |

---

## Domain Context

Medical imaging devices (MRI, CT) are high-capital assets ($1M–$3M each) where unplanned downtime directly disrupts patient care. Predictive maintenance models in this domain must:

- Meet **ISO 13485** medical device quality management requirements
- Comply with **HIPAA** for any patient-adjacent data
- Maintain **explainability** for biomedical engineering review
- Handle **firmware upgrades** that cause distribution shifts in sensor readings

The drift monitoring module (`drift_monitor.py`) directly addresses the firmware upgrade scenario, using PSI to detect when post-upgrade sensor distributions diverge from training data and signal retraining.
