"""
api/main.py

FastAPI scoring endpoint for the medical device fault prediction model.
Accepts sensor readings, runs feature engineering, and returns:
  - fault_probability: float 0-1
  - risk_tier: low / medium / high / critical
  - top_risk_drivers: top SHAP features explaining the score

Run locally:
    uvicorn api.main:app --reload --port 8000

Example request:
    curl -X POST http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      -d '{
        "device_id": "DEV_00001",
        "device_type": "MRI_3T",
        "age_years": 7.5,
        "temperature_c": 52.3,
        "vibration_rms": 0.28,
        "error_count": 4,
        "usage_hours": 18.2,
        "utilization_rate": 0.72,
        "helium_pct": 83.0
      }'
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import mlflow.xgboost
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import warnings
warnings.filterwarnings("ignore")

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Medical Device Fault Prediction API",
    description=(
        "Predicts fault probability for MRI and CT imaging devices using "
        "XGBoost trained on 12K+ device telemetry. "
        "Built to demonstrate predictive maintenance methodology from GE Healthcare work."
    ),
    version="1.0.0",
)

MLFLOW_URI  = "mlflow_runs"
MODEL_URI   = "models:/fault_detector_xgb/1"
_model      = None   # lazy loaded on first request

RISK_TIERS = {
    "low":      (0.00, 0.25),
    "medium":   (0.25, 0.50),
    "high":     (0.50, 0.75),
    "critical": (0.75, 1.00),
}

FW_RANK = {"v3.8": 0, "v3.9": 1, "v4.0": 2, "v4.1": 3, "v4.2": 4, "v4.3": 5, "v5.0": 6}
DT_ENC  = {"MRI_1.5T": 0, "MRI_3T": 1, "CT_64slice": 2, "CT_128slice": 3, "CT_256slice": 4}


# ── Request / Response models ─────────────────────────────────────────────────

class DeviceReading(BaseModel):
    """Single-device sensor reading for fault scoring."""
    device_id:        str          = Field(...,  example="DEV_00001")
    device_type:      str          = Field(...,  example="MRI_3T",
                                          description="One of: MRI_1.5T, MRI_3T, CT_64slice, CT_128slice, CT_256slice")
    age_years:        float        = Field(...,  ge=0, le=20,  example=7.5)
    temperature_c:    float        = Field(...,  example=52.3)
    vibration_rms:    float        = Field(...,  ge=0,         example=0.28)
    error_count:      int          = Field(...,  ge=0,         example=4)
    usage_hours:      float        = Field(...,  ge=0, le=24,  example=18.2)
    utilization_rate: float        = Field(...,  ge=0, le=1,   example=0.72)
    helium_pct:       Optional[float] = Field(None, ge=0, le=100, example=83.0,
                                              description="Required for MRI devices; null for CT")
    firmware_version: Optional[str]   = Field(None, example="v4.3")
    manufacturer:     Optional[str]   = Field(None, example="GE")


class FaultPrediction(BaseModel):
    device_id:          str
    fault_probability:  float
    risk_tier:          str
    top_risk_drivers:   list
    model_version:      str = "fault_detector_xgb/v1"
    warning:            Optional[str] = None


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    version:       str


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model():
    global _model
    if _model is not None:
        return _model
    try:
        mlflow.set_tracking_uri(f"file://{Path(MLFLOW_URI).resolve()}")
        _model = mlflow.xgboost.load_model(MODEL_URI)
        print(f"Model loaded: {MODEL_URI}")
        return _model
    except Exception as e:
        print(f"Model load failed: {e}")
        return None


# ── Feature construction ──────────────────────────────────────────────────────

def build_single_row_features(reading: DeviceReading) -> pd.DataFrame:
    """
    Constructs feature vector for a single real-time reading.
    For rolling/lag features we use the point-in-time values as proxies
    (in production these would be fetched from a feature store).
    """
    is_mri = int("MRI" in reading.device_type)
    he     = reading.helium_pct if reading.helium_pct is not None else -1.0
    fw     = FW_RANK.get(reading.firmware_version or "v4.1", 3)
    dt_enc = DT_ENC.get(reading.device_type, 2)
    age    = reading.age_years

    temp = reading.temperature_c
    vib  = reading.vibration_rms
    errs = reading.error_count

    # Baseline approximations for rolling features (single-reading inference)
    # In production: fetch from feature store keyed on device_id
    temp_base_approx = {0: 38, 1: 42, 2: 35, 3: 36.5, 4: 38}.get(dt_enc, 38) * (1 + min(age/12,1)*0.3)
    vib_base_approx  = {0: 0.12, 1: 0.15, 2: 0.10, 3: 0.11, 4: 0.13}.get(dt_enc, 0.12) * (1 + min(age/12,1)*0.4)

    features = {
        # Raw sensors
        "temperature_c":       temp,
        "vibration_rms":       vib,
        "usage_hours":         reading.usage_hours,
        "utilization_rate":    reading.utilization_rate,
        "error_count":         errs,
        "age_years":           age,
        "helium_pct":          he,

        # Rolling approximations (current value as proxy for all windows)
        **{f"temp_mean_{w}d":  temp     for w in [3, 7, 14]},
        **{f"temp_std_{w}d":   1.5      for w in [3, 7, 14]},
        **{f"temp_max_{w}d":   temp     for w in [3, 7, 14]},
        **{f"vib_mean_{w}d":   vib      for w in [3, 7, 14]},
        **{f"vib_max_{w}d":    vib      for w in [3, 7, 14]},
        **{f"vib_std_{w}d":    0.02     for w in [3, 7, 14]},
        **{f"error_sum_{w}d":  errs * w for w in [3, 7, 14]},
        **{f"error_mean_{w}d": errs     for w in [3, 7, 14]},

        # Lags (using current as proxy)
        **{f"temp_lag{l}":     temp for l in [1, 2, 3, 7]},
        **{f"vib_lag{l}":      vib  for l in [1, 2, 3, 7]},
        **{f"error_lag{l}":    errs for l in [1, 2, 3, 7]},

        # Trend (zero for single reading — no history)
        "temp_slope_7d":       0.0,
        "vib_slope_7d":        0.0,

        # Anomaly flags
        "temp_spike_flag":     int(temp > temp_base_approx * 1.18),
        "vib_spike_flag":      int(vib  > vib_base_approx  * 2.0),
        "error_burst_flag":    int(errs >= 3),
        "helium_low_flag":     int(is_mri and he < 85),

        # Interactions
        "temp_x_age":          temp * age,
        "vib_x_age":           vib  * age,
        "usage_x_age":         reading.usage_hours * age,
        "error_x_vib":         errs * vib,

        # Time-since (unknown at inference — use neutral value)
        "days_since_error":    0 if errs > 0 else 5,
        "cumulative_usage_hours": reading.usage_hours * 365 * (age / 2),
        "usage_intensity_ratio":  reading.utilization_rate,

        # Calendar (unknown at inference — use midweek default)
        "is_weekend":          0,
        "is_monday":           0,

        # Encoded categoricals
        "device_type_enc":     dt_enc,
        "is_mri":              is_mri,
        "manufacturer_enc":    {"GE": 0, "Siemens": 1, "Philips": 2, "Canon": 3}.get(
                                   reading.manufacturer or "GE", 0),
        "firmware_rank":       fw,
    }

    return pd.DataFrame([features]).astype(float)


def get_risk_tier(prob: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= prob < hi:
            return tier
    return "critical"


def get_top_shap_drivers(model, X: pd.DataFrame, n: int = 5) -> list:
    """Returns top N features by SHAP value magnitude."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        vals = np.abs(shap_values[0])
        top_idx = vals.argsort()[::-1][:n]
        return [
            {
                "feature":    X.columns[i],
                "shap_value": round(float(shap_values[0][i]), 4),
                "direction":  "increases_risk" if shap_values[0][i] > 0 else "decreases_risk",
            }
            for i in top_idx
        ]
    except Exception:
        # SHAP fallback: use feature importances from model
        fi = model.feature_importances_
        top_idx = fi.argsort()[::-1][:n]
        return [{"feature": X.columns[i], "shap_value": None, "direction": "unknown"}
                for i in top_idx]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Liveness + model readiness check."""
    model = load_model()
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        version="1.0.0",
    )


@app.post("/predict", response_model=FaultPrediction)
def predict_fault(reading: DeviceReading):
    """
    Predict fault probability for a single device sensor reading.
    Returns probability, risk tier, and top SHAP-based risk drivers.
    """
    model = load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train_fault_model.py first.",
        )

    # Validate device type
    if reading.device_type not in DT_ENC:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown device_type '{reading.device_type}'. "
                   f"Valid: {list(DT_ENC.keys())}",
        )

    # MRI requires helium
    warning = None
    if "MRI" in reading.device_type and reading.helium_pct is None:
        warning = "helium_pct not provided for MRI device — helium features set to default."

    # Build features and score
    X = build_single_row_features(reading)
    prob = float(model.predict_proba(X)[0, 1])
    tier = get_risk_tier(prob)
    drivers = get_top_shap_drivers(model, X, n=5)

    return FaultPrediction(
        device_id=reading.device_id,
        fault_probability=round(prob, 4),
        risk_tier=tier,
        top_risk_drivers=drivers,
        warning=warning,
    )


@app.post("/predict/batch")
def predict_batch(readings: list[DeviceReading]):
    """Score multiple devices in one call (max 500)."""
    if len(readings) > 500:
        raise HTTPException(status_code=422, detail="Batch size limit: 500 devices.")

    model = load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    results = []
    for reading in readings:
        try:
            X    = build_single_row_features(reading)
            prob = float(model.predict_proba(X)[0, 1])
            results.append({
                "device_id":         reading.device_id,
                "fault_probability": round(prob, 4),
                "risk_tier":         get_risk_tier(prob),
            })
        except Exception as e:
            results.append({"device_id": reading.device_id, "error": str(e)})

    return {"predictions": results, "count": len(results)}


@app.get("/model/info")
def model_info():
    """Returns loaded model metadata."""
    model = load_model()
    if model is None:
        return {"loaded": False}
    return {
        "loaded":         True,
        "model_uri":      MODEL_URI,
        "n_estimators":   int(model.get_params().get("n_estimators", "?")),
        "max_depth":      int(model.get_params().get("max_depth", "?")),
        "risk_tiers":     RISK_TIERS,
    }
