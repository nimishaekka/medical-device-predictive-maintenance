"""
drift_monitor.py

Production drift detection for the fault prediction model.
Computes Population Stability Index (PSI) on input feature distributions
and concept drift metrics on model predictions.

Simulates a firmware upgrade scenario — the kind of drift event mentioned
in the GE Healthcare resume bullet: "predictive stability across device
firmware upgrades."

Usage:
    python src/drift_monitor.py
    python src/drift_monitor.py --psi_threshold 0.15
"""

import argparse
import json
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FEATURES_PATH = "data/processed/features.parquet"
MLFLOW_URI    = "mlflow_runs"
EXPERIMENT    = "drift_monitoring"
REPORT_DIR    = Path("mlflow_runs/drift_reports")

# PSI thresholds (industry standard for credit/insurance scoring):
#   PSI < 0.10  → no significant drift
#   PSI 0.10–0.25 → moderate shift, monitor closely
#   PSI > 0.25  → major shift, trigger retraining
PSI_THRESHOLDS = {"low": 0.10, "high": 0.20}

# Features most sensitive to firmware changes
MONITORED_FEATURES = [
    "temperature_c", "vibration_rms", "error_count",
    "temp_mean_7d", "vib_mean_7d", "error_sum_7d",
    "temp_slope_7d", "vib_slope_7d",
    "utilization_rate", "usage_hours",
]


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Population Stability Index between two distributions.
    PSI = sum((actual_pct - expected_pct) * ln(actual_pct / expected_pct))

    Args:
        expected: reference distribution (e.g. training data)
        actual:   monitoring distribution (e.g. post-firmware data)
        n_bins:   number of equal-width bins

    Returns:
        PSI score (float)
    """
    # Create bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    breakpoints = np.unique(breakpoints)  # remove duplicate edges

    if len(breakpoints) < 3:
        return 0.0  # constant feature — no drift by definition

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts   = np.histogram(actual,   bins=breakpoints)[0]

    # Convert to proportions, clip to avoid log(0)
    expected_pct = np.clip(expected_counts / len(expected), 1e-6, None)
    actual_pct   = np.clip(actual_counts   / len(actual),   1e-6, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(float(psi), 6)


def simulate_firmware_drift(df: pd.DataFrame, drift_strength: float = 0.3) -> pd.DataFrame:
    """
    Simulates post-firmware-upgrade data distribution shift.
    In production this would be real incoming data.

    Firmware upgrades in imaging devices typically affect:
    - Temperature baselines (recalibration)
    - Error code thresholds (new firmware resets error counters differently)
    - Utilization measurement precision (software update changes rounding)
    """
    rng = np.random.default_rng(2024)
    df_post = df.copy()

    # Simulate firmware effect: temperature reporting +2°C on MRI devices
    mri_mask = df_post["is_mri"] == 1
    df_post.loc[mri_mask, "temperature_c"] += (
        rng.normal(2.0, 0.5, mri_mask.sum()) * drift_strength
    )
    df_post.loc[mri_mask, "temp_mean_7d"] += (
        rng.normal(1.8, 0.4, mri_mask.sum()) * drift_strength
    )
    df_post.loc[mri_mask, "temp_slope_7d"] += (
        rng.normal(0.1, 0.05, mri_mask.sum()) * drift_strength
    )

    # Error count reset behavior changes post-firmware
    df_post["error_count"] = np.clip(
        df_post["error_count"] * (1 + rng.normal(0, 0.2 * drift_strength, len(df_post))),
        0, None
    ).round().astype(int)
    df_post["error_sum_7d"] = np.clip(
        df_post["error_sum_7d"] * (1 + rng.normal(0, 0.15 * drift_strength, len(df_post))),
        0, None
    )

    # Utilization precision change (new firmware reports 2 decimal places vs 4)
    df_post["utilization_rate"] = df_post["utilization_rate"].round(2)

    return df_post


def compute_feature_drift(
    df_ref: pd.DataFrame,
    df_monitor: pd.DataFrame,
    features: list,
) -> pd.DataFrame:
    """
    Computes PSI for each monitored feature between reference and monitoring data.
    Returns a DataFrame with drift scores and status flags.
    """
    results = []
    for feat in features:
        if feat not in df_ref.columns or feat not in df_monitor.columns:
            continue

        ref_vals = df_ref[feat].dropna().values.astype(float)
        mon_vals = df_monitor[feat].dropna().values.astype(float)

        psi = compute_psi(ref_vals, mon_vals)

        if psi < PSI_THRESHOLDS["low"]:
            status = "stable"
        elif psi < PSI_THRESHOLDS["high"]:
            status = "warning"
        else:
            status = "alert"

        results.append({
            "feature":         feat,
            "psi_score":       psi,
            "status":          status,
            "ref_mean":        round(float(ref_vals.mean()), 4),
            "monitor_mean":    round(float(mon_vals.mean()), 4),
            "mean_shift_pct":  round((float(mon_vals.mean()) - float(ref_vals.mean()))
                                     / (abs(float(ref_refs := ref_vals.mean())) + 1e-9) * 100, 2),
        })

    return pd.DataFrame(results).sort_values("psi_score", ascending=False)


def compute_prediction_drift(
    model,
    df_ref: pd.DataFrame,
    df_monitor: pd.DataFrame,
    feature_cols: list,
) -> dict:
    """
    Concept drift: compares model score distributions between reference and monitoring sets.
    If the model was trained on ref distribution, high PSI on predictions signals concept drift.
    """
    ref_preds = model.predict_proba(df_ref[feature_cols].fillna(-1).astype(float))[:, 1]
    mon_preds = model.predict_proba(df_monitor[feature_cols].fillna(-1).astype(float))[:, 1]

    pred_psi = compute_psi(ref_preds, mon_preds)

    return {
        "prediction_psi":      pred_psi,
        "ref_mean_score":      round(float(ref_preds.mean()), 4),
        "monitor_mean_score":  round(float(mon_preds.mean()), 4),
        "ref_high_risk_pct":   round(float((ref_preds > 0.5).mean()), 4),
        "monitor_high_risk_pct": round(float((mon_preds > 0.5).mean()), 4),
        "status": (
            "stable"  if pred_psi < PSI_THRESHOLDS["low"]  else
            "warning" if pred_psi < PSI_THRESHOLDS["high"] else
            "alert"
        ),
    }


def generate_drift_report(
    feature_drift: pd.DataFrame,
    prediction_drift: dict,
    drift_strength: float,
) -> dict:
    """Assembles the full drift monitoring report."""
    alert_features   = feature_drift[feature_drift["status"] == "alert"]["feature"].tolist()
    warning_features = feature_drift[feature_drift["status"] == "warning"]["feature"].tolist()

    overall_status = "stable"
    if len(alert_features) > 0 or prediction_drift["status"] == "alert":
        overall_status = "alert — retrain recommended"
    elif len(warning_features) > 2 or prediction_drift["status"] == "warning":
        overall_status = "warning — monitor closely"

    return {
        "overall_status":        overall_status,
        "features_monitored":    len(feature_drift),
        "features_stable":       int((feature_drift["status"] == "stable").sum()),
        "features_warning":      int((feature_drift["status"] == "warning").sum()),
        "features_alert":        int((feature_drift["status"] == "alert").sum()),
        "alert_features":        alert_features,
        "warning_features":      warning_features,
        "prediction_psi":        prediction_drift["prediction_psi"],
        "prediction_status":     prediction_drift["status"],
        "mean_score_shift": round(
            (prediction_drift["monitor_mean_score"] or 0.0)
            - (prediction_drift["ref_mean_score"] or 0.0), 4
        ),
        "drift_simulation_strength": drift_strength,
    }


def run_monitoring(
    features_path: str = FEATURES_PATH,
    psi_threshold_high: float = PSI_THRESHOLDS["high"],
    drift_strength: float = 0.3,
) -> dict:
    """Full monitoring pipeline."""
    print(f"\n── Loading feature data ──────────────────────────────────────")
    df = pd.read_parquet(features_path)

    drop = ["days_since_fault", "fault_lag1", "fault_lag2", "fault_lag3", "fault_lag7"]
    from src.feature_engineering import get_feature_columns
    fcols = [c for c in get_feature_columns() if c not in drop and c in df.columns]
    df["helium_pct"] = df["helium_pct"].fillna(-1)

    # Reference = first 60% of data (training window)
    # Monitor   = last 40% (simulates post-deployment monitoring window)
    split_idx  = int(len(df) * 0.60)
    df_ref     = df.iloc[:split_idx].copy()
    df_monitor_base = df.iloc[split_idx:].copy()

    # Simulate firmware upgrade drift on the monitoring window
    df_monitor = simulate_firmware_drift(df_monitor_base, drift_strength=drift_strength)

    print(f"  Reference rows:   {len(df_ref):,}")
    print(f"  Monitor rows:     {len(df_monitor):,}")
    print(f"  Drift simulation: firmware upgrade (strength={drift_strength})")

    # ── Feature drift ────────────────────────────────────────────────────────
    print(f"\n── Feature drift (PSI) ───────────────────────────────────────")
    feature_drift = compute_feature_drift(df_ref, df_monitor, MONITORED_FEATURES)
    print(feature_drift[["feature", "psi_score", "status", "ref_mean",
                          "monitor_mean", "mean_shift_pct"]].to_string(index=False))

    # ── Prediction drift (needs trained model) ───────────────────────────────
    print(f"\n── Prediction drift ──────────────────────────────────────────")
    pred_drift_result = {"prediction_psi": None, "status": "no_model", "ref_mean_score": None,
                         "monitor_mean_score": None, "ref_high_risk_pct": None,
                         "monitor_high_risk_pct": None}
    try:
        import mlflow.xgboost
        mlflow.set_tracking_uri(f"file://{Path(MLFLOW_URI).resolve()}")
        model_uri = "models:/fault_detector_xgb/1"
        model = mlflow.xgboost.load_model(model_uri)
        pred_drift_result = compute_prediction_drift(model, df_ref, df_monitor, fcols)
        print(f"  Prediction PSI:        {pred_drift_result['prediction_psi']:.4f}  "
              f"→  {pred_drift_result['status'].upper()}")
        print(f"  Ref mean score:        {pred_drift_result['ref_mean_score']:.4f}")
        print(f"  Monitor mean score:    {pred_drift_result['monitor_mean_score']:.4f}")
        print(f"  Ref high-risk %:       {pred_drift_result['ref_high_risk_pct']:.2%}")
        print(f"  Monitor high-risk %:   {pred_drift_result['monitor_high_risk_pct']:.2%}")
    except Exception as e:
        print(f"  No trained model found in registry ({e}). Skipping prediction drift.")
        print(f"  Run train_fault_model.py first to enable prediction drift monitoring.")

    # ── Report ───────────────────────────────────────────────────────────────
    report = generate_drift_report(feature_drift, pred_drift_result, drift_strength)

    print(f"\n── Drift Report ──────────────────────────────────────────────")
    print(f"  Overall status:       {report['overall_status'].upper()}")
    print(f"  Features stable:      {report['features_stable']}/{report['features_monitored']}")
    print(f"  Features warning:     {report['features_warning']}")
    print(f"  Features alert:       {report['features_alert']}")
    if report["alert_features"]:
        print(f"  Alert features:       {', '.join(report['alert_features'])}")
    if report["warning_features"]:
        print(f"  Warning features:     {', '.join(report['warning_features'])}")

    # ── Log to MLflow ─────────────────────────────────────────────────────────
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file://{Path(MLFLOW_URI).resolve()}")
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="drift_check_firmware_upgrade"):
        mlflow.log_param("drift_strength",     drift_strength)
        mlflow.log_param("psi_threshold_low",  PSI_THRESHOLDS["low"])
        mlflow.log_param("psi_threshold_high", psi_threshold_high)
        mlflow.log_param("overall_status",     report["overall_status"])

        mlflow.log_metric("features_alert",    report["features_alert"])
        mlflow.log_metric("features_warning",  report["features_warning"])
        mlflow.log_metric("mean_psi",
            round(float(feature_drift["psi_score"].mean()), 4))
        mlflow.log_metric("max_psi",
            round(float(feature_drift["psi_score"].max()), 4))

        if pred_drift_result.get("prediction_psi") is not None:
            mlflow.log_metric("prediction_psi",     pred_drift_result["prediction_psi"])
            mlflow.log_metric("mean_score_shift",   report["mean_score_shift"])

        # Save full report
        report_path = REPORT_DIR / "drift_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact(str(report_path))

        feature_drift_path = REPORT_DIR / "feature_drift_scores.csv"
        feature_drift.to_csv(feature_drift_path, index=False)
        mlflow.log_artifact(str(feature_drift_path))

    print(f"\n  Report saved to: {REPORT_DIR}/drift_report.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run drift monitoring checks")
    parser.add_argument("--features_path",     default=FEATURES_PATH)
    parser.add_argument("--psi_threshold",     type=float, default=PSI_THRESHOLDS["high"],
                        help="PSI alert threshold (default: 0.20)")
    parser.add_argument("--drift_strength",    type=float, default=0.3,
                        help="Simulated firmware drift strength 0-1 (default: 0.3)")
    args = parser.parse_args()

    run_monitoring(
        features_path=args.features_path,
        psi_threshold_high=args.psi_threshold,
        drift_strength=args.drift_strength,
    )
