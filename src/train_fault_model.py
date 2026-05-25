"""
train_fault_model.py

Trains an XGBoost binary classifier for MRI/CT device fault prediction.
Handles class imbalance via scale_pos_weight. Logs all experiments to MLflow.
Saves best model to MLflow model registry.

Usage:
    python src/train_fault_model.py
    python src/train_fault_model.py --tune          # with Optuna hyperparameter search
    python src/train_fault_model.py --n_trials 30   # tune with 30 trials
"""

import argparse
import json
import warnings
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, classification_report,
    confusion_matrix, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

warnings.filterwarnings("ignore")

sys_path = Path(__file__).parent.parent
import sys; sys.path.insert(0, str(sys_path))
from src.feature_engineering import build_features, get_feature_columns

# ── paths ──────────────────────────────────────────────────────────────────────
FEATURES_PATH  = "data/processed/features.parquet"
RAW_PATH       = "data/raw/telemetry.parquet"
MLFLOW_URI     = "mlflow_runs"
EXPERIMENT     = "fault_detection_xgboost"

# ── default hyperparameters ────────────────────────────────────────────────────
DEFAULT_PARAMS = {
    "n_estimators":     400,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma":            0.1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "tree_method":      "hist",
    "eval_metric":      "aucpr",
    "random_state":     42,
}


def load_data(features_path: str) -> tuple:
    """Load features, return X, y, groups (device_id for group-aware CV)."""
    if not Path(features_path).exists():
        print(f"Features not found at {features_path}. Running feature engineering...")
        build_features(
            input_path=RAW_PATH,
            output_path=features_path,
            use_spark=False,
        )

    df = pd.read_parquet(features_path)

    feature_cols = get_feature_columns()
    available = [c for c in feature_cols if c in df.columns]

    # Impute helium_pct NaN (CT devices) with -1 — XGBoost handles this natively
    df["helium_pct"] = df["helium_pct"].fillna(-1)

    X = df[available].copy()
    y = df["fault_label"].values
    groups = df["device_id"].values

    print(f"  Features: {X.shape[1]} | Rows: {len(X):,} | Fault rate: {y.mean():.2%}")
    return X, y, groups, df


def compute_metrics(y_true, y_pred_proba, threshold: float = 0.5) -> dict:
    """Computes all metrics logged to MLflow."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)
    roc    = roc_auc_score(y_true, y_pred_proba)
    avg_p  = average_precision_score(y_true, y_pred_proba)
    cm     = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "roc_auc":          round(roc, 4),
        "pr_auc":           round(pr_auc, 4),
        "avg_precision":    round(avg_p, 4),
        "precision":        round(tp / (tp + fp + 1e-9), 4),
        "recall":           round(tp / (tp + fn + 1e-9), 4),
        "f1":               round(2 * tp / (2 * tp + fp + fn + 1e-9), 4),
        "specificity":      round(tn / (tn + fp + 1e-9), 4),
        "true_positives":   int(tp),
        "false_positives":  int(fp),
        "false_negatives":  int(fn),
        "true_negatives":   int(tn),
    }


def cross_validate(X, y, groups, params: dict, n_splits: int = 5) -> dict:
    """
    StratifiedGroupKFold — ensures:
      1. Same device doesn't appear in both train and val (prevents data leakage)
      2. Fault rate is balanced across folds
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Compute scale_pos_weight from training class ratio
    neg, pos = np.bincount(y)
    scale_pos_weight = neg / pos
    print(f"  Class ratio (neg/pos): {scale_pos_weight:.1f}x → used as scale_pos_weight")

    fold_metrics = []
    models = []

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            verbosity=0,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        proba = model.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, proba)
        metrics["fold"] = fold + 1
        fold_metrics.append(metrics)
        models.append(model)

        print(f"  Fold {fold+1}/{n_splits}  AUC={metrics['roc_auc']:.4f}  "
              f"PR-AUC={metrics['pr_auc']:.4f}  "
              f"Recall={metrics['recall']:.4f}  "
              f"Precision={metrics['precision']:.4f}")

    # Average metrics across folds
    avg = {
        k: round(np.mean([m[k] for m in fold_metrics]), 4)
        for k in fold_metrics[0]
        if k != "fold"
    }
    avg["cv_std_auc"] = round(np.std([m["roc_auc"] for m in fold_metrics]), 4)

    # Best model = highest AUC fold
    best_idx = np.argmax([m["roc_auc"] for m in fold_metrics])
    return avg, models[best_idx], fold_metrics


def tune_hyperparameters(X, y, groups, n_trials: int = 20) -> dict:
    """Optuna-based hyperparameter search (optional)."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("Optuna not installed. Run: pip install optuna")
        print("Falling back to default parameters.")
        return DEFAULT_PARAMS

    neg, pos = np.bincount(y)
    scale_pos_weight = neg / pos
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 600),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0, 0.5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 2.0),
            "tree_method":      "hist",
            "eval_metric":      "aucpr",
            "random_state":     42,
            "scale_pos_weight": scale_pos_weight,
            "use_label_encoder": False,
            "verbosity": 0,
        }
        aucs = []
        for tr_idx, val_idx in sgkf.split(X, y, groups):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]
            m = xgb.XGBClassifier(**params)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            proba = m.predict_proba(X_val)[:, 1]
            aucs.append(roc_auc_score(y_val, proba))
        return np.mean(aucs)

    print(f"  Running Optuna search: {n_trials} trials...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = DEFAULT_PARAMS.copy()
    best.update(study.best_params)
    print(f"  Best trial AUC: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    return best


def train(
    features_path: str = FEATURES_PATH,
    tune: bool = False,
    n_trials: int = 20,
    run_name: str = "xgb_fault_detector",
) -> str:
    """
    Full training pipeline. Returns MLflow run_id.
    """
    print("\n── Loading data ──────────────────────────────────────────────")
    X, y, groups, df = load_data(features_path)

    # ── optional Optuna tuning ────────────────────────────────────────────────
    if tune:
        print("\n── Hyperparameter tuning ─────────────────────────────────────")
        params = tune_hyperparameters(X, y, groups, n_trials=n_trials)
    else:
        params = DEFAULT_PARAMS.copy()

    # ── MLflow setup ──────────────────────────────────────────────────────────
    Path(MLFLOW_URI).mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"file://{Path(MLFLOW_URI).resolve()}")
    mlflow.set_experiment(EXPERIMENT)

    print("\n── Cross-validation ──────────────────────────────────────────")
    avg_metrics, best_model, fold_metrics = cross_validate(X, y, groups, params)

    print(f"\n── CV Summary ─────────────────────────────────────────────────")
    print(f"  ROC AUC:        {avg_metrics['roc_auc']:.4f} ± {avg_metrics['cv_std_auc']:.4f}")
    print(f"  PR  AUC:        {avg_metrics['pr_auc']:.4f}")
    print(f"  Recall:         {avg_metrics['recall']:.4f}")
    print(f"  Precision:      {avg_metrics['precision']:.4f}")
    print(f"  F1:             {avg_metrics['f1']:.4f}")

    # ── MLflow run ────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=run_name) as run:
        # Log parameters
        mlflow.log_params(params)
        mlflow.log_param("n_features",       X.shape[1])
        mlflow.log_param("n_devices",        len(set(groups)))
        mlflow.log_param("n_rows_train",     len(X))
        mlflow.log_param("fault_rate",       round(y.mean(), 4))
        mlflow.log_param("tuned",            tune)

        # Log averaged CV metrics
        mlflow.log_metrics({f"cv_{k}": v for k, v in avg_metrics.items()})

        # Log individual fold results as JSON artifact
        fold_path = Path("mlflow_runs/fold_metrics.json")
        fold_path.parent.mkdir(exist_ok=True)
        with open(fold_path, "w") as f:
            json.dump(fold_metrics, f, indent=2)
        mlflow.log_artifact(str(fold_path))

        # Log feature importance
        fi = pd.DataFrame({
            "feature":   X.columns,
            "importance": best_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        fi_path = Path("mlflow_runs/feature_importance.csv")
        fi.to_csv(fi_path, index=False)
        mlflow.log_artifact(str(fi_path))

        # Log model to registry
        mlflow.xgboost.log_model(
            best_model,
            artifact_path="model",
            registered_model_name="fault_detector_xgb",
        )

        run_id = run.info.run_id

    print(f"\n── MLflow run logged ─────────────────────────────────────────")
    print(f"  Run ID:    {run_id}")
    print(f"  Tracking:  {MLFLOW_URI}/")
    print(f"  View UI:   mlflow ui --backend-store-uri file://{Path(MLFLOW_URI).resolve()}")

    # ── Print top features ────────────────────────────────────────────────────
    print(f"\n── Top 15 features by importance ─────────────────────────────")
    print(fi.head(15).to_string(index=False))

    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost fault detection model")
    parser.add_argument("--features_path", default=FEATURES_PATH)
    parser.add_argument("--tune",      action="store_true", help="Run Optuna HPO")
    parser.add_argument("--n_trials",  type=int, default=20, help="Optuna trials")
    parser.add_argument("--run_name",  default="xgb_fault_detector")
    args = parser.parse_args()

    run_id = train(
        features_path=args.features_path,
        tune=args.tune,
        n_trials=args.n_trials,
        run_name=args.run_name,
    )
