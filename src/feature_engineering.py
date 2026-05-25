"""
feature_engineering.py

PySpark-based feature pipeline with Pandas fallback for local runs.
Produces rolling statistics, lag features, anomaly flags, and interaction terms
aligned with real-world predictive maintenance feature sets.

Usage:
    from src.feature_engineering import build_features
    df_features = build_features("data/raw/telemetry.parquet", use_spark=False)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


# ── Rolling window configs ─────────────────────────────────────────────────────
WINDOWS = [3, 7, 14]   # days


def build_features(
    input_path: str,
    output_path: Optional[str] = None,
    use_spark: bool = False,
) -> pd.DataFrame:
    """
    Main entry point. Loads raw telemetry, engineers features, returns DataFrame.

    Args:
        input_path:  Path to raw telemetry parquet file.
        output_path: If provided, saves processed features to this parquet path.
        use_spark:   Use PySpark (True) or Pandas (False). Pandas used for local dev.

    Returns:
        DataFrame with all engineered features and fault_label column.
    """
    print(f"Loading data from {input_path}...")
    df = pd.read_parquet(input_path)
    df = df.sort_values(["device_id", "date"]).reset_index(drop=True)
    print(f"  {len(df):,} rows, {df['device_id'].nunique():,} devices loaded.")

    if use_spark:
        return _build_features_spark(df, output_path)
    else:
        return _build_features_pandas(df, output_path)


# ── Pandas pipeline (local / notebook use) ────────────────────────────────────

def _build_features_pandas(df: pd.DataFrame, output_path: Optional[str]) -> pd.DataFrame:
    print("Building features (Pandas mode)...")

    grp = df.groupby("device_id")

    # ── 1. Rolling stats: temperature ────────────────────────────────────────
    for w in WINDOWS:
        df[f"temp_mean_{w}d"]  = grp["temperature_c"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).mean()
        )
        df[f"temp_std_{w}d"]   = grp["temperature_c"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).std().fillna(0)
        )
        df[f"temp_max_{w}d"]   = grp["temperature_c"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).max()
        )

    # ── 2. Rolling stats: vibration ──────────────────────────────────────────
    for w in WINDOWS:
        df[f"vib_mean_{w}d"]   = grp["vibration_rms"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).mean()
        )
        df[f"vib_max_{w}d"]    = grp["vibration_rms"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).max()
        )
        df[f"vib_std_{w}d"]    = grp["vibration_rms"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).std().fillna(0)
        )

    # ── 3. Rolling stats: error counts ───────────────────────────────────────
    for w in WINDOWS:
        df[f"error_sum_{w}d"]  = grp["error_count"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).sum()
        )
        df[f"error_mean_{w}d"] = grp["error_count"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).mean()
        )

    # ── 4. Lag features ──────────────────────────────────────────────────────
    for lag in [1, 2, 3, 7]:
        df[f"temp_lag{lag}"]      = grp["temperature_c"].shift(lag)
        df[f"vib_lag{lag}"]       = grp["vibration_rms"].shift(lag)
        df[f"error_lag{lag}"]     = grp["error_count"].shift(lag)
        df[f"fault_lag{lag}"]     = grp["fault_label"].shift(lag)   # prior fault history

    # ── 5. Trend features (slope over 7-day window) ──────────────────────────
    def rolling_slope(series, window=7):
        """Linear regression slope over rolling window — captures deterioration trends."""
        def slope(x):
            if len(x) < 2:
                return 0.0
            t = np.arange(len(x))
            m = np.polyfit(t, x, 1)[0]
            return m
        return series.shift(1).rolling(window, min_periods=2).apply(slope, raw=True).fillna(0)

    df["temp_slope_7d"] = grp["temperature_c"].transform(rolling_slope)
    df["vib_slope_7d"]  = grp["vibration_rms"].transform(rolling_slope)

    # ── 6. Anomaly flags ─────────────────────────────────────────────────────
    # Temperature spike: today's temp > device's 7-day mean + 2 std
    df["temp_spike_flag"]  = (
        df["temperature_c"] > df["temp_mean_7d"] + 2 * df["temp_std_7d"]
    ).astype(int)

    # Vibration spike: above 0.22 mm/s RMS (known fault threshold in literature)
    df["vib_spike_flag"]   = (df["vibration_rms"] > 0.22).astype(int)

    # Error burst: 3+ errors in rolling 3-day window
    df["error_burst_flag"] = (df["error_sum_3d"] >= 3).astype(int)

    # Helium low flag (MRI only)
    df["helium_low_flag"]  = (
        df["helium_pct"].notna() & (df["helium_pct"] < 85.0)
    ).astype(int)

    # ── 7. Interaction features ──────────────────────────────────────────────
    df["temp_x_age"]       = df["temperature_c"] * df["age_years"]
    df["vib_x_age"]        = df["vibration_rms"]  * df["age_years"]
    df["usage_x_age"]      = df["usage_hours"]    * df["age_years"]
    df["error_x_vib"]      = df["error_count"]    * df["vibration_rms"]

    # ── 8. Time since last error / fault ────────────────────────────────────
    def days_since_event(series):
        """Returns days since last non-zero value (errors or faults)."""
        result = []
        counter = 99   # default: no prior event seen
        for val in series:
            if val > 0:
                counter = 0
            result.append(counter)
            counter = min(counter + 1, 99)
        return result

    df["days_since_error"] = grp["error_count"].transform(days_since_event)
    df["days_since_fault"] = grp["fault_label"].transform(days_since_event)

    # ── 9. Cumulative usage / device age proxy ───────────────────────────────
    df["cumulative_usage_hours"] = grp["usage_hours"].transform("cumsum")
    df["usage_intensity_ratio"]  = df["usage_hours"] / (df["cumulative_usage_hours"] + 1)

    # ── 10. Calendar features ────────────────────────────────────────────────
    df["is_weekend"]       = (df["day_of_week"] >= 5).astype(int)
    df["is_monday"]        = (df["day_of_week"] == 0).astype(int)   # post-weekend spikes

    # ── 11. Categorical encodings ────────────────────────────────────────────
    df["device_type_enc"]  = df["device_type"].map({
        "MRI_1.5T": 0, "MRI_3T": 1,
        "CT_64slice": 2, "CT_128slice": 3, "CT_256slice": 4
    })
    df["is_mri"]           = df["device_type"].str.startswith("MRI").astype(int)
    df["manufacturer_enc"] = df["manufacturer"].map({"GE": 0, "Siemens": 1, "Philips": 2, "Canon": 3})

    # Firmware recency (higher = newer firmware)
    fw_rank = {"v3.8": 0, "v3.9": 1, "v4.0": 2, "v4.1": 3, "v4.2": 4, "v4.3": 5, "v5.0": 6}
    df["firmware_rank"]    = df["firmware_version"].map(fw_rank).fillna(3)

    # ── 12. Fill NaN from lags/rolling on first rows ─────────────────────────
    lag_cols = [c for c in df.columns if "lag" in c or "slope" in c]
    df[lag_cols] = df[lag_cols].fillna(0)

    df = df.dropna(subset=["temp_mean_3d"])   # drop very first rows per device

    feature_cols = get_feature_columns()
    n_features = len([c for c in feature_cols if c in df.columns])
    print(f"  Feature engineering complete: {n_features} features, {len(df):,} rows.")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        print(f"  Saved to {output_path}")

    return df


def get_feature_columns() -> list:
    """
    Returns the canonical list of model input features.
    Excludes IDs, dates, target, and raw categoricals.
    """
    cols = []

    # Raw sensors
    cols += ["temperature_c", "vibration_rms", "usage_hours",
             "utilization_rate", "error_count", "age_years"]
    cols += ["helium_pct"]   # NaN for CT devices — imputed during training

    # Rolling stats
    for sensor, tag in [("temp", "temp"), ("vib", "vib"), ("error", "error")]:
        for w in WINDOWS:
            if sensor == "error":
                cols += [f"error_sum_{w}d", f"error_mean_{w}d"]
            elif sensor == "temp":
                cols += [f"temp_mean_{w}d", f"temp_std_{w}d", f"temp_max_{w}d"]
            elif sensor == "vib":
                cols += [f"vib_mean_{w}d", f"vib_max_{w}d", f"vib_std_{w}d"]

    # Lag features
    for lag in [1, 2, 3, 7]:
        cols += [f"temp_lag{lag}", f"vib_lag{lag}",
                 f"error_lag{lag}", f"fault_lag{lag}"]

    # Trend
    cols += ["temp_slope_7d", "vib_slope_7d"]

    # Flags
    cols += ["temp_spike_flag", "vib_spike_flag",
             "error_burst_flag", "helium_low_flag"]

    # Interactions
    cols += ["temp_x_age", "vib_x_age", "usage_x_age", "error_x_vib"]

    # Time-since
    cols += ["days_since_error", "days_since_fault"]

    # Usage
    cols += ["cumulative_usage_hours", "usage_intensity_ratio"]

    # Calendar
    cols += ["is_weekend", "is_monday"]

    # Encoded categoricals
    cols += ["device_type_enc", "is_mri", "manufacturer_enc", "firmware_rank"]

    return cols


# ── PySpark pipeline (production / cluster use) ───────────────────────────────

def _build_features_spark(df: pd.DataFrame, output_path: Optional[str]) -> pd.DataFrame:
    """
    PySpark implementation — same feature set, runs on Spark cluster.
    Uses local[*] mode when no cluster is configured.
    In production: replace master("local[*]") with EMR/Databricks cluster config.
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
        from pyspark.sql.window import Window
    except ImportError:
        print("PySpark not available — falling back to Pandas mode.")
        return _build_features_pandas(df, output_path)

    print("Initializing Spark session (local mode)...")
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("PredictiveMaintenance_FeatureEngineering")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    sdf = spark.createDataFrame(df)

    # Window partitioned by device, ordered by date
    w_device = Window.partitionBy("device_id").orderBy("date")

    # Rolling windows (Spark uses rowsBetween with preceding days)
    def rolling_w(col_name, w):
        return Window.partitionBy("device_id").orderBy("date").rowsBetween(-w, -1)

    for w in WINDOWS:
        sdf = sdf.withColumn(f"temp_mean_{w}d",  F.avg("temperature_c").over(rolling_w("temperature_c", w)))
        sdf = sdf.withColumn(f"temp_max_{w}d",   F.max("temperature_c").over(rolling_w("temperature_c", w)))
        sdf = sdf.withColumn(f"vib_mean_{w}d",   F.avg("vibration_rms").over(rolling_w("vibration_rms", w)))
        sdf = sdf.withColumn(f"vib_max_{w}d",    F.max("vibration_rms").over(rolling_w("vibration_rms", w)))
        sdf = sdf.withColumn(f"error_sum_{w}d",  F.sum("error_count").over(rolling_w("error_count", w)))

    # Lag features
    for lag in [1, 2, 3, 7]:
        sdf = sdf.withColumn(f"temp_lag{lag}",  F.lag("temperature_c", lag).over(w_device))
        sdf = sdf.withColumn(f"vib_lag{lag}",   F.lag("vibration_rms", lag).over(w_device))
        sdf = sdf.withColumn(f"fault_lag{lag}", F.lag("fault_label", lag).over(w_device))

    # Flags
    sdf = sdf.withColumn("vib_spike_flag",   (F.col("vibration_rms") > 0.22).cast("int"))
    sdf = sdf.withColumn("helium_low_flag",  (F.col("helium_pct") < 85.0).cast("int"))
    sdf = sdf.withColumn("error_burst_flag", (F.col("error_sum_3d") >= 3).cast("int"))

    # Categorical encodings
    device_map = F.create_map(
        F.lit("MRI_1.5T"), F.lit(0), F.lit("MRI_3T"), F.lit(1),
        F.lit("CT_64slice"), F.lit(2), F.lit("CT_128slice"), F.lit(3), F.lit("CT_256slice"), F.lit(4)
    )
    sdf = sdf.withColumn("device_type_enc", device_map[F.col("device_type")])
    sdf = sdf.withColumn("is_mri", F.col("device_type").startswith("MRI").cast("int"))

    result = sdf.toPandas()
    result = result.fillna(0)

    if output_path:
        result.to_parquet(output_path, index=False)

    spark.stop()
    print(f"  Spark feature engineering complete: {len(result):,} rows.")
    return result


if __name__ == "__main__":
    df_features = build_features(
        input_path="data/raw/telemetry.parquet",
        output_path="data/processed/features.parquet",
        use_spark=False,
    )
    print(df_features[get_feature_columns()].head(3))
    print(f"\nFeature columns ({len(get_feature_columns())} total):")
    print(get_feature_columns())
