"""
generate_telemetry.py

Generates synthetic sensor telemetry for 12,000+ simulated MRI/CT imaging devices.
Data mirrors real-world distributions from predictive maintenance contexts.
Proprietary GE Healthcare data is not used — this script demonstrates the modeling approach.

Output: data/raw/telemetry.parquet  (~360K rows, one row per device per day)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse

SEED = 42
rng = np.random.default_rng(SEED)

N_DEVICES           = 12_000
DAYS                = 30
FAULT_BASE_RATE     = 0.06
OUTPUT_PATH         = Path(__file__).parent / "raw" / "telemetry.parquet"

DEVICE_TYPES        = ["MRI_1.5T", "MRI_3T", "CT_64slice", "CT_128slice", "CT_256slice"]
DEVICE_TYPE_WEIGHTS = [0.28, 0.22, 0.25, 0.15, 0.10]
MANUFACTURERS       = ["GE", "Siemens", "Philips", "Canon"]
MFR_WEIGHTS         = [0.40, 0.30, 0.20, 0.10]
SITES               = [f"SITE_{i:03d}" for i in range(1, 201)]


def generate_device_master(n: int) -> pd.DataFrame:
    device_types = rng.choice(DEVICE_TYPES, size=n, p=DEVICE_TYPE_WEIGHTS)
    manufacturers = rng.choice(MANUFACTURERS, size=n, p=MFR_WEIGHTS)
    install_years = rng.uniform(0.5, 12.0, size=n)
    sites = rng.choice(SITES, size=n)
    fw_map = {
        "MRI": ["v4.1","v4.2","v4.3","v5.0"],
        "CT":  ["v3.8","v3.9","v4.0","v4.1"],
    }
    firmware = [
        rng.choice(fw_map["MRI"] if "MRI" in dt else fw_map["CT"])
        for dt in device_types
    ]
    return pd.DataFrame({
        "device_id":        [f"DEV_{i:05d}" for i in range(n)],
        "device_type":      device_types,
        "manufacturer":     manufacturers,
        "site_id":          sites,
        "age_years":        install_years.round(2),
        "firmware_version": firmware,
    })


def generate_telemetry(devices: pd.DataFrame) -> pd.DataFrame:
    """
    Generates daily sensor readings. Fault labels are correlated with sensor
    patterns but include realistic noise so no single feature is perfectly predictive.
    """
    rows = []
    temp_bases  = {"MRI_1.5T": 38, "MRI_3T": 42, "CT_64slice": 35,
                   "CT_128slice": 36.5, "CT_256slice": 38}
    vib_bases   = {"MRI_1.5T": 0.12, "MRI_3T": 0.15, "CT_64slice": 0.10,
                   "CT_128slice": 0.11, "CT_256slice": 0.13}
    he_bases    = {"MRI_1.5T": 95, "MRI_3T": 94}

    for _, dev in devices.iterrows():
        age_risk   = min(dev["age_years"] / 12.0, 1.0)
        temp_base  = temp_bases[dev["device_type"]] * (1 + age_risk * 0.25)
        vib_base   = vib_bases[dev["device_type"]]  * (1 + age_risk * 0.35)
        he_base    = he_bases.get(dev["device_type"])

        for day in range(DAYS):
            date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)
            util = rng.beta(2, 3)

            # Sensor readings with independent noise
            temp = temp_base + util * 8 + rng.normal(0, 2.5)
            vib  = max(0.01, vib_base + rng.normal(0, 0.03) + age_risk * rng.exponential(0.04))
            he   = max(0, min(100, he_base - day * rng.uniform(0.01, 0.05) + rng.normal(0, 0.8))) \
                   if he_base else np.nan
            errs = int(rng.poisson(0.15 + age_risk * 0.6 + float(vib > 0.22) * 0.4))
            usage = min(24, max(0, rng.normal(13, 3) * util))

            # Fault probability — correlated with sensors but noisy
            p = FAULT_BASE_RATE
            p += 0.06 * age_risk
            p += 0.09 * float(vib > vib_base * 1.5)         # vibration spike
            p += 0.07 * float(temp > temp_base * 1.12)      # temperature exceedance
            p += 0.08 * float(errs >= 2)                     # error burst
            p += 0.12 * float(he is not np.nan and not np.isnan(he) and he < 87)
            p += rng.uniform(-0.03, 0.03)                    # irreducible noise
            p = float(np.clip(p, 0.01, 0.75))

            fault = int(rng.random() < p)

            rows.append({
                "device_id":         dev["device_id"],
                "device_type":       dev["device_type"],
                "manufacturer":      dev["manufacturer"],
                "site_id":           dev["site_id"],
                "age_years":         dev["age_years"],
                "firmware_version":  dev["firmware_version"],
                "date":              date,
                "day_of_week":       date.dayofweek,
                "temperature_c":     round(float(temp), 2),
                "vibration_rms":     round(float(vib), 4),
                "helium_pct":        round(float(he), 2) if not np.isnan(he) else np.nan,
                "error_count":       errs,
                "usage_hours":       round(float(usage), 2),
                "utilization_rate":  round(float(util), 4),
                "fault_label":       fault,
            })

    return pd.DataFrame(rows)


def main(n_devices: int = N_DEVICES) -> pd.DataFrame:
    print(f"Generating telemetry for {n_devices:,} devices x {DAYS} days...")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    devices   = generate_device_master(n_devices)
    telemetry = generate_telemetry(devices)
    telemetry.to_parquet(OUTPUT_PATH, index=False)

    print(f"\n  Rows:       {len(telemetry):,}")
    print(f"  Devices:    {telemetry['device_id'].nunique():,}")
    print(f"  Fault rate: {telemetry['fault_label'].mean():.2%}")
    print(f"  Saved to:   {OUTPUT_PATH}")
    return telemetry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_devices", type=int, default=N_DEVICES)
    args = parser.parse_args()
    main(n_devices=args.n_devices)
