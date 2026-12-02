# src/preprocess.py
# ─────────────────────────────────────────────────────────────────
# Cleans the raw synthetic noise data:
#   1. Detects outliers (sensor spikes) in day_db and blanks them
#   2. Fills all missing values with group medians
#   3. Recalculates the breach labels from the cleaned readings
# Input : data/raw/noise_data.csv
# Output: data/processed/noise_clean.csv
# ─────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from pathlib import Path

# ── 1. Paths ─────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
RAW_PATH = ROOT / "data" / "raw" / "noise_data.csv"
OUT_PATH = ROOT / "data" / "processed" / "noise_clean.csv"

# A reading this many dB away from its city+zone median is an outlier
OUTLIER_THRESHOLD = 10

# ── 2. Load the raw data ─────────────────────────────────────────
df = pd.read_csv(RAW_PATH)

print("=" * 55)
print("  PREPROCESSING")
print("=" * 55)
print(f"Loaded shape            : {df.shape}")
print(f"Missing day_db (before) : {df['day_db'].isna().sum()}")
print(f"Missing night_db (before): {df['night_db'].isna().sum()}")
print(f"Breach flag (before)    :\n{df['breach_flag'].value_counts().to_string()}")

# ── 3. Detect and blank outliers in day_db ───────────────────────
# Median is used because it is not pulled around by the spikes.
group_median = df.groupby(["city", "zone_type"])["day_db"].transform("median")
deviation = (df["day_db"] - group_median).abs()
is_outlier = deviation > OUTLIER_THRESHOLD
n_outliers = int(is_outlier.sum())
df.loc[is_outlier, "day_db"] = np.nan   # treat as missing, fill next

# ── 4. Fill missing values with group medians ────────────────────
# First choice: median of the same city + zone + year.
# Fallback    : median of the same zone (in case a group is all blank).
for col in ["day_db", "night_db"]:
    local_median = df.groupby(["city", "zone_type", "year"])[col].transform("median")
    df[col] = df[col].fillna(local_median)
    zone_median = df.groupby("zone_type")[col].transform("median")
    df[col] = df[col].fillna(zone_median)
    df[col] = df[col].round(2)

# ── 5. Recalculate breach labels from the cleaned readings ───────
df["breach_day"] = (df["day_db"] > df["limit_day"]).astype(int)
df["breach_night"] = (df["night_db"] > df["limit_night"]).astype(int)
df["breach_flag"] = ((df["breach_day"] == 1) | (df["breach_night"] == 1)).astype(int)

# ── 6. Save the cleaned data ─────────────────────────────────────
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_PATH, index=False)

# ── 7. Summary ───────────────────────────────────────────────────
print("-" * 55)
print(f"Outliers detected and replaced : {n_outliers}")
print(f"Missing day_db (after)         : {df['day_db'].isna().sum()}")
print(f"Missing night_db (after)       : {df['night_db'].isna().sum()}")
print(f"day_db range (after)           : {df['day_db'].min()} to {df['day_db'].max()}")
print(f"Breach flag (after)            :\n{df['breach_flag'].value_counts().to_string()}")
print(f"\nSaved to : {OUT_PATH}")
print(f"Shape    : {df.shape[0]} rows x {df.shape[1]} columns")
print("=" * 55)