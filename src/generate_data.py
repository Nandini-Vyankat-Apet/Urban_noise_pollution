# src/generate_data.py
# ─────────────────────────────────────────────────────────────────
# Generates a SYNTHETIC urban noise pollution dataset.
# Modelled on the structure of CPCB India monitoring data (2011-2018).
# NOTE: This is NOT real data. It is synthetic for learning purposes.
# ─────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from pathlib import Path

# ── 1. Reproducibility ───────────────────────────────────────────
# A fixed seed means the "random" data is identical every time we run this.
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# ── 2. Cities and their size factor (extra dB added) ────────────
# Larger metros are louder due to more traffic and dense activity.
CITIES = {
    "Delhi":     5,
    "Mumbai":    5,
    "Kolkata":   4,
    "Chennai":   4,
    "Bengaluru": 4,
    "Hyderabad": 3,
    "Pune":      3,
    "Ahmedabad": 2,
    "Lucknow":   1,
    "Solapur":   0,
}

# ── 3. Zone types: base noise levels and CPCB legal limits ───────
# base_day / base_night  : typical starting noise for that zone type
# limit_day / limit_night: the legal maximum (CPCB India standards)
ZONES = {
    "Industrial": {
        "base_day": 72, "base_night": 65,
        "limit_day": 75, "limit_night": 70,
    },
    "Commercial": {
        "base_day": 62, "base_night": 52,
        "limit_day": 65, "limit_night": 55,
    },
    "Residential": {
        "base_day": 52, "base_night": 42,
        "limit_day": 55, "limit_night": 45,
    },
    "Silence": {
        "base_day": 47, "base_night": 37,
        "limit_day": 50, "limit_night": 40,
    },
}

YEARS             = list(range(2011, 2019))  # 2011 to 2018 inclusive
STATIONS_PER_ZONE = 4                        # monitoring stations per city-zone combo
YEARLY_INCREASE   = 0.4                      # dB added per year (slow upward trend)
NOISE_STD         = 3.0                      # standard deviation for Gaussian variation
OUTLIER_FRACTION  = 0.02                     # 2% of rows get a sensor spike
MISSING_FRACTION  = 0.02                     # 2% of dB readings set to missing (NaN)

# ── 4. Generate rows ─────────────────────────────────────────────
rows = []

for city, city_extra in CITIES.items():
    for zone, z in ZONES.items():
        for year in YEARS:
            for station_num in range(1, STATIONS_PER_ZONE + 1):

                # Station ID example: DEL_IND_01
                station_id = (
                    f"{city[:3].upper()}_{zone[:3].upper()}_{station_num:02d}"
                )

                # How much noisier this year is vs 2011
                trend = (year - 2011) * YEARLY_INCREASE

                # Day noise = base + city size + yearly trend + random variation
                day_db = (
                    z["base_day"]
                    + city_extra
                    + trend
                    + rng.normal(0, NOISE_STD)   # bell-curve random variation
                )

                # Night is quieter: subtract a random gap of 8-12 dB
                night_gap = rng.uniform(8, 12)
                night_db  = day_db - night_gap + rng.normal(0, NOISE_STD * 0.5)

                rows.append({
                    "year":        year,
                    "city":        city,
                    "station_id":  station_id,
                    "zone_type":   zone,
                    "day_db":      round(day_db,   2),
                    "night_db":    round(night_db, 2),
                    "limit_day":   z["limit_day"],
                    "limit_night": z["limit_night"],
                })

df = pd.DataFrame(rows)

# ── 5. Add outliers (simulate faulty sensor readings) ────────────
n_outliers  = int(len(df) * OUTLIER_FRACTION)
outlier_idx = rng.choice(df.index, size=n_outliers, replace=False)
spikes      = rng.uniform(10, 15, size=n_outliers)
signs       = rng.choice([-1, 1], size=n_outliers)   # spike up or down
df.loc[outlier_idx, "day_db"] = (
    df.loc[outlier_idx, "day_db"] + signs * spikes
).round(2)

# ── 6. Add missing values (simulate gaps in monitoring data) ─────
n_missing         = int(len(df) * MISSING_FRACTION)
missing_day_idx   = rng.choice(df.index, size=n_missing, replace=False)
missing_night_idx = rng.choice(df.index, size=n_missing, replace=False)
df.loc[missing_day_idx,   "day_db"]   = np.nan
df.loc[missing_night_idx, "night_db"] = np.nan

# ── 7. Breach labels (Classification target) ─────────────────────
# NaN comparisons return False in pandas, so NaN rows show breach = 0 here.
# We will handle NaN rows properly in Phase 4 (preprocessing).
df["breach_day"]   = (df["day_db"]   > df["limit_day"]).astype(int)
df["breach_night"] = (df["night_db"] > df["limit_night"]).astype(int)

# breach_flag = 1 if the location breaches either the day OR night limit
df["breach_flag"]  = (
    (df["breach_day"] == 1) | (df["breach_night"] == 1)
).astype(int)

# ── 8. Save to CSV ───────────────────────────────────────────────
# Path(__file__) = location of this script (src/)
# .parent.parent = project root (urban project new/)
output_path = Path(__file__).parent.parent / "data" / "raw" / "noise_data.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)  # create folder if missing

df.to_csv(output_path, index=False)

# ── 9. Print a summary ───────────────────────────────────────────
print("=" * 55)
print("  SYNTHETIC NOISE DATASET — generation complete")
print("=" * 55)
print(f"  Saved to : {output_path}")
print(f"  Shape    : {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumns   : {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head().to_string(index=False))
print(f"\nMissing values per column:")
print(df.isnull().sum().to_string())
print(f"\nBreach flag (0=no breach, 1=breach):")
print(df["breach_flag"].value_counts().to_string())
print("=" * 55)