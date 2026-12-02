# src/utils.py
# ─────────────────────────────────────────────────────────────────
# Shared settings and helper functions used by both training scripts
# and, later, by the Streamlit app.
# ─────────────────────────────────────────────────────────────────

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# ── Paths and settings ───────────────────────────────────────────
ROOT = Path(__file__).parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "noise_clean.csv"
MODELS_DIR = ROOT / "models"
RANDOM_SEED = 42

# ── Which columns the models use ─────────────────────────────────
CATEGORICAL = ["city", "zone_type"]            # text columns to encode

REG_TARGET = "day_db"                          # regression target
REG_FEATURES = ["city", "zone_type", "year"]

CLF_TARGET = "breach_flag"                     # classification target
CLF_FEATURES = ["city", "zone_type", "year", "day_db", "night_db"]
# breach_day and breach_night are NOT included: they are calculated
# directly from the readings (data leakage).


def load_clean_data():
    """Read the cleaned CSV created by preprocess.py."""
    return pd.read_csv(CLEAN_PATH)


def split_data(df):
    """80% train / 20% test, keeping the breach proportion equal in both."""
    return train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=df[CLF_TARGET],
    )


def make_preprocessor(features):
    """One-hot encode the text columns; pass numeric columns through."""
    cat_cols = [c for c in features if c in CATEGORICAL]
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        remainder="passthrough",
    )


# ── Quick self-test: run this file directly to check the setup ───
if __name__ == "__main__":
    df = load_clean_data()
    train_df, test_df = split_data(df)

    print("=" * 55)
    print("  FEATURE PREPARATION CHECK")
    print("=" * 55)
    print(f"Train rows : {len(train_df)}")
    print(f"Test rows  : {len(test_df)}")
    print(f"Breach rate in train : {train_df[CLF_TARGET].mean() * 100:.1f}%")
    print(f"Breach rate in test  : {test_df[CLF_TARGET].mean() * 100:.1f}%")

    for name, feats in [("Regression", REG_FEATURES), ("Classification", CLF_FEATURES)]:
        prep = make_preprocessor(feats)
        X_train = prep.fit_transform(train_df[feats])
        print(f"\n{name} features : {feats}")
        print(f"  Encoded train matrix shape : {X_train.shape}")
        print(f"  First 5 encoded columns    : {list(prep.get_feature_names_out()[:5])}")
    print("=" * 55)