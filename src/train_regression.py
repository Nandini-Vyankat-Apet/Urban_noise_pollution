# src/train_regression.py
# ─────────────────────────────────────────────────────────────────
# Trains regression models to predict day_db from city, zone, year.
# Compares Linear Regression with Random Forest, saves the better one.
# ─────────────────────────────────────────────────────────────────

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).parent))
from utils import (
    MODELS_DIR, RANDOM_SEED, REG_FEATURES, REG_TARGET,
    load_clean_data, make_preprocessor, split_data,
)

# ── 1. Load and split ────────────────────────────────────────────
df = load_clean_data()
train_df, test_df = split_data(df)

X_train, y_train = train_df[REG_FEATURES], train_df[REG_TARGET]
X_test, y_test = test_df[REG_FEATURES], test_df[REG_TARGET]

# ── 2. The two candidate models ──────────────────────────────────
# Each is a Pipeline: encode the text columns, then fit the model.
candidates = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=RANDOM_SEED
    ),
}

# ── 3. Train and evaluate each one ───────────────────────────────
print("=" * 55)
print("  REGRESSION: predicting day_db")
print("=" * 55)

results = {}
fitted = {}
for name, model in candidates.items():
    pipe = Pipeline([
        ("prep", make_preprocessor(REG_FEATURES)),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    fitted[name] = pipe
    print(f"\n{name}")
    print(f"  MAE  : {mae:.2f} dB")
    print(f"  RMSE : {rmse:.2f} dB")
    print(f"  R2   : {r2:.3f}")

# ── 4. Save the better model (lowest RMSE) ───────────────────────
best_name = min(results, key=lambda n: results[n]["RMSE"])
MODELS_DIR.mkdir(exist_ok=True)
save_path = MODELS_DIR / "regression_model.joblib"
joblib.dump(fitted[best_name], save_path)

print("\n" + "-" * 55)
print(f"Best model : {best_name}")
print(f"Saved to   : {save_path}")

# ── 5. Try one prediction ────────────────────────────────────────
import pandas as pd
example = pd.DataFrame([{"city": "Delhi", "zone_type": "Residential", "year": 2018}])
print(f"\nExample: Delhi, Residential, 2018 -> "
      f"{fitted[best_name].predict(example)[0]:.1f} dB")
print("=" * 55)