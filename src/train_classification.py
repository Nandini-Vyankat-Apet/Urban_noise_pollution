# src/train_classification.py
# ─────────────────────────────────────────────────────────────────
# Trains classifiers to predict breach_flag (1 = breaches legal limit).
# Compares Logistic Regression with Random Forest, saves the better one.
# ─────────────────────────────────────────────────────────────────

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

sys.path.append(str(Path(__file__).parent))
from utils import (
    CLF_FEATURES, CLF_TARGET, MODELS_DIR, RANDOM_SEED, ROOT,
    load_clean_data, split_data,
)

# ── 1. Load and split ────────────────────────────────────────────
df = load_clean_data()
train_df, test_df = split_data(df)

X_train, y_train = train_df[CLF_FEATURES], train_df[CLF_TARGET]
X_test, y_test = test_df[CLF_FEATURES], test_df[CLF_TARGET]

# ── 2. Preprocessor: one-hot for text, scale the numbers ─────────
# Scaling helps Logistic Regression; it does not hurt Random Forest.
def make_clf_preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["city", "zone_type"]),
        ("num", StandardScaler(), ["year", "day_db", "night_db"]),
    ])

# ── 3. The two candidate models ──────────────────────────────────
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
}

print("=" * 55)
print("  CLASSIFICATION: predicting breach_flag")
print("=" * 55)

results, fitted, preds = {}, {}, {}
for name, model in candidates.items():
    pipe = Pipeline([("prep", make_clf_preprocessor()), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    }
    fitted[name], preds[name] = pipe, pred

    print(f"\n{name}")
    for metric, value in results[name].items():
        print(f"  {metric:<9}: {value:.3f}")
    print(f"  Confusion matrix [[TN, FP], [FN, TP]]:\n  {confusion_matrix(y_test, pred).tolist()}")

# ── 4. Save the better model (highest F1) ────────────────────────
best_name = max(results, key=lambda n: results[n]["F1"])
MODELS_DIR.mkdir(exist_ok=True)
save_path = MODELS_DIR / "classification_model.joblib"
joblib.dump(fitted[best_name], save_path)

# ── 5. Save the confusion matrix chart ───────────────────────────
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_test, preds[best_name], display_labels=["No breach", "Breach"],
    cmap="Blues", ax=ax,
)
ax.set_title(f"Confusion matrix: {best_name}")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "05_confusion_matrix.png", dpi=150)
plt.close(fig)

print("\n" + "-" * 55)
print(f"Best model : {best_name}")
print(f"Saved to   : {save_path}")

# ── 6. Try one prediction ────────────────────────────────────────
example = pd.DataFrame([{
    "city": "Delhi", "zone_type": "Residential", "year": 2018,
    "day_db": 60.0, "night_db": 50.0,
}])
proba = fitted[best_name].predict_proba(example)[0][1]
print(f"\nExample: Delhi, Residential, 2018, day 60 dB, night 50 dB")
print(f"  Breach probability: {proba * 100:.1f}%")
print("=" * 55)# src/train_classification.py
# ─────────────────────────────────────────────────────────────────
# Trains classifiers to predict breach_flag (1 = breaches legal limit).
# Compares Logistic Regression with Random Forest, saves the better one.
# ─────────────────────────────────────────────────────────────────

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

sys.path.append(str(Path(__file__).parent))
from utils import (
    CLF_FEATURES, CLF_TARGET, MODELS_DIR, RANDOM_SEED, ROOT,
    load_clean_data, split_data,
)

# ── 1. Load and split ────────────────────────────────────────────
df = load_clean_data()
train_df, test_df = split_data(df)

X_train, y_train = train_df[CLF_FEATURES], train_df[CLF_TARGET]
X_test, y_test = test_df[CLF_FEATURES], test_df[CLF_TARGET]

# ── 2. Preprocessor: one-hot for text, scale the numbers ─────────
# Scaling helps Logistic Regression; it does not hurt Random Forest.
def make_clf_preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["city", "zone_type"]),
        ("num", StandardScaler(), ["year", "day_db", "night_db"]),
    ])

# ── 3. The two candidate models ──────────────────────────────────
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
}

print("=" * 55)
print("  CLASSIFICATION: predicting breach_flag")
print("=" * 55)

results, fitted, preds = {}, {}, {}
for name, model in candidates.items():
    pipe = Pipeline([("prep", make_clf_preprocessor()), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    }
    fitted[name], preds[name] = pipe, pred

    print(f"\n{name}")
    for metric, value in results[name].items():
        print(f"  {metric:<9}: {value:.3f}")
    print(f"  Confusion matrix [[TN, FP], [FN, TP]]:\n  {confusion_matrix(y_test, pred).tolist()}")

# ── 4. Save the better model (highest F1) ────────────────────────
best_name = max(results, key=lambda n: results[n]["F1"])
MODELS_DIR.mkdir(exist_ok=True)
save_path = MODELS_DIR / "classification_model.joblib"
joblib.dump(fitted[best_name], save_path)

# ── 5. Save the confusion matrix chart ───────────────────────────
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_test, preds[best_name], display_labels=["No breach", "Breach"],
    cmap="Blues", ax=ax,
)
ax.set_title(f"Confusion matrix: {best_name}")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "05_confusion_matrix.png", dpi=150)
plt.close(fig)

print("\n" + "-" * 55)
print(f"Best model : {best_name}")
print(f"Saved to   : {save_path}")

# ── 6. Try one prediction ────────────────────────────────────────
example = pd.DataFrame([{
    "city": "Delhi", "zone_type": "Residential", "year": 2018,
    "day_db": 60.0, "night_db": 50.0,
}])
proba = fitted[best_name].predict_proba(example)[0][1]
print(f"\nExample: Delhi, Residential, 2018, day 60 dB, night 50 dB")
print(f"  Breach probability: {proba * 100:.1f}%")
print("=" * 55)