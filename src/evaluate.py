# src/evaluate.py
# ─────────────────────────────────────────────────────────────────
# Reloads the saved models, re-scores them on the held-out test set,
# saves two charts and a metrics file into reports/.
# ─────────────────────────────────────────────────────────────────

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score,
)

sys.path.append(str(Path(__file__).parent))
from utils import (
    CLF_FEATURES, CLF_TARGET, MODELS_DIR, REG_FEATURES, REG_TARGET, ROOT,
    load_clean_data, split_data,
)

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

# ── 1. Load the saved models and the SAME test split as training ─
reg_model = joblib.load(MODELS_DIR / "regression_model.joblib")
clf_model = joblib.load(MODELS_DIR / "classification_model.joblib")

df = load_clean_data()
train_df, test_df = split_data(df)

# ── 2. Regression: score on the test set ─────────────────────────
y_true = test_df[REG_TARGET]
y_pred = reg_model.predict(test_df[REG_FEATURES])

reg_metrics = {
    "MAE": mean_absolute_error(y_true, y_pred),
    "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    "R2": r2_score(y_true, y_pred),
}
within_3db = float((np.abs(y_true - y_pred) <= 3).mean() * 100)

# ── 3. Classification: score on the test set ─────────────────────
c_true = test_df[CLF_TARGET]
c_pred = clf_model.predict(test_df[CLF_FEATURES])

clf_metrics = {
    "Accuracy": accuracy_score(c_true, c_pred),
    "Precision": precision_score(c_true, c_pred),
    "Recall": recall_score(c_true, c_pred),
    "F1": f1_score(c_true, c_pred),
}

# ── 4. Chart 6: predicted vs actual day_db ───────────────────────
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for zone in ["Industrial", "Commercial", "Residential", "Silence"]:
    mask = test_df["zone_type"] == zone
    ax.scatter(y_true[mask], y_pred[mask], s=18, alpha=0.6, label=zone)
lo, hi = float(y_true.min()), float(y_true.max())
ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="Perfect prediction")
ax.set_title(f"Predicted vs actual day noise (R2 = {reg_metrics['R2']:.3f})")
ax.set_xlabel("Actual day_db (dB)")
ax.set_ylabel("Predicted day_db (dB)")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "06_regression_pred_vs_actual.png", dpi=150)
plt.close(fig)

# ── 5. Chart 7: what the classifier relies on ────────────────────
top_features = []
clf_step = clf_model.named_steps["model"]
if hasattr(clf_step, "feature_importances_"):
    names = clf_model.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]       # drop "cat__"/"num__"
    order = np.argsort(clf_step.feature_importances_)[::-1][:10]
    top_features = [(names[i], float(clf_step.feature_importances_[i])) for i in order]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [n for n, _ in top_features][::-1]
    values = [v for _, v in top_features][::-1]
    ax.barh(labels, values)
    ax.set_title("Top 10 features used by the breach classifier")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(REPORTS / "07_classifier_feature_importance.png", dpi=150)
    plt.close(fig)

# ── 6. Year effect from the regression model (if linear) ─────────
year_slope = None
reg_step = reg_model.named_steps["model"]
if hasattr(reg_step, "coef_"):
    reg_names = list(reg_model.named_steps["prep"].get_feature_names_out())
    if "remainder__year" in reg_names:
        year_slope = float(reg_step.coef_[reg_names.index("remainder__year")])

# ── 7. Save all metrics to reports/metrics.json ──────────────────
summary = {
    "test_rows": int(len(test_df)),
    "regression": {
        "model": type(reg_step).__name__,
        **{k: round(float(v), 4) for k, v in reg_metrics.items()},
        "within_3_dB_percent": round(within_3db, 1),
    },
    "classification": {
        "model": type(clf_step).__name__,
        **{k: round(float(v), 4) for k, v in clf_metrics.items()},
    },
}
(REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))

# ── 8. Print a readable summary ──────────────────────────────────
print("=" * 55)
print("  EVALUATION OF SAVED MODELS (test set)")
print("=" * 55)
print(f"Test rows : {len(test_df)}")
print(f"\nRegression ({type(reg_step).__name__}) - predicting day_db")
print(f"  MAE  : {reg_metrics['MAE']:.2f} dB")
print(f"  RMSE : {reg_metrics['RMSE']:.2f} dB")
print(f"  R2   : {reg_metrics['R2']:.3f}")
print(f"  Predictions within 3 dB of the truth : {within_3db:.1f}%")
if year_slope is not None:
    print(f"  Yearly trend learned : {year_slope:+.2f} dB per year")

print(f"\nClassification ({type(clf_step).__name__}) - predicting breach_flag")
for k, v in clf_metrics.items():
    print(f"  {k:<9}: {v:.3f}")

if top_features:
    print("\nTop 5 features for the classifier:")
    for name, value in top_features[:5]:
        print(f"  {name:<22} {value:.3f}")

print("\nSaved: reports/06_regression_pred_vs_actual.png")
print("       reports/07_classifier_feature_importance.png")
print("       reports/metrics.json")
print("=" * 55)