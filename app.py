# app.py
# ─────────────────────────────────────────────────────────────────
# Urban Noise Pollution app (Streamlit)
# Run with:  streamlit run app.py
# ─────────────────────────────────────────────────────────────────

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru",
          "Pune", "Hyderabad", "Ahmedabad", "Lucknow", "Solapur"]
ZONES = ["Industrial", "Commercial", "Residential", "Silence"]
# Legal limits (day dB, night dB) used when the data was generated
LIMITS = {
    "Industrial": (75, 70),
    "Commercial": (65, 55),
    "Residential": (55, 45),
    "Silence": (50, 40),
}


@st.cache_resource
def load_models():
    reg = joblib.load(ROOT / "models" / "regression_model.joblib")
    clf = joblib.load(ROOT / "models" / "classification_model.joblib")
    return reg, clf


reg_model, clf_model = load_models()

st.set_page_config(page_title="Urban Noise Pollution", page_icon="🔊", layout="wide")
st.title("🔊 Urban Noise Pollution Predictor")
st.caption("Built on a synthetic dataset for 10 Indian cities, 2011-2018. "
           "Years after 2018 are extrapolated from the trend.")

# ── Sidebar: shared choices ──────────────────────────────────────
st.sidebar.header("Choose a location")
city = st.sidebar.selectbox("City", CITIES)
zone = st.sidebar.selectbox("Zone type", ZONES)
year = st.sidebar.slider("Year", min_value=2011, max_value=2030, value=2018)
limit_day, limit_night = LIMITS[zone]
st.sidebar.write(f"**Legal limits for {zone}:** {limit_day} dB day, {limit_night} dB night")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Predict", "Check a reading", "Compare", "Model and charts"]
)

# ── Tab 1: predicted day noise ───────────────────────────────────
with tab1:
    st.subheader("Expected day noise")
    row = pd.DataFrame([{"city": city, "zone_type": zone, "year": year}])
    prediction = float(reg_model.predict(row)[0])
    diff = prediction - limit_day

    st.metric(
        f"{city}, {zone}, {year}",
        f"{prediction:.1f} dB",
        delta=f"{diff:+.1f} dB vs the {limit_day} dB limit",
        delta_color="inverse",
    )
    if diff > 0:
        st.warning("The expected day noise is above the legal limit for this zone.")
    else:
        st.success("The expected day noise is within the legal limit for this zone.")
    st.caption("The model typically misses by about 2.4 dB (average error).")

# ── Tab 2: check a measured reading ──────────────────────────────
with tab2:
    st.subheader("Is a measured reading a breach?")
    st.write(f"Uses the city, zone and year from the sidebar: "
             f"**{city}, {zone}, {year}**.")
    day_in = st.number_input("Measured day noise (dB)", 30.0, 110.0, 60.0, 0.5)
    night_in = st.number_input("Measured night noise (dB)", 20.0, 100.0, 50.0, 0.5)

    if st.button("Check for breach"):
        reading = pd.DataFrame([{
            "city": city, "zone_type": zone, "year": year,
            "day_db": day_in, "night_db": night_in,
        }])
        proba = float(clf_model.predict_proba(reading)[0][1])
        if proba >= 0.5:
            st.error(f"Breach likely. Probability: {proba * 100:.1f}%")
        else:
            st.success(f"No breach likely. Breach probability: {proba * 100:.1f}%")
        st.write(f"Day: {day_in:.1f} dB vs limit {limit_day} dB. "
                 f"Night: {night_in:.1f} dB vs limit {limit_night} dB.")

# ── Tab 3: comparisons ───────────────────────────────────────────
with tab3:
    st.subheader(f"Predicted day noise in every city ({zone}, {year})")
    all_cities = pd.DataFrame({"city": CITIES, "zone_type": zone, "year": year})
    city_chart = pd.DataFrame(
        {"Predicted day noise (dB)": reg_model.predict(all_cities)}, index=CITIES
    )
    st.bar_chart(city_chart)

    st.subheader(f"Trend for {city}, {zone}")
    years = list(range(2011, 2031))
    trend_in = pd.DataFrame({"city": city, "zone_type": zone, "year": years})
    trend = pd.DataFrame(
        {"Predicted day noise (dB)": reg_model.predict(trend_in)}, index=years
    )
    st.line_chart(trend)

# ── Tab 4: model scores and charts ───────────────────────────────
with tab4:
    st.subheader("How well do the models perform?")
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.write(f"Scores on {m['test_rows']} test rows the models never saw.")

        st.markdown(f"**Regression ({m['regression']['model']})**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"{m['regression']['MAE']:.2f} dB")
        c2.metric("RMSE", f"{m['regression']['RMSE']:.2f} dB")
        c3.metric("R²", f"{m['regression']['R2']:.3f}")
        c4.metric("Within 3 dB", f"{m['regression']['within_3_dB_percent']:.1f}%")

        st.markdown(f"**Classification ({m['classification']['model']})**")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Accuracy", f"{m['classification']['Accuracy']:.3f}")
        d2.metric("Precision", f"{m['classification']['Precision']:.3f}")
        d3.metric("Recall", f"{m['classification']['Recall']:.3f}")
        d4.metric("F1", f"{m['classification']['F1']:.3f}")
    else:
        st.info("reports/metrics.json not found. Run src/evaluate.py first.")

    st.subheader("Charts")
    charts = [
        ("01_day_db_by_zone.png", "Average day noise by zone"),
        ("02_day_db_by_city.png", "Average day noise by city"),
        ("03_trend_by_year.png", "Noise trend over the years"),
        ("04_breach_rate_by_zone.png", "Breach rate by zone"),
        ("05_confusion_matrix.png", "Classifier confusion matrix"),
        ("06_regression_pred_vs_actual.png", "Predicted vs actual day noise"),
        ("07_classifier_feature_importance.png", "Classifier feature importance"),
    ]
    for filename, caption in charts:
        path = ROOT / "reports" / filename
        if path.exists():
            st.image(str(path), caption=caption)