# app.py
# ─────────────────────────────────────────────────────────────────
# Urban Noise Pollution app (Streamlit)
# Run with:  streamlit run app.py
# ─────────────────────────────────────────────────────────────────

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from chatbot import WELCOME, answer

# Must be the first Streamlit command
st.set_page_config(page_title="Urban Noise Pollution", page_icon="🔊", layout="wide")

ROOT = Path(__file__).parent
CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru",
          "Pune", "Hyderabad", "Ahmedabad", "Lucknow", "Solapur"]
ZONES = ["Industrial", "Commercial", "Residential", "Silence"]
ZONE_ICONS = {"Industrial": "🏭", "Commercial": "🏢", "Residential": "🏠", "Silence": "🤫"}
# Legal limits (day dB, night dB) used when the data was generated
LIMITS = {
    "Industrial": (75, 70),
    "Commercial": (65, 55),
    "Residential": (55, 45),
    "Silence": (50, 40),
}

# Colours: change these to restyle the whole app
TEAL, AMBER, RED, GREEN = "#1F6F8B", "#E8A33D", "#D64545", "#2E9E6B"


@st.cache_resource
def load_models():
    reg = joblib.load(ROOT / "models" / "regression_model.joblib")
    clf = joblib.load(ROOT / "models" / "classification_model.joblib")
    return reg, clf


reg_model, clf_model = load_models()


def html(markup, target=st):
    """Show HTML. Leading spaces are removed so Markdown doesn't treat it as code."""
    cleaned = "\n".join(line.strip() for line in markup.strip().splitlines())
    target.markdown(cleaned, unsafe_allow_html=True)


def show_chart(chart):
    """Draw an Altair chart at full width (works on old and new Streamlit)."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


# ── Styling ──────────────────────────────────────────────────────
html("""
<style>
html { font-size: 17px; }
.hero {
  background: linear-gradient(120deg, #14213D 0%, #1F6F8B 100%);
  padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.2rem;
}
.hero h1 { color: #FFFFFF !important; font-size: 2.4rem !important; margin: 0 !important; padding: 0 !important; }
.hero p { color: #D6E4EE !important; font-size: 1.15rem !important; margin: 0.5rem 0 0 0 !important; }
.chip {
  display: inline-block; background: rgba(255,255,255,0.16); color: #FFFFFF;
  padding: 0.25rem 0.85rem; border-radius: 999px; margin: 0.8rem 0.5rem 0 0; font-size: 0.95rem;
}
.card {
  border-radius: 16px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
  border: 1px solid rgba(128,128,128,0.28); background: rgba(128,128,128,0.08);
}
.big { font-size: 3.6rem; font-weight: 700; line-height: 1.1; margin: 0.2rem 0 0.6rem 0; }
.small { opacity: 0.75; font-size: 0.98rem; }
.badge {
  display: inline-block; padding: 0.25rem 0.9rem; border-radius: 999px;
  font-weight: 600; font-size: 1rem; color: #FFFFFF;
}
.bad { background: #D64545; }
.good { background: #2E9E6B; }
.bar-wrap { position: relative; height: 14px; border-radius: 8px; background: rgba(128,128,128,0.3); margin-top: 1.4rem; }
.bar-fill { height: 100%; border-radius: 8px; }
.bar-limit { position: absolute; top: -6px; width: 4px; height: 26px; border-radius: 2px; background: #E8A33D; }
[role="tablist"] { gap: 0.6rem !important; }
[role="tab"] { padding: 1rem 1.4rem !important; height: auto !important; }
[role="tab"] *, [data-testid="stTab"] * { font-size: 1.7rem !important; font-weight: 700 !important; line-height: 1.3 !important; }
h3 { font-size: 1.8rem !important; }
[data-testid="stMetricValue"] { font-size: 2.4rem !important; }
@media (max-width: 640px) {
  html { font-size: 15px; }
  .big { font-size: 2.8rem; }
  .hero h1 { font-size: 1.7rem !important; }
  [role="tab"] { padding: 0.6rem 0.8rem !important; }
  [role="tab"] *, [data-testid="stTab"] * { font-size: 1.1rem !important; }
}
</style>
""")

html("""
<div class="hero">
<h1>🔊 Urban Noise Pollution Predictor</h1>
<p>Predict daytime noise and check legal-limit breaches for 10 Indian cities.</p>
<span class="chip">Synthetic dataset · 2011-2018</span>
<span class="chip">Linear Regression + Random Forest</span>
</div>
""")

# ── Sidebar: shared choices ──────────────────────────────────────
st.sidebar.header("📍 Choose a location")
city = st.sidebar.selectbox("City", CITIES)
zone = st.sidebar.selectbox("Zone type", ZONES)
year = st.sidebar.slider("Year", min_value=2011, max_value=2030, value=2018)
limit_day, limit_night = LIMITS[zone]
html(f"""
<div class="card">
<div class="small">Legal limits · {ZONE_ICONS[zone]} {zone}</div>
<div style="font-size:1.3rem;font-weight:700;margin-top:0.3rem">☀️ {limit_day} dB day</div>
<div style="font-size:1.3rem;font-weight:700">🌙 {limit_night} dB night</div>
</div>
""", target=st.sidebar)
st.sidebar.caption("Years after 2018 are extrapolated from the 2011-2018 trend.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Predict", "Check a reading", "Compare", "Model and charts", "Chatbot"]
)

# ── Tab 1: predicted day noise ───────────────────────────────────
with tab1:
    st.subheader("Expected day noise")
    row = pd.DataFrame([{"city": city, "zone_type": zone, "year": year}])
    prediction = float(reg_model.predict(row)[0])
    diff = prediction - limit_day
    above = diff > 0
    badge_cls = "bad" if above else "good"
    badge_txt = (f"▲ {abs(diff):.1f} dB above the limit" if above
                 else f"▼ {abs(diff):.1f} dB below the limit")
    fill = RED if above else GREEN

    left, right = st.columns([3, 2])
    with left:
        html(f"""
        <div class="card">
        <div class="small">{ZONE_ICONS[zone]} {city} · {zone} · {year}</div>
        <div class="big">{prediction:.1f} dB</div>
        <span class="badge {badge_cls}">{badge_txt}</span>
        <div class="bar-wrap">
        <div class="bar-fill" style="width:{min(prediction, 100):.1f}%;background:{fill}"></div>
        <div class="bar-limit" style="left:{limit_day}%"></div>
        </div>
        <div class="small" style="margin-top:0.7rem">Amber marker = legal day limit ({limit_day} dB). Scale: 0 to 100 dB.</div>
        </div>
        """)
    with right:
        note = ("This is an extrapolation beyond 2018, so treat it as a trend estimate."
                if year > 2018 else "This year is inside the 2011-2018 data range.")
        html(f"""
        <div class="card">
        <div style="font-weight:700;font-size:1.2rem">How to read this</div>
        <p class="small" style="margin-top:0.5rem">The model's average error is about 2.4 dB, so the real value is usually within a few dB of the number shown.</p>
        <p class="small">{note}</p>
        </div>
        """)

# ── Tab 2: check a measured reading ──────────────────────────────
with tab2:
    st.subheader("Is a measured reading a breach?")
    st.write(f"Using the sidebar choice: **{city}, {zone}, {year}**.")
    c1, c2 = st.columns(2)
    day_in = c1.number_input("☀️ Measured day noise (dB)", 30.0, 110.0, 60.0, 0.5)
    night_in = c2.number_input("🌙 Measured night noise (dB)", 20.0, 100.0, 50.0, 0.5)

    if st.button("Check for breach", type="primary"):
        reading = pd.DataFrame([{
            "city": city, "zone_type": zone, "year": year,
            "day_db": day_in, "night_db": night_in,
        }])
        proba = float(clf_model.predict_proba(reading)[0][1])
        breach = proba >= 0.5
        color = RED if breach else GREEN
        cls = "bad" if breach else "good"
        label = "Breach likely" if breach else "No breach likely"
        html(f"""
        <div class="card" style="border-left:8px solid {color}">
        <span class="badge {cls}">{label}</span>
        <div class="big">{proba * 100:.1f}%</div>
        <div class="small">Probability that this reading breaches a legal limit</div>
        </div>
        """)
        m1, m2 = st.columns(2)
        m1.metric("Day reading", f"{day_in:.1f} dB",
                  delta=f"{day_in - limit_day:+.1f} dB vs {limit_day} dB limit",
                  delta_color="inverse", border=True)
        m2.metric("Night reading", f"{night_in:.1f} dB",
                  delta=f"{night_in - limit_night:+.1f} dB vs {limit_night} dB limit",
                  delta_color="inverse", border=True)

# ── Tab 3: comparisons ───────────────────────────────────────────
with tab3:
    st.subheader(f"Predicted day noise in every city ({zone}, {year})")
    all_cities = pd.DataFrame({"city": CITIES, "zone_type": zone, "year": year})
    city_df = pd.DataFrame({
        "City": CITIES,
        "dB": reg_model.predict(all_cities),
        "Selected": [c == city for c in CITIES],
    })
    bars = alt.Chart(city_df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("City:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("dB:Q", title="Predicted day noise (dB)"),
        color=alt.condition("datum.Selected", alt.value(AMBER), alt.value(TEAL)),
        tooltip=["City", alt.Tooltip("dB:Q", format=".1f")],
    )
    limit_rule = alt.Chart(pd.DataFrame({"limit": [limit_day]})).mark_rule(
        color=RED, strokeDash=[6, 4], size=2).encode(y="limit:Q")
    show_chart((bars + limit_rule).properties(height=340))
    st.caption(f"Amber bar = your selected city. Red dashed line = {limit_day} dB legal limit.")

    st.subheader(f"Trend for {city}, {zone}")
    years = list(range(2011, 2031))
    trend_in = pd.DataFrame({"city": city, "zone_type": zone, "year": years})
    trend_df = pd.DataFrame({"Year": years, "dB": reg_model.predict(trend_in)})
    line = alt.Chart(trend_df).mark_line(color=TEAL, strokeWidth=3, point=True).encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0, values=list(range(2011, 2031, 2)))),
        y=alt.Y("dB:Q", title="Predicted day noise (dB)", scale=alt.Scale(zero=False)),
        tooltip=["Year", alt.Tooltip("dB:Q", format=".1f")],
    )
    trend_limit = alt.Chart(pd.DataFrame({"limit": [limit_day]})).mark_rule(
        color=RED, strokeDash=[6, 4], size=2).encode(y="limit:Q")
    data_end = alt.Chart(pd.DataFrame({"Year": [2018]})).mark_rule(
        color="gray", strokeDash=[2, 4], size=2).encode(x="Year:O")
    show_chart((line + trend_limit + data_end).properties(height=320))
    st.caption("Right of the gray dotted line (after 2018) = extrapolated. Red dashed line = legal limit.")

# ── Tab 4: model scores and charts ───────────────────────────────
with tab4:
    st.subheader("How well do the models perform?")
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.write(f"Scores on {m['test_rows']} test rows the models never saw.")

        st.markdown(f"**📈 Regression ({m['regression']['model']})**")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("MAE", f"{m['regression']['MAE']:.2f} dB", border=True)
        a2.metric("RMSE", f"{m['regression']['RMSE']:.2f} dB", border=True)
        a3.metric("R²", f"{m['regression']['R2']:.3f}", border=True)
        a4.metric("Within 3 dB", f"{m['regression']['within_3_dB_percent']:.1f}%", border=True)

        st.markdown(f"**🎯 Classification ({m['classification']['model']})**")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Accuracy", f"{m['classification']['Accuracy']:.3f}", border=True)
        b2.metric("Precision", f"{m['classification']['Precision']:.3f}", border=True)
        b3.metric("Recall", f"{m['classification']['Recall']:.3f}", border=True)
        b4.metric("F1", f"{m['classification']['F1']:.3f}", border=True)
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
    existing = [(f, c) for f, c in charts if (ROOT / "reports" / f).exists()]
    cols = st.columns(2)
    for i, (filename, caption) in enumerate(existing):
        with cols[i % 2]:
            with st.container(border=True):
                st.image(str(ROOT / "reports" / filename), caption=caption)

# ── Tab 5: chatbot ───────────────────────────────────────────────
with tab5:
    st.subheader("Ask the noise assistant")
    st.caption("A rule-based assistant that answers with the project's own models.")
    if "chat" not in st.session_state:
        st.session_state.chat = [{"role": "assistant", "content": WELCOME}]
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    question = st.chat_input("Ask about noise, limits or a reading...")
    if question:
        reply = answer(question, reg_model, clf_model, city, zone, year)
        st.session_state.chat.append({"role": "user", "content": question})
        st.session_state.chat.append({"role": "assistant", "content": reply})
        st.rerun()

st.divider()
st.caption("Built with Python, scikit-learn and Streamlit · Data is synthetic, so scores "
           "show the models learned the generating rules, not real-world accuracy.")