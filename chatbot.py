# chatbot.py
# ─────────────────────────────────────────────────────────────────
# A simple rule-based assistant for the noise app.
# It reads keywords in the question and answers with the saved models.
# ─────────────────────────────────────────────────────────────────

import re

import pandas as pd

CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru",
          "Pune", "Hyderabad", "Ahmedabad", "Lucknow", "Solapur"]
ZONES = ["Industrial", "Commercial", "Residential", "Silence"]
LIMITS = {
    "Industrial": (75, 70),
    "Commercial": (65, 55),
    "Residential": (55, 45),
    "Silence": (50, 40),
}
CITY_ALIASES = {"bangalore": "Bengaluru", "bombay": "Mumbai",
                "calcutta": "Kolkata", "madras": "Chennai", "sholapur": "Solapur"}
ZONE_ALIASES = {"industrial": "Industrial", "industry": "Industrial", "factory": "Industrial",
                "commercial": "Commercial", "market": "Commercial",
                "residential": "Residential", "housing": "Residential",
                "silence": "Silence", "silent": "Silence", "hospital": "Silence",
                "school": "Silence"}

WELCOME = (
    "Hi! I'm the noise assistant. Try asking:\n\n"
    "- *What is the noise in Delhi industrial in 2025?*\n"
    "- *Is day 60 night 50 a breach in Pune residential?*\n"
    "- *What is the legal limit for silence zones?*\n"
    "- *Which city is loudest for commercial in 2020?*\n"
    "- *How much does noise rise per year in Mumbai?*\n"
    "- *How accurate is the model?*\n\n"
    "If you don't name a city, zone or year, I use your sidebar choice."
)


def find_city(q):
    for name in CITIES:
        if name.lower() in q:
            return name
    for alias, name in CITY_ALIASES.items():
        if alias in q:
            return name
    return None


def find_zone(q):
    for name in ZONES:
        if name.lower() in q:
            return name
    for alias, name in ZONE_ALIASES.items():
        if alias in q:
            return name
    return None


def find_year(q):
    m = re.search(r"\b(20[1-3]\d)\b", q)
    if m and 2011 <= int(m.group(1)) <= 2030:
        return int(m.group(1))
    return None


def find_readings(q):
    """Find the day and night readings, e.g. 'day 60 night 50' or '60 db day and 50 night'."""
    masked = re.sub(r"\b20[1-3]\d\b", lambda m: " " * len(m.group()), q)  # ignore years
    words = list(re.finditer(r"\b(day|night)(?:time)?\b", masked))
    nums = list(re.finditer(r"\d+(?:\.\d+)?", masked))
    if not words or not nums:
        return None, None
    word_first = words[0].start() < nums[0].start()
    found = {}
    for w in words:
        if word_first:      # "day 60 night 50": the number after the word
            candidates = [n for n in nums if n.start() >= w.end()]
            pick = candidates[0] if candidates else None
        else:               # "60 db day, 50 night": the number before the word
            candidates = [n for n in nums if n.end() <= w.start()]
            pick = candidates[-1] if candidates else None
        if pick is not None:
            found.setdefault(w.group(1), float(pick.group()))
    return found.get("day"), found.get("night")


def predict_day(reg_model, city, zone, year):
    row = pd.DataFrame([{"city": city, "zone_type": zone, "year": year}])
    return float(reg_model.predict(row)[0])


def has_any(q, words):
    return any(w in q for w in words)


def answer(question, reg_model, clf_model, city, zone, year):
    q = question.lower().strip()
    c, z, y = find_city(q), find_zone(q), find_year(q)
    uc, uz, uy = c or city, z or zone, y or year
    assumed = [name for name, val in (("city", c), ("zone", z), ("year", y)) if val is None]
    note = (f"\n\n*(Used your sidebar choice for: {', '.join(assumed)}.)*"
            if assumed and len(assumed) < 3 else "")

    # 1. Greeting or help
    if q in ("hi", "hello", "hey", "help") or has_any(q, ("what can you do", "help me")):
        return WELCOME

    # 2. Legal limits
    if "limit" in q:
        if z:
            d, n = LIMITS[z]
            return f"The legal limits for **{z}** zones are **{d} dB by day** and **{n} dB by night**."
        lines = [f"- {name}: {d} dB day, {n} dB night" for name, (d, n) in LIMITS.items()]
        return "Legal limits used in this project:\n\n" + "\n".join(lines)

    # 3. Is a reading a breach?
    day, night = find_readings(q)
    if day is not None and night is not None:
        reading = pd.DataFrame([{"city": uc, "zone_type": uz, "year": uy,
                                 "day_db": day, "night_db": night}])
        proba = float(clf_model.predict_proba(reading)[0][1])
        verdict = "a breach is **likely**" if proba >= 0.5 else "a breach is **not likely**"
        ld, ln = LIMITS[uz]
        return (f"For **{uc}, {uz}, {uy}**, with {day:.1f} dB by day and {night:.1f} dB by night, "
                f"{verdict} ({proba * 100:.1f}% probability).\n\n"
                f"The limits for this zone are {ld} dB day and {ln} dB night." + note)
    if has_any(q, ("breach", "exceed", "violat")):
        return ("To check a reading, give me both numbers, for example: "
                "*Is day 60 night 50 a breach in Pune residential?*")

    # 4. Compare cities
    if has_any(q, ("loudest", "quietest", "noisiest", "compare", "which city", "highest", "lowest", "rank")):
        frame = pd.DataFrame({"city": CITIES, "zone_type": uz, "year": uy})
        order = sorted(zip(CITIES, reg_model.predict(frame)), key=lambda t: -t[1])
        lines = [f"{i + 1}. {name}: {p:.1f} dB" for i, (name, p) in enumerate(order)]
        return (f"Predicted day noise for **{uz}** zones in **{uy}**, loudest first:\n\n"
                + "\n".join(lines) + note)

    # 5. Trend over the years
    if has_any(q, ("trend", "increase", "rise", "rising", "per year", "over the years")):
        p0, p1 = predict_day(reg_model, uc, uz, 2011), predict_day(reg_model, uc, uz, 2018)
        slope = (p1 - p0) / 7
        return (f"For **{uc}, {uz}**, the model expects day noise to rise by about "
                f"**{slope:.2f} dB per year** (from {p0:.1f} dB in 2011 to {p1:.1f} dB in 2018).")

    # 6. About the models
    if has_any(q, ("accura", "error", "model", "r2", "f1", "how good", "score")):
        return ("**Day noise (regression):** Linear Regression, average error 2.43 dB, R² 0.915.\n\n"
                "**Breach check (classification):** Random Forest, accuracy 98.8%, F1 0.992, "
                "and it missed none of the 187 real breaches in the test data.")

    # 7. About the data
    if has_any(q, ("synthetic", "real data", "fake", "dataset")):
        return ("The data is **synthetic**: 1,280 rows for 10 cities, 4 zones and 2011-2018, generated "
                "from simple rules plus random variation. The scores show the models learned those "
                "rules, not how they would do on real measurements.")

    # 8. Predict day noise
    if has_any(q, ("noise", "predict", "expect", "how loud", "level", "db", "decibel")) or c or z or y:
        pred = predict_day(reg_model, uc, uz, uy)
        lim = LIMITS[uz][0]
        diff = pred - lim
        side = "above" if diff > 0 else "below"
        text = (f"**{uc}, {uz}, {uy}:** expected day noise is about **{pred:.1f} dB**, "
                f"{abs(diff):.1f} dB {side} the {lim} dB day limit. "
                f"The model's average error is about 2.4 dB.")
        if uy > 2018:
            text += " This year is after 2018, so it is a trend extrapolation."
        return text + note

    # 9. Fallback
    return "Sorry, I didn't understand that.\n\n" + WELCOME