# notebooks/eda.py
# ─────────────────────────────────────────────────────────────────
# Exploratory Data Analysis on the cleaned noise data.
# Saves 4 charts into the reports/ folder.
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).parent.parent
df = pd.read_csv(ROOT / "data" / "processed" / "noise_clean.csv")
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# ── Chart 1: Average day noise by zone, with the legal limit ─────
zone_order = ["Industrial", "Commercial", "Residential", "Silence"]
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(data=df, x="zone_type", y="day_db", order=zone_order, errorbar=None, ax=ax)
limits = df.groupby("zone_type")["limit_day"].first()
for i, z in enumerate(zone_order):
    ax.hlines(limits[z], i - 0.4, i + 0.4, colors="red", linestyles="--")
ax.set_title("Average day noise by zone (red dashes = legal limit)")
ax.set_xlabel("Zone type")
ax.set_ylabel("Day noise (dB)")
fig.tight_layout()
fig.savefig(REPORTS / "01_day_db_by_zone.png", dpi=150)
plt.close(fig)

# ── Chart 2: Average day noise by city ───────────────────────────
city_avg = df.groupby("city")["day_db"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.barplot(x=city_avg.index, y=city_avg.values, ax=ax)
ax.set_title("Average day noise by city")
ax.set_xlabel("City")
ax.set_ylabel("Day noise (dB)")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout()
fig.savefig(REPORTS / "02_day_db_by_city.png", dpi=150)
plt.close(fig)

# ── Chart 3: Noise trend over the years ──────────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.lineplot(data=df, x="year", y="day_db", hue="zone_type",
             hue_order=zone_order, errorbar=None, marker="o", ax=ax)
ax.set_title("Average day noise over the years")
ax.set_xlabel("Year")
ax.set_ylabel("Day noise (dB)")
fig.tight_layout()
fig.savefig(REPORTS / "03_trend_by_year.png", dpi=150)
plt.close(fig)

# ── Chart 4: Breach rate by zone ─────────────────────────────────
breach_rate = (df.groupby("zone_type")["breach_flag"].mean() * 100).reindex(zone_order)
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(x=breach_rate.index, y=breach_rate.values, ax=ax)
ax.set_title("Breach rate by zone (%)")
ax.set_xlabel("Zone type")
ax.set_ylabel("Rows breaching the limit (%)")
fig.tight_layout()
fig.savefig(REPORTS / "04_breach_rate_by_zone.png", dpi=150)
plt.close(fig)

# ── Text summary ─────────────────────────────────────────────────
print("=" * 55)
print("  EDA complete - 4 charts saved in reports/")
print("=" * 55)
print("\nAverage day_db by city:")
print(city_avg.round(1).to_string())
print("\nBreach rate by zone (%):")
print(breach_rate.round(1).to_string())
print("\nBreach rate by year (%):")
print((df.groupby("year")["breach_flag"].mean() * 100).round(1).to_string())
print("=" * 55)