"""
Analyzes all CA DMV disengagement data (pre-incident-matching) to show
month-by-month and year-by-year category/attribute trends across the full
disengagement population. Outputs CSVs and plots prefixed with dis_.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)
from config import DISENGAGEMENT_YEARS

DIS_PATHS = [
    os.path.join(ROOT_DIR, y["output_dir"], "output_summary", "disengagements_labeled_all_rows.csv")
    for y in DISENGAGEMENT_YEARS
]

CSV_DIR  = os.path.join(SCRIPT_DIR, "csv")
PLOT_DIR = os.path.join(SCRIPT_DIR, "plots")

os.makedirs(CSV_DIR,  exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

LOW_DATA_THRESHOLD = 100   # higher threshold since this dataset is much larger
SMA_WINDOW = 6

CATEGORY_ORDER = [
    "Planning", "Perception", "System", "Non-ADS Factors",
    "Prediction", "Control", "Localization", "Unknown",
]

CATEGORY_COLORS = {
    "Planning":        "#2196F3",
    "Perception":      "#FF9800",
    "System":          "#9C27B0",
    "Non-ADS Factors": "#F44336",
    "Prediction":      "#4CAF50",
    "Control":         "#00BCD4",
    "Localization":    "#795548",
    "Unknown":         "#9E9E9E",
}

# ---------------------------------------------------------------------------
# Load all years
# ---------------------------------------------------------------------------
frames = []
for path in DIS_PATHS:
    frames.append(pd.read_csv(path, low_memory=False))
df = pd.concat(frames, ignore_index=True)
print(f"Loaded {len(df)} total disengagement rows")

# Drop rows without a date (blanks from DMV template rows are already removed
# by preprocess, but guard here just in case)
df = df[df["date"].notna()].copy()
print(f"Rows with date: {len(df)}")

df["month_year"] = pd.to_datetime(df["date"], errors="coerce").dt.to_period("M")
df = df[df["month_year"].notna()].copy()
print(f"Rows with parseable month_year: {len(df)}\n")

# ---------------------------------------------------------------------------
# Build core tables
# ---------------------------------------------------------------------------
month_totals = df.groupby("month_year").size()
year_totals  = df.groupby("year").size()

month_cat  = pd.crosstab(df["month_year"], df["table7_category"])
month_attr = pd.crosstab(df["month_year"], df["table7_attribute"])
year_cat   = pd.crosstab(df["year"],       df["table7_category"])
year_attr  = pd.crosstab(df["year"],       df["table7_attribute"])

month_cat_rate  = month_cat.div(month_totals,  axis=0).mul(100).round(2)
month_attr_rate = month_attr.div(month_totals, axis=0).mul(100).round(2)
year_cat_rate   = year_cat.div(year_totals,    axis=0).mul(100).round(2)
year_attr_rate  = year_attr.div(year_totals,   axis=0).mul(100).round(2)

# ---------------------------------------------------------------------------
# Save CSVs
# ---------------------------------------------------------------------------
month_totals.to_csv(os.path.join(CSV_DIR, "dis_month_totals.csv"), header=["total_rows"])
year_totals.to_csv( os.path.join(CSV_DIR, "dis_year_totals.csv"),  header=["total_rows"])
month_cat.to_csv(      os.path.join(CSV_DIR, "dis_month_category_counts.csv"))
month_cat_rate.to_csv( os.path.join(CSV_DIR, "dis_month_category_rates.csv"))
month_attr.to_csv(     os.path.join(CSV_DIR, "dis_month_attribute_counts.csv"))
month_attr_rate.to_csv(os.path.join(CSV_DIR, "dis_month_attribute_rates.csv"))
year_cat.to_csv(       os.path.join(CSV_DIR, "dis_year_category_counts.csv"))
year_cat_rate.to_csv(  os.path.join(CSV_DIR, "dis_year_category_rates.csv"))
year_attr.to_csv(      os.path.join(CSV_DIR, "dis_year_attribute_counts.csv"))
year_attr_rate.to_csv( os.path.join(CSV_DIR, "dis_year_attribute_rates.csv"))
print(f"CSVs saved to {CSV_DIR}")

# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def low_flag(n):
    return " (*)" if n < LOW_DATA_THRESHOLD else ""


def plot_dual_axis(month_counts, month_totals, col, color, title, filename):
    """Dual y-axis: raw counts (bars, left) + rate % (line, right)."""
    idx = month_totals.index
    counts = month_counts.reindex(idx, fill_value=0)
    rates  = (counts / month_totals.replace(0, np.nan) * 100).round(2)
    x      = range(len(idx))
    x_labels = [str(p) for p in idx]
    low_mask = month_totals.values < LOW_DATA_THRESHOLD

    fig, ax1 = plt.subplots(figsize=(16, 5))
    bar_colors = ["#b0bec5" if low_mask[i] else color for i in range(len(idx))]
    ax1.bar(x, counts.values, color=bar_colors, alpha=0.7, label="Raw count")
    ax1.set_ylabel("Raw count", color=color)
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(bottom=0)

    ax2 = ax1.twinx()
    ax2.plot(x, rates.values, color="black", linewidth=1.8,
             marker="o", markersize=3, label="Rate (%)")
    low_x = [i for i, m in enumerate(low_mask) if m]
    low_y = [rates.values[i] for i in low_x]
    ax2.scatter(low_x, low_y, color="red", zorder=5, s=25,
                label=f"Low data (< {LOW_DATA_THRESHOLD} rows)")
    ax2.set_ylabel("Rate (% of month rows)", color="black")
    ax2.tick_params(axis="y", labelcolor="black")
    ax2.set_ylim(bottom=0)

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax1.set_xlabel("Month")
    plt.title(title, fontsize=11)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def plot_all_lines(month_table, month_totals, col_order, colors_map,
                   title, filename, sma=None, ncol_legend=1, cmap_name=None):
    """
    All series as rate % lines on one plot.
    If sma is set, applies a rolling SMA instead of raw rates.
    cmap_name: use a matplotlib colormap (for attributes where there are many series).
    """
    idx = month_totals.index
    x = range(len(idx))
    x_labels = [str(p) for p in idx]
    cols = [c for c in col_order if c in month_table.columns] if col_order \
           else [c for c in month_table.columns if str(c) != "nan"]

    cmap = plt.get_cmap(cmap_name) if cmap_name else None

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, col in enumerate(cols):
        counts = month_table[col].reindex(idx, fill_value=0)
        rates  = counts / month_totals.replace(0, np.nan) * 100
        if sma:
            rates = rates.rolling(sma, min_periods=1).mean()
        color = colors_map.get(col) if colors_map else cmap(i % 20)
        lw = 2.2 if sma else 1.8
        ms = 0  if sma else 3
        label = f"{col} ({sma}m SMA)" if sma else col
        ax.plot(x, rates.values, color=color, linewidth=lw,
                marker="o", markersize=ms, label=label)

    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ylabel = f"Rate (% of month rows{f', {sma}m SMA' if sma else ''})"
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Month")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, loc="upper left", ncol=ncol_legend)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def plot_year_bar(year_table, year_totals, col_order, colors_map,
                  title, filename, cmap_name=None):
    """Grouped bar chart of rate % by year for each category/attribute."""
    cols = [c for c in col_order if c in year_table.columns] if col_order \
           else [c for c in year_table.columns if str(c) != "nan"]
    rates = year_table[cols].div(year_totals, axis=0).mul(100)
    cmap  = plt.get_cmap(cmap_name) if cmap_name else None

    years = rates.index.tolist()
    x = np.arange(len(years))
    width = 0.8 / len(cols)

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, col in enumerate(cols):
        color = colors_map.get(col) if colors_map else cmap(i % 20)
        ax.bar(x + i * width, rates[col].values, width,
               label=col, color=color, alpha=0.85)

    ax.set_xticks(x + width * (len(cols) - 1) / 2)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel("Rate (% of year rows)")
    ax.set_xlabel("Year")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Generate plots
# ---------------------------------------------------------------------------
print("Generating plots...")

# -- Per-category dual-axis month trend --
for cat in CATEGORY_ORDER:
    if cat not in month_cat.columns:
        continue
    color = CATEGORY_COLORS.get(cat, "#607D8B")
    plot_dual_axis(
        month_cat[cat], month_totals, cat, color,
        title=f"[All Disengagements] Month Trend: {cat}\n(bars=raw count, line=% of month rows)",
        filename=os.path.join(PLOT_DIR, f"dis_month_trend_{cat.replace(' ','_').replace('/','_')}.png"),
    )

# -- All categories raw rate lines --
plot_all_lines(
    month_cat, month_totals, CATEGORY_ORDER, CATEGORY_COLORS,
    title="[All Disengagements] Month-by-Month Category Rates",
    filename=os.path.join(PLOT_DIR, "dis_month_trend_ALL_categories.png"),
)

# -- All categories SMA lines --
plot_all_lines(
    month_cat, month_totals, CATEGORY_ORDER, CATEGORY_COLORS,
    title=f"[All Disengagements] Month-by-Month Category Rates — {SMA_WINDOW}-Month SMA",
    filename=os.path.join(PLOT_DIR, f"dis_month_trend_ALL_categories_SMA{SMA_WINDOW}.png"),
    sma=SMA_WINDOW,
)

# -- Year grouped bar: categories --
plot_year_bar(
    year_cat, year_totals, CATEGORY_ORDER, CATEGORY_COLORS,
    title="[All Disengagements] Category Rate by Year",
    filename=os.path.join(PLOT_DIR, "dis_year_category_rates.png"),
)

# -- Per-attribute dual-axis month trend --
cmap = plt.get_cmap("tab20")
attrs = [c for c in month_attr.columns if str(c) != "nan"]
for i, attr in enumerate(attrs):
    color = cmap(i % 20)
    safe  = str(attr).replace(" ","_").replace("/","_").replace(".","")[:60]
    plot_dual_axis(
        month_attr[attr], month_totals, attr, color,
        title=f"[All Disengagements] Month Trend: {attr}\n(bars=raw count, line=% of month rows)",
        filename=os.path.join(PLOT_DIR, f"dis_month_trend_attr_{safe}.png"),
    )

# -- All attributes raw rate lines --
plot_all_lines(
    month_attr, month_totals, None, None,
    title="[All Disengagements] Month-by-Month Attribute Rates",
    filename=os.path.join(PLOT_DIR, "dis_month_trend_ALL_attributes.png"),
    cmap_name="tab20", ncol_legend=2,
)

# -- All attributes SMA lines --
plot_all_lines(
    month_attr, month_totals, None, None,
    title=f"[All Disengagements] Month-by-Month Attribute Rates — {SMA_WINDOW}-Month SMA",
    filename=os.path.join(PLOT_DIR, f"dis_month_trend_ALL_attributes_SMA{SMA_WINDOW}.png"),
    sma=SMA_WINDOW, cmap_name="tab20", ncol_legend=2,
)

# -- Year grouped bar: attributes --
plot_year_bar(
    year_attr, year_totals, None, None,
    title="[All Disengagements] Attribute Rate by Year",
    filename=os.path.join(PLOT_DIR, "dis_year_attribute_rates.png"),
    cmap_name="tab20",
)

print(f"Plots saved to {PLOT_DIR}")

# ---------------------------------------------------------------------------
# Print summary tables
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("YEAR-BY-YEAR CATEGORY RATES (% of year rows)")
print("="*70)
print(year_cat_rate.reindex(columns=CATEGORY_ORDER).to_string())

print("\n" + "="*70)
print("YEAR-BY-YEAR CATEGORY COUNTS")
print("="*70)
print(year_cat.reindex(columns=CATEGORY_ORDER).to_string())

print("\n" + "="*70)
print(f"NOTE: Low-data threshold for monthly plots = {LOW_DATA_THRESHOLD} rows (red dots)")
print(f"      SMA window = {SMA_WINDOW} months")
print("="*70)
