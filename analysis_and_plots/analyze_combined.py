"""
analyze_combined.py

Comprehensive analysis of combined_incidents_disengagements.csv.
Produces:
  - Text summary (analyze_combined_output.txt)
  - CSV tables in analysis_and_plots/csv/
  - Plots in analysis_and_plots/plots/

Month-by-month trend plots show raw counts (left y-axis) and
rate-adjusted % (right y-axis) on the same figure.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)
from config import COMBINED_OUTPUT

INPUT_PATH = os.path.join(ROOT_DIR, COMBINED_OUTPUT)
CSV_DIR = os.path.join(SCRIPT_DIR, "csv")
PLOT_DIR = os.path.join(SCRIPT_DIR, "plots")
OUTPUT_TXT = os.path.join(SCRIPT_DIR, "analyze_combined_output.txt")

os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

LOW_DATA_THRESHOLD = 30
SMA_WINDOW = 6          # months for simple moving average
SEP = "=" * 78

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
# Load
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_PATH, low_memory=False)

# ---------------------------------------------------------------------------
# Derived columns
# ---------------------------------------------------------------------------
df["year"] = df["Incident Date"].str.extract(r"(\d{4})").astype(float).astype("Int64")
df["month_year"] = pd.to_datetime(
    df["Incident Date"].str.strip(), format="%b-%Y", errors="coerce"
).dt.to_period("M")

injury_any = {
    "Minor", "Minor W/O Hospitalization", "Minor W/ Hospitalization",
    "Moderate", "Moderate W/ Hospitalization", "Serious", "Fatality",
}
df["any_injury"] = df["Highest Injury Severity Alleged"].isin(injury_any)
df["vehicle_towed"] = df["Was Any Vehicle Towed?"].fillna("").str.contains("Yes")
df["speed"] = pd.to_numeric(df["SV Precrash Speed (MPH)"], errors="coerce")

def dominant(series):
    counts = series.value_counts(dropna=True)
    return counts.index[0] if len(counts) > 0 else np.nan

incident_df = (
    df.groupby("Report ID")
    .agg(
        year=("year", "first"),
        month_year=("month_year", "first"),
        any_injury=("any_injury", "first"),
        vehicle_towed=("vehicle_towed", "first"),
        speed=("speed", "first"),
        dominant_category=("dis_table7_category", dominant),
        dominant_attribute=("dis_table7_attribute", dominant),
        dis_count=("dis_count_for_incident", "first"),
    )
    .reset_index()
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def low_flag(n):
    return " (*)" if n < LOW_DATA_THRESHOLD else ""

def print_section(title, f=None):
    line = f"\n{SEP}\n{title}\n{SEP}"
    print(line)
    if f:
        f.write(line + "\n")

def write_line(s, f=None):
    print(s)
    if f:
        f.write(s + "\n")

def combined_table(counts, totals, f=None, col_order=None):
    if col_order:
        counts = counts.reindex(columns=col_order, fill_value=0)
    rates = counts.div(totals, axis=0).mul(100).round(1)
    flagged_index = [f"{idx}{low_flag(totals.get(idx, 0))}" for idx in counts.index]
    raw = counts.copy(); raw.index = flagged_index
    pct = rates.copy(); pct.index = flagged_index
    write_line("\n  Raw counts:", f)
    write_line(raw.to_string(), f)
    write_line("\n  Rate (% of rows in that period):", f)
    write_line(pct.to_string(), f)
    write_line(f"\n  (*) = fewer than {LOW_DATA_THRESHOLD} rows in period — interpret with caution", f)

# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def plot_month_trend(month_counts, month_totals, col, color, title, filename):
    """
    Dual y-axis plot: raw counts (bars, left axis) + rate % (line, right axis).
    month_counts: Series indexed by Period, raw counts for this col.
    month_totals: Series indexed by Period, total rows per month.
    """
    # Align index
    idx = month_totals.index
    counts = month_counts.reindex(idx, fill_value=0)
    rates = (counts / month_totals.replace(0, np.nan) * 100).round(2)

    x = range(len(idx))
    x_labels = [str(p) for p in idx]
    low_mask = month_totals.values < LOW_DATA_THRESHOLD

    fig, ax1 = plt.subplots(figsize=(14, 5))

    # Bars: colour low-data months differently
    bar_colors = ["#b0bec5" if low_mask[i] else color for i in range(len(idx))]
    ax1.bar(x, counts.values, color=bar_colors, alpha=0.7, label="Raw count")
    ax1.set_ylabel("Raw count", color=color)
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(bottom=0)

    # Line: rate on right axis
    ax2 = ax1.twinx()
    ax2.plot(x, rates.values, color="black", linewidth=1.8, marker="o",
             markersize=3, label="Rate (%)")
    # Mark low-data points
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

    # Combined legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
               loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def plot_month_all_categories(month_cat, month_totals, outdir):
    """
    One plot per category: raw counts (bars) + rate % (line), dual y-axis.
    Also one combined rate-% line plot for all categories.
    """
    idx = month_totals.index
    for cat in CATEGORY_ORDER:
        if cat not in month_cat.columns:
            continue
        color = CATEGORY_COLORS.get(cat, "#607D8B")
        title = f"Month-by-Month Trend: {cat}\n(bars=raw count, line=% of month rows)"
        fname = os.path.join(outdir, f"month_trend_{cat.replace(' ', '_').replace('/', '_')}.png")
        plot_month_trend(month_cat[cat], month_totals, cat, color, title, fname)

    # Combined: all categories rate % lines on one plot
    fig, ax = plt.subplots(figsize=(15, 6))
    x = range(len(idx))
    x_labels = [str(p) for p in idx]
    for cat in CATEGORY_ORDER:
        if cat not in month_cat.columns:
            continue
        counts = month_cat[cat].reindex(idx, fill_value=0)
        rates = (counts / month_totals.replace(0, np.nan) * 100).round(2)
        ax.plot(x, rates.values, label=cat,
                color=CATEGORY_COLORS.get(cat, "#607D8B"), linewidth=1.8, marker="o", markersize=3)

    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Rate (% of month rows)")
    ax.set_xlabel("Month")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left")
    plt.title("Month-by-Month Category Rates (all categories)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "month_trend_ALL_categories.png"), dpi=150)
    plt.close()


def plot_month_all_categories_sma(month_cat, month_totals, outdir):
    """Combined rate % lines for all categories with SMA overlay."""
    idx = month_totals.index
    x = range(len(idx))
    x_labels = [str(p) for p in idx]

    fig, ax = plt.subplots(figsize=(15, 6))
    for cat in CATEGORY_ORDER:
        if cat not in month_cat.columns:
            continue
        counts = month_cat[cat].reindex(idx, fill_value=0)
        rates = (counts / month_totals.replace(0, np.nan) * 100)
        sma = rates.rolling(SMA_WINDOW, min_periods=1).mean()
        color = CATEGORY_COLORS.get(cat, "#607D8B")
        ax.plot(x, sma.values, color=color, linewidth=2.2,
                label=f"{cat} ({SMA_WINDOW}m SMA)")

    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(f"Rate (% of month rows, {SMA_WINDOW}m SMA)")
    ax.set_xlabel("Month")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left")
    plt.title(
        f"Month-by-Month Category Rates — {SMA_WINDOW}-Month Simple Moving Average",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"month_trend_ALL_categories_SMA{SMA_WINDOW}.png"), dpi=150)
    plt.close()


def plot_month_all_attributes_sma(month_attr, month_totals, outdir):
    """Combined rate % lines for all attributes with SMA overlay."""
    idx = month_totals.index
    x = range(len(idx))
    x_labels = [str(p) for p in idx]
    cmap = plt.get_cmap("tab20")
    attrs = [c for c in month_attr.columns if str(c) != "nan"]

    fig, ax = plt.subplots(figsize=(15, 7))
    for i, attr in enumerate(attrs):
        counts = month_attr[attr].reindex(idx, fill_value=0)
        rates = (counts / month_totals.replace(0, np.nan) * 100)
        sma = rates.rolling(SMA_WINDOW, min_periods=1).mean()
        color = cmap(i % 20)
        ax.plot(x, sma.values, color=color, linewidth=2.0,
                label=f"{attr} ({SMA_WINDOW}m SMA)")

    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(f"Rate (% of month rows, {SMA_WINDOW}m SMA)")
    ax.set_xlabel("Month")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6, loc="upper left", ncol=2)
    plt.title(
        f"Month-by-Month Attribute Rates — {SMA_WINDOW}-Month Simple Moving Average",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"month_trend_ALL_attributes_SMA{SMA_WINDOW}.png"), dpi=150)
    plt.close()


def plot_month_all_attributes(month_attr, month_totals, outdir):
    """One plot per attribute (dual y-axis), plus a combined rate % lines plot."""
    idx = month_totals.index
    cmap = plt.get_cmap("tab20")
    attrs = [c for c in month_attr.columns if str(c) != "nan"]

    for i, attr in enumerate(attrs):
        color = cmap(i % 20)
        safe_name = str(attr).replace(" ", "_").replace("/", "_").replace(".", "")[:60]
        title = f"Month-by-Month Trend: {attr}\n(bars=raw count, line=% of month rows)"
        fname = os.path.join(outdir, f"month_trend_attr_{safe_name}.png")
        plot_month_trend(month_attr[attr], month_totals, attr, color, title, fname)

    # Combined rate % lines for all attributes
    fig, ax = plt.subplots(figsize=(15, 7))
    x = range(len(idx))
    x_labels = [str(p) for p in idx]
    for i, attr in enumerate(attrs):
        counts = month_attr[attr].reindex(idx, fill_value=0)
        rates = (counts / month_totals.replace(0, np.nan) * 100).round(2)
        ax.plot(x, rates.values, label=str(attr),
                color=cmap(i % 20), linewidth=1.5, marker="o", markersize=2)

    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Rate (% of month rows)")
    ax.set_xlabel("Month")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6, loc="upper left", ncol=2)
    plt.title("Month-by-Month Attribute Rates (all attributes)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "month_trend_ALL_attributes.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Build core tables
# ---------------------------------------------------------------------------
year_totals = df.groupby("year").size()
month_totals = df.groupby("month_year").size()

year_cat = pd.crosstab(df["year"], df["dis_table7_category"])
year_attr = pd.crosstab(df["year"], df["dis_table7_attribute"])
month_cat = pd.crosstab(df["month_year"], df["dis_table7_category"])
month_attr = pd.crosstab(df["month_year"], df["dis_table7_attribute"])

year_cat_rate = year_cat.div(year_totals, axis=0).mul(100).round(2)
year_attr_rate = year_attr.div(year_totals, axis=0).mul(100).round(2)
month_cat_rate = month_cat.div(month_totals, axis=0).mul(100).round(2)
month_attr_rate = month_attr.div(month_totals, axis=0).mul(100).round(2)

# ---------------------------------------------------------------------------
# Save CSVs
# ---------------------------------------------------------------------------
year_totals.to_csv(os.path.join(CSV_DIR, "year_totals.csv"), header=["total_rows"])
month_totals.to_csv(os.path.join(CSV_DIR, "month_totals.csv"), header=["total_rows"])
year_cat.to_csv(os.path.join(CSV_DIR, "year_category_counts.csv"))
year_cat_rate.to_csv(os.path.join(CSV_DIR, "year_category_rates.csv"))
year_attr.to_csv(os.path.join(CSV_DIR, "year_attribute_counts.csv"))
year_attr_rate.to_csv(os.path.join(CSV_DIR, "year_attribute_rates.csv"))
month_cat.to_csv(os.path.join(CSV_DIR, "month_category_counts.csv"))
month_cat_rate.to_csv(os.path.join(CSV_DIR, "month_category_rates.csv"))
month_attr.to_csv(os.path.join(CSV_DIR, "month_attribute_counts.csv"))
month_attr_rate.to_csv(os.path.join(CSV_DIR, "month_attribute_rates.csv"))

# Injury/tow by category and attribute
overall_stats = incident_df.groupby("dominant_category").agg(
    incidents=("Report ID", "count"),
    injuries=("any_injury", "sum"),
    towed=("vehicle_towed", "sum"),
    mean_speed=("speed", "mean"),
    median_speed=("speed", "median"),
).reindex(CATEGORY_ORDER).dropna(how="all")
overall_stats["injury_%"] = (100 * overall_stats["injuries"] / overall_stats["incidents"]).round(1)
overall_stats["tow_%"] = (100 * overall_stats["towed"] / overall_stats["incidents"]).round(1)
overall_stats["mean_speed"] = overall_stats["mean_speed"].round(1)
overall_stats["median_speed"] = overall_stats["median_speed"].round(1)
overall_stats.to_csv(os.path.join(CSV_DIR, "category_injury_tow_stats.csv"))

attr_stats = incident_df.groupby("dominant_attribute").agg(
    incidents=("Report ID", "count"),
    injuries=("any_injury", "sum"),
    towed=("vehicle_towed", "sum"),
).query("incidents >= 5")
attr_stats["injury_%"] = (100 * attr_stats["injuries"] / attr_stats["incidents"]).round(1)
attr_stats["tow_%"] = (100 * attr_stats["towed"] / attr_stats["incidents"]).round(1)
attr_stats = attr_stats.sort_values("incidents", ascending=False)
attr_stats.to_csv(os.path.join(CSV_DIR, "attribute_injury_tow_stats.csv"))

print(f"CSVs saved to {CSV_DIR}")

# ---------------------------------------------------------------------------
# Generate plots
# ---------------------------------------------------------------------------
print("Generating plots...")
plot_month_all_categories(month_cat, month_totals, PLOT_DIR)
plot_month_all_attributes(month_attr, month_totals, PLOT_DIR)
plot_month_all_categories_sma(month_cat, month_totals, PLOT_DIR)
plot_month_all_attributes_sma(month_attr, month_totals, PLOT_DIR)
print(f"Plots saved to {PLOT_DIR}")

# ---------------------------------------------------------------------------
# Text output
# ---------------------------------------------------------------------------
with open(OUTPUT_TXT, "w") as f:

    header = f"Loaded {len(df)} rows, {df['Report ID'].nunique()} unique incidents\n"
    write_line(header, f)

    # 1. Overall category frequency
    print_section("1. OVERALL CATEGORY FREQUENCY (disengagement-level)", f)
    total_dis = len(df)
    cat_counts = df["dis_table7_category"].value_counts(dropna=False)
    write_line(f"\n  {'Category':<35} {'Count':>6}  {'%':>6}", f)
    write_line(f"  {'-'*35} {'-'*6}  {'-'*6}", f)
    for cat, n in cat_counts.items():
        write_line(f"  {str(cat):<35} {n:>6}  {100*n/total_dis:>5.1f}%", f)

    # 2. Overall attribute frequency
    print_section("2. OVERALL ATTRIBUTE FREQUENCY (disengagement-level)", f)
    attr_counts = df["dis_table7_attribute"].value_counts(dropna=False)
    write_line(f"\n  {'Attribute':<55} {'Count':>6}  {'%':>6}", f)
    write_line(f"  {'-'*55} {'-'*6}  {'-'*6}", f)
    for attr, n in attr_counts.items():
        write_line(f"  {str(attr):<55} {n:>6}  {100*n/total_dis:>5.1f}%", f)

    # 3. Attribute breakdown within each category
    print_section("3. ATTRIBUTE BREAKDOWN WITHIN EACH CATEGORY", f)
    for cat_name in CATEGORY_ORDER:
        sub = df[df["dis_table7_category"] == cat_name]
        if sub.empty:
            continue
        write_line(f"\n  {cat_name} ({len(sub)} rows):", f)
        write_line(f"    {'Attribute':<55} {'Count':>5}  {'% of cat':>8}", f)
        write_line(f"    {'-'*55} {'-'*5}  {'-'*8}", f)
        for attr, cnt in sub["dis_table7_attribute"].value_counts(dropna=False).items():
            write_line(f"    {str(attr):<55} {cnt:>5}  {100*cnt/len(sub):>7.1f}%", f)

    # 4. Year-by-year category
    print_section("4. YEAR-BY-YEAR CATEGORY BREAKDOWN (disengagement-level)", f)
    combined_table(year_cat, year_totals, f, col_order=CATEGORY_ORDER)

    # 5. Year-by-year attribute
    print_section("5. YEAR-BY-YEAR ATTRIBUTE BREAKDOWN (disengagement-level)", f)
    combined_table(year_attr, year_totals, f)

    # 6. Month-by-month category
    print_section("6. MONTH-BY-MONTH CATEGORY BREAKDOWN (disengagement-level)", f)
    combined_table(month_cat, month_totals, f, col_order=CATEGORY_ORDER)

    # 7. Month-by-month attribute
    print_section("7. MONTH-BY-MONTH ATTRIBUTE BREAKDOWN (disengagement-level)", f)
    combined_table(month_attr, month_totals, f)

    # 8. Injury & tow by category per year
    print_section("8. INJURY & TOW RATE BY CATEGORY AND YEAR (incident-level)", f)
    for year in sorted(incident_df["year"].dropna().unique()):
        sub = incident_df[incident_df["year"] == year]
        write_line(f"\n  Year {int(year)} ({len(sub)} incidents):", f)
        stats = sub.groupby("dominant_category").agg(
            incidents=("Report ID", "count"),
            injuries=("any_injury", "sum"),
            towed=("vehicle_towed", "sum"),
        ).reindex(CATEGORY_ORDER).dropna(how="all")
        stats["injury_%"] = (100 * stats["injuries"] / stats["incidents"]).round(1)
        stats["tow_%"] = (100 * stats["towed"] / stats["incidents"]).round(1)
        write_line(stats.to_string(), f)

    # 9. Overall injury & tow by category
    print_section("9. OVERALL INJURY & TOW RATE BY CATEGORY (incident-level)", f)
    write_line(overall_stats.to_string(), f)

    # 10. Injury & tow by attribute
    print_section("10. INJURY & TOW RATE BY ATTRIBUTE (incident-level, >= 5 incidents)", f)
    write_line(attr_stats.to_string(), f)

    # 11. Injury & tow trend by year
    print_section("11. INJURY & TOW RATE TREND BY YEAR (incident-level)", f)
    year_outcome = incident_df.groupby("year").agg(
        incidents=("Report ID", "count"),
        injuries=("any_injury", "sum"),
        towed=("vehicle_towed", "sum"),
        mean_speed=("speed", "mean"),
    )
    year_outcome["injury_%"] = (100 * year_outcome["injuries"] / year_outcome["incidents"]).round(1)
    year_outcome["tow_%"] = (100 * year_outcome["towed"] / year_outcome["incidents"]).round(1)
    year_outcome["mean_speed"] = year_outcome["mean_speed"].round(1)
    write_line(year_outcome.to_string(), f)

    # 12. Match confidence vs injury
    print_section("12. MATCH CONFIDENCE (dis_count) vs INJURY & TOW (incident-level)", f)
    incident_df["count_bucket"] = pd.cut(
        incident_df["dis_count"],
        bins=[0, 1, 2, 5, 100],
        labels=["1 (highest confidence)", "2", "3-5", "6+ (lowest confidence)"]
    )
    conf_stats = incident_df.groupby("count_bucket", observed=True).agg(
        incidents=("Report ID", "count"),
        injuries=("any_injury", "sum"),
        towed=("vehicle_towed", "sum"),
    )
    conf_stats["injury_%"] = (100 * conf_stats["injuries"] / conf_stats["incidents"]).round(1)
    conf_stats["tow_%"] = (100 * conf_stats["towed"] / conf_stats["incidents"]).round(1)
    write_line(conf_stats.to_string(), f)

    # 13. Smoothed 3-month rolling category %
    print_section("13. SMOOTHED CATEGORY TREND (3-month rolling % of rows)", f)
    month_cat_pct = month_cat.div(month_totals, axis=0).mul(100)
    month_cat_pct = month_cat_pct.reindex(columns=CATEGORY_ORDER, fill_value=0)
    rolled = month_cat_pct.rolling(3, min_periods=1).mean().round(1)
    rolled.index = [
        f"{str(idx)}{low_flag(month_totals.get(idx, 0))}"
        for idx in month_cat_pct.index
    ]
    write_line(rolled.to_string(), f)
    write_line(f"\n  (*) = fewer than {LOW_DATA_THRESHOLD} rows in that month", f)

    write_line(f"\n{'='*78}\nAnalysis complete.", f)

print(f"\nText output saved to {OUTPUT_TXT}")
