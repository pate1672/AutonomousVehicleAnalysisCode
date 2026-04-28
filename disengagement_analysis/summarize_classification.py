from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CATEGORY_ORDER = [
    "Localization",
    "Perception",
    "Prediction",
    "Planning",
    "Control",
    "System",
    "Non-ADS Factors",
]


ATTRIBUTE_ORDER = {
    "Localization": [
        "Mapping Discrepancy",
        "Lane Detection Issue",
        "Navigation/Localization Issue",
        "Positioning Error/Discrepancy",
    ],
    "Perception": [
        "Inaccurate Object Detection",
        "Inaccurate Traffic-Light Detection at Intersection",
        "Inaccurate Road/Road-Lines Perception",
        "Lane Detection Issue",
        "Sensor Issue",
        "Inaccurate Car Detection",
        "Inaccurate Intersection Perception",
        "Inaccurate Traffic-Sign Detection at Intersection",
        "Inaccurate Traffic-Light or Stop-Line Perception",
    ],
    "Prediction": [
        "Incorrect Behavior/Trajectory Estimation of Other Road Users",
    ],
    "Planning": [
        "Motion-Planning Issue",
        "Failure to Yield/Give Priority to Another Road User",
        "Traffic Situation",
        "Inaccurate Path Planning",
        "Incorrect Self Trajectory Plan",
        "Lane-Change Planning Issue",
    ],
    "Control": [
        "Lane-Keeping Issue",
        "Maneuver Issue",
        "Maintaining Desired Path",
        "Braking Issue",
        "Speed Control",
        "ODD Issue",
        "Acceleration Issue",
        "Steering Issue",
    ],
    "System": [
        "Hardware Issue",
        "Software Issue",
        "System Performance Issue",
        "Sensor Input Delay",
    ],
    "Non-ADS Factors": [
        "Other Road User",
        "Unexpected Road Conditions",
        "Obstacle in Path",
        "Construction Zone",
        "Another Vehicle Making an Illegal Maneuver",
        "User Behaving Poorly",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Propagate review_key-level Table 7 labels onto all disengagement rows and build summary tables. "
                    "Processes all years defined in config.py."
    )
    parser.add_argument(
        "--label-category-col",
        default="pred_category",
        help="Column in labels CSV containing category labels",
    )
    parser.add_argument(
        "--label-attribute-col",
        default="pred_attribute",
        help="Column in labels CSV containing attribute labels",
    )
    parser.add_argument("--year", type=int,
                        help="Process only this year (default: all years in config.py).")
    return parser.parse_args()


def validate_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"{df_name} is missing required columns: {missing}")


def build_category_summary(labeled_df: pd.DataFrame) -> pd.DataFrame:
    total_reports = len(labeled_df)

    category_counts = (
        labeled_df.groupby("table7_category", dropna=False)
        .size()
        .reset_index(name="count")
    )

    category_counts["percent_of_all_reports"] = (
        100.0 * category_counts["count"] / total_reports
    ).round(2)

    category_counts["category_order"] = category_counts["table7_category"].map(
        {cat: i for i, cat in enumerate(CATEGORY_ORDER)}
    )
    category_counts = category_counts.sort_values(
        ["category_order", "table7_category"]
    ).drop(columns=["category_order"])

    return category_counts


def build_attribute_summary(labeled_df: pd.DataFrame) -> pd.DataFrame:
    total_reports = len(labeled_df)

    category_totals = labeled_df.groupby("table7_category").size().to_dict()

    attr_counts = (
        labeled_df.groupby(["table7_category", "table7_attribute"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    def pct_of_category(row):
        cat_total = category_totals.get(row["table7_category"], 0)
        if cat_total == 0:
            return 0.0
        return round(100.0 * row["count"] / cat_total, 2)

    attr_counts["percent_of_category"] = attr_counts.apply(pct_of_category, axis=1)
    attr_counts["percent_of_all_reports"] = (
        100.0 * attr_counts["count"] / total_reports
    ).round(2)

    category_order_map = {cat: i for i, cat in enumerate(CATEGORY_ORDER)}
    attr_order_map = {}
    for cat, attrs in ATTRIBUTE_ORDER.items():
        for i, attr in enumerate(attrs):
            attr_order_map[(cat, attr)] = i

    attr_counts["category_order"] = attr_counts["table7_category"].map(category_order_map)
    attr_counts["attribute_order"] = attr_counts.apply(
        lambda r: attr_order_map.get((r["table7_category"], r["table7_attribute"]), 999),
        axis=1,
    )

    attr_counts = attr_counts.sort_values(
        ["category_order", "attribute_order", "table7_attribute"]
    ).drop(columns=["category_order", "attribute_order"])

    return attr_counts


def build_paper_like_summary(
    category_summary: pd.DataFrame,
    attribute_summary: pd.DataFrame,
) -> pd.DataFrame:
    category_count_map = dict(
        zip(category_summary["table7_category"], category_summary["count"])
    )
    category_pct_map = dict(
        zip(category_summary["table7_category"], category_summary["percent_of_all_reports"])
    )

    rows = []
    for cat in CATEGORY_ORDER:
        if cat not in category_count_map:
            continue

        cat_total = category_count_map[cat]
        cat_pct_all = category_pct_map[cat]

        cat_attrs = attribute_summary[attribute_summary["table7_category"] == cat].copy()

        for _, r in cat_attrs.iterrows():
            rows.append(
                {
                    "category": cat,
                    "category_total_count": cat_total,
                    "category_percent_of_all_reports": cat_pct_all,
                    "attribute": r["table7_attribute"],
                    "attribute_count": r["count"],
                    "percent_of_category": r["percent_of_category"],
                    "percent_of_all_reports": r["percent_of_all_reports"],
                }
            )

    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()

    ROOT_DIR = Path(__file__).parent.parent
    import sys
    sys.path.insert(0, str(ROOT_DIR))
    from config import DISENGAGEMENT_YEARS

    years_to_run = DISENGAGEMENT_YEARS
    if args.year:
        years_to_run = [y for y in years_to_run if y["year"] == args.year]
        if not years_to_run:
            print(f"Year {args.year} not found in config.py")
            return 1

    for cfg in years_to_run:
        out_dir = ROOT_DIR / cfg["output_dir"]
        outdir = out_dir / "output_summary"
        outdir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Year {cfg['year']} ===")
        pre_df = pd.read_csv(out_dir / "disengagements_preprocessed.csv")
        labels_df = pd.read_csv(out_dir / "LLM_classification.csv")

        validate_columns(pre_df, ["review_key"], "preprocessed CSV")
        validate_columns(
            labels_df,
            ["review_key", args.label_category_col, args.label_attribute_col],
            "labels CSV",
        )

        labels_use = labels_df[
            ["review_key", args.label_category_col, args.label_attribute_col]
        ].copy()
        labels_use = labels_use.rename(
            columns={
                args.label_category_col: "table7_category",
                args.label_attribute_col: "table7_attribute",
            }
        )

        labels_use = labels_use.drop_duplicates(subset=["review_key"])

        labeled_df = pre_df.merge(labels_use, on="review_key", how="left")

        unlabeled_count = labeled_df["table7_category"].isna().sum()
        total_count = len(labeled_df)

        category_summary = build_category_summary(
            labeled_df.dropna(subset=["table7_category"])
        )
        attribute_summary = build_attribute_summary(
            labeled_df.dropna(subset=["table7_category", "table7_attribute"])
        )
        paper_like_summary = build_paper_like_summary(category_summary, attribute_summary)

        labeled_df.to_csv(outdir / "disengagements_labeled_all_rows.csv", index=False)
        category_summary.to_csv(outdir / "table7_category_summary_all_rows.csv", index=False)
        attribute_summary.to_csv(outdir / "table7_attribute_summary_all_rows.csv", index=False)
        paper_like_summary.to_csv(outdir / "table7_paper_like_summary_all_rows.csv", index=False)

        summary = pd.DataFrame(
            [
                {
                    "total_reports": total_count,
                    "unlabeled_reports": int(unlabeled_count),
                    "labeled_reports": int(total_count - unlabeled_count),
                    "percent_labeled": round(100.0 * (total_count - unlabeled_count) / total_count, 2)
                    if total_count > 0
                    else 0.0,
                }
            ]
        )
        summary.to_csv(outdir / "propagation_summary.csv", index=False)

        print(f"Wrote outputs to: {outdir}")
        print(f"Total reports: {total_count}")
        print(f"Labeled reports: {total_count - unlabeled_count}")
        print(f"Unlabeled reports: {unlabeled_count}")

    return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
