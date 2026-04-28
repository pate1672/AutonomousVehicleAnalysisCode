from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


COLUMN_MAP = {
    "MANUFACTURER": "manufacturer",
    "Manufacturer": "manufacturer",
    "Permit Number": "permit_number",
    "PERMIT NUMBER": "permit_number",
    "DATE": "date",
    "Date": "date",
    "VIN NUMBER": "vin",
    "VIN Number": "vin",
    "VIN": "vin",
    "Vehicle is capable of operating without a driver": "capable_without_driver",
    "VEHICLE IS CAPABLE OF OPERATING WITHOUT A DRIVER": "capable_without_driver",
    "DRIVER PRESENT": "driver_present",
    "Driver Present": "driver_present",
    "DISENGAGEMENT INITIATED BY": "disengagement_initiated_by",
    "Disengagement Initiated By": "disengagement_initiated_by",
    "LOCATION OF DISENGAGEMENT": "disengagement_location",
    "Location of Disengagement": "disengagement_location",
    "DISENGAGEMENT LOCATION": "disengagement_location",
    "DESCRIPTION OF FACTS CAUSING DISENGAGEMENT": "description_of_facts",
    "Description of Facts Causing Disengagement": "description_of_facts",
}

CANONICAL_COLUMNS = [
    "manufacturer",
    "permit_number",
    "date",
    "vin",
    "capable_without_driver",
    "driver_present",
    "disengagement_initiated_by",
    "disengagement_location",
    "description_of_facts",
]


def standardize_metadata_value(value):
    if pd.isna(value):
        return pd.NA

    s = str(value).strip()
    if not s:
        return pd.NA

    replacements = {
        "TEST DRIVER": "Test Driver",
        "Driver": "Test Driver",
        "DRIVERLESS": "Driverless",
        "Vehicle System": "Vehicle System",
        "Road, Highway": "Road+Highway",
        "Road/Highway": "Road+Highway",
        "Parking lot": "Parking Facility",
        "Parking Lot": "Parking Facility",
    }
    return replacements.get(s, s)


def strip_obvious_leading_boilerplate(text: str) -> str:
    patterns = [
        r"^\s*test driver disengaged (the )?(autonomous vehicle|av|autonomous mode|automated driving system|ads)\s*(due to|because of|because)?\s*",
        r"^\s*disengagement (was )?(initiated )?(due to|because of|because)\s*",
        r"^\s*(the )?(autonomous vehicle|av|autonomous mode|automated driving system|ads) was disengaged (due to|because of|because)\s*",
        r"^\s*disengaged (due to|because of|because)\s*",
    ]
    out = text
    for pat in patterns:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)
    return out.strip(" :;-,")


def normalize_description(text: str) -> str:
    if pd.isna(text):
        return ""

    s = str(text)

    replacements = {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\xa0": " ",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)

    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = s.lower()

    abbrev_map = {
        r"\bav\b": "autonomous vehicle",
        r"\bads\b": "automated driving system",
        r"\bhdv\b": "human driven vehicle",
    }
    for pat, repl in abbrev_map.items():
        s = re.sub(pat, repl, s)

    s = strip_obvious_leading_boilerplate(s)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


GENERIC_STATUS_PATTERNS = [
    r"(?:^|[\s.;,-]+)(conditions?\s*:\s*[^.;]+)\s*$",
    r"(?:^|[\s.;,-]+)(weather\s*:\s*[^.;]+)\s*$",
    r"(?:^|[\s.;,-]+)(road\s+surface\s*:\s*[^.;]+)\s*$",
    r"(?:^|[\s.;,-]+)(lighting\s*:\s*[^.;]+)\s*$",
    r"(?:^|[\s.;,-]+)(visibility\s*:\s*[^.;]+)\s*$",
]


def extract_generic_status_suffix(text: str) -> tuple[str, str]:
    """
    Returns:
        core_text: narrative with trailing generic status suffix removed
        status_text: concatenated extracted suffix text, if any
    Only removes suffixes at the END of the narrative.
    """
    if not text:
        return "", ""

    core = text.strip()
    extracted = []

    changed = True
    while changed:
        changed = False
        for pat in GENERIC_STATUS_PATTERNS:
            m = re.search(pat, core, flags=re.IGNORECASE)
            if m:
                extracted_text = m.group(1).strip(" .;,-")
                extracted.append(extracted_text)
                core = core[: m.start()].strip(" .;,-")
                changed = True
                break

    status_text = " | ".join(reversed(extracted))
    return core.strip(), status_text


def build_review_key(normalized_text: str) -> tuple[str, str]:
    """
    Builds a cleaner review key for grouping distinct descriptions.
    Removes only trailing generic condition/status boilerplate.
    """
    if not normalized_text:
        return "", ""

    core, status = extract_generic_status_suffix(normalized_text)
    core = re.sub(r"\s+", " ", core).strip(" .;,-")
    return core, status


def load_and_standardize_csv(path: Path) -> pd.DataFrame:
    encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]

    last_error = None
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError as e:
            last_error = e
    else:
        raise UnicodeDecodeError(
            last_error.encoding,
            last_error.object,
            last_error.start,
            last_error.end,
            f"Could not decode {path} with tried encodings: {encodings_to_try}",
        )

    # Normalize column headers: collapse internal newlines/whitespace and strip
    # parenthetical suffixes like "(Yes or No)" that appear in some source files.
    # This ensures COLUMN_MAP keys match regardless of how the DMV formatted headers.
    def normalize_col(c):
        s = re.sub(r"\s+", " ", str(c)).strip()
        s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
        return s

    df.columns = [normalize_col(c) for c in df.columns]
    df = df.rename(columns=COLUMN_MAP)

    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[CANONICAL_COLUMNS].copy()
    df["source_file"] = path.name

    for col in [
        "manufacturer",
        "permit_number",
        "vin",
        "capable_without_driver",
        "driver_present",
        "disengagement_initiated_by",
        "disengagement_location",
    ]:
        df[col] = df[col].map(standardize_metadata_value)

    # Source files use many date formats. Try each explicit format in order,
    # filling in any remaining NaT from the next attempt.
    # Formats seen across all source files:
    #   "2021.12.06. 10:39:23"  (2022 source, dot-separated with trailing dot)
    #   "2021.03.04."           (2021 source, dot-separated date with trailing dot, no time)
    #   "2021-12-01 13:22:35"   (ISO datetime)
    #   "2022-12-06"            (ISO date)
    #   "2022/03/02"            (slash-separated ISO)
    #   "20230308"              (compact YYYYMMDD)
    #   "2022.12.01"            (dot-separated ISO, no time)
    #   "1/10/2022", "10/16/2023", etc. (M/D/YYYY and variants)
    #   "8/22/22", "10/10/22"   (M/D/YY short year)
    #   "17/Jun/21"             (2021 source, D/Mon/YY)
    explicit_formats = [
        "%Y.%m.%d. %H:%M:%S",  # "2021.12.06. 10:39:23"
        "%Y.%m.%d.",            # "2021.03.04."
        "%Y-%m-%d / %H:%M:%S", # "2020-12-07 / 10:11:26"
        "%Y-%m-%d %H:%M:%S",   # "2021-12-01 13:22:35"
        "%Y-%m-%d",            # "2022-12-06"
        "%Y/%m/%d",            # "2022/03/02"
        "%Y%m%d",              # "20230308"
        "%Y.%m.%d",            # "2022.12.01"
        "%m/%d/%Y",            # "1/10/2022", "10/16/2023"
        "%m/%d/%y",            # "8/22/22", "10/10/22"
        "%d/%b/%y",            # "17/Jun/21"
    ]
    # Strip leading/trailing whitespace from date strings before parsing
    # (some source files have tab-padded values like '\t2021.04.14. ')
    df["date"] = df["date"].map(lambda x: x.strip() if isinstance(x, str) else x)

    parsed = pd.Series(pd.NaT, index=df.index)
    remaining_mask = parsed.isna()
    for fmt in explicit_formats:
        if not remaining_mask.any():
            break
        attempt = pd.to_datetime(
            df["date"].where(remaining_mask), format=fmt, errors="coerce"
        )
        parsed = parsed.combine_first(attempt)
        remaining_mask = parsed.isna() & df["date"].notna()

    # Warn about any non-null source dates that still couldn't be parsed
    unparsed = df.loc[remaining_mask, "date"]
    if not unparsed.empty:
        import warnings
        warnings.warn(
            f"{len(unparsed)} date values in {path.name} could not be parsed "
            f"and will be set to NaT. Sample values: {unparsed.head(5).tolist()}"
        )

    # Normalize to date-only string (YYYY-MM-DD) so downstream tools parse
    # consistently regardless of whether the source had a time component.
    df["date"] = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), other=None)
    df["year"] = parsed.dt.year

    # Drop rows where all canonical data fields are null (empty template rows
    # present in some DMV source files, e.g. 2024 CSV-1 has ~10k blank rows)
    data_cols = ["manufacturer", "date", "vin", "description_of_facts"]
    df = df.dropna(subset=data_cols, how="all").reset_index(drop=True)

    df["description_of_facts"] = df["description_of_facts"].fillna("").astype(str)

    # Compute derived text fields as local variables — only review_key is saved
    # to df since summarize_classification.py needs it for joining labels.
    # The rest are only needed transiently to build the distinct description tables.
    description_normalized = df["description_of_facts"].map(normalize_description)
    review_pairs = description_normalized.map(build_review_key)
    df["review_key"] = review_pairs.map(lambda x: x[0])

    return df


def build_distinct_table(df: pd.DataFrame, text_col: str, hash_col: str) -> pd.DataFrame:
    grouped = (
        df.groupby([hash_col, text_col], dropna=False)
        .agg(
            count=("source_file", "size"),
            manufacturers=("manufacturer", lambda x: sorted({str(v) for v in x if pd.notna(v)})),
            source_files=("source_file", lambda x: sorted({str(v) for v in x if pd.notna(v)})),
            initiators=("disengagement_initiated_by", lambda x: sorted({str(v) for v in x if pd.notna(v)})),
            locations=("disengagement_location", lambda x: sorted({str(v) for v in x if pd.notna(v)})),
            years=("year", lambda x: sorted({int(v) for v in x if pd.notna(v)})),
        )
        .reset_index()
        .sort_values(["count", text_col], ascending=[False, True])
    )
    return grouped


def build_near_duplicate_candidates(
    distinct_df: pd.DataFrame,
    text_col: str,
    min_similarity: float = 0.85,
) -> pd.DataFrame:
    texts = distinct_df[text_col].fillna("").astype(str).tolist()
    if len(texts) < 2:
        return pd.DataFrame(columns=["text_a", "text_b", "similarity"])

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(texts)
    sim = cosine_similarity(X)

    rows = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            score = float(sim[i, j])
            if score >= min_similarity:
                rows.append(
                    {
                        "text_a": texts[i],
                        "text_b": texts[j],
                        "similarity": round(score, 4),
                    }
                )

    return (
        pd.DataFrame(rows).sort_values("similarity", ascending=False)
        if rows
        else pd.DataFrame(columns=["text_a", "text_b", "similarity"])
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Preprocess CA DMV disengagement CSVs for all years defined in config.py."
    )
    parser.add_argument("--similarity-threshold", type=float, default=0.85)
    parser.add_argument("--year", type=int,
                        help="Process only this year (default: all years in config.py).")
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)

    ROOT_DIR = Path(__file__).parent.parent
    sys.path.insert(0, str(ROOT_DIR))
    from config import DISENGAGEMENT_YEARS

    years_to_run = DISENGAGEMENT_YEARS
    if args.year:
        years_to_run = [y for y in years_to_run if y["year"] == args.year]
        if not years_to_run:
            print(f"Year {args.year} not found in config.py")
            return 1

    for cfg in years_to_run:
        input_files = [str(ROOT_DIR / f) for f in cfg["input_files"]]
        outdir = Path(ROOT_DIR / cfg["output_dir"])
        outdir.mkdir(parents=True, exist_ok=True)

        frames = []
        for input_path in input_files:
            frames.append(load_and_standardize_csv(Path(input_path)))

        df = pd.concat(frames, ignore_index=True)

        # Build a temporary working copy with derived text columns needed only for
        # the distinct description tables. These are never saved to the preprocessed CSV.
        tmp = df.copy()
        tmp["description_exact"] = tmp["description_of_facts"]
        tmp["description_normalized"] = tmp["description_of_facts"].map(normalize_description)
        review_pairs = tmp["description_normalized"].map(build_review_key)
        tmp["conditions_text"] = review_pairs.map(lambda x: x[1])
        tmp["description_exact_hash"] = tmp["description_exact"].map(stable_hash)
        tmp["description_normalized_hash"] = tmp["description_normalized"].map(stable_hash)
        tmp["review_key_hash"] = tmp["review_key"].map(stable_hash)

        exact_distinct = build_distinct_table(tmp, "description_exact", "description_exact_hash")
        normalized_distinct = build_distinct_table(tmp, "description_normalized", "description_normalized_hash")
        review_key_distinct = build_distinct_table(tmp, "review_key", "review_key_hash")

        near_dupes = build_near_duplicate_candidates(
            review_key_distinct,
            "review_key",
            min_similarity=args.similarity_threshold,
        )

        df.to_csv(outdir / "disengagements_preprocessed.csv", index=False)
        exact_distinct.to_csv(outdir / "distinct_descriptions_exact.csv", index=False)
        normalized_distinct.to_csv(outdir / "distinct_descriptions_normalized.csv", index=False)
        review_key_distinct.to_csv(outdir / "distinct_descriptions_review_key.csv", index=False)
        near_dupes.to_csv(outdir / "near_duplicate_candidates.csv", index=False)

        summary = {
            "total_rows": int(len(df)),
            "exact_unique_descriptions": int(tmp["description_exact_hash"].nunique()),
            "normalized_unique_descriptions": int(tmp["description_normalized_hash"].nunique()),
            "review_key_unique_descriptions": int(tmp["review_key_hash"].nunique()),
            "input_files": input_files,
            "similarity_threshold": args.similarity_threshold,
        }

        with open(outdir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
