"""
Matches CA DMV disengagement records to NHTSA SGO crash reports for California
ADS incidents. Matching uses truncated VIN (11 chars), manufacturer, and
incident month. Only ADS-engaged incidents are included. Paths defined in config.py.
"""

import re
import pandas as pd
from config import NHTSA_COMBINED, DISENGAGEMENT_YEARS, COMBINED_OUTPUT

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NHTSA_PATH = NHTSA_COMBINED
DIS_PATHS = [
    f"{y['output_dir']}/output_summary/disengagements_labeled_all_rows.csv"
    for y in DISENGAGEMENT_YEARS
]
OUTPUT_PATH = COMBINED_OUTPUT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# Aliases for companies that appear under different legal names across datasets.
# Map any normalized variant -> canonical name used for matching.
COMPANY_ALIASES = {
    "mercedesbenz usa":                                   "mercedesbenz",
    "mercedesbenz research development north america":    "mercedesbenz",
    "mercedesbenz research and development north america":"mercedesbenz",
    "mercedesbenz rd na":                                 "mercedesbenz",
    "general motors":                                     "gm",
    "cruise":                                             "gm cruise",
    "cruise llc":                                         "gm cruise",
}


def normalize_company(s):
    """Lowercase, strip punctuation/extra whitespace, remove trailing legal
    entity suffixes, then apply alias map for known cross-dataset name variants."""
    if pd.isna(s):
        return ""
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s)
    # Remove trailing legal suffixes so e.g. "argo ai" matches "argo ai llc"
    s = re.sub(r"\b(llc|inc|corp|ltd|co|usa|north america|llp|plc|gmbh)\b$", "", s).strip()
    return COMPANY_ALIASES.get(s, s)


def parse_mon_year(s):
    """Parse 'JAN-2026' -> (month_int, year_int). Returns None on failure."""
    try:
        dt = pd.to_datetime(s, format="%b-%Y")
        return (dt.month, dt.year)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Load and deduplicate NHTSA data
# ---------------------------------------------------------------------------
print("Loading NHTSA data...")
nhtsa = pd.read_csv(NHTSA_PATH, low_memory=False)
print(f"  Raw rows: {len(nhtsa)}")

# Keep only the highest Report Version per Report ID
nhtsa["Report Version"] = pd.to_numeric(nhtsa["Report Version"], errors="coerce")
nhtsa = (
    nhtsa
    .sort_values("Report Version", ascending=False)
    .drop_duplicates(subset="Report ID", keep="first")
)
print(f"  After deduplicating by Report ID (keep latest version): {len(nhtsa)} rows")

# Filter to California-only -- disengagement causing a crash must happen at the
# same location, and CA DMV data is California-only
nhtsa = nhtsa[nhtsa["State"].fillna("").str.strip().str.upper() == "CA"].copy()
print(f"  After filtering to California incidents only: {len(nhtsa)} rows")

# Derived match keys
nhtsa["_entity_norm"] = nhtsa["Reporting Entity"].map(normalize_company)
nhtsa["_op_entity_norm"] = nhtsa["Operating Entity"].map(normalize_company)
nhtsa["_vin_trunc"] = nhtsa["VIN"].fillna("").str.strip().str.upper().str[:11]
nhtsa["_vin_trunc"] = nhtsa["_vin_trunc"].where(nhtsa["_vin_trunc"] != "", None)

nhtsa["_incident_mon_year"] = nhtsa["Incident Date"].map(parse_mon_year)


# ---------------------------------------------------------------------------
# Load and combine disengagement data
# ---------------------------------------------------------------------------
print("Loading disengagement data...")
dis_frames = []
for path in DIS_PATHS:
    d = pd.read_csv(path, low_memory=False)
    d["dis_dataset"] = path

    # Parse dates per-file while the column is uniformly typed (no mixed str/float
    # from concat). Every real data row is expected to have a date; warn if not.
    d["_date_parsed"] = pd.to_datetime(d["date"], errors="coerce")

    real_rows = d["date"].notna()           # rows that aren't fully blank
    failed = real_rows & d["_date_parsed"].isna()
    if failed.any():
        print(f"  WARNING: {failed.sum()} non-null date value(s) in {path} "
              f"could not be parsed and will be excluded from matching.")
        print(f"    Sample unparseable values: {d.loc[failed, 'date'].head(5).tolist()}")

    dis_frames.append(d)
    print(f"  {path}: {len(d)} rows "
          f"({real_rows.sum()} with data, {failed.sum()} date parse failures)")

dis = pd.concat(dis_frames, ignore_index=True)
print(f"  Total disengagement rows: {len(dis)}")

# Derived match keys
dis["_mfr_norm"] = dis["manufacturer"].map(normalize_company)
dis["_vin_trunc"] = dis["vin"].fillna("").str.strip().str.upper().str[:11]
# Null out malformed VINs (e.g. "~5200") that start with non-alphanumeric characters
dis["_vin_trunc"] = dis["_vin_trunc"].where(
    dis["_vin_trunc"].str.match(r'^[A-HJ-NPR-Z0-9]', na=False), None
)
dis["_vin_trunc"] = dis["_vin_trunc"].where(dis["_vin_trunc"] != "", None)

# _date_parsed already computed per-file; derive month-year tuple for matching
dis["_dis_mon_year"] = dis["_date_parsed"].apply(
    lambda dt: (dt.month, dt.year) if pd.notna(dt) else None
)


# ---------------------------------------------------------------------------
# Match
# ---------------------------------------------------------------------------
print("Matching incidents to disengagements...")

matched_rows = []

# Pre-compute dis columns (excluding internal helpers) for output
dis_output_cols = [c for c in dis.columns if not c.startswith("_")]
nhtsa_output_cols = [c for c in nhtsa.columns if not c.startswith("_")]


def add_matches(cands, nrow, match_type, vin_match, c_field):
    for _, drow in cands.iterrows():
        row = {}
        for col in dis_output_cols:
            row[f"dis_{col}"] = drow[col]
        row["match_type"] = match_type
        row["vin_match"] = vin_match
        row["company_match_field"] = c_field
        for col in nhtsa_output_cols:
            row[col] = nrow[col]
        matched_rows.append(row)


for _, nrow in nhtsa.iterrows():
    n_entity = nrow["_entity_norm"]        # normalized Reporting Entity
    n_op_entity = nrow["_op_entity_norm"]  # normalized Operating Entity (fallback)
    n_vin = nrow["_vin_trunc"]             # 11-char truncated VIN or None
    n_mon_year = nrow["_incident_mon_year"]

    if n_mon_year is None:
        # Cannot match without a date
        continue

    # Only include incidents where the ADS was confirmed engaged at crash time.
    # A disengagement cannot have caused a crash if ADS was not active.
    if nrow["Automation System Engaged?"] != "ADS":
        continue

    # --- Candidate disengagement rows for this incident ---
    # Month+year must always match (minimum requirement)
    mask_date = dis["_dis_mon_year"] == n_mon_year
    mask_vin = (dis["_vin_trunc"].notna()) & (dis["_vin_trunc"] == n_vin)

    # Company mask: try Reporting Entity first, fall back to Operating Entity
    mask_company_re = dis["_mfr_norm"] == n_entity
    mask_company_oe = dis["_mfr_norm"] == n_op_entity

    # Determine best company mask and which field it came from.
    # A non-empty normalized entity that matches at least one disengagement row wins.
    re_matches_any = n_entity and (dis.loc[mask_date, "_mfr_norm"] == n_entity).any()
    oe_matches_any = n_op_entity and (dis.loc[mask_date, "_mfr_norm"] == n_op_entity).any()

    if re_matches_any:
        mask_company = mask_company_re
        company_field = "Reporting Entity"
    elif oe_matches_any:
        mask_company = mask_company_oe
        company_field = "Operating Entity"
    else:
        # Neither matched -- company+month tier will produce no results anyway,
        # but keep masks consistent so VIN-only tier still runs
        mask_company = mask_company_re
        company_field = "Reporting Entity"

    has_vin = n_vin is not None

    candidates_vin_company  = dis[mask_date & mask_company & has_vin & mask_vin]
    candidates_vin_only     = dis[mask_date & ~mask_company & has_vin & mask_vin]
    candidates_company_only = dis[mask_date & mask_company & ~mask_vin]

    # Priority 1: VIN + Company + Month (strongest match)
    add_matches(candidates_vin_company, nrow, "VIN+Company+Month", True, company_field)

    # Priority 2: VIN + Month only (company mismatch -- possible name variation)
    # Only include if NOT already captured by priority 1
    vin_company_dis_idx = set(candidates_vin_company.index)
    vin_only_new = candidates_vin_only[~candidates_vin_only.index.isin(vin_company_dis_idx)]
    add_matches(vin_only_new, nrow, "VIN+Month", True, "None")

    # Company+Month only (no VIN match) is intentionally excluded -- matching
    # solely on company and month is too loose to establish a meaningful link
    # between a specific disengagement and a specific crash incident.


print(f"  Total matched rows (incident x disengagement pairs): {len(matched_rows)}")

if not matched_rows:
    print("WARNING: No matches found. Check company name normalization and date ranges.")
else:
    result = pd.DataFrame(matched_rows)

    # Drop internal helper columns if any leaked through
    result = result[[c for c in result.columns if not c.startswith("_")]]

    # Add dis_count_for_incident: how many disengagement rows matched this
    # incident. A count of 1 is the strongest signal; higher counts mean more
    # candidate disengagements and lower certainty about which one caused the crash.
    dis_counts = result.groupby("Report ID")["Report ID"].transform("count")
    # Insert after the match metadata columns
    meta_cols = ["match_type", "vin_match", "company_match_field"]
    meta_idx = result.columns.get_loc("company_match_field") + 1
    result.insert(meta_idx, "dis_count_for_incident", dis_counts)

    print(f"  Unique NHTSA Report IDs matched: {result['Report ID'].nunique()}")
    print(f"  Match type breakdown:")
    print(result["match_type"].value_counts().to_string())
    print(f"  VIN match breakdown:")
    print(result["vin_match"].value_counts().to_string())
    print(f"  Company match field breakdown:")
    print(result["company_match_field"].value_counts().to_string())
    print(f"  dis_count_for_incident distribution:")
    print(result.groupby("Report ID")["dis_count_for_incident"].first().value_counts().sort_index().to_string())

    result.to_csv(OUTPUT_PATH, index=False)
    print(f"\nOutput written to: {OUTPUT_PATH}")
