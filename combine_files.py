"""
Combine NHTSA ADS incident report CSVs into one file.
All columns from all files are preserved. Where a column does not exist
in one of the files, the rows from that file will have NaN for that column.
Output written to ads_combined.csv.
"""

import pandas as pd
from config import NHTSA_SOURCE_FILES, NHTSA_COMBINED

OUT = NHTSA_COMBINED
LOG = "./combine_files.txt"

frames = []
for path in NHTSA_SOURCE_FILES:
    df = pd.read_csv(path, low_memory=False)
    df["source_file"] = path
    frames.append(df)
    print(f"Loaded {len(df):,} rows from {path}")

df_combined = pd.concat(frames, axis=0, ignore_index=True, sort=False)
df_combined.to_csv(OUT, index=False)

lines = []
for df in frames:
    lines.append(f"{df['source_file'].iloc[0]:<70} rows: {len(df):>6,}  |  columns: {df.shape[1]}")
lines.append(f"{'Combined':<70} rows: {len(df_combined):>6,}  |  columns: {df_combined.shape[1]}")
lines.append(f"Output: {OUT}")
lines.append("")
lines.append(f"{'#':<4} {'Column':<65} {'dtype':<10} {'nuniq':>6} {'null%':>7} {'top%':>7}")
lines.append("-" * 115)

for i, col in enumerate(df_combined.columns, 1):
    nuniq    = df_combined[col].nunique(dropna=True)
    pct_null = df_combined[col].isna().mean() * 100
    vc       = df_combined[col].value_counts(dropna=True)
    top_pct  = vc.iloc[0] / len(df_combined) * 100 if len(vc) > 0 else 0.0
    dtype    = str(df_combined[col].dtype)
    lines.append(f"{i:<4} {col:<65} {dtype:<10} {nuniq:>6} {pct_null:>7.1f} {top_pct:>7.1f}")

with open(LOG, "w") as f:
    f.write("
".join(lines))

print(f"Combined CSV written to: {OUT}")
print(f"Log written to:          {LOG}")
