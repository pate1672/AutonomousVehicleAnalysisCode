# Pipeline configuration for ADS disengagement + crash analysis.
# All paths are relative to the project root.
# Update this file when running on a new machine or adding new data years.

# ---------------------------------------------------------------------------
# NHTSA SGO source files (combined by combine_files.py into ads_combined.csv)
# ---------------------------------------------------------------------------
NHTSA_SOURCE_FILES = [
    "SGO-2021-01_Incident_Reports_ADS.csv",
    "SGO-2021-01_Incident_Reports_ADS (1).csv",
]
NHTSA_COMBINED = "ads_combined.csv"

# ---------------------------------------------------------------------------
# CA DMV disengagement source files, per reporting year.
# Each entry: (year, input_files, output_dir)
#   input_files : raw CA DMV CSVs fed to preprocess_disengagements.py
#   output_dir  : where preprocess, LLM classification, and summarize write output
# ---------------------------------------------------------------------------
DISENGAGEMENT_YEARS = [
    {
        "year": 2021,
        "input_files": [
            "2021/2021-Autonomous-Vehicle-Disengagements-Reports-CSV.csv",
            "2021/2020-21-Autonomous-Vehicle-Disengagement-Reports-CSVdriverless.csv",
            "2021/2020-21-Autonomous-Vehicle-Disengagement-Reports-CSVfirst-time-filers.csv",
        ],
        "output_dir": "disengagement_analysis/output_2021",
    },
    {
        "year": 2022,
        "input_files": [
            "2022/2022-Autonomous-Vehicle-Disengagement-Reports-CSV.csv",
            "2022/2021-22-Autonomous-Vehicle-Disengagement-Reports-CSV-first-time-filers.csv",
        ],
        "output_dir": "disengagement_analysis/output_2022",
    },
    {
        "year": 2023,
        "input_files": [
            "2023/2023-Autonomous-Vehicle-Disengagement-Reports-CSV.csv",
            "2023/2023-Autonomous-Vehicle-Disengagement-Reports-CSVdriverless.csv",
            "2023/2022-23-Autonomous-Vehicle-Disengagement-Reports-CSVfirst-time-filers.csv",
        ],
        "output_dir": "disengagement_analysis/output_2023",
    },
    {
        "year": 2024,
        "input_files": [
            "2024/2024-Autonomous-Vehicle-Disengagement-Reports-CSV-1.csv",
            "2024/2024-Autonomous-Vehicle-Disengagement-Reports-CSVdriverless.csv",
            "2024/2023-24-Autonomous-Vehicle-Disengagement-Reports-CSVfirst-time-filers.csv",
        ],
        "output_dir": "disengagement_analysis/output_2024",
    },
    {
        "year": 2025,
        "input_files": [
            "2025/2025 Autonomous Vehicle Disengagement Reports (CSV).csv",
            "2025/2025 Autonomous Vehicle Disengagement Reports (CSV)(driverless).csv",
        ],
        "output_dir": "disengagement_analysis/output_2025",
    },
]

# ---------------------------------------------------------------------------
# combine_datasets.py output
# ---------------------------------------------------------------------------
COMBINED_OUTPUT = "combined_incidents_disengagements.csv"
