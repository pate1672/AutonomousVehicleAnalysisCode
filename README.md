# Autonomous Vehicle Analysis Code

Analysis of CA DMV ADS disengagement reports (2021–2025) linked to NHTSA SGO crash reports, to identify which categories of ADS disengagement are disproportionately associated with crashes.

## Repository Structure

```
config.py                              # All file paths for the pipeline — edit this first
combine_files.py                       # Step 0: combine NHTSA source CSVs
combine_datasets.py                    # Step 4: match disengagements to NHTSA crash reports

disengagement_analysis/
  preprocess_disengagements.py         # Step 1: clean and normalize raw CA DMV CSVs
  LLM_classification.py                # Step 2: classify disengagement narratives via LLM
  summarize_classification.py          # Step 3: merge labels back into full dataset

analysis_and_plots/
  analyze_combined.py                  # Step 5a: analyze crash-matched data, generate plots
  analyze_disengagements.py            # Step 5b: analyze raw disengagement data, generate plots
```

## Setup

Install dependencies:
```bash
pip install pandas numpy matplotlib openai scikit-learn
```

Set your OpenAI API key (required for Step 2 only):
```bash
export OPENAI_API_KEY=your_key_here
```

## Configuration

All input/output file paths are defined in `config.py`. Update this file if your source files are in different locations or if you are adding a new data year.

## Running the Pipeline

All scripts read year configurations from `config.py`. Each accepts an optional `--year` flag to process a single year instead of all years.

### Step 0 — Combine NHTSA source files
Run once to combine the NHTSA source CSVs. Input and output paths are defined by `NHTSA_SOURCE_FILES` and `NHTSA_COMBINED` in `config.py`:
```bash
python combine_files.py
```

### Step 1 — Preprocess CA DMV disengagement files
```bash
python disengagement_analysis/preprocess_disengagements.py
# or for a single year:
python disengagement_analysis/preprocess_disengagements.py --year 2025
```

### Step 2 — LLM classification
Classifies disengagement narratives using the OpenAI API. Use `--resume` to skip narratives already classified. **Skip this step entirely if `LLM_classification.csv` already exists for all years.**
```bash
python disengagement_analysis/LLM_classification.py --resume
# or for a single year:
python disengagement_analysis/LLM_classification.py --year 2025 --resume
```

### Step 3 — Summarize classification
Merges LLM labels back into the full disengagement dataset:
```bash
python disengagement_analysis/summarize_classification.py
# or for a single year:
python disengagement_analysis/summarize_classification.py --year 2025
```

Repeat Steps 1–3 when adding a new data year. Rerun Step 0 if new NHTSA data arrives.

### Step 4 — Combine datasets
Matches classified disengagements to NHTSA crash reports:
```bash
python combine_datasets.py
```
Output path is defined by `COMBINED_OUTPUT` in `config.py`.

### Step 5 — Analysis and plots
```bash
python analysis_and_plots/analyze_combined.py
python analysis_and_plots/analyze_disengagements.py
```
Outputs are written to `analysis_and_plots/csv/` and `analysis_and_plots/plots/`.
