# output_20xx directory format:
- LLM_classification.csv: provides classifications for all unique narratives presented
- distinct_descriptions_exact.csv: contains the set of exact unique disengagement narratives found in the row-level corpus
- distinct_descriptions_normalized.csv: contains the set of normalized unique disengagement narratives after light text preprocessing
- distinct_descriptions_review_key.csv: Contains the set of review-ready unique disengagement descriptions used as the main unit for manual or LLM-based labeling
## output_summary format:
- disengagements_labeled_all_rows.csv: all disengagements and their classifications(contains non de-duplicated rows)
- table7_paper_like_summary_all_rows.csv: provides stats on causal factor category classification and attributes of disengagements
