# Review notes (Caro, Nov 12)

## Setup gotchas
- data/ is git-ignored, so pulling main doesn't create data/processed/final_diabetes.csv. Run: uv run python -m utils.cleaning.final_data (and clean_data first if cleaned_diabetes_odd_years.csv is older than Oct 29).
- A notebook already open in VS Code isn't reloaded after git pull. A stale copy of final_notebook.ipynb fails with "Features not found in final_diabetes.csv" because it uses the old column names. Close it without saving and reopen.
- uv sync on main removes shap, openpyxl, tableone, lightgbm and imbalanced-learn because they aren't in main's pyproject.toml.

## What I ran
- final_notebook.ipynb runs end to end on the new data. Binary (prediabetes excluded) test set: 261,608 rows.
- Unweighted logistic regression: ROC-AUC 0.829, diabetes recall 0.19, precision 0.57. Weighted: recall about 0.73 to 0.77, precision about 0.30.
- XGBoost: class weighting changes recall and precision but not AUC (about 0.848 on validation).

## Open questions
- The "top 10" logistic features leave out High_BP and High_Chol even though their odds ratios (about 2.18 and 1.84) exceed Age_Group's. How is "top 10" chosen?
- XGBoost AUC (validation, survey-weighted) and logistic AUC (test, unweighted) aren't directly comparable.
- Some notebook headings still say "multinomial" and "Class 2" for a binary model.
- notebooks/Model_Comparison.ipynb still uses the old getSplit.
