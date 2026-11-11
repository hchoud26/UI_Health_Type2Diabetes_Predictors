# UI Health 2026 | Diabetes Status and Risk Factor Interactions

This project uses Behavioral Risk Factor Surveillance System (BRFSS) survey responses from 2011, 2013, and 2015 to predict **self-reported diabetes status** and study how clinical, lifestyle, and demographic factors work together. The project covers data harmonization, exploratory analysis, model training and evaluation, interpretation, and a Streamlit dashboard.

## Research questions

**Clinical question.** Does diabetes risk come from a simple sum of independent risk factors, or do specific combinations (for example, high BMI, high blood pressure, and low income) compound non-linearly and multiply individual risk?

**Modeling question.** Can we build a model that captures complex pairwise risk interactions without becoming an uninterpretable "black box"? Specifically, can an Explainable Boosting Machine (EBM) or an interaction-augmented linear model match tree-based ensembles such as XGBoost while exposing exactly how features interact?

**Primary RQ (model and methodological gap).** In a population-representative health survey (BRFSS 2011, 2013, and 2015), does explicitly modeling pairwise risk factor interactions using Explainable Boosting Machines (EBMs) significantly improve diabetes risk calibration (Brier score) and discrimination (PR-AUC) over standard additive models while maintaining clinical interpretability?

**Secondary RQ 1 (metabolic synergies).** Which specific pairwise interactions (for example, BMI × Age versus HighBP × HighChol) generate the largest non-linear risk compounding according to model interaction terms and SHAP interaction matrices?

**Secondary RQ 2 (socioeconomic buffering).** Does modeling pairwise feature interactions disproportionately improve the recall and precision of Type 2 diabetes predictions in high-risk, multi-comorbid individuals compared to low-risk profiles?

An additive risk score provides a motivating example for testing interactions. BRFSS measures predictors and reported diabetes status in a cross-sectional survey. The target cannot establish diabetes subtype or predict who will develop diabetes in the future, and model associations cannot establish causality.

## Start here

Use Python 3.11 and `uv`. Install `uv` with `winget install --id=astral-sh.uv -e` on Windows or `brew install uv` on macOS. From the repository root, update `main` and sync dependencies:

```bash
git switch main
git pull --ff-only
uv sync
```

In VS Code, select the project's `.venv` kernel for notebooks. To open Jupyter from the terminal, run `uv run jupyter notebook`. When adding dependencies with `uv add`, commit both `pyproject.toml` and `uv.lock`.

## Data and study cohort

The pipeline starts with the annual survey files so source variables and recodes are traceable. The 2011, 2013, and 2015 files retain key measures such as high blood pressure, high cholesterol, and fruit and vegetable consumption that were unavailable in the intermediate extraction for 2012 and 2014. Difficulty walking was excluded because it was unavailable in 2011.

| Stage | Role |
| --- | --- |
| Raw annual CSVs in `data/` | Source survey responses and survey weights |
| `data/processed/cleaned_diabetes_odd_years.csv` | Intermediate file with harmonized names, survey-specific missing codes, and derived fields |
| `data/processed/final_diabetes.csv` | Modeling cohort with 36 features, target and metadata, and fixed split assignments |

The test set is approximately 84.62% no diabetes, 1.75% prediabetes, and 13.63% diabetes. That imbalance makes per-class performance essential.

## Build the shared dataset

If you need to build the intermediate file, download the [BRFSS raw data](https://www.kaggle.com/datasets/cdc/behavioral-risk-factor-surveillance-system), extract the annual CSV files into `data/`, and run:

```bash
uv run python -m utils.cleaning.clean_data
```

Once `data/processed/cleaned_diabetes_odd_years.csv` exists, build the modeling file:

```bash
uv run python -m utils.cleaning.final_data
```

Every model uses `data/processed/final_diabetes.csv`. The file contains 36 model features and six target or metadata columns. The target, `Diabetes_012`, uses 0 for no diabetes (including pregnancy-only diabetes), 1 for prediabetes, and 2 for diabetes. Keep raw data, generated datasets, and `.venv/` local.

### Verify your build

The expected shape is **887,588 rows × 42 columns**. The `split` column should have these counts:

| Split | Rows |
| --- | ---: |
| `train` | 497,048 |
| `val` | 124,263 |
| `test` | 266,277 |

If your shape or split counts differ, flag the mismatch before modeling.

## Codebook and preprocessing

Use the [data key](docs/DATA_KEY.md) for column definitions, category labels, and reference groups in analyses and slides. Use [`src/codebook.py`](src/codebook.py) for the model feature list.

- Yes/no features use 0/1 coding, with 1 marking the risk-coded level. This corrects the previous 1/2 coding used in odds-ratio analyses.
- `Age_Group`, `Income`, `Education`, `General_Health`, and `Smoker_Status` have three ordered levels (0, 1, 2), with higher codes corresponding to higher risk-coded categories.
- Race, marital status, employment, and housing use dummy columns with fixed reference groups. Source Race code 4 is multiracial, non-Hispanic, and code 5 is Hispanic. The mappings agree across [2011 `_RACEGR2`](https://www.cdc.gov/brfss/annual_data/2011/pdf/CODEBOOK11_LLCP.pdf#page=163), [2013 `_RACEGR3`](https://www.cdc.gov/brfss/annual_data/2013/pdf/2013_calculated_variables_version15.pdf#page=17), and [2015 `_RACEGR3`](https://www.cdc.gov/brfss/annual_data/2015/pdf/2015_calculated_variables_version4.pdf#page=17).
- The final build excludes rows with remaining unknown answers and adds no imputation at that stage. About 18% of intermediate rows were removed, with little change in the overall class and survey-year mix. The intermediate notebook documentation describes upstream numeric median fills, so this final-stage rule should be read separately from upstream cleaning.
- `Smoker` was removed because it overlaps with `Smoker_Status`. `Urban_Rural` was removed because its coding differed across survey years.

| Previous column | Final column |
| --- | --- |
| `Phys_Activity` | `Phys_Inactive` |
| `Health_Coverage` | `No_Coverage` |
| `Fruit_Consum` | `Low_Fruit` |
| `Veg_Consum` | `Low_Veg` |
| `Sex` | `Male` |

## Analysis workflow

1. **Explore the cohort.** Inspect class balance, survey-year coverage, missing-answer exclusions, and the distributions of clinical, lifestyle, and demographic features. Use the generated data key to interpret groups and reference levels.
2. **Establish a baseline.** A majority-class classifier predicts no diabetes for everyone. It reaches 84.6% test accuracy while recalling zero prediabetes and diabetes cases.
3. **Fit and compare models.** Multinomial logistic regression estimates associations for each outcome relative to no diabetes. XGBoost checks whether a nonlinear model improves discrimination. The comparison notebook evaluates both on the same test rows using macro and per-class ROC AUC, average precision, and class-level precision and recall. It reports sample and survey-weighted metrics separately.
4. **Interpret the fits.** Logistic regression odds ratios compare a binary 1 with 0, an ordinal one-level increase, a numeric one-standard-deviation increase, or a dummy category with its reference. XGBoost uses permutation importance, SHAP, and binary predicted-odds contrasts. These explain fitted model behavior.
5. **Check robustness.** The binary XGBoost analysis excludes prediabetes within each existing split and compares the binary fit with the three-class model on the same eligible test rows. The planned sensitivity analysis asks whether key logistic regression odds ratios hold after removing potentially downstream health features.

### Use the shared split in code

```python
import pandas as pd

from src.codebook import model_features
from utils.models.split import splitsFromColumn

df = pd.read_csv("data/processed/final_diabetes.csv")
features = model_features()
train, val, test = splitsFromColumn(df)
```

The stratified split is stored in the CSV. Use the training rows for fitting and the validation rows for model selection. XGBoost tests unweighted, survey-weighted, class-weighted, and combined training variants and ranks them by survey-weighted validation macro F1. Survey weighting accounts for the survey sample design in the reported metrics, while class weighting gives rare outcome classes greater influence during fitting.

### Run the analysis and dashboard

```bash
uv run python -m utils.models.baseline
uv run python -m utils.models.run_xgboost
uv run python -m utils.models.run_xgboost --binary --three-class-model results/xgb/final_class_weighted.json
uv run streamlit run app.py
```

Run the three-class XGBoost command first. It saves models and evaluation files under `results/xgb/`; binary artifacts go under `results/xgb_binary/`. Fit logistic regression through the final notebook or import `run_model_evaluation` from `utils.models.log_reg_UW`.

| Where to look | What it covers |
| --- | --- |
| [`final_notebook.ipynb`](final_notebook.ipynb) | Project walkthrough, baseline, XGBoost, logistic regression, and interpretation |
| [`notebooks/Model_Comparison_final.ipynb`](notebooks/Model_Comparison_final.ipynb) | Like-for-like three-class evaluation and paired bootstrap AUC comparison. Requires the saved three-class XGBoost models. |
| [`docs/DATA_KEY.md`](docs/DATA_KEY.md) | Generated column definitions, source codes, missingness, and reference groups |
| [`src/codebook.py`](src/codebook.py) | Canonical feature definitions and grouped recodes |
| [`utils/cleaning/`](utils/cleaning/) | Annual-file harmonization and final dataset generation |
| [`utils/models/`](utils/models/) | Split loading, baseline, logistic regression, XGBoost, and comparison helpers |
| [`app.py`](app.py) | Streamlit dashboard entry point |

## Findings

The comparison notebook reports ROC AUC and average precision (AP) on the shared test set, with separate sample and survey-weighted summaries. These are the saved sample results for the unweighted models:

| Model | Macro AUC | Diabetes AUC | Diabetes AP | Prediabetes AUC | Prediabetes AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.781 | 0.825 | 0.418 | 0.699 | 0.034 |
| XGBoost | 0.786 | 0.831 | 0.437 | 0.703 | 0.035 |

The estimated unweighted macro AUC gap (XGBoost minus logistic regression) was 0.0058, with a 95% bootstrap interval of [0.0047, 0.0069]. The class-balanced pair both round to 0.773 macro AUC. The working plan is to use logistic regression for the primary odds-ratio analysis and XGBoost as a nonlinear comparison.

Prediabetes made up 1.75% of the test rows. Both unweighted models had prediabetes AUC near 0.70, AP near 0.035, and zero prediabetes recall under argmax predictions. Report prediabetes separately as a weak result.

For the exploratory binary XGBoost run, the validation-selected combined-weighted model recovered more diabetes cases on the filtered test set (survey-weighted recall 0.769 versus 0.609 for the three-class comparison) with lower precision (0.321 versus 0.364). The two models are compared on the same 261,608 eligible test rows.

## Limitations and remaining analysis

- Complete-case filtering at the final stage can change who is represented even when overall class and year proportions are similar.
- Prediabetes is rare and self-reported. Treat its discrimination, precision, and recall as separate from diabetes performance.
- The shared split is a held-out sample from the pooled survey years. Generalization to later years or a clinical cohort remains untested.
- Estimate explicit logistic regression interaction terms for blood pressure × age, cholesterol × inactivity, and smoking status × inactivity. Compare subgroup odds ratios with uncertainty.
- Refit without kidney disease, heart disease, stroke, general health, and the physical and mental health day counts. Compare the key odds ratios on the same split.
