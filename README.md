# UI Health 2026 | Type 2 Diabetes Predictors

This project uses Behavioral Risk Factor Surveillance System (BRFSS) survey data from 2011, 2013, and 2015 to compare diabetes-status models and study how health, lifestyle, and demographic features interact. The repository also includes a Streamlit dashboard.

## Start here

Pull the latest `main` before modeling. Commit `eb11fc2` introduced the shared modeling dataset and train/validation/test split. From the repository root, after saving any local work you want to keep:

```bash
git switch main
git pull --ff-only
uv sync
```

Start new modeling branches from the updated `main`. For branches based on the previous data pipeline, bring over the analysis changes you still need and adapt them to the new schema.

The project uses Python 3.11 and `uv`. If you need to install `uv`, use `winget install --id=astral-sh.uv -e` on Windows or `brew install uv` on macOS. When adding a dependency with `uv add`, commit both `pyproject.toml` and `uv.lock`.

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

The expected shape for `eb11fc2` is **887,588 rows × 42 columns**. The `split` column should have these counts:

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
- Rows with any unknown answer were excluded without imputation. About 18% of rows were removed, with little change in the overall class and survey-year mix.
- `Smoker` was removed because it overlaps with `Smoker_Status`. `Urban_Rural` was removed because its coding differed across survey years.

| Previous column | Final column |
| --- | --- |
| `Phys_Activity` | `Phys_Inactive` |
| `Health_Coverage` | `No_Coverage` |
| `Fruit_Consum` | `Low_Fruit` |
| `Veg_Consum` | `Low_Veg` |
| `Sex` | `Male` |

## Run models on the shared split

In new scripts and notebooks, load the final CSV, get the features from the codebook, and use the split assignments already stored in the file. Keep those assignments for every run and reserve the test set for final evaluation.

```python
import pandas as pd

from src.codebook import model_features
from utils.models.split import splitsFromColumn

df = pd.read_csv("data/processed/final_diabetes.csv")
features = model_features()
train, val, test = splitsFromColumn(df)
```

The baseline, logistic regression, and XGBoost scripts now use this workflow.

```bash
uv run python -m utils.models.baseline
uv run python -m utils.models.log_reg_UW
uv run python -m utils.models.run_xgboost
```

The model comparison code lives in [`utils/models/compare_models.py`](utils/models/compare_models.py).

### Notebooks and dashboard

In VS Code, open the notebook and select the project's `.venv` kernel. Run `uv sync` if an import is missing. For browser-based Jupyter, run `uv run jupyter notebook`. To launch the dashboard, run `uv run streamlit run app.py`.

| Notebook | Use |
| --- | --- |
| `final_notebook.ipynb` | Project background and analysis walkthrough. Some saved outputs and codebook notes still refer to the earlier dataset and need refreshing. |
| `notebooks/Model_Comparison_final.ipynb` | Shared-split model comparison. Run the three-class XGBoost command above first to generate `results/xgb/final_*.json`. The notebook refits logistic regression and evaluates both model families on the same 266,277 test rows. |

## Preliminary results and next steps

The comparison notebook reports ROC AUC and average precision (AP) on the shared test set, with separate sample and survey-weighted summaries. These are the saved sample results for the unweighted models:

| Model | Macro AUC | Diabetes AUC | Diabetes AP | Prediabetes AUC | Prediabetes AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.781 | 0.825 | 0.418 | 0.699 | 0.034 |
| XGBoost | 0.786 | 0.831 | 0.437 | 0.703 | 0.035 |

The estimated unweighted macro AUC gap (XGBoost minus logistic regression) was 0.0058, with a 95% bootstrap interval of [0.0047, 0.0069]. The class-balanced pair both round to 0.773 macro AUC. The working plan is to use logistic regression for the primary odds-ratio analysis and XGBoost as a nonlinear comparison.

Prediabetes made up 1.75% of the test rows. Both unweighted models had prediabetes AUC near 0.70, AP near 0.035, and zero prediabetes recall under argmax predictions. Report prediabetes separately as a weak result.

### Remaining analysis

- Estimate logistic regression interaction odds ratios for `High_BP × Age_Group`, `High_Chol × Phys_Inactive`, and `Smoker_Status × Phys_Inactive`.
- Refit on the shared split after excluding `Kidney_Disease`, `Heart_Disease`, `Stroke`, `General_Health`, `Phys_Health_Days`, and `Ment_Health_Days`. Compare the key odds ratios to see how sensitive they are to excluding features that may reflect consequences of diabetes.
- Replace the outdated Race verification note in `src/codebook.py` and regenerate the data key so it records the confirmed CDC mappings.
