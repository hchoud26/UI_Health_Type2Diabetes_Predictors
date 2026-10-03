# UI_Health_2026: Type 2 Diabetes Predictor

Data science pipeline and Streamlit dashboard for analyzing and predicting Type 2 Diabetes risk. Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python 3.11). Please don't use `pip` or `conda`.

## Setup

1. **Install uv**
   - Windows: `winget install --id=astral-sh.uv -e` (then restart your terminal)
   - macOS: `brew install uv`
2. **Install dependencies** from the repo root:
```bash
   uv sync
```
   This creates `.venv/` with the exact versions in `uv.lock` and downloads Python 3.11 if needed.

## Data

The BRFSS data is too large for Git, so each collaborator downloads it locally:

1. Download from [Kaggle](https://www.kaggle.com/datasets/cdc/behavioral-risk-factor-surveillance-system).
2. Unzip into `data/` at the repo root (e.g. `data/2015.csv`).
3. Clean it:
```bash
   uv run python src/ui_health_2026/clean_data.py
```

`.csv`, `.xlsx`, `.pkl`, and `.venv/` are gitignored. Never commit patient or training data.

## Usage

```bash
uv run python train_model.py     # train the model
uv run streamlit run app.py      # launch the dashboard
uv run jupyter notebook          # browser-based notebooks
```

**Notebooks in VS Code:** open the `.ipynb` → *Select Kernel* → *Python Environments* → choose `.venv (UI_Health_2026)`.

## Adding packages

```bash
uv add package_name
```

Commit both `pyproject.toml` and `uv.lock` afterward.