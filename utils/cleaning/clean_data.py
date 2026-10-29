"""Clean the raw BRFSS files (odd years 2011, 2013, 2015) into one analysis-ready CSV.

Run from the repo root:
    uv run python -m utils.cleaning.clean_data
"""
from pathlib import Path

import numpy as np
import pandas as pd

import sys

# Add the project root directory (two levels up from utils/cleaning/) to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import DATA_DIR, PROCESSED_DATA_DIR

# -----------------------------------------------------------------------------
# 1. FEATURE CONFIGURATION
# -----------------------------------------------------------------------------
# clean_name: ([raw column names to try, in order], [BRFSS codes meaning "missing"])
#
# - Raw column names can change between survey years, so for each year we use the
#   first candidate that exists in that file. Anything not found is reported below
#   and ends up as NaN for that year.
# - Missing codes are PER COLUMN. A code that means "Refused" in one column is a real
#   answer in another (e.g. 7 = age group 60-64, 9 = Connecticut in _STATE).
# - Values keep their raw BRFSS coding (e.g. 1 = Yes, 2 = No). Recode in notebooks.
# - Heart_Disease, Fruit_Consum and Veg_Consum are NOT listed here: they are built
#   from raw columns in derive_features() below.
# - Diff_Walk is left out on purpose: it was not asked in 2011.
FEATURES = {
    # --- Target ---------------------------------------------------------------
    # DIABETE3: 1 = Yes, 2 = Yes only during pregnancy, 3 = No, 4 = Pre-diabetes
    "Diabetes_Status": (["DIABETE3"], [7, 9]),
    # --- Metabolic / clinical ---------------------------------------------------
    # High_BP / High_Chol are only asked in odd years, which is why we use odd years only
    "High_BP": (["_RFHYPE5"], [9]),                      # 1 = No, 2 = Yes
    "High_Chol": (["_RFCHOL", "_RFCHOL1"], [9]),         # 1 = No, 2 = Yes
    "BMI": (["_BMI5"], [9999]),                          # stored as BMI * 100
    "Stroke": (["CVDSTRK3"], [7, 9]),
    "Asthma": (["ASTHMA3"], [7, 9]),
    "Other_Cancer": (["CHCOCNCR"], [7, 9]),
    "Arthritis": (["HAVARTH3"], [7, 9]),
    "Depression": (["ADDEPEV2"], [7, 9]),
    "Kidney_Disease": (["CHCKIDNY"], [7, 9]),
    # --- Lifestyle --------------------------------------------------------------
    "Smoker": (["SMOKE100"], [7, 9]),                    # smoked 100+ cigarettes EVER
    # 1 = current every day, 2 = current some days, 3 = former, 4 = never
    "Smoker_Status": (["_SMOKER3"], [9]),
    "Phys_Activity": (["_TOTINDA"], [9]),                # 1 = Yes, 2 = No
    "Heavy_Alcohol": (["_RFDRHV4", "_RFDRHV5"], [9]),    # renamed in 2015
    # --- General health and access ---------------------------------------------
    "General_Health": (["GENHLTH"], [7, 9]),             # 1 = Excellent ... 5 = Poor
    "Phys_Health_Days": (["PHYSHLTH"], [77, 99]),        # 88 = none -> 0
    "Ment_Health_Days": (["MENTHLTH"], [77, 99]),        # 88 = none -> 0
    "Health_Coverage": (["HLTHPLN1"], [7, 9]),
    "Skipped_Doc_Cost": (["MEDCOST"], [7, 9]),
    # --- Demographics -----------------------------------------------------------
    "Age_Group": (["_AGEG5YR"], [14]),                   # 1 = 18-24 ... 13 = 80+
    "Sex": (["SEX"], [7, 9]),
    "Race": (["_RACEGR3", "_RACEGR2"], [9]),             # renamed 2013
    "Marital": (["MARITAL"], [9]),
    "Employment": (["EMPLOY1", "EMPLOY"], [9]),          # renamed 2013
    "Veteran": (["VETERAN3"], [7, 9]),
    "Children": (["CHILDREN"], [99]),                    # 88 = none -> 0
    # --- Socioeconomic and geography -------------------------------------------
    "Income": (["INCOME2"], [77, 99]),                   # 1-8 income brackets
    "Education": (["EDUCA"], [9]),                       # 1-6
    "Housing": (["RENTHOM1"], [7, 9]),                   # 1 = Own, 2 = Rent, 3 = Other
    "State": (["_STATE"], []),                           # FIPS code (no missing codes)
    "Urban_Rural": (["MSCODE", "_URBSTAT"], []),
    # --- Survey design ----------------------------------------------------------
    # Final weight. NOT a model feature, drop it before training. Divide by the
    # number of pooled years (3) when using it so the total is one population.
    "Survey_Weight": (["_LLCPWT"], []),
}

# Columns where 88 means "none" (a real zero), not a missing value
NONE_CODE_COLUMNS = ["Phys_Health_Days", "Ment_Health_Days", "Children"]

# Raw columns loaded only to BUILD other features (dropped afterwards)
EXTRA_RAW_COLUMNS = [
    "CVDINFR4", "CVDCRHD4",        # heart attack, coronary heart disease
    "_FRUTSUM", "_VEGESUM",        # daily servings x 100 (odd years only)
    "_FRTLT1", "_VEGLT1",          # only used to sanity-check the derived flags
]

# Odd years only: even years do not ask High_BP, High_Chol, Fruit or Veg
years = ["2011", "2013", "2015"]

# Columns filled with their median. Everything else is categorical.
numericColumns = ["BMI", "Phys_Health_Days", "Ment_Health_Days", "Children", "Survey_Weight"]

# Stand-in value for "unknown" in categorical columns
unknownCode = -1


# -----------------------------------------------------------------------------
# 2. CLEANING FUNCTIONS
# -----------------------------------------------------------------------------
def servings_flag(df: pd.DataFrame, raw_col: str, clean_name: str) -> None:
    """1 = one or more servings per day, 2 = less than once per day, NaN = not asked/missing."""
    if raw_col not in df.columns:
        df[clean_name] = np.nan
        return
    s = pd.to_numeric(df[raw_col], errors="coerce")
    df[clean_name] = np.where(s.isna(), np.nan, np.where(s >= 100, 1, 2))


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds features that have no consistently named column across years."""
    # Heart disease (same definition as _MICHD): 1 = Yes (MI or CHD), 2 = No
    if {"CVDINFR4", "CVDCRHD4"} <= set(df.columns):
        mi, chd = df["CVDINFR4"], df["CVDCRHD4"]
        hd = pd.Series(np.nan, index=df.index)
        hd[(mi == 2) & (chd == 2)] = 2
        hd[(mi == 1) | (chd == 1)] = 1      # "yes" wins; 7/9/blank otherwise stay NaN
        df["Heart_Disease"] = hd
    else:
        df["Heart_Disease"] = np.nan

    # Fruit / veg: same definition every year, built from daily servings (x100)
    servings_flag(df, "_FRUTSUM", "Fruit_Consum")
    servings_flag(df, "_VEGESUM", "Veg_Consum")

    # Sanity check against CDC's own flag in years where it exists
    for official, ours in [("_FRTLT1", "Fruit_Consum"), ("_VEGLT1", "Veg_Consum")]:
        if official in df.columns:
            valid = df[official].isin([1, 2])
            match = (df.loc[valid, official] == df.loc[valid, ours]).mean()
            print(f"    Check {ours} vs {official}: {match:.1%} agree (want ~100%)")

    return df.drop(columns=[c for c in EXTRA_RAW_COLUMNS if c in df.columns])


def clean_year_file(file_path: Path) -> pd.DataFrame:
    """Reads one year's CSV, keeps the configured columns, and maps missing codes to NaN."""
    print(f"--> Processing {file_path.name}...")

    # Find which raw column to use for each feature in THIS year's file
    header = pd.read_csv(file_path, nrows=0).columns.tolist()
    raw_to_clean = {}
    for clean_name, (candidates, _) in FEATURES.items():
        raw_name = next((c for c in candidates if c in header), None)
        if raw_name is None:
            print(f"    Not found in {file_path.name}: {clean_name} (tried {candidates})")
        else:
            raw_to_clean[raw_name] = clean_name

    if not raw_to_clean:
        print(f"Warning: No matching feature columns found in {file_path.name}.")
        return pd.DataFrame()

    # Load only the needed columns to save memory, then use readable names
    extras = [c for c in EXTRA_RAW_COLUMNS if c in header]
    df = pd.read_csv(file_path, usecols=list(raw_to_clean) + extras, low_memory=False)
    df = df.rename(columns=raw_to_clean)

    # 88 = "none" is a real zero for day-count / children columns
    for col in NONE_CODE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].replace(88, 0)

    # Replace BRFSS "Don't know" / "Refused" codes with NaN, column by column
    for clean_name, (_, missing_codes) in FEATURES.items():
        if clean_name in df.columns and missing_codes:
            df[clean_name] = df[clean_name].replace(missing_codes, np.nan)

    # BRFSS stores BMI * 100
    if "BMI" in df.columns:
        df["BMI"] = df["BMI"] / 100.0

    df = derive_features(df)

    df["SURVEY_YEAR"] = int(file_path.stem)
    return df


def fillMissing(df: pd.DataFrame) -> pd.DataFrame:
    """Drops rows with no diabetes label, drops rows with more NaNs than the median
    row, then fills the leftover gaps (median for numeric, unknownCode for categorical)."""
    df = df.dropna(subset=["Diabetes_Status"])

    countCols = [c for c in df.columns if c != "SURVEY_YEAR"]
    nanCounts = df[countCols].isna().sum(axis=1)
    medianNans = nanCounts.median()
    print(f"\nMedian NaNs per row: {medianNans}")
    df = df[nanCounts <= medianNans].copy()

    for col in df.columns:
        if col in numericColumns:
            df[col] = df[col].fillna(df[col].median())
        elif col != "SURVEY_YEAR":
            df[col] = df[col].fillna(unknownCode)

    print("Rows kept per year:")
    print(df["SURVEY_YEAR"].value_counts().sort_index().to_string())
    return df


def run_pipeline():
    """Cleans the odd-year raw files and exports one combined CSV."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    dfs = []

    for year in years:
        file_path = DATA_DIR / f"{year}.csv"
        if file_path.exists():
            df_cleaned = clean_year_file(file_path)
            if not df_cleaned.empty:
                dfs.append(df_cleaned)
        else:
            print(f"Skipping {year}.csv (File not found in {DATA_DIR})")

    if not dfs:
        print("Pipeline aborted: No valid raw datasets found.")
        return

    print("\nMerging all years into unified dataset...")
    full_df = pd.concat(dfs, ignore_index=True)

    # Report columns that are completely empty in a given year (should be none for odd years)
    all_missing = full_df.groupby("SURVEY_YEAR").agg(lambda s: s.isna().all())
    print("\nColumns entirely missing, by year:")
    for year, row in all_missing.iterrows():
        cols = row[row].index.tolist()
        print(f"    {year}: {cols if cols else 'none'}")

    full_df = fillMissing(full_df)

    # Target for the multinomial model: 0 = no diabetes (incl. pregnancy-only),
    # 1 = prediabetes, 2 = diabetes. Raw Diabetes_Status is kept alongside it.
    full_df["Diabetes_012"] = full_df["Diabetes_Status"].map({3: 0, 2: 0, 4: 1, 1: 2})

    output_path = PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv"
    print(f"\nSaving {len(full_df):,} total rows x {full_df.shape[1]} columns to {output_path}...")
    full_df.to_csv(output_path, index=False)
    print("Data cleaning pipeline execution finished successfully!\n")


if __name__ == "__main__":
    run_pipeline()