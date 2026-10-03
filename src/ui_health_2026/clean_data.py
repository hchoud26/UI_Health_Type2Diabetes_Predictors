from pathlib import Path
import pandas as pd
import numpy as np
from ui_health_2026.config import DATA_DIR, PROCESSED_DATA_DIR

# -----------------------------------------------------------------------------
# 1. FEATURE CONFIGURATION 
# -----------------------------------------------------------------------------
# Common BRFSS column candidates (10 baseline placeholders)
FEATURE_MAPPING = {
    "DIABETE3": "Diabetes_Status",   # Target variable (1=Yes, 2=Yes-Pregnancy, 3=No, 4=Pre-diabetes)
    "_RFHYPE5": "High_BP",          # High Blood Pressure calculated variable
    "_RFCHOL":  "High_Chol",        # High Cholesterol calculated variable
    "_BMI5":    "BMI",              # Body Mass Index (raw value is multiplied by 100)
    "SMOKE100": "Smoker",           # Smoked at least 100 cigarettes
    "CVDSTRK3": "Stroke",           # Ever told had a stroke
    "_TOTINDA": "Phys_Activity",    # Physical activity in past 30 days
    "_FRTLT1":  "Fruit_Consum",     # Consumed fruit 1+ times per day
    "_VEGLT1":  "Veg_Consum",       # Consumed vegetables 1+ times per day
    "SEX":      "Sex",              # Sex of respondent
}

# Values treated as missing across BRFSS raw responses
MISSING_CODES = [7, 9, 77, 99, 777, 999, 7777, 9999]


# -----------------------------------------------------------------------------
# 2. CLEANING FUNCTIONS
# -----------------------------------------------------------------------------
def clean_year_file(file_path: Path) -> pd.DataFrame:
    """Reads a single year's CSV, filters columns, and maps special codes to NaN."""
    print(f"--> Processing {file_path.name}...")

    # Read header first to find matching columns available in this specific CSV
    header = pd.read_csv(file_path, nrows=0).columns.tolist()
    available_cols = [col for col in FEATURE_MAPPING.keys() if col in header]

    if not available_cols:
        print(f"Warning: No matching feature columns found in {file_path.name}.")
        return pd.DataFrame()

    # Load only necessary columns to save memory
    df = pd.read_csv(file_path, usecols=available_cols, low_memory=False)

    # Add Survey Year identifier
    df["SURVEY_YEAR"] = int(file_path.stem)

    # Replace BRFSS "Refused" and "Don't Know" codes with NaN
    df = df.replace(MISSING_CODES, np.nan)

    # Fix BRFSS raw BMI scaling (raw values are stored as BMI * 100)
    if "_BMI5" in df.columns:
        df["_BMI5"] = df["_BMI5"] / 100.0

    # Rename columns to human-readable names for cleaner EDA
    df = df.rename(columns=FEATURE_MAPPING)

    return df


def run_pipeline():
    """Runs data cleaning across all 5 raw datasets and exports a combined file."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    years = ["2011", "2012", "2013", "2014", "2015"]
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

    print("\nMerging all 5 years into unified dataset...")
    full_df = pd.concat(dfs, ignore_index=True)

    # Export to CSV (or Parquet if preferred) inside data/processed
    output_path = PROCESSED_DATA_DIR / "cleaned_diabetes_5yr.csv"
    print(f"Saving {len(full_df):,} total rows to {output_path}...")
    full_df.to_csv(output_path, index=False)
    print("Data cleaning pipeline execution finished successfully!\n")


if __name__ == "__main__":
    run_pipeline()