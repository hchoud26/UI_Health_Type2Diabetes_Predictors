from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb

# Add the 'src' directory to Python's module search path so it finds config.py
sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "src"))

from config import PROCESSED_DATA_DIR

def run_xgboost():
    # 1. Load the processed dataset
    data_path = PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv"
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    # 2. Define Features (X) and Target (y)
    # Dropping target columns and non-feature metadata columns
    drop_cols = ["Diabetes_Status", "Diabetes_012", "SURVEY_YEAR", "State"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    # Using Diabetes_012: 0 = No diabetes, 1 = Prediabetes, 2 = Diabetes
    y = df["Diabetes_012"]

    # Drop rows where target is NaN (if any slipped through)
    valid_idx = y.notna()
    X = X.loc[valid_idx]
    y = y.loc[valid_idx]

    print(f"Dataset shape for training: {X.shape}")

    # 3. Train/Test Split (stratified to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Initialize and train the XGBoost classifier
    print("Training XGBoost classifier...")
    clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=3,
        random_state=42,
        n_jobs=-1
    )

    clf.fit(
        X_train, 
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=True
    )

    # 5. Evaluate
    print("\nEvaluating model...")
    preds = clf.predict(X_test)
    probas = clf.predict_proba(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    # Feature Importance check
    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": clf.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10))

if __name__ == "__main__":
    run_xgboost()