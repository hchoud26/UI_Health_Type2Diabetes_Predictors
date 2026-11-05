"""Majority-class baseline for Diabetes_012 (0 = no diabetes, 1 = prediabetes, 2 = diabetes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

from src.config import PROCESSED_DATA_DIR
from utils.models.split import getSplit

TARGET = "Diabetes_012"

df = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv", low_memory=False)
df = df.dropna(subset=[TARGET])
print("Class shares:")
print(df[TARGET].astype(int).value_counts(normalize=True).sort_index().round(4))

# Same shared 70/30 split every other model uses
train_df, test_df = getSplit(df)

# The baseline ignores the features, so any columns work as X
cols = ["BMI", "Age_Group"]
X_train, y_train = train_df[cols], train_df[TARGET].astype(int)
X_test, y_test = test_df[cols], test_df[TARGET].astype(int)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
guess = baseline.predict(X_test)

print(f"\nTest rows: {len(y_test):,}")
print("Accuracy:", round(accuracy_score(y_test, guess), 3))
print("Recall per class [no, pre, diabetes]:",
      recall_score(y_test, guess, average=None, labels=[0, 1, 2]).round(3))