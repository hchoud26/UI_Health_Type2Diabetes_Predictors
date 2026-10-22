"""Majority-class baseline for Diabetes_012 (0 = no diabetes, 1 = prediabetes, 2 = diabetes).
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

from config import PROCESSED_DATA_DIR

# Load all years (2011-2015)
df = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv", low_memory=False)

# Target built by clean_data.py: 0 = no diabetes, 1 = prediabetes, 2 = diabetes
df = df.dropna(subset=["Diabetes_012"])
y = df["Diabetes_012"].astype(int)
print("Class shares:")
print(y.value_counts(normalize=True).sort_index().round(4))

# The baseline ignores the features, so any columns work as X
X = df[["BMI", "Age_Group"]]

# Train/test split (stratify keeps the 3 class shares equal in both halves)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Baseline: always predict the most common class
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
guess = baseline.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, guess), 3))
print("Recall per class [no, pre, diabetes]:",
      recall_score(y_test, guess, average=None, labels=[0, 1, 2]).round(3))
