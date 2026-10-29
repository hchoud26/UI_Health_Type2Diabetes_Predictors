# utils/models/log_reg_UW.py

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from src.config import PROCESSED_DATA_DIR
from utils.models.split import getSplit

def run_model_evaluation(features, target="Diabetes_012"):
    """
    Chunk 1 helper: Loads data, applies feature selection and shared split,
    trains the unregularized multinomial logistic regression model, and prints results.
    """
    # Load data
    df = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv")

    # Keep available features and drop NaNs
    available_features = [c for c in features if c in df.columns]
    model_df = df[available_features + [target]].dropna()

    # Get shared train/test split
    train_df, test_df = getSplit(model_df)

    X_train = train_df[available_features]
    y_train = train_df[target]
    X_test = test_df[available_features]
    y_test = test_df[target]

    # Build Pipeline: Scaler + Unregularized Multinomial Logistic Regression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('log_reg', LogisticRegression(
            penalty=None, 
            solver='lbfgs', 
            max_iter=2000, 
            class_weight='balanced', 
            random_state=42
        ))
    ])

    # Train and Evaluate
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Format classification report into a rounded DataFrame
    report_dict = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose().round(2)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print("--- Multiclass Unregularized Logistic Regression Report ---")
    display(report_df)

    print("\n--- Confusion Matrix ---")
    print(conf_matrix)

    # Return pipeline and metadata needed for Chunk 2
    return pipeline, available_features


def run_odds_ratio_analysis(pipeline, available_features):
    """
    Chunk 2 helper: Extracts log-odds coefficients, converts to Odds Ratios,
    displays top drivers, and plots the results.
    """
    log_reg_model = pipeline.named_steps['log_reg']
    detected_classes = log_reg_model.classes_

    print(f"\nModel detected classes: {detected_classes}")

    # Create DataFrame of log-odds coefficients and convert to Odds Ratios (e^coef)
    log_odds_df = pd.DataFrame(
        log_reg_model.coef_, 
        columns=available_features, 
        index=[f"Class {int(c)}" for c in detected_classes]
    ).T

    odds_ratio_df = np.exp(log_odds_df)

    # Print top drivers with greatest overall influence
    for cls_label in odds_ratio_df.columns:
        print(f"\n--- Top 10 Strongest Drivers of {cls_label} (Odds Ratios) ---")
        extreme_features = log_odds_df[cls_label].abs().sort_values(ascending=False).head(10).index
        display(odds_ratio_df.loc[extreme_features, cls_label])

    # Plot Odds Ratios across classes
    num_classes = len(detected_classes)
    fig, axes = plt.subplots(1, num_classes, figsize=(6 * num_classes, 8), sharey=True)

    if num_classes == 1:
        axes = [axes]

    colors = ["skyblue", "orange", "crimson"]

    for i, cls_label in enumerate(odds_ratio_df.columns):
        sorted_ors = odds_ratio_df[cls_label].sort_values()
        axes[i].barh(sorted_ors.index, sorted_ors.values, color=colors[i % len(colors)])
        axes[i].set_title(cls_label)
        axes[i].set_xlabel("Odds Ratio ($e^{\\beta}$)")
        axes[i].axvline(x=1.0, color='grey', linestyle='--', linewidth=1)

    plt.suptitle("Odds Ratios Across Classes (Reference Line at 1.0 = No Effect)", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()