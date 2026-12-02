
# utils/models/log_reg_W.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from src.config import PROCESSED_DATA_DIR
from src.codebook import model_features, NON_FEATURES
from utils.models.split import splitsFromColumn


# Real-valued predictors only. The final dataset already contains the
# recoded binary, ordinal, and dummy-coded categorical columns.
NUMERIC = ["BMI", "Phys_Health_Days", "Ment_Health_Days", "Children"]
EXCLUDE = set(NON_FEATURES)

#log reg balanced model func

def run_balanced_model_evaluation(features=None, target="Diabetes_012", class_weight="balanced"):
    """
    Fit binary logistic regression for diabetes vs no diabetes using class_weight='balanced',
    excluding prediabetes. Uses the shared split stored in final_diabetes.csv.
    """
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")

    # Keep only no-diabetes and diabetes rows, drop prediabetes.
    df = df.loc[df[target].isin([0, 2])].copy()
    df["Diabetes_Binary"] = (df[target] == 2).astype(int)
    binary_target = "Diabetes_Binary"

    if features is None:
        features = model_features()

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Features not found in final_diabetes.csv: {missing}")

    available_features = [c for c in features if c not in EXCLUDE]
    model_df = df[available_features + [binary_target, "split"]]

    if model_df.isna().any().any():
        raise ValueError("Unexpected NaN in final dataset model columns")

    train_df, _, test_df = splitsFromColumn(model_df)

    X_train = train_df[available_features]
    y_train = train_df[binary_target].astype(int)
    X_test = test_df[available_features]
    y_test = test_df[binary_target].astype(int)

    print(f"Train: {len(X_train):,}  Test: {len(X_test):,}")
    print(f"Class counts in test: {pd.Series(y_test).value_counts().to_dict()}")

    numeric = [c for c in NUMERIC if c in available_features]
    passthrough = [c for c in available_features if c not in numeric]

    prep = make_column_transformer(
        (StandardScaler(), numeric),
        ("passthrough", passthrough),
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline([
        ("prep", prep),
        ("log_reg", LogisticRegression(
            C=np.inf,
            solver="lbfgs",
            max_iter=300,
            tol=1e-3,
            class_weight= "balanced",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]  # probability of diabetes class

    if y_test.nunique() == 2:
        auc = roc_auc_score(y_test, y_prob)
        print(f"\nDiabetes vs no-diabetes ROC AUC (Weighted): {auc:.4f}")
    else:
        print("\nAUC not calculated: test set contains only one class.")

    report_df = pd.DataFrame(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["No diabetes", "Diabetes"],
            zero_division=0,
            output_dict=True,
        )
    ).transpose().round(2)

    print(f"\n--- Binary Logistic Regression Report (Weighted) ---")
    display(report_df)

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    return pipeline, available_features

#odds ratio func
def run_balanced_odds_ratio_analysis(pipeline, available_features, top_n=10):
    """
    Extracts feature coefficients from the weighted model, calculates Odds Ratios, 
    and groups one-hot encoded categories back under their base feature names.
    """
    log_reg_model = pipeline.named_steps["log_reg"]
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    coefs = log_reg_model.coef_[0]

    log_odds_class2 = pd.Series(coefs, index=feature_names)
    ors_class2 = np.exp(log_odds_class2)
    log_odds_class0 = -log_odds_class2
    ors_class0 = np.exp(log_odds_class0)

    def get_base_name(name):
        if "_" in name:
            base, suffix = name.rsplit("_", 1)
            try:
                float(suffix)
                if base in available_features:
                    return base
            except ValueError:
                pass
        return name

    base_features = pd.Series([get_base_name(name) for name in feature_names])
    
    print("\n==================================================")
    print("   TOP WEIGHTED FEATURE GROUPS BY MAX ABSOLUTE IMPACT")
    print("==================================================")

    temp_df = pd.DataFrame({"base": base_features, "abs_val": log_odds_class2.abs()})
    top_bases = temp_df.groupby("base")["abs_val"].max().sort_values(ascending=False).head(top_n).index.tolist()

    filtered_names = [name for name in feature_names if get_base_name(name) in top_bases]

    df_class2 = pd.DataFrame({
        "Odds Ratio": ors_class2.loc[filtered_names]
    }).sort_values(by="Odds Ratio", ascending=False)
    
    print(f"\n--- Weighted Class 2: Diabetic (Top {top_n} Feature Groups Breakdown) ---")
    display(df_class2)

    # --- Unified Grouped Comparison Chart for Weighted Model ---
    plot_df = pd.DataFrame({
        "Non-Diabetic (Class 0)": ors_class0.loc[filtered_names],
        "Diabetic (Class 2)": ors_class2.loc[filtered_names]
    }).sort_values(by="Diabetic (Class 2)", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(plot_df) * 0.35)))
    
    y_pos = np.arange(len(plot_df))
    bar_width = 0.35

    ax.barh(y_pos - bar_width/2, plot_df["Non-Diabetic (Class 0)"], bar_width, label="Non-Diabetic (Class 0)", color="skyblue")
    ax.barh(y_pos + bar_width/2, plot_df["Diabetic (Class 2)"], bar_width, label="Diabetic (Class 2)", color="crimson")

    ax.axvline(x=1.0, color="grey", linestyle="--", linewidth=1.2, label="No Effect (1.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df.index)
    ax.set_xlabel("Odds Ratio ($e^{\\beta}$)")
    ax.set_title("Weighted Odds Ratios by Category (Grouped by Top Features)", fontsize=14)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.show()


#reduced balanced log reg model with found top n features

def run_balanced_reduced_model(pipeline, available_features, top_n=10, target="Diabetes_012", class_weight="balanced"):
    """
    Extracts the top N feature groups from the fitted model's odds ratio analysis, 
    filters the dataset to those features, and evaluates a new reduced model.
    """
    log_reg_model = pipeline.named_steps["log_reg"]
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    coefs = log_reg_model.coef_[0]

    log_odds_class2 = pd.Series(coefs, index=feature_names)

    # Helper to get the base feature name (stripping OHE suffixes)
    def get_base_name(name):
        if "_" in name:
            base, suffix = name.rsplit("_", 1)
            try:
                float(suffix)
                if base in available_features:
                    return base
            except ValueError:
                pass
        return name

    # Group max absolute impact by base feature name to select top N base features
    base_features = pd.Series([get_base_name(name) for name in feature_names])
    temp_df = pd.DataFrame({"base": base_features, "abs_val": log_odds_class2.abs()})
    top_bases = temp_df.groupby("base")["abs_val"].max().sort_values(ascending=False).head(top_n).index.tolist()

    print(f"\n==================================================")
    print(f"   EVALUATING REDUCED MODEL (Top {top_n} Feature Groups)")
    print(f"==================================================")
    print(f"Selected Features: {top_bases}\n")

    # Re-run the full evaluation pipeline using ONLY the pruned top_bases features
    return run_balanced_model_evaluation(features=top_bases, target=target, class_weight= "balanced")



# odds ratios for all features of weighted modl
def run_balanced_full_odds_ratio_analysis(pipeline, available_features, top_n=36):
    """
    Extracts feature coefficients from the weighted model, calculates Odds Ratios, 
    and groups one-hot encoded categories back under their base feature names.
    """
    log_reg_model = pipeline.named_steps["log_reg"]
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    coefs = log_reg_model.coef_[0]

    log_odds_class2 = pd.Series(coefs, index=feature_names)
    ors_class2 = np.exp(log_odds_class2)
    log_odds_class0 = -log_odds_class2
    ors_class0 = np.exp(log_odds_class0)

    def get_base_name(name):
        if "_" in name:
            base, suffix = name.rsplit("_", 1)
            try:
                float(suffix)
                if base in available_features:
                    return base
            except ValueError:
                pass
        return name

    base_features = pd.Series([get_base_name(name) for name in feature_names])
    
    print("\n==================================================")
    print("   TOP WEIGHTED FEATURE GROUPS BY MAX ABSOLUTE IMPACT")
    print("==================================================")

    temp_df = pd.DataFrame({"base": base_features, "abs_val": log_odds_class2.abs()})
    top_bases = temp_df.groupby("base")["abs_val"].max().sort_values(ascending=False).head(top_n).index.tolist()

    filtered_names = [name for name in feature_names if get_base_name(name) in top_bases]

    df_class2 = pd.DataFrame({
        "Odds Ratio": ors_class2.loc[filtered_names]
    }).sort_values(by="Odds Ratio", ascending=False)
    
    print(f"\n--- Weighted Class 2: Diabetic (Top {top_n} Feature Groups Breakdown) ---")
    display(df_class2)

    # --- Unified Grouped Comparison Chart for Weighted Model ---
    plot_df = pd.DataFrame({
        "Non-Diabetic (Class 0)": ors_class0.loc[filtered_names],
        "Diabetic (Class 2)": ors_class2.loc[filtered_names]
    }).sort_values(by="Diabetic (Class 2)", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(plot_df) * 0.35)))
    
    y_pos = np.arange(len(plot_df))
    bar_width = 0.35

    ax.barh(y_pos - bar_width/2, plot_df["Non-Diabetic (Class 0)"], bar_width, label="Non-Diabetic (Class 0)", color="skyblue")
    ax.barh(y_pos + bar_width/2, plot_df["Diabetic (Class 2)"], bar_width, label="Diabetic (Class 2)", color="crimson")

    ax.axvline(x=1.0, color="grey", linestyle="--", linewidth=1.2, label="No Effect (1.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df.index)
    ax.set_xlabel("Odds Ratio ($e^{\\beta}$)")
    ax.set_title("Weighted Odds Ratios by Category (Grouped by Top Features)", fontsize=14)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.show()
