# utils/models/log_reg_UW.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from src.config import PROCESSED_DATA_DIR
from utils.models.split import getSplit

NUMERIC = ["BMI", "Phys_Health_Days", "Ment_Health_Days", "Children"]
# Same exclusions as run_xgboost.py so both models see the same inputs.
# State alone adds ~50 one-hot columns and makes the unregularized fit very slow.
EXCLUDE = {"State", "Survey_Weight", "Diabetes_Status", "SURVEY_YEAR"}


def run_model_evaluation(features, target="Diabetes_012", class_weight=None):
    """
    Loads the odd-years data, applies the shared split, trains an unregularized
    multinomial logistic regression, and displays results.
    class_weight=None  -> unweighted (default, matches the section title)
    class_weight="balanced" -> weighted variant
    """
    df = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv")

    available_features = [c for c in features if c in df.columns and c not in EXCLUDE]
    model_df = df[available_features + [target]]
    assert not model_df.isna().any().any(), "Cleaned file should have no NaN in model columns"

    train_df, test_df = getSplit(model_df)
    X_train, y_train = train_df[available_features], train_df[target].astype(int)
    X_test, y_test = test_df[available_features], test_df[target].astype(int)
    print(f"Train: {len(X_train):,}  Test: {len(X_test):,}")

    numeric = [c for c in NUMERIC if c in available_features]
    categorical = [c for c in available_features if c not in numeric]

    # Scale real numbers; one-hot everything else (so codes like -1 or State FIPS
    # are not read as ordered numbers). drop="first" avoids perfect collinearity,
    # which matters because this model has no regularization.
    reference = [X_train[c].mode()[0] for c in categorical]
    prep = make_column_transformer (
        (StandardScaler(), numeric),
        (OneHotEncoder(drop=reference, handle_unknown="ignore", sparse_output=False), categorical),
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline([
        ("prep", prep),
        ("log_reg", LogisticRegression(
            C=np.inf,            # no regularization (replaces deprecated penalty=None)
            solver="lbfgs",
            max_iter=300,        # raise if you see a ConvergenceWarning AND the metrics look off
            tol=1e-3,
            class_weight=class_weight,
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    report_df = pd.DataFrame(
        classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    ).transpose().round(2)

    label = "Weighted" if class_weight else "Unweighted"
    print(f"--- Multiclass Unregularized Logistic Regression Report ({label}) ---")
    display(report_df)
    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    return pipeline, available_features


def run_odds_ratio_analysis(pipeline, available_features, top_n=10):
    """
    Converts coefficients to odds ratios and shows the top drivers per class.
    Numeric features are per 1 standard deviation; one-hot features are versus
    that column's reference (first) category.
    """
    log_reg_model = pipeline.named_steps["log_reg"]
    classes = log_reg_model.classes_
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    print(f"\nModel detected classes: {classes}")

    log_odds_df = pd.DataFrame(
        log_reg_model.coef_, columns=feature_names,
        index=[f"Class {int(c)}" for c in classes],
    ).T
    odds_ratio_df = np.exp(log_odds_df)

    for cls in odds_ratio_df.columns:
        print(f"\n--- Top {top_n} Strongest Drivers of {cls} (Odds Ratios) ---")
        top = log_odds_df[cls].abs().sort_values(ascending=False).head(top_n).index
        display(odds_ratio_df.loc[top, cls])

    fig, axes = plt.subplots(1, len(classes), figsize=(6 * len(classes), 8))
    axes = np.atleast_1d(axes)
    colors = ["skyblue", "orange", "crimson"]
    for i, cls in enumerate(odds_ratio_df.columns):
        top = log_odds_df[cls].abs().sort_values(ascending=False).head(15).index
        ors = odds_ratio_df.loc[top, cls].sort_values()
        axes[i].barh(ors.index, ors.values, color=colors[i % len(colors)])
        axes[i].set_title(f"{cls} (top 15)")
        axes[i].set_xlabel("Odds Ratio ($e^{\\beta}$)")
        axes[i].axvline(x=1.0, color="grey", linestyle="--", linewidth=1)

    plt.suptitle("Odds Ratios (Reference Line at 1.0 = No Effect)", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()