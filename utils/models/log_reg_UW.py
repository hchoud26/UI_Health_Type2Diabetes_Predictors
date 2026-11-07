# utils/models/log_reg_UW.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from src.config import PROCESSED_DATA_DIR
from src.codebook import NON_FEATURES
from utils.models.split import splitsFromColumn

NUMERIC = ["BMI", "Phys_Health_Days", "Ment_Health_Days", "Children"]
# Target, weights, ids and the split column are never features (same set run_xgboost.py excludes).
EXCLUDE = set(NON_FEATURES)


def run_model_evaluation(features, target="Diabetes_012", class_weight=None, verbose=True):
    """
    Loads final_diabetes.csv, uses the shared split column, trains an unregularized
    multinomial logistic regression, and displays results.
    class_weight=None  -> unweighted (default, matches the section title)
    class_weight="balanced" -> weighted variant
    verbose=False -> train quietly (no report or confusion matrix); used by utils/models/compare_models.py
    """
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")

    # Fail loudly: silently dropping a misspelled or renamed feature would change the model unnoticed.
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Not in final_diabetes.csv: {missing}")
    available_features = [c for c in features if c not in EXCLUDE]
    model_df = df[available_features + [target, "split"]]
    assert not model_df.isna().any().any(), "Final file should have no NaN in model columns"

    # Train rows only, so this model sees exactly the rows XGBoost trains on; test rows are identical for all models.
    train_df, _, test_df = splitsFromColumn(model_df)
    X_train, y_train = train_df[available_features], train_df[target].astype(int)
    X_test, y_test = test_df[available_features], test_df[target].astype(int)
    if verbose:
        print(f"Train: {len(X_train):,}  Test: {len(X_test):,}")

    # Scale only the real numbers. Everything else in final_diabetes.csv is already coded
    # (0/1 pointing toward risk, 0/1/2 ordinals, or dummy columns with a fixed reference group),
    # so it passes through untouched. Re-one-hot-encoding would pick the most common value as the
    # reference and could flip an odds ratio's direction.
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
            C=np.inf,            # no regularization (replaces deprecated penalty=None)
            solver="lbfgs",
            max_iter=300,        # raise if you see a ConvergenceWarning AND the metrics look off
            tol=1e-3,
            class_weight=class_weight,
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    if not verbose:
        return pipeline, available_features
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
    Converts coefficients to odds ratios and shows the top drivers of each class VERSUS class 0
    (no diabetes). Numeric features are per 1 standard deviation; binary features are 1 vs 0
    (1 points toward risk); 0/1/2 ordinals are per one step up; dummy columns are vs their
    reference group (see docs/DATA_KEY.md).
    """
    log_reg_model = pipeline.named_steps["log_reg"]
    classes = log_reg_model.classes_
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    print(f"\nModel detected classes: {classes}")

    log_odds_df = pd.DataFrame(
        log_reg_model.coef_, columns=feature_names,
        index=[f"Class {int(c)}" for c in classes],
    ).T
    # Unregularized multinomial coefficients are only identified up to a shift shared by all
    # classes, so express each class relative to class 0 before exponentiating.
    log_odds_df = log_odds_df.sub(log_odds_df["Class 0"], axis=0).drop(columns="Class 0")
    odds_ratio_df = np.exp(log_odds_df)

    for cls in odds_ratio_df.columns:
        print(f"\n--- Top {top_n} Strongest Drivers of {cls} vs Class 0 (Odds Ratios) ---")
        top = log_odds_df[cls].abs().sort_values(ascending=False).head(top_n).index
        display(odds_ratio_df.loc[top, cls])

    n_panels = len(odds_ratio_df.columns)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 8))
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