# utils/models/sweep_top_n.py
import numpy as np
import pandas as pd
from IPython.display import display

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

from src.config import PROCESSED_DATA_DIR
from src.codebook import model_features, NON_FEATURES
from utils.models.split import splitsFromColumn
from utils.models.log_reg_W import run_balanced_model_evaluation

NUMERIC = ["BMI", "Phys_Health_Days", "Ment_Health_Days", "Children"]
EXCLUDE = set(NON_FEATURES)

def run_top_n_sweep(step_size=5, target="Diabetes_012"):
    """
    Fits the full model once, ranks base features by absolute coefficient magnitude,
    and evaluates nested subsets from 5 up to all features in increments of step_size,
    recording all classification metrics.
    """
    print("Fitting full weighted model to establish global feature ranking...")
    full_pipeline, available_features = run_balanced_model_evaluation(
        features=None, target=target, class_weight="balanced"
    )
    
    log_reg_model = full_pipeline.named_steps["log_reg"]
    feature_names = full_pipeline.named_steps["prep"].get_feature_names_out()
    coefs = log_reg_model.coef_[0]
    log_odds_class2 = pd.Series(coefs, index=feature_names)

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
    temp_df = pd.DataFrame({"base": base_features, "abs_val": log_odds_class2.abs()})
    ranked_bases = temp_df.groupby("base")["abs_val"].max().sort_values(ascending=False).index.tolist()

    total_features = len(ranked_bases)
    
    # Dynamically generate n_values: e.g., 5, 10, 15, ..., up to total_features (32)
    n_values = list(range(step_size, total_features + 1, step_size))
    if n_values[-1] != total_features:
        n_values.append(total_features)

    print(f"\n" + "="*60)
    print(f"   COMPREHENSIVE TOP-N FEATURE SWEEP (5 to {total_features} Features)")
    print("="*60)
    print(f"Testing feature counts: {n_values}\n")

    sweep_results = []
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")
    df = df.loc[df[target].isin([0, 2])].copy()
    df["Diabetes_Binary"] = (df[target] == 2).astype(int)
    binary_target = "Diabetes_Binary"
    model_df = df[available_features + [binary_target, "split"]]
    train_df, _, test_df = splitsFromColumn(model_df)

    for n in n_values:
        current_features = ranked_bases[:n]

        X_train = train_df[current_features]
        y_train = train_df[binary_target].astype(int)
        X_test = test_df[current_features]
        y_test = test_df[binary_target].astype(int)

        numeric = [c for c in NUMERIC if c in current_features]
        passthrough = [c for c in current_features if c not in numeric]

        prep = make_column_transformer(
            (StandardScaler(), numeric),
            ("passthrough", passthrough),
            verbose_feature_names_out=False,
        )

        pipeline = Pipeline([
            ("prep", prep),
            ("log_reg", LogisticRegression(
                C=np.inf, solver="lbfgs", max_iter=300, tol=1e-3,
                class_weight="balanced", random_state=42
            )),
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, labels=[0, 1], output_dict=True, zero_division=0)

        sweep_results.append({
            "N_Features": n,
            "ROC_AUC": round(auc, 4),
            "Accuracy": round(report["accuracy"], 4),
            
            # Class 0: No Diabetes
            "NoDiab_Precision": round(report["0"]["precision"], 4),
            "NoDiab_Recall": round(report["0"]["recall"], 4),
            "NoDiab_F1": round(report["0"]["f1-score"], 4),
            
            # Class 1: Diabetes
            "Diab_Precision": round(report["1"]["precision"], 4),
            "Diab_Recall": round(report["1"]["recall"], 4),
            "Diab_F1": round(report["1"]["f1-score"], 4),
            
            # Macro Average
            "Macro_Precision": round(report["macro avg"]["precision"], 4),
            "Macro_Recall": round(report["macro avg"]["recall"], 4),
            "Macro_F1": round(report["macro avg"]["f1-score"], 4),
            
            # Weighted Average
            "Weighted_Precision": round(report["weighted avg"]["precision"], 4),
            "Weighted_Recall": round(report["weighted avg"]["recall"], 4),
            "Weighted_F1": round(report["weighted avg"]["f1-score"], 4),
            
            "Features": ", ".join(current_features),
        })

    summary_df = pd.DataFrame(sweep_results)
    
    # Configure pandas to display all columns nicely in Jupyter
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    print("\n")
    display(summary_df)
    return summary_df

if __name__ == "__main__":
    run_top_n_sweep(step_size=5)