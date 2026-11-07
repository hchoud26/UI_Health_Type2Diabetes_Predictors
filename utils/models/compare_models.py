"""Compare logistic regression and XGBoost on the SAME test rows with the SAME metrics.

Used by notebooks/Model_Comparison_final.ipynb. Needs:
  - data/processed/final_diabetes.csv   (utils/cleaning/final_data.py)
  - results/xgb/final_*.json            (run_xgboost.py WITHOUT --binary; saved XGBoost models)

Logistic regression is refit here (quietly) on the shared train rows, so both model families are
trained on identical rows and scored on identical test rows.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

from src.codebook import model_features
from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from utils.models.log_reg_UW import run_model_evaluation
from utils.models.split import splitsFromColumn

TARGET = "Diabetes_012"
CLASSES = [0, 1, 2]
CLASS_NAMES = ["No diabetes", "Prediabetes", "Diabetes"]
XGB_LABELS = ["unweighted", "survey_weighted", "class_weighted", "combined_weighted"]


def load_test():
    """Full final data and the shared test rows."""
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")
    _, _, test = splitsFromColumn(df)
    return df, test


def logreg_probabilities(test, class_weight=None):
    """Fit the unregularized multinomial log reg on the shared train rows; return test probabilities."""
    pipeline, features = run_model_evaluation(model_features(), class_weight=class_weight, verbose=False)
    return pipeline.predict_proba(test[features])


def xgb_probabilities(test, label, results_dir=None):
    """Load a saved XGBoost model (results/xgb/final_<label>.json); return test probabilities."""
    path = Path(results_dir or RESULTS_DIR / "xgb") / f"final_{label}.json"
    model = xgb.XGBClassifier()
    model.load_model(str(path))
    names = model.get_booster().feature_names or model_features()  # use the training column order
    return model.predict_proba(test[names].astype(np.float32))


def score(y, proba, weights=None):
    """One row of metrics. AUC and AP do not depend on a threshold; recall/precision do (argmax)."""
    pred = proba.argmax(axis=1)
    row = {
        "accuracy": accuracy_score(y, pred, sample_weight=weights),
        "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", sample_weight=weights, zero_division=0),
        "macro_auc": roc_auc_score(y, proba, labels=CLASSES, multi_class="ovr",
                                   average="macro", sample_weight=weights),
    }
    for k, name in enumerate(CLASS_NAMES):
        key = name.lower().replace(" ", "_")
        row[f"{key}_auc"] = roc_auc_score(y == k, proba[:, k], sample_weight=weights)
        row[f"{key}_ap"] = average_precision_score(y == k, proba[:, k], sample_weight=weights)
        row[f"{key}_recall"] = recall_score(y == k, pred == k, sample_weight=weights, zero_division=0)
        row[f"{key}_precision"] = precision_score(y == k, pred == k, sample_weight=weights, zero_division=0)
    return row


def compare(test, probas):
    """(unweighted table, survey-weighted table), one row per model."""
    y = test[TARGET].to_numpy(dtype=int)
    w = test["Survey_Weight"].to_numpy(dtype=float)
    unweighted = pd.DataFrame({name: score(y, p) for name, p in probas.items()}).T
    weighted = pd.DataFrame({name: score(y, p, w) for name, p in probas.items()}).T
    return unweighted, weighted


def plot_roc(test, probas, names):
    """One-vs-rest ROC curves for each class, for the models in `names`."""
    y = test[TARGET].to_numpy(dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for k, ax in enumerate(axes):
        for name in names:
            fpr, tpr, _ = roc_curve(y == k, probas[name][:, k])
            auc = roc_auc_score(y == k, probas[name][:, k])
            ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        ax.set(title=CLASS_NAMES[k], xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("One-vs-rest ROC on the shared test rows")
    fig.tight_layout()
    return fig


def plot_metric_bars(table, metrics, title):
    """Grouped bars: one group per metric, one bar per model."""
    ax = table[metrics].T.plot(kind="bar", figsize=(11, 4.5), width=0.8)
    ax.set(title=title, ylabel="score")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(frameon=False, fontsize=8)
    ax.figure.tight_layout()
    return ax.figure


def bootstrap_auc_gap(test, proba_a, proba_b, n_boot=100, seed=42):
    """AUC(a) minus AUC(b) over bootstrap resamples of the test rows (unweighted).
    Returns macro / diabetes / prediabetes gaps with a 95% interval. If the interval excludes 0
    the gap is real; whether it is big enough to matter is a separate judgment call."""
    y = test[TARGET].to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y)
    gaps = {"macro": [], "diabetes": [], "prediabetes": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        auc_a = [roc_auc_score(y[idx] == k, proba_a[idx, k]) for k in CLASSES]
        auc_b = [roc_auc_score(y[idx] == k, proba_b[idx, k]) for k in CLASSES]
        gaps["macro"].append(np.mean(auc_a) - np.mean(auc_b))   # macro one-vs-rest AUC = mean of class AUCs
        gaps["diabetes"].append(auc_a[2] - auc_b[2])
        gaps["prediabetes"].append(auc_a[1] - auc_b[1])
    rows = {}
    for name, g in gaps.items():
        lo, hi = np.percentile(g, [2.5, 97.5])
        rows[name] = {"mean_gap": np.mean(g), "ci_low": lo, "ci_high": hi}
    return pd.DataFrame(rows).T