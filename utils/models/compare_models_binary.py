"""Compare BINARY logistic regression and XGBoost on the SAME test rows with the SAME metrics.

Binary target: diabetes (Diabetes_012 == 2) vs no diabetes (== 0). Prediabetes rows are dropped,
the same way utils/models/log_reg_UW.py, log_reg_W.py and run_xgboost.py --binary do it.

Used by notebooks/Model_Comparison_binary.ipynb (3-class version: compare_models.py). Needs:
  - data/processed/final_diabetes.csv     (utils/cleaning/final_data.py)
  - results/xgb_binary/final_*.json       (run_xgboost.py --binary; saved XGBoost models)

Logistic regression is refit here (quietly) on the shared train rows, so both model families are
trained on identical rows and scored on identical test rows.
"""
import contextlib
import io
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.codebook import NON_FEATURES, model_features
from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from utils.models import log_reg_UW, log_reg_W
from utils.models.split import splitsFromColumn

TARGET = "Diabetes_012"
Y = "Diabetes_Binary"        # 1 = diabetes, 0 = no diabetes
THRESHOLD = 0.5              # yes/no cutoff for recall / precision / F1 / accuracy
DEFAULT_N_BOOT = 100         # bootstrap resamples; raise (e.g. 1000) for final confidence intervals
XGB_LABELS = ["unweighted", "survey_weighted", "class_weighted", "combined_weighted"]

# Like-for-like pairs: (logistic regression, XGBoost)
PAIRS = [("LogReg (unweighted)", "XGB unweighted"),
         ("LogReg (balanced)", "XGB class_weighted")]


def load_test():
    """Shared test rows, prediabetes dropped, with a 0/1 diabetes column."""
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")
    _, _, test = splitsFromColumn(df)
    test = test.loc[test[TARGET].isin([0, 2])].copy()
    test[Y] = (test[TARGET] == 2).astype(int)
    return test


def _quiet(fn, *args, **kwargs):
    """Run a log reg script function without its printouts and tables."""
    module = sys.modules[fn.__module__]
    with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(module, "display", lambda *a, **k: None):
        return fn(*args, **kwargs)


def logreg_probabilities(test, balanced=False):
    """Fit the binary log reg on the shared train rows (log_reg_UW / log_reg_W); return P(diabetes) on test."""
    if balanced:
        pipeline, features = _quiet(log_reg_W.run_balanced_model_evaluation, model_features())
    else:
        pipeline, features = _quiet(log_reg_UW.run_model_evaluation, model_features())
    return pipeline.predict_proba(test[features])[:, 1]


def xgb_probabilities(test, label, results_dir=None):
    """Load a saved binary XGBoost model (results/xgb_binary/final_<label>.json); return P(diabetes) on test."""
    path = Path(results_dir or RESULTS_DIR / "xgb_binary") / f"final_{label}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: uv run python -m utils.models.run_xgboost --binary")
    model = xgb.XGBClassifier()
    model.load_model(str(path))
    names = model.get_booster().feature_names or model_features()  # use the training column order
    return model.predict_proba(test[names].astype(np.float32))[:, 1]


def score(y, p, weights=None):
    """One row of metrics. AUC, PR-AUC and Brier use the risk score directly; the rest use the 0.5 cutoff."""
    pred = (p >= THRESHOLD).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p, sample_weight=weights),
        "pr_auc": average_precision_score(y, p, sample_weight=weights),
        "brier": brier_score_loss(y, p, sample_weight=weights),
        "recall": recall_score(y, pred, sample_weight=weights, zero_division=0),
        "precision": precision_score(y, pred, sample_weight=weights, zero_division=0),
        "f1": f1_score(y, pred, sample_weight=weights, zero_division=0),
        "accuracy": accuracy_score(y, pred, sample_weight=weights),
        "mean_predicted_risk": np.average(p, weights=weights),
        "actual_diabetes_rate": np.average(y, weights=weights),
    }


def compare(test, probas):
    """(sample table, survey-weighted table), one row per model."""
    y = test[Y].to_numpy(dtype=int)
    w = test["Survey_Weight"].to_numpy(dtype=float)
    sample = pd.DataFrame({name: score(y, p) for name, p in probas.items()}).T
    weighted = pd.DataFrame({name: score(y, p, w) for name, p in probas.items()}).T
    return sample, weighted


def plot_curves(test, probas, names):
    """ROC curve, precision-recall curve and calibration curve side by side (sample rows)."""
    y = test[Y].to_numpy(dtype=int)
    fig, (roc_ax, pr_ax, cal_ax) = plt.subplots(1, 3, figsize=(17, 5))
    for name in names:
        p = probas[name]
        fpr, tpr, _ = roc_curve(y, p)
        roc_ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        pr_ax.plot(rec, prec, label=f"{name} ({average_precision_score(y, p):.3f})")
        cal = calibration_table(y, p)
        cal_ax.plot(cal["predicted"], cal["actual"], marker="o", label=name)
    roc_ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    roc_ax.set(title="ROC: ranking (higher is better)", xlabel="False positive rate", ylabel="True positive rate")
    pr_ax.axhline(y.mean(), color="gray", linestyle="--", linewidth=1, label=f"random guess ({y.mean():.3f})")
    pr_ax.set(title="Precision-recall: finding true cases", xlabel="Recall", ylabel="Precision")
    cal_ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="perfect")
    cal_ax.set(title="Calibration: is the predicted risk honest?",
               xlabel="Predicted risk (average in bin)", ylabel="Actual diabetes rate in bin")
    for ax in (roc_ax, pr_ax, cal_ax):
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def calibration_table(y, p, bins=10):
    """Split people into `bins` equal-size groups by predicted risk; average predicted vs actual rate per group."""
    groups = pd.qcut(p, bins, labels=False, duplicates="drop")
    frame = pd.DataFrame({"predicted": p, "actual": y, "group": groups})
    return frame.groupby("group")[["predicted", "actual"]].mean()


def plot_metric_bars(table, metrics, title):
    """Grouped bars: one group per metric, one bar per model."""
    ax = table[metrics].T.plot(kind="bar", figsize=(11, 4.5), width=0.8)
    ax.set(title=title, ylabel="score")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False, fontsize=8)
    ax.figure.tight_layout()
    return ax.figure


def bootstrap_gap(test, p_xgb, p_lr, n_boot=DEFAULT_N_BOOT, seed=42, weighted=False):
    """First model minus second model (XGBoost minus log reg here; also used for interactions minus main
    effects) for ROC AUC, PR-AUC and Brier over bootstrap resamples of the test rows (sample).
    Positive AUC / PR-AUC gap = first model better. NEGATIVE Brier gap = first model better (lower is better).
    If the 95% interval excludes 0 the gap is real; whether it is big enough to matter is a separate call.
    Both models are scored on the same resampled people in every draw.
    weighted=True: people are resampled with probability proportional to Survey_Weight, and the metrics are
    then computed unweighted on that resample (a population view of the gap)."""
    y = test[Y].to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y)
    if weighted:
        w = test["Survey_Weight"].to_numpy(dtype=float)
        prob = w / w.sum()
    metrics = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score, "brier": brier_score_loss}
    gaps = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True, p=prob) if weighted else rng.integers(0, n, n)
        for m, fn in metrics.items():
            gaps[m].append(fn(y[idx], p_xgb[idx]) - fn(y[idx], p_lr[idx]))
    rows = {}
    for m, g in gaps.items():
        lo, hi = np.percentile(g, [2.5, 97.5])
        rows[m] = {"mean_gap": np.mean(g), "ci_low": lo, "ci_high": hi, "real_gap": not (lo <= 0 <= hi)}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# Do the interactions from our research help? Nested log reg: main effects vs main effects + pairs.
# ---------------------------------------------------------------------------------------------

# Pairs from results/forest_plot/odds_ratios_with_interactions.csv (chosen before looking at test rows)
INTERACTIONS = [("BMI", "High_BP"), ("Age_Group", "High_BP"), ("BMI", "Age_Group"),
                ("High_BP", "High_Chol"), ("High_Chol", "Phys_Inactive"), ("Smoker_Status", "Phys_Inactive")]


def add_interactions(X, pairs, center=False, means=None):
    """Copy of X with one product column 'A x B' per pair.
    Uncentered products (the default) make each main-effect odds ratio mean "the effect when the other
    factor is 0" (e.g. the BMI effect in the youngest age group), not an average effect.
    center=True: subtract each factor's TRAINING-set mean before multiplying, so main effects mean "the
    effect at the other factor's average". Pass `means` (a Series of training means) when X is val/test rows;
    if omitted, the means are taken from X itself, which is only right when X is the training rows.
    Only the product columns change; the main-effect columns stay as they are."""
    X = X.copy()
    if center and means is None:
        means = X[sorted({f for pair in pairs for f in pair})].mean()
    for a, b in pairs:
        if center:
            X[f"{a} x {b}"] = (X[a] - means[a]) * (X[b] - means[b])
        else:
            X[f"{a} x {b}"] = X[a] * X[b]
    return X


def load_binary_split(split):
    """Shared train / val / test rows, prediabetes dropped, with a 0/1 diabetes column."""
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")
    rows = dict(zip(["train", "val", "test"], splitsFromColumn(df)))[split]
    rows = rows.loc[rows[TARGET].isin([0, 2])].copy()
    rows[Y] = (rows[TARGET] == 2).astype(int)
    return rows


def fit_logreg(train, pairs=(), class_weight=None):
    """Unpenalized binary log reg (C=inf, lbfgs, random_state=42) on main effects plus optional interaction pairs.
    Differs from log_reg_UW: EVERY column (including 0/1, ordinal, dummy and product columns) is standardized,
    not only the 4 numeric ones, and the solver runs longer (max_iter=1000, tol=1e-4 vs 300 and 1e-3).
    Without a penalty, scaling does not change predictions; the tighter solver settings can move the
    results in the last decimal places relative to log_reg_UW."""
    features = [c for c in model_features() if c not in set(NON_FEATURES)]
    X = add_interactions(train[features], pairs)
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=np.inf, solver="lbfgs", max_iter=1000, tol=1e-4, class_weight=class_weight, random_state=42))
    model.fit(X, train[Y].to_numpy(dtype=int))
    model.features_, model.pairs_ = features, list(pairs)
    return model


def predict_logreg(model, rows):
    """P(diabetes) from a fit_logreg model."""
    return model.predict_proba(add_interactions(rows[model.features_], model.pairs_))[:, 1]


def likelihood_ratio_test(main_model, inter_model, train):
    """Do the interaction terms improve the TRAINING fit more than chance? (nested models, unweighted only)
    LR statistic = 2 * (logL_inter - logL_main), chi-square with df = number of added terms.
    With ~488k training rows tiny effects come out significant, so read this next to the test-set gaps."""
    y = train[Y].to_numpy(dtype=int)
    ll = {name: -log_loss(y, predict_logreg(m, train), normalize=False)
          for name, m in [("main", main_model), ("inter", inter_model)]}
    stat = 2 * (ll["inter"] - ll["main"])
    df = len(inter_model.pairs_) - len(main_model.pairs_)
    return pd.Series({"lr_stat": stat, "df": df, "p_value": chi2.sf(stat, df)})


def interaction_odds_ratios(model):
    """Interaction odds ratios per 1 SD of the product column (they are standardized in fit_logreg)."""
    names = model[:-1].get_feature_names_out()
    coefs = pd.Series(model[-1].coef_[0], index=names)
    return np.exp(coefs[[n for n in names if " x " in n]]).rename("OR per 1 SD").to_frame()


def drop_one_interaction(train, test, pairs=INTERACTIONS, eval_split="test"):
    """Which single pair carries the gain? Refit without each pair; AUC / PR-AUC lost vs the full set (sample).
    Positive 'auc_lost' = that pair helps.
    eval_split="test" scores on the `test` rows passed in. eval_split="val" ignores `test` and scores on the
    shared validation rows instead, so pairs can be ranked without looking at the test set."""
    rows_eval = test if eval_split == "test" else load_binary_split(eval_split)
    y = rows_eval[Y].to_numpy(dtype=int)
    p_full = predict_logreg(fit_logreg(train, pairs), rows_eval)
    full = {"roc_auc": roc_auc_score(y, p_full), "pr_auc": average_precision_score(y, p_full)}
    rows = {}
    for pair in pairs:
        p = predict_logreg(fit_logreg(train, [q for q in pairs if q != pair]), rows_eval)
        rows[f"{pair[0]} x {pair[1]}"] = {"auc_lost": full["roc_auc"] - roc_auc_score(y, p),
                                          "pr_auc_lost": full["pr_auc"] - average_precision_score(y, p)}
    return pd.DataFrame(rows).T.sort_values("auc_lost", ascending=False)


def save_test_predictions(test, probas, name="comparison_binary"):
    """Write results/<name>/test_predictions.csv: one row per test person with row_id (the row's index in
    final_diabetes.csv), SURVEY_YEAR, Survey_Weight, Diabetes_012, Diabetes_Binary and one p_<model> column
    (P(diabetes)) per entry in `probas`. row_id is only stable while everyone uses the same final_diabetes.csv."""
    out = test[["SURVEY_YEAR", "Survey_Weight", TARGET, Y]].copy()
    out.insert(0, "row_id", test.index)
    for model, p in probas.items():
        out[f"p_{model}"] = p
    path = RESULTS_DIR / name / "test_predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path
