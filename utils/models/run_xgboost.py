"""Compare numeric-coded and selectively one-hot-encoded XGBoost models.

Run from the repository root:
    uv run python runxgboost.py
Or:
    python runxgboost.py

Optional:
    python runxgboost.py --data path/to/cleaned_diabetes_odd_years.csv
    python runxgboost.py --skip-shap

Requires: numpy, pandas, scikit-learn, xgboost, matplotlib.
Outputs are saved to results/xgb/ (RESULTS_DIR in src/config.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
if not hasattr(xgb, "XGBClassifier"):
    raise ImportError(
        "'xgboost' resolved to the wrong thing: "
        f"{getattr(xgb, '__file__', None) or list(getattr(xgb, '__path__', []))}. "
        "Look for an xgboost.py file or xgboost/ folder in the repo, or reinstall xgboost in .venv."
    )
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight

from src.config import RESULTS_DIR
from utils.models.split import getSplit

SEED = 42
CLASSES = np.array([0, 1, 2])
CLASS_NAMES = ["No diabetes", "Prediabetes", "Diabetes"]
TARGET = "Diabetes_012"
EXCLUDE = {TARGET, "Diabetes_Status", "SURVEY_YEAR", "State", "Survey_Weight", "surveyWeight", "wNorm"}
NOMINAL = ["Race", "Employment", "Marital", "Housing", "Smoker_Status"]
# Urban_Rural is deliberately excluded until cross-year coding is verified.
# If verified, add "Urban_Rural" to NOMINAL.
WEIGHT_MODES = ["unweighted", "survey_weighted", "class_weighted", "combined_weighted"]
ENCODINGS = ["numeric", "onehot"]
PARAMS = dict(
    n_estimators=100, max_depth=5, learning_rate=0.1,
    objective="multi:softprob", num_class=3, random_state=SEED,
    n_jobs=-1, tree_method="hist", eval_metric="mlogloss",
)


def find_data(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        return path
    candidates = [
        Path("data/processed/cleaned_diabetes_odd_years.csv"),
        Path("data/processed_data/cleaned_diabetes_odd_years.csv"),
        Path("processed_data/cleaned_diabetes_odd_years.csv"),
        Path("cleaned_diabetes_odd_years.csv"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(Path(".").rglob("cleaned_diabetes_odd_years.csv"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError("Could not uniquely locate cleaned_diabetes_odd_years.csv. Pass --data PATH.")


def get_splits(df: pd.DataFrame):
    # Shared 70/30 split (utils/models/split.py); validation comes ONLY from the 70% train portion.
    train_val, test = getSplit(df)
    train, val = train_test_split(
        train_val, test_size=0.20, random_state=SEED,
        stratify=train_val[TARGET]
    )
    return train.copy(), val.copy(), test.copy()


def make_encoder():
    # sklearn versions differ in the sparse argument name.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


def prepare_features(train, val, test, features, encoding):
    # Explicit unknown categories (-1) remain their own indicator when one-hot encoded.
    # We also treat -1 as missing for non-one-hot numeric-coded categories, so it
    # cannot be interpreted as an ordered value below valid categories.
    nominal = [c for c in NOMINAL if c in features]
    numeric = [c for c in features if c not in nominal]
    if encoding == "numeric":
        # Reproduce the existing numeric-coded baseline exactly.
        return (
            train[features].astype(np.float32),
            val[features].astype(np.float32),
            test[features].astype(np.float32),
            list(features),
            {c: [c] for c in features},
        )

    # Fit category definitions on TRAIN ONLY. Unknown (-1) is treated as a
    # distinct category; unseen categories at validation/test time are ignored.
    transformer = ColumnTransformer(
        transformers=[("nominal", make_encoder(), nominal),
                      ("numeric", "passthrough", numeric)],
        remainder="drop", sparse_threshold=0,
        verbose_feature_names_out=False,
    )
    x_train = transformer.fit_transform(train[features])
    x_val = transformer.transform(val[features])
    x_test = transformer.transform(test[features])
    columns = list(transformer.get_feature_names_out())
    # Build original-feature groups, using the fitted encoder's output widths.
    groups = {}
    encoder = transformer.named_transformers_["nominal"]
    offset = 0
    for original, categories in zip(nominal, encoder.categories_):
        groups[original] = columns[offset:offset + len(categories)]
        offset += len(categories)
    for original in numeric:
        groups[original] = [original]
    def as_frame(values, index):
        return pd.DataFrame(np.asarray(values, dtype=np.float32), columns=columns, index=index)
    return (as_frame(x_train, train.index), as_frame(x_val, val.index),
            as_frame(x_test, test.index), columns, groups)


def survey_weights(df):
    # /3 pools the three BRFSS years; dividing by the mean stabilizes training.
    w = pd.to_numeric(df["Survey_Weight"], errors="coerce").to_numpy(dtype=float) / 3.0
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Survey_Weight must contain positive finite values.")
    return w


def sample_weights(mode, train, mean_train_weight, class_lookup):
    sw = survey_weights(train) / mean_train_weight
    cw = np.array([class_lookup[int(c)] for c in train[TARGET]], dtype=float)
    if mode == "unweighted":
        return None
    if mode == "survey_weighted":
        return sw
    if mode == "class_weighted":
        return cw
    if mode == "combined_weighted":
        combined = sw * cw
        return combined / combined.mean()
    raise ValueError(mode)


def metrics_for(model, x, frame, weights, prefix, classes=CLASSES, class_names=CLASS_NAMES):
    return prediction_metrics(
        frame, weights, prefix, model.predict(x), model.predict_proba(x),
        classes, class_names,
    )


def prediction_metrics(frame, weights, prefix, prediction, probabilities, classes, class_names):
    truth = frame[TARGET].to_numpy(dtype=int)
    row = {
        "split": prefix,
        "accuracy": accuracy_score(truth, prediction, sample_weight=weights),
        "macro_f1": f1_score(truth, prediction, labels=classes,
                             average="macro", sample_weight=weights, zero_division=0),
        "macro_recall": recall_score(truth, prediction, labels=classes,
                                     average="macro", sample_weight=weights, zero_division=0),
    }
    try:
        row["macro_auc"] = roc_auc_score(
            truth, probabilities[:, 1] if len(classes) == 2 else probabilities,
            labels=classes, multi_class="ovr",
            average="macro", sample_weight=weights,
        )
    except ValueError:
        row["macro_auc"] = np.nan
    for i, label in enumerate(class_names):
        name = label.lower().replace(" ", "_")
        row[f"{name}_recall"] = recall_score(
            truth == i, prediction == i, sample_weight=weights, zero_division=0
        )
        row[f"{name}_precision"] = (
            np.sum(weights[(truth == i) & (prediction == i)]) /
            np.sum(weights[prediction == i])
            if np.sum(weights[prediction == i]) > 0 else 0.0
        )
        row[f"{name}_ap"] = average_precision_score(truth == i, probabilities[:, i], sample_weight=weights)
    return row, prediction, probabilities


def save_reports(model, x_test, test, test_weights, output, label, classes=CLASSES, class_names=CLASS_NAMES):
    y = test[TARGET].to_numpy(dtype=int)
    predicted = model.predict(x_test)
    report = classification_report(
        y, predicted, labels=classes, target_names=class_names,
        sample_weight=test_weights, zero_division=0,
    )
    (output / f"{label}_classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y, predicted, labels=classes, sample_weight=test_weights)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        output / f"{label}_confusion_matrix.csv"
    )


def sample_stratified(x, y, n):
    if len(x) <= n:
        return x
    _, subset = train_test_split(
        np.arange(len(x)), test_size=n, stratify=y, random_state=SEED
    )
    return x.iloc[subset].copy()


def interpret_selected(model, x_test, test, test_weights, features, groups, output, label,
                       shap_n=1000, permutation_n=3000):
    folder = output / f"{label}_plots"
    folder.mkdir(parents=True, exist_ok=True)
    y_test = test[TARGET].to_numpy(dtype=int)

    # XGBoost's built-in gain importance (fast, descriptive).
    gain = model.get_booster().get_score(importance_type="gain")
    gain_df = pd.DataFrame({"encoded_feature": features,
                            "gain": [gain.get(f, 0.0) for f in features]})
    gain_df.sort_values("gain", ascending=False).to_csv(
        output / f"{label}_encoded_gain.csv", index=False
    )
    grouped_gain = pd.DataFrame([
        {"feature": original,
         "gain_sum": sum(gain.get(f, 0.0) for f in encoded)}
        for original, encoded in groups.items()
    ]).sort_values("gain_sum", ascending=False)
    grouped_gain.to_csv(output / f"{label}_grouped_gain.csv", index=False)

    # Permutation importance on the model's encoded columns. Use macro F1 for
    # consistency with model selection. Note: individual dummies are permuted;
    # grouped gain above is a more compact feature-level summary.
    sample = sample_stratified(x_test, y_test, permutation_n)
    sample_y = test.loc[sample.index, TARGET]
    print(f"Calculating permutation importance on {len(sample):,} rows...")
    result = permutation_importance(
        model, sample, sample_y, scoring="f1_macro", n_repeats=2,
        random_state=SEED, n_jobs=1,
    )
    pd.DataFrame({"encoded_feature": features,
                  "permutation_f1_drop": result.importances_mean}).sort_values(
        "permutation_f1_drop", ascending=False
    ).to_csv(output / f"{label}_permutation_importance.csv", index=False)

    # Native XGBoost SHAP interactions. For multiclass, XGBoost returns
    # [n, n_features+1, n_features+1, n_classes] in some versions and
    # [n, n_classes, n_features+1, n_features+1] in others.
    sample = sample_stratified(x_test, y_test, shap_n)
    print(f"Calculating SHAP interactions on {len(sample):,} rows...")
    matrix = xgb.DMatrix(sample, feature_names=features)
    interaction = model.get_booster().predict(matrix, pred_interactions=True)
    p = len(features)
    if interaction.shape == (len(sample), p + 1, p + 1):
        diabetes = interaction[:, :p, :p]
    elif interaction.shape == (len(sample), 1, p + 1, p + 1):
        diabetes = interaction[:, 0, :p, :p]
    elif interaction.shape == (len(sample), len(CLASSES), p + 1, p + 1):
        diabetes = interaction[:, 2, :p, :p]
    elif interaction.shape == (len(sample), p + 1, p + 1, len(CLASSES)):
        diabetes = interaction[:, :p, :p, 2]
    else:
        raise RuntimeError(f"Unexpected SHAP interaction dimensions: {interaction.shape}")

    # Aggregate encoded interaction matrices back to ORIGINAL features.
    # Each off-diagonal matrix cell is half of the total pair contribution.
    originals = list(groups)
    indexes = {name: [features.index(f) for f in encoded]
               for name, encoded in groups.items()}
    rows = []
    ranked = []
    sw = test_weights[test.index.get_indexer(sample.index)]
    for i, a in enumerate(originals):
        ia = indexes[a]
        for b in originals[i + 1:]:
            ib = indexes[b]
            # 2x converts SHAP's off-diagonal half-contribution to full pair contribution.
            pair = 2.0 * diabetes[:, ia, :][:, :, ib].sum(axis=(1, 2))
            magnitude = float(np.average(np.abs(pair), weights=sw))
            rows.append({"feature_a": a, "feature_b": b,
                         "weighted_mean_abs_interaction": magnitude,
                         "weighted_mean_signed_interaction": float(np.average(pair, weights=sw)),
                         "weighted_positive_fraction": float(np.average(pair > 0, weights=sw)),
                         "n_rows": len(sample)})
            ranked.append((magnitude, a, b, pair))
    pd.DataFrame(rows).sort_values("weighted_mean_abs_interaction", ascending=False).to_csv(
        output / f"{label}_interactions.csv", index=False
    )
    ranked.sort(key=lambda r: r[0], reverse=True)

    # Scatter plots for the five strongest original-feature interactions.
    for rank, (magnitude, a, b, pair) in enumerate(ranked[:5], 1):
        fig, ax = plt.subplots(figsize=(8, 5))
        plotted = ax.scatter(test.loc[sample.index, a], pair,
                             c=test.loc[sample.index, b], s=13, alpha=0.4,
                             cmap="viridis", rasterized=True)
        fig.colorbar(plotted, ax=ax, label=b)
        ax.axhline(0, color="gray", linewidth=1)
        ax.set(xlabel=a, ylabel="SHAP pair interaction (raw margin)",
               title=f"#{rank}: {a} × {b} | mean absolute={magnitude:.4f}")
        fig.tight_layout()
        fig.savefig(folder / f"top_{rank}_{a}_x_{b}.png", dpi=160)
        plt.close(fig)

    # Grouped weighted heatmaps for ordinal/binary combinations when values
    # are sufficiently few; counts are annotated and unknown -1 is omitted.
    for a, b in [("General_Health", "High_BP"), ("High_BP", "Age_Group")]:
        match = next((r for r in ranked if {r[1], r[2]} == {a, b}), None)
        if match is None:
            continue
        values = pd.DataFrame({"a": test.loc[sample.index, a].to_numpy(),
                               "b": test.loc[sample.index, b].to_numpy(),
                               "interaction": match[3], "weight": sw})
        values = values[(values["a"] != -1) & (values["b"] != -1)].copy()
        if values.empty:
            continue
        summary = values.groupby(["a", "b"]).apply(
            lambda d: pd.Series({"weighted_mean": np.average(d["interaction"], weights=d["weight"]),
                                 "n": len(d)}), include_groups=False
        ).reset_index()
        summary.to_csv(folder / f"heatmap_{a}_x_{b}_values.csv", index=False)
        heat = summary.pivot(index="a", columns="b", values="weighted_mean")
        counts = summary.pivot(index="a", columns="b", values="n")
        fig, ax = plt.subplots(figsize=(max(7, len(heat.columns) * .65), max(4, len(heat.index) * .5)))
        vmax = float(np.nanmax(np.abs(heat.to_numpy())))
        if vmax == 0:
            vmax = 1e-9
        im = ax.imshow(heat.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax, label="Survey-weighted mean SHAP pair interaction (raw margin)")
        ax.set_xticks(np.arange(len(heat.columns)), labels=heat.columns)
        ax.set_yticks(np.arange(len(heat.index)), labels=heat.index)
        ax.set(xlabel=b, ylabel=a, title=f"{a} × {b} (numbers = sample counts)")
        for i in range(len(heat.index)):
            for j in range(len(heat.columns)):
                if np.isfinite(heat.iloc[i, j]):
                    ax.text(j, i, str(int(counts.iloc[i, j])), ha="center", va="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / f"heatmap_{a}_x_{b}.png", dpi=160)
        plt.close(fig)


def save_predicted_odds_ratios(models, x_test, test, test_weights, output):
    """Summarize binary predicted odds contrasts within observed subgroups."""
    weights = pd.Series(test_weights, index=test.index)
    comparisons = [
        ("rq1_bp_odds_by_age", "High_BP", "Age_Group"),
        ("rq2_cholesterol_odds_by_activity", "High_Chol", "Phys_Activity"),
    ]
    for filename, exposure, subgroup in comparisons:
        required = {exposure, subgroup}
        if exposure not in x_test.columns or not required.issubset(test.columns):
            print(f"Skipping {filename}: required model features are missing.")
            continue

        # The cleaned BRFSS indicators use 1 = No and 2 = Yes.
        valid_subgroup = test[subgroup].isin([1, 2]) if subgroup == "Phys_Activity" else test[subgroup].between(1, 13)
        eligible = test[exposure].isin([1, 2]) & valid_subgroup
        observed = test.loc[eligible, subgroup]
        if observed.empty:
            print(f"Skipping {filename}: no respondents with known codes.")
            continue

        x_no = x_test.loc[observed.index].assign(**{exposure: np.float32(1)})
        x_yes = x_test.loc[observed.index].assign(**{exposure: np.float32(2)})
        rows = []
        for fit in ("survey_weighted", "class_weighted"):
            model = models[f"onehot_{fit}"]
            # A binary raw margin is log-odds, so this difference is log(OR).
            log_or = pd.Series(
                model.predict(x_yes, output_margin=True)
                - model.predict(x_no, output_margin=True),
                index=observed.index,
            )
            for level, group in observed.groupby(observed):
                mean_log_or = np.average(log_or.loc[group.index], weights=weights.loc[group.index])
                rows.append({
                    "training_fit": fit,
                    "exposure": exposure,
                    "subgroup": subgroup,
                    "subgroup_code": level,
                    "test_rows": len(group),
                    "predicted_OR_yes_vs_no": np.exp(mean_log_or),
                })

        table = pd.DataFrame(rows)
        table.to_csv(output / f"{filename}.csv", index=False)
        print(f"\nPredicted diabetes odds ratios: {exposure} (Yes = 2 vs. No = 1) by {subgroup}")
        print(table.round(3).to_string(index=False))

        fig, ax = plt.subplots(figsize=(8, 4))
        for fit, group in table.groupby("training_fit", sort=False):
            ax.plot(
                group["subgroup_code"].astype(int).astype(str), group["predicted_OR_yes_vs_no"],
                marker="o", label=fit.replace("_", " ").capitalize(),
            )
        ax.axhline(1, color="gray", linestyle="--", linewidth=1)
        ax.set(
            title=f"{exposure.replace('_', ' ')}: Yes vs. No",
            xlabel=f"{subgroup.replace('_', ' ')} code",
            ylabel="Predicted diabetes odds ratio",
        )
        if subgroup == "Phys_Activity":
            activity_codes = sorted(table["subgroup_code"].unique())
            ax.set_xticks(range(len(activity_codes)), [
                "Active" if code == 1 else "Inactive" for code in activity_codes
            ])
            ax.set_xlabel("Physical activity")
        ax.legend(frameon=False)
        fig.tight_layout()
        plot_path = output / f"{filename}.png"
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)

        # Display the saved figure inline even with the Agg backend.
        try:
            from IPython import get_ipython
            from IPython.display import Image, display
        except ImportError:
            continue
        if getattr(get_ipython(), "kernel", None) is not None:
            display(Image(filename=str(plot_path)))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="Path to cleaned_diabetes_odd_years.csv")
    parser.add_argument("--out", help="Override the mode-specific results folder")
    parser.add_argument("--binary", action="store_true", help="Exclude prediabetes")
    parser.add_argument("--three-class-model", type=Path,
                        help="Optional original one-hot model for binary test comparison")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--shap-sample", type=int, default=1000)
    args = parser.parse_args()

    if args.three_class_model and not args.binary:
        parser.error("--three-class-model requires --binary")
    output = Path(args.out) if args.out else RESULTS_DIR / ("xgb_binary" if args.binary else "xgb")
    output.mkdir(parents=True, exist_ok=True)
    path = find_data(args.data)
    print(f"Reading {path}...")
    df = pd.read_csv(path)
    required = {TARGET, "Survey_Weight"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {required - set(df.columns)}")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset(set(CLASSES)):
        raise ValueError("Diabetes_012 must contain only labels 0, 1, 2 with no missing values.")
    features = [c for c in df.columns if c not in EXCLUDE]
    if df[features].isna().any().any():
        raise ValueError("Unexpected NaNs in cleaned model features.")
    print(f"Rows: {len(df):,}; original model features: {len(features)}")
    train, val, test = get_splits(df)
    classes, class_names = CLASSES, CLASS_NAMES
    params, encodings = PARAMS.copy(), ENCODINGS
    if args.binary:
        full_train, full_val, full_test = train, val, test

        def binary_subset(frame):
            subset = frame.loc[frame[TARGET].isin([0, 2])].copy()
            subset[TARGET] = subset[TARGET].map({0: 0, 2: 1})
            return subset

        train, val, test = map(binary_subset, (train, val, test))
        classes = np.array([0, 1])
        class_names = ["No diabetes", "Diabetes"]
        encodings = ["onehot"]
        params.pop("num_class")
        params.update(objective="binary:logistic", eval_metric="logloss")
        print("Binary target: no diabetes = 0, diabetes = 1 (prediabetes excluded)")
    focus = "diabetes" if args.binary else "prediabetes"
    focus_metrics = [f"{focus}_{metric}" for metric in ("recall", "precision", "ap")]
    print(f"Train: {len(train):,}; validation: {len(val):,}; test: {len(test):,}")
    print("Class distributions:")
    for name, split in [("train", train), ("validation", val), ("test", test)]:
        print(name, split[TARGET].value_counts().sort_index().to_dict())
    # Test/validation weights use raw survey weights for comparable survey-weighted metrics.
    val_weights = survey_weights(val)
    test_weights = survey_weights(test)
    mean_train_weight = survey_weights(train).mean()
    class_values = compute_class_weight(class_weight="balanced", classes=classes,
                                        y=train[TARGET].to_numpy(dtype=int))
    class_lookup = dict(zip(CLASSES, class_values))
    print("Class weights:", {int(k): round(float(v), 4) for k, v in class_lookup.items()})
    rows = []
    models = {}
    feature_data = {}
    for encoding in encodings:
        x_train, x_val, x_test, names, groups = prepare_features(train, val, test, features, encoding)
        feature_data[encoding] = (x_train, x_val, x_test, names, groups)
        print(f"\nEncoding: {encoding} ({len(names)} model columns)")
        for mode in WEIGHT_MODES:
            label = f"{encoding}_{mode}"
            print(f"Training {label}...")
            model = xgb.XGBClassifier(**params)
            weights = sample_weights(mode, train, mean_train_weight, class_lookup)
            model.fit(x_train, train[TARGET], sample_weight=weights, verbose=False)
            models[label] = model
            for split_name, x, frame, sw in [
                ("validation", x_val, val, val_weights),
                ("test", x_test, test, test_weights),
            ]:
                # Test metrics are descriptive; model selection below uses validation only.
                metrics, _, _ = metrics_for(model, x, frame, sw, split_name, classes, class_names)
                rows.append({"model": label, "encoding": encoding,
                             "weighting": mode, **metrics})
            model.save_model(str(output / f"{label}.json"))
    results = pd.DataFrame(rows)
    results.to_csv(output / "all_model_metrics.csv", index=False)
    val_results = results[results["split"] == "validation"].sort_values(
        ["macro_f1", "macro_auc"], ascending=False
    )
    val_results.to_csv(output / "validation_ranking.csv", index=False)
    best_label = str(val_results.iloc[0]["model"])
    best_encoding = str(val_results.iloc[0]["encoding"])
    best_model = models[best_label]
    _, _, best_test_x, best_names, best_groups = feature_data[best_encoding]
    save_reports(best_model, best_test_x, test, test_weights, output, best_label, classes, class_names)
    print("\nVALIDATION RANKING (survey-weighted metrics):")
    print(val_results[["model", "macro_f1", "macro_auc", *focus_metrics]].to_string(index=False))
    print(f"\nSelected by validation macro F1: {best_label}")
    best_test = results[(results["split"] == "test") & (results["model"] == best_label)]
    print("HELD-OUT TEST RESULTS:")
    print(best_test[["accuracy", "macro_f1", "macro_auc", *focus_metrics]].to_string(index=False))
    if args.three_class_model:
        _, _, original_test, _, _ = prepare_features(
            full_train, full_val, full_test, features, "onehot"
        )
        original_test = original_test.loc[test.index]
        original = xgb.XGBClassifier()
        original.load_model(str(args.three_class_model))
        diabetes_scores = original.predict_proba(original_test)[:, 2]
        original_metrics, _, _ = prediction_metrics(
            test, test_weights, "test", (original.predict(original_test) == 2).astype(int),
            np.column_stack((1 - diabetes_scores, diabetes_scores)), classes, class_names,
        )
        comparison = pd.DataFrame([
            best_test.iloc[0].to_dict(),
            {"model": "original_three_class", **original_metrics},
        ])
        columns = ["model", "accuracy", "macro_f1", "macro_auc", *focus_metrics]
        comparison[columns].to_csv(output / "binary_test_comparison.csv", index=False)
        print("\nHELD-OUT COMPARISON ON THE SAME BINARY COHORT:")
        print(comparison[columns].to_string(index=False))
    (output / "selected_model.json").write_text(json.dumps({
        "selected_model": best_label, "selection_metric": "survey-weighted validation macro_f1",
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "original_features": features, "model_features": best_names,
        "feature_groups": best_groups,
        "notes": ["Survey weights are used for validation/test metrics across all models.",
                  "One-hot category mappings were learned from training rows only.",
                  "Urban_Rural is not one-hot encoded pending verification of cross-year codes.",
                  "SHAP interactions describe model margin nonadditivity, not causal or clinical risk."],
    }, indent=2), encoding="utf-8")
    if args.binary:
        save_predicted_odds_ratios(models, best_test_x, test, test_weights, output)
    if not args.skip_shap:
        interpret_selected(best_model, best_test_x, test, test_weights, best_names,
                           best_groups, output, best_label, shap_n=args.shap_sample)
    print(f"\nDone. Files saved to: {output.resolve()}")


if __name__ == "__main__":
    main()