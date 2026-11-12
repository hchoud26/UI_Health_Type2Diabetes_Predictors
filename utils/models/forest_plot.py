"""Forest plot of adjusted odds ratios (diabetes vs no diabetes), main effects + interactions.

Model A: all 36 model features (main effects)          -> top panel
Model B: Model A + pre-specified interaction pairs     -> bottom panel, and the RQ2 test
Fit on the shared train split, prediabetes excluded. Unweighted MLE (class weights distort ORs).
Run from the repo root: uv run python -m utils.models.forest_plot
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, average_precision_score

from src.codebook import model_features
from utils.models.split import splitsFromColumn

OUT = Path("results/forest_plot")  # git-ignored
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/processed/final_diabetes.csv")
df = df[df["Diabetes_012"] != 1]  # binary task: prediabetes excluded
train, val, test = splitsFromColumn(df)

FEATURES = model_features()
# Pairs the team already flagged: advisor example, Carolina's top SHAP pairs, Ushnah's "what's left" list.
PAIRS = [("BMI", "High_BP"), ("Age_Group", "High_BP"), ("BMI", "Age_Group"),
         ("High_BP", "High_Chol"), ("High_Chol", "Phys_Inactive"), ("Smoker_Status", "Phys_Inactive")]


def design(d, pairs):
    X = d[FEATURES].astype(float).copy()
    X["BMI"] = (X["BMI"] - train["BMI"].mean()) / 5  # per 5 kg/m², centered so main effects stay meaningful
    for a, b in pairs:
        X[f"{a} x {b}"] = X[a] * X[b]
    return sm.add_constant(X)


def fit(pairs):
    return sm.Logit((train["Diabetes_012"] == 2).astype(int), design(train, pairs)).fit(disp=0, maxiter=200)


A, B = fit([]), fit(PAIRS)
y_test = (test["Diabetes_012"] == 2).astype(int)
pA, pB = A.predict(design(test, [])), B.predict(design(test, PAIRS))
lr = 2 * (B.llf - A.llf)
rq2 = (f"Interactions added: LR test chi²={lr:.0f}, df={len(PAIRS)}, p={chi2.sf(lr, len(PAIRS)):.1g}; "
       f"test ROC-AUC {roc_auc_score(y_test, pA):.4f} → {roc_auc_score(y_test, pB):.4f}, "
       f"PR-AUC {average_precision_score(y_test, pA):.4f} → {average_precision_score(y_test, pB):.4f}")
print(rq2)


def table(m):
    ci = np.exp(m.conf_int())
    return pd.DataFrame({"OR": np.exp(m.params), "lo": ci[0], "hi": ci[1], "p": m.pvalues}).drop("const")


tA, tB = table(A), table(B)
tA.to_csv(OUT / "odds_ratios_main_effects.csv")
tB.to_csv(OUT / "odds_ratios_with_interactions.csv")

LABELS = {"High_BP": "High blood pressure (yes vs no)", "High_Chol": "High cholesterol (yes vs no)",
          "BMI": "BMI (per 5 kg/m²)", "Age_Group": "Age group (per step: 18–44 → 45–64 → 65+)",
          "General_Health": "Fair/poor general health (per step)", "Kidney_Disease": "Kidney disease (yes vs no)",
          "Heart_Disease": "Heart disease (yes vs no)", "Male": "Male (vs female)",
          "Income": "Lower income (per step)", "Phys_Inactive": "Physically inactive (vs active)",
          "Smoker_Status": "Smoking (per step: never → former → current)", "Heavy_Alcohol": "Heavy alcohol use (yes vs no)"}
main = tA.loc[list(LABELS)].rename(index=LABELS).sort_values("OR")
inter = tB.loc[[f"{a} x {b}" for a, b in PAIRS]].sort_values("OR")
inter.index = [i.replace("_", " ").replace(" x ", " × ") for i in inter.index]

rows = pd.concat([inter, main])
color = ["#8c564b"] * len(inter) + ["#1f77b4"] * len(main)
fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 2))
y = np.arange(len(rows))
ax.hlines(y, rows["lo"], rows["hi"], colors=color, lw=1.8)
ax.scatter(rows["OR"], y, c=color, zorder=3)
for yi, (_, r) in zip(y, rows.iterrows()):
    ax.text(r["hi"] * 1.03, yi, f"OR {r['OR']:.2f} [{r['lo']:.2f}–{r['hi']:.2f}]", va="center", fontsize=8.5)
ax.axvline(1, ls="--", c="grey", lw=1)
ax.axhline(len(inter) - 0.5, c="black", lw=0.6)
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 4])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
ax.set_xlim(rows["lo"].min() * 0.85, rows["hi"].max() * 1.6)
ax.set_yticks(y, rows.index)
ax.text(1.0, len(inter) - 0.3, "Main effects (Model A)", transform=ax.get_yaxis_transform(), ha="right", fontsize=9, weight="bold")
ax.text(1.0, len(inter) - 0.85, "Interactions (Model B)", transform=ax.get_yaxis_transform(), ha="right", fontsize=9, weight="bold")
ax.set_ylim(-1.2, len(rows) - 0.4)
ax.set_xlabel("Adjusted odds ratio, 95% CI (log scale)")
ax.set_title("Factors associated with diabetes (vs no diabetes)\nBRFSS 2011/2013/2015, logistic regression adjusted for all 36 features")
fig.text(0.01, 0.005, rq2 + "\nInteraction OR = multiplier on top of the two main effects; 1.00 = factors simply add (on log-odds).",
         fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "forest_plot.png", dpi=200)
print(f"saved {OUT}/forest_plot.png")
print(main.round(3).to_string(), "\n", inter.round(3).to_string())
