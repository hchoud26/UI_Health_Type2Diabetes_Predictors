from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.inspection import permutation_importance

sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from config import PROCESSED_DATA_DIR
from split import getSplit

numYears = 3


def fitModel(xTrain, yTrain, w):
    clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        objective="multi:softprob",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(xTrain, yTrain, sample_weight=w)
    return clf


def scoreModel(clf, xTest, yTest, wTest, label):
    probas = clf.predict_proba(xTest)
    print(f"\n=== {label} ===")
    print(classification_report(yTest, probas.argmax(axis=1), sample_weight=wTest, zero_division=0))
    print("macro AUC (ovr):", roc_auc_score(yTest, probas, multi_class="ovr", average="macro", sample_weight=wTest))
    for k in [0, 1, 2]:
        print(f"AUC class {k}:", roc_auc_score(yTest == k, probas[:, k], sample_weight=wTest))


def run():
    df = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv")

    # pooled years: divide the final weight by number of years so the total is one population
    df["surveyWeight"] = df["Survey_Weight"] / numYears
    df["wNorm"] = df["surveyWeight"] / df["surveyWeight"].mean()

    # every column except the target, the answer leak, bookkeeping and weights is a feature
    dropCols = ["Diabetes_Status", "Diabetes_012", "SURVEY_YEAR", "State", "Survey_Weight", "surveyWeight", "wNorm"]
    featureCols = [c for c in df.columns if c not in dropCols]
    print(f"Using {len(featureCols)} features")

    # shared 70/30 split, same rows as the baseline and every other model
    trainDf, testDf = getSplit(df)
    xTrain, xTest = trainDf[featureCols], testDf[featureCols]
    yTrain, yTest = trainDf["Diabetes_012"].astype(int), testDf["Diabetes_012"].astype(int)
    wTrain, wTest = trainDf["wNorm"], testDf["wNorm"]

    # model A: no weights (pure prediction), model B: survey weighted (population level)
    clfPlain = fitModel(xTrain, yTrain, None)
    clfSurvey = fitModel(xTrain, yTrain, wTrain)
    scoreModel(clfPlain, xTest, yTest, None, "unweighted")
    scoreModel(clfSurvey, xTest, yTest, wTest, "survey weighted")

    # permutation importance on held out data (drop in AUC when a column is shuffled)
    perm = permutation_importance(
        clfSurvey, xTest, yTest, scoring="roc_auc_ovr", sample_weight=wTest,
        n_repeats=5, random_state=42, n_jobs=-1,
    )

    # SHAP style contributions for every class, on a test sample
    sample = xTest.sample(20000, random_state=42)
    booster = clfSurvey.get_booster()
    dm = xgb.DMatrix(sample)
    contribs = booster.predict(dm, pred_contribs=True)
    shapCols = {f"MeanAbsShap_class{k}": np.abs(contribs[:, k, :-1]).mean(axis=0) for k in [0, 1, 2]}

    importance = pd.DataFrame({
        "Feature": featureCols,
        "Gain": clfSurvey.feature_importances_,
        "PermAucDrop": perm.importances_mean,
        "PermSd": perm.importances_std,
        **shapCols,
    })
    print("\nFeature importance, all features (top 15 by permutation, full table saved to csv):")
    print(importance.sort_values("PermAucDrop", ascending=False).head(15).round(4).to_string(index=False))

    # every pairwise interaction the trees use (diabetes class), diagonal zeroed out
    inter = booster.predict(dm, pred_interactions=True)
    meanInter = np.abs(inter[:, 2, :-1, :-1]).mean(axis=0)
    np.fill_diagonal(meanInter, 0)
    pairs = [
        (featureCols[i], featureCols[j], meanInter[i, j])
        for i in range(len(featureCols))
        for j in range(i + 1, len(featureCols))
    ]
    pairDf = pd.DataFrame(pairs, columns=["FeatureA", "FeatureB", "MeanAbsInteraction"])
    pairDf = pairDf.sort_values("MeanAbsInteraction", ascending=False)
    print(f"\nTop 20 of {len(pairDf)} feature pairs by mean |interaction| (diabetes class):")
    print(pairDf.head(20).round(4).to_string(index=False))

    outDir = PROCESSED_DATA_DIR / "xgb_results"
    outDir.mkdir(parents=True, exist_ok=True)
    importance.sort_values("PermAucDrop", ascending=False).to_csv(outDir / "importance_all_features.csv", index=False)
    pairDf.to_csv(outDir / "interactions_all_pairs.csv", index=False)
    print(f"\nSaved full tables to {outDir}")


if __name__ == "__main__":
    run()