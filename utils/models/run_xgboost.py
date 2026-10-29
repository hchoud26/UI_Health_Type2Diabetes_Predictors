
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    f1_score,
    average_precision_score,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.inspection import permutation_importance

sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from config import PROCESSED_DATA_DIR
from split import getSplit


numYears = 3
randomState = 42
shapSampleSize = 1000
permSampleSize = 10000


def fitModel(xTrain, yTrain, w=None):
    clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=3,
        random_state=randomState,
        n_jobs=-1,
        tree_method="hist",
    )

    clf.fit(xTrain, yTrain, sample_weight=w)
    return clf


def scoreModel(clf, xTest, yTest, wTest, label):
    probas = clf.predict_proba(xTest)
    predictions = clf.predict(xTest)

    print(f"\n=== {label} ===")

    print("\nClassification report:")
    print(
        classification_report(
            yTest,
            predictions,
            labels=[0, 1, 2],
            sample_weight=wTest,
            zero_division=0,
        )
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            yTest,
            predictions,
            labels=[0, 1, 2],
            sample_weight=wTest,
        )
    )

    macroAuc = roc_auc_score(
        yTest,
        probas,
        multi_class="ovr",
        average="macro",
        sample_weight=wTest,
    )

    macroF1 = f1_score(
        yTest,
        predictions,
        average="macro",
        sample_weight=wTest,
        zero_division=0,
    )

    print(f"\nMacro AUC (OVR): {macroAuc:.4f}")
    print(f"Macro F1: {macroF1:.4f}")

    results = {
        "Model": label,
        "MacroAUC": macroAuc,
        "MacroF1": macroF1,
    }

    for k in [0, 1, 2]:
        binaryTarget = (yTest == k).astype(int)

        classAuc = roc_auc_score(
            binaryTarget,
            probas[:, k],
            sample_weight=wTest,
        )

        classAP = average_precision_score(
            binaryTarget,
            probas[:, k],
            sample_weight=wTest,
        )

        print(f"Class {k} AUC: {classAuc:.4f}")
        print(f"Class {k} Average Precision: {classAP:.4f}")

        results[f"AUC_class{k}"] = classAuc
        results[f"AP_class{k}"] = classAP

    return results


def getClassWeights(yTrain):
    classes = np.array([0, 1, 2])

    classWeights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=yTrain,
    )

    classWeightMap = dict(zip(classes, classWeights))

    print("\nClass weights:")
    for k, weight in classWeightMap.items():
        print(f"Class {k}: {weight:.4f}")

    return yTrain.map(classWeightMap)


def getStratifiedSample(x, y, size):
    if len(x) <= size:
        return x.copy()

    _, sampleIndices = __import__(
        "sklearn.model_selection",
        fromlist=["train_test_split"]
    ).train_test_split(
        np.arange(len(x)),
        test_size=size,
        random_state=randomState,
        stratify=y,
    )

    return x.iloc[sampleIndices]


def analyzeModel(clf, xTest, yTest, wTest, featureCols, label, outDir):
    print(f"\n=== INTERPRETABILITY: {label} ===")

    # Smaller held-out sample for permutation importance
    permX = getStratifiedSample(
        xTest, yTest, min(permSampleSize, len(xTest))
    )

    permY = yTest.loc[permX.index]
    permW = wTest.loc[permX.index]

    print("\nCalculating permutation importance...")

    perm = permutation_importance(
        clf,
        permX,
        permY,
        scoring="roc_auc_ovr",
        sample_weight=permW,
        n_repeats=3,
        random_state=randomState,
        n_jobs=1,
    )

    # Stratified sample for SHAP
    sample = getStratifiedSample(
        xTest, yTest, min(shapSampleSize, len(xTest))
    )

    booster = clf.get_booster()
    dm = xgb.DMatrix(sample, feature_names=featureCols)

    print("Calculating SHAP contributions...")
    contribs = booster.predict(dm, pred_contribs=True)

    shapCols = {
        f"MeanAbsShap_class{k}":
            np.abs(contribs[:, k, :-1]).mean(axis=0)
        for k in [0, 1, 2]
    }

    importance = pd.DataFrame({
        "Feature": featureCols,
        "Gain": clf.feature_importances_,
        "PermAucDrop": perm.importances_mean,
        "PermSd": perm.importances_std,
        **shapCols,
    })

    importance = importance.sort_values(
        "PermAucDrop", ascending=False
    )

    print("\nTop 15 features by permutation importance:")
    print(importance.head(15).round(4).to_string(index=False))

    # SHAP interaction values for diabetes class
    print("\nCalculating SHAP interactions...")
    inter = booster.predict(dm, pred_interactions=True)

    meanInter = np.abs(
        inter[:, 2, :-1, :-1]
    ).mean(axis=0)

    np.fill_diagonal(meanInter, 0)

    pairs = [
        (featureCols[i], featureCols[j], meanInter[i, j])
        for i in range(len(featureCols))
        for j in range(i + 1, len(featureCols))
    ]

    pairDf = pd.DataFrame(
        pairs,
        columns=[
            "FeatureA",
            "FeatureB",
            "MeanAbsInteraction",
        ],
    )

    pairDf = pairDf.sort_values(
        "MeanAbsInteraction", ascending=False
    )

    print(f"\nTop 20 of {len(pairDf)} feature interactions:")
    print(pairDf.head(20).round(4).to_string(index=False))

    # Save separate results for each model
    importance.to_csv(
        outDir / f"{label}_importance.csv",
        index=False,
    )

    pairDf.to_csv(
        outDir / f"{label}_interactions.csv",
        index=False,
    )

    print(f"\nSaved interpretability results for {label}")

    return importance, pairDf


def run():
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "cleaned_diabetes_odd_years.csv"
    )

    # BRFSS pooled survey weights
    df["surveyWeight"] = df["Survey_Weight"] / numYears
    df["wNorm"] = (
        df["surveyWeight"] / df["surveyWeight"].mean()
    )

    # Remove target leakage and bookkeeping columns
    dropCols = [
        "Diabetes_Status",
        "Diabetes_012",
        "SURVEY_YEAR",
        "State",
        "Survey_Weight",
        "surveyWeight",
        "wNorm",
    ]

    featureCols = [
        c for c in df.columns if c not in dropCols
    ]

    print(f"Using {len(featureCols)} features")

    # Shared 70/30 stratified split
    trainDf, testDf = getSplit(df)

    xTrain = trainDf[featureCols]
    xTest = testDf[featureCols]

    yTrain = trainDf["Diabetes_012"].astype(int)
    yTest = testDf["Diabetes_012"].astype(int)

    wTrain = trainDf["wNorm"]
    wTest = testDf["wNorm"]

    # Compute class weights using TRAINING DATA ONLY
    wClass = getClassWeights(yTrain)

    # Combine survey weights and class weights
    wCombined = wTrain * wClass
    wCombined = wCombined / wCombined.mean()

    # Train four models
    print("\nTraining unweighted model...")
    clfPlain = fitModel(xTrain, yTrain)

    print("\nTraining survey-weighted model...")
    clfSurvey = fitModel(xTrain, yTrain, wTrain)

    print("\nTraining class-weighted model...")
    clfClass = fitModel(xTrain, yTrain, wClass)

    print("\nTraining combined-weighted model...")
    clfCombined = fitModel(xTrain, yTrain, wCombined)

    # Evaluate all models on the same weighted test set
    results = []

    models = {
        "unweighted": clfPlain,
        "survey_weighted": clfSurvey,
        "class_weighted": clfClass,
        "combined_weighted": clfCombined,
    }

    for label, clf in models.items():
        results.append(
            scoreModel(clf, xTest, yTest, wTest, label)
        )

    outDir = PROCESSED_DATA_DIR / "xgb_results"
    outDir.mkdir(parents=True, exist_ok=True)

    # Save model comparison
    resultsDf = pd.DataFrame(results)

    resultsDf.to_csv(
        outDir / "model_comparison.csv",
        index=False,
    )

    print("\n=== MODEL COMPARISON ===")
    print(resultsDf.round(4).to_string(index=False))

    # Interpret survey-weighted baseline
    analyzeModel(
        clfSurvey,
        xTest,
        yTest,
        wTest,
        featureCols,
        "survey_weighted",
        outDir,
    )

    # Interpret combined-weighted model
    analyzeModel(
        clfCombined,
        xTest,
        yTest,
        wTest,
        featureCols,
        "combined_weighted",
        outDir,
    )

    print(f"\nAll results saved to {outDir}")


if __name__ == "__main__":
    run()
