"""Binary diabetes-rate baseline, evaluated like the binary model comparison."""
import numpy as np

from utils.models import compare_models_binary as cm

# Shared binary cohort: diabetes (1) vs no diabetes (0); prediabetes excluded.
train = cm.load_binary_split("train")
test = cm.load_test()

y_train = train[cm.Y].to_numpy(dtype=int)

# Give everyone the training-set diabetes rate as their predicted risk.
training_diabetes_rate = y_train.mean()
baseline_probabilities = np.full(len(test), training_diabetes_rate)

# Uses the same metrics and evaluation weights as the comparison notebook.
sample, survey_weighted = cm.compare(
    test,
    {"Baseline (training rate)": baseline_probabilities},
)

cols = [
    "roc_auc",
    "pr_auc",
    "brier",
    "recall",
    "precision",
    "f1",
    "accuracy",
    "mean_predicted_risk",
]

print(f"Training diabetes rate: {training_diabetes_rate:.4f}")
print("\nSAMPLE (each test respondent counts equally)")
print(sample[cols].round(4).to_string())

print("\nSURVEY-WEIGHTED (BRFSS survey weights)")
print(survey_weighted[cols].round(4).to_string())