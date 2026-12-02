# utils/models/log_reg_Wbootstrap.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from IPython.display import display

from src.config import PROCESSED_DATA_DIR
from src.codebook import model_features, NON_FEATURES
from utils.models.split import splitsFromColumn

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

NUMERIC = ["BMI", "Phys_Health_Days", "Ment_Health_Days", "Children"]
EXCLUDE = set(NON_FEATURES)

def run_bootstrap_inference(n_iterations=100, target="Diabetes_012", random_state=42):
    """
    Runs bootstrapping on the FULL weighted logistic regression model 
    (class_weight='balanced') to compute robust Odds Ratios and 95% CIs.
    """
    print("1. Loading processed data and applying shared train split...")
    df = pd.read_csv(PROCESSED_DATA_DIR / "final_diabetes.csv")
    df = df.loc[df[target].isin([0, 2])].copy()
    df["Diabetes_Binary"] = (df[target] == 2).astype(int)
    binary_target = "Diabetes_Binary"

    available_features = [c for c in model_features() if c not in EXCLUDE]
    model_df = df[available_features + [binary_target, "split"]]
    train_df, _, _ = splitsFromColumn(model_df)

    X_train = train_df[available_features].copy()
    y_train = train_df[binary_target].astype(int)

    # Scale numeric features consistently
    numeric_cols = [c for c in NUMERIC if c in available_features]
    if numeric_cols:
        scaler = StandardScaler()
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])

    boot_df = X_train.copy()
    boot_df['target'] = y_train.values
    feature_names = X_train.columns
    bootstrap_or_results = {feat: [] for feat in feature_names}

    print(f"2. Running {n_iterations} bootstrap iterations (class_weight='balanced')...")
    
    for i in tqdm(range(n_iterations)):
        sample = resample(boot_df, random_state=i)
        X_sample = sample[feature_names]
        y_sample = sample['target']

        model = LogisticRegression(
            C=np.inf, solver="lbfgs", max_iter=300, tol=1e-3,
            class_weight="balanced", random_state=i
        )
        model.fit(X_sample, y_sample)

        ors = np.exp(model.coef_[0])
        for feat, or_val in zip(feature_names, ors):
            bootstrap_or_results[feat].append(or_val)

    print("3. Fitting baseline model for point estimates and calculating 95% CIs...")
    original_model = LogisticRegression(
        C=np.inf, solver="lbfgs", max_iter=300, tol=1e-3,
        class_weight="balanced", random_state=random_state
    )
    original_model.fit(X_train, y_train)
    original_ors = np.exp(original_model.coef_[0])

    summary_data = []
    for idx, feat in enumerate(feature_names):
        or_dist = bootstrap_or_results[feat]
        ci_lower = np.percentile(or_dist, 2.5)
        ci_upper = np.percentile(or_dist, 97.5)
        
        is_significant = "Yes" if (ci_lower > 1.0 or ci_upper < 1.0) else "No"

        summary_data.append({
            "Feature": feat,
            "Odds Ratio": round(original_ors[idx], 4),
            "95% CI Lower": round(ci_lower, 4),
            "95% CI Upper": round(ci_upper, 4),
            "Significant (p < 0.05)": is_significant
        })

    inference_df = pd.DataFrame(summary_data).sort_values(by="Odds Ratio", ascending=False).reset_index(drop=True)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    print("\n" + "="*70)
    print("   BOOTSTRAPPED FULL WEIGHTED MODEL: RANKED ODDS RATIOS & 95% CIs")
    print("="*70)
    display(inference_df)
    
    return inference_df


def plot_bootstrap_odds_ratios(inference_df, top_n=None):
    """
    Generates a separate forest plot visualization for the Odds Ratios and 95% CIs.
    Optionally allows filtering for the top N features for clean slide presentation.
    """
    plot_df = inference_df.copy()
    if top_n:
        # Take top and bottom extremes or just the highest ranking features
        plot_df = plot_df.head(top_n)

    # Sort ascending for horizontal bar plotting (so highest appears at the top of the chart)
    plot_df = plot_df.sort_values(by="Odds Ratio", ascending=True)

    plt.figure(figsize=(10, max(6, len(plot_df) * 0.35)))
    
    # Calculate error bar deltas for matplotlib
    y_pos = np.arange(len(plot_df))
    err_lower = plot_df["Odds Ratio"] - plot_df["95% CI Lower"]
    err_upper = plot_df["95% CI Upper"] - plot_df["Odds Ratio"]
    asymmetric_err = [err_lower, err_upper]

    plt.errorbar(
        plot_df["Odds Ratio"], y_pos, 
        xerr=asymmetric_err, fmt='o', color='firebrick', 
        ecolor='gray', elinewidth=1.5, capsize=3
    )

    # Reference line at OR = 1.0 (Null effect)
    plt.axvline(x=1.0, color='black', linestyle='--', linewidth=1, alpha=0.7)

    plt.yticks(y_pos, plot_df["Feature"])
    plt.xlabel("Odds Ratio (95% Confidence Interval)", fontsize=11, fontweight='bold')
    plt.title("Bootstrapped Odds Ratios (Weighted Full Model)", fontsize=13, fontweight='bold', pad=15)
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_bootstrap_odds_ratios_by_magnitude_linear(inference_df, top_n=15):
  """Generates a forest plot showing the top N features ranked by

  their magnitude (distance from center at OR = 1.0), plotted on a
  standard linear scale using the original Odds Ratio values.
  """
  plot_df = inference_df.copy()

  # 1. Calculate distance from center using log-odds to correctly rank magnitude
  plot_df['Distance'] = np.abs(np.log(plot_df['Odds Ratio']))

  # 2. Sort by magnitude descending, then take the top N
  plot_df = plot_df.sort_values(by='Distance', ascending=False)
  if top_n:
    plot_df = plot_df.head(top_n)

  # 3. Sort ascending so the largest magnitude lands at the top of the horizontal chart
  plot_df = plot_df.sort_values(by='Distance', ascending=True)

  plt.figure(figsize=(10, max(6, len(plot_df) * 0.35)))

  # Calculate error bar deltas for matplotlib using original OR values
  y_pos = np.arange(len(plot_df))
  err_lower = plot_df['Odds Ratio'] - plot_df['95% CI Lower']
  err_upper = plot_df['95% CI Upper'] - plot_df['Odds Ratio']
  asymmetric_err = [err_lower, err_upper]

  plt.errorbar(
      plot_df['Odds Ratio'],
      y_pos,
      xerr=asymmetric_err,
      fmt='o',
      color='firebrick',
      ecolor='gray',
      elinewidth=1.5,
      capsize=3,
  )

  # Reference line at OR = 1.0 (Null effect center)
  plt.axvline(x=1.0, color='black', linestyle='--', linewidth=1, alpha=0.7)

  # Explicitly using linear scale (default, but stated clearly)
  plt.xscale('linear')

  plt.yticks(y_pos, plot_df['Feature'])
  plt.xlabel(
      'Odds Ratio (Linear Scale, 95% Confidence Interval)',
      fontsize=11,
      fontweight='bold',
  )
  plt.title(
      f'Top {top_n} Odds Ratios Ranked by Magnitude (Linear Scale)',
      fontsize=13,
      fontweight='bold',
      pad=15,
  )
  plt.grid(axis='x', linestyle=':', alpha=0.6)
  plt.tight_layout()
  plt.show()