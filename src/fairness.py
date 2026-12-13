"""
fairness.py – Fairlearn metrics and ThresholdOptimizer mitigation.
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
)
from fairlearn.postprocessing import ThresholdOptimizer

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
SEED = 42


def acceptance_rate(y_true, y_pred):
    """Fraction predicted as 'accepted' (non-default)."""
    return (y_pred == 0).mean()


def false_rejection_rate(y_true, y_pred):
    """Among actual non-defaulters (good borrowers), fraction rejected."""
    good = y_true == 0
    if good.sum() == 0:
        return 0.0
    return (y_pred[good] == 1).mean()


def compute_fairness_metrics(y_true, y_prob, sensitive, threshold=0.5):
    """Compute fairness metrics for a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)

    dpd = demographic_parity_difference(
        y_true, y_pred, sensitive_features=sensitive
    )
    eod = equalized_odds_difference(
        y_true, y_pred, sensitive_features=sensitive
    )

    mf = MetricFrame(
        metrics={
            "acceptance_rate": acceptance_rate,
            "false_rejection_rate": false_rejection_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    return {
        "demographic_parity_diff": round(float(dpd), 4),
        "equalized_odds_diff": round(float(eod), 4),
        "group_metrics": mf.by_group.to_dict(),
    }


def find_threshold_for_acceptance_rate(y_prob, target_rate=0.80):
    """Find threshold that yields approximately target acceptance rate."""
    thresholds = np.linspace(0.01, 0.99, 500)
    best_t = 0.5
    best_diff = 1.0
    for t in thresholds:
        rate = (y_prob < t).mean()
        diff = abs(rate - target_rate)
        if diff < best_diff:
            best_diff = diff
            best_t = t
    return best_t


def run_fairness_analysis():
    """Run full fairness analysis on test set."""
    test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
    train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))

    with open(os.path.join(PROCESSED, "feature_cols.txt")) as f:
        feature_cols = [line.strip() for line in f if line.strip()]

    X_test = test[feature_cols]
    y_test = test["TARGET"].astype(int)

    # Load models
    models = {}
    for name in ["logistic", "lightgbm", "xgboost"]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)

    # Sensitive attributes
    sensitive_attrs = {
        "Gender": test["CODE_GENDER"].map({0: "Female", 1: "Male"}).fillna("Unknown"),
        "Age_Group": test["AGE_GROUP"].fillna("Unknown"),
        "Thin_File": test["THIN_FILE"].map({0: "Bureau-history", 1: "Thin-file"}),
    }

    all_fairness = {}

    for model_name, model in models.items():
        X = X_test.copy()
        if model_name == "logistic":
            X = X.fillna(train[feature_cols].median())
        y_prob = model.predict_proba(X)[:, 1]

        # Find threshold for ~80% acceptance rate
        threshold = find_threshold_for_acceptance_rate(y_prob, target_rate=0.80)
        print(f"\n{model_name}: threshold={threshold:.4f} for ~80% acceptance rate")

        model_fairness = {}
        for attr_name, attr_values in sensitive_attrs.items():
            metrics = compute_fairness_metrics(y_test, y_prob, attr_values, threshold)
            model_fairness[attr_name] = metrics
            print(f"  {attr_name}: DPD={metrics['demographic_parity_diff']:.4f}, "
                  f"EOD={metrics['equalized_odds_diff']:.4f}")

        all_fairness[model_name] = model_fairness

    # ThresholdOptimizer mitigation on best model (LightGBM)
    print("\n" + "=" * 60)
    print("ThresholdOptimizer mitigation (LightGBM, sensitive=Thin_File)")
    print("=" * 60)

    lgb_model = models["lightgbm"]
    X_train_feat = train[feature_cols]
    y_train = train["TARGET"].astype(int)
    sensitive_train = train["THIN_FILE"].map({0: "Bureau-history", 1: "Thin-file"})
    sensitive_test = sensitive_attrs["Thin_File"]

    to = ThresholdOptimizer(
        estimator=lgb_model,
        constraints="demographic_parity",
        objective="balanced_accuracy_score",
        prefit=True,
    )
    to.fit(X_train_feat, y_train, sensitive_features=sensitive_train)
    y_pred_mitigated = to.predict(X_test, sensitive_features=sensitive_test)

    # Metrics after mitigation
    # For AUC we need probabilities – use interpolated thresholds
    auc_before = roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:, 1])

    dpd_after = demographic_parity_difference(
        y_test, y_pred_mitigated, sensitive_features=sensitive_test
    )
    eod_after = equalized_odds_difference(
        y_test, y_pred_mitigated, sensitive_features=sensitive_test
    )

    # Approximate AUC after mitigation (binary predictions only)
    from sklearn.metrics import balanced_accuracy_score, accuracy_score
    acc_after = accuracy_score(y_test, y_pred_mitigated)
    bacc_after = balanced_accuracy_score(y_test, y_pred_mitigated)

    mitigation_results = {
        "before": {
            "AUC": round(float(auc_before), 4),
            "DPD_thin_file": round(float(all_fairness["lightgbm"]["Thin_File"]["demographic_parity_diff"]), 4),
            "EOD_thin_file": round(float(all_fairness["lightgbm"]["Thin_File"]["equalized_odds_diff"]), 4),
        },
        "after_ThresholdOptimizer": {
            "accuracy": round(float(acc_after), 4),
            "balanced_accuracy": round(float(bacc_after), 4),
            "DPD_thin_file": round(float(dpd_after), 4),
            "EOD_thin_file": round(float(eod_after), 4),
        },
    }

    print(f"Before:  AUC={auc_before:.4f}, DPD={all_fairness['lightgbm']['Thin_File']['demographic_parity_diff']:.4f}")
    print(f"After:   Acc={acc_after:.4f}, BalAcc={bacc_after:.4f}, DPD={dpd_after:.4f}")

    # Save
    all_fairness["mitigation"] = mitigation_results
    with open(os.path.join(RESULTS_DIR, "fairness_metrics.json"), "w") as f:
        json.dump(all_fairness, f, indent=2, default=str)

    # Plot: acceptance rates by group
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, (attr_name, attr_values) in enumerate(sensitive_attrs.items()):
        ax = axes[idx]
        for model_name in models:
            X = X_test.copy()
            if model_name == "logistic":
                X = X.fillna(train[feature_cols].median())
            y_prob = models[model_name].predict_proba(X)[:, 1]
            threshold = find_threshold_for_acceptance_rate(y_prob, 0.80)
            y_pred = (y_prob < threshold).astype(int)  # accepted = predicted non-default

            groups = attr_values.unique()
            rates = []
            for g in sorted(groups, key=str):
                mask = attr_values == g
                rates.append((y_pred[mask] == 1).mean())

            ax.bar(
                np.arange(len(groups)) + 0.25 * list(models.keys()).index(model_name),
                rates,
                width=0.25,
                label=model_name,
            )
        ax.set_xticks(np.arange(len(groups)) + 0.25)
        ax.set_xticklabels(sorted(groups, key=str), rotation=15)
        ax.set_ylabel("Acceptance Rate")
        ax.set_title(f"By {attr_name}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Acceptance Rates by Sensitive Attribute (~80% target)", fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fairness_acceptance_rates.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nFairness results saved to {RESULTS_DIR}/fairness_metrics.json")
    return all_fairness


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    run_fairness_analysis()
