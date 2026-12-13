"""
evaluate.py – Compute AUC, Gini, KS, Brier score; calibration curves.
Metrics computed globally and per thin-file group.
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
from sklearn.metrics import (
    roc_auc_score, brier_score_loss, roc_curve
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")


def ks_statistic(y_true, y_prob):
    """Kolmogorov-Smirnov statistic."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return np.max(tpr - fpr)


def gini_from_auc(auc):
    return 2 * auc - 1


def compute_metrics(y_true, y_prob):
    """Return dict with AUC, Gini, KS, Brier."""
    auc = roc_auc_score(y_true, y_prob)
    return {
        "AUC": round(auc, 4),
        "Gini": round(gini_from_auc(auc), 4),
        "KS": round(ks_statistic(y_true, y_prob), 4),
        "Brier": round(brier_score_loss(y_true, y_prob), 4),
    }


def plot_roc_curves(results, y_test, save_path=None):
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, probs in results.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves – Test Set")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(results, y_test, save_path=None):
    """Plot calibration curves before calibration."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, probs in results.items():
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "s-", label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curves – Test Set")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_all():
    """Load models, predict on test set, compute metrics globally and by thin-file."""
    test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
    train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))

    with open(os.path.join(PROCESSED, "feature_cols.txt")) as f:
        feature_cols = [line.strip() for line in f if line.strip()]

    X_test = test[feature_cols]
    y_test = test["TARGET"].astype(int)
    thin_file = test["THIN_FILE"].astype(int)

    # Load models
    models = {}
    for name in ["logistic", "lightgbm", "xgboost"]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)

    # Predict
    results = {}
    for name, model in models.items():
        X = X_test.copy()
        if name == "logistic":
            X = X.fillna(train[feature_cols].median())
        results[name] = model.predict_proba(X)[:, 1]

    # Metrics
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_metrics = {}
    for name, probs in results.items():
        m = {"Overall": compute_metrics(y_test, probs)}
        # Thin-file vs non-thin-file
        mask_thin = thin_file == 1
        mask_bureau = thin_file == 0
        if mask_thin.sum() > 50:
            m["Thin-file"] = compute_metrics(y_test[mask_thin], probs[mask_thin])
        if mask_bureau.sum() > 50:
            m["Bureau-history"] = compute_metrics(y_test[mask_bureau], probs[mask_bureau])
        all_metrics[name] = m

    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS (Test Set)")
    print("=" * 70)
    for name, groups in all_metrics.items():
        for group, metrics in groups.items():
            print(f"{name:15s} | {group:15s} | " +
                  " | ".join(f"{k}={v}" for k, v in metrics.items()))
    print("=" * 70)

    # Save JSON
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Plots
    plot_roc_curves(results, y_test,
                    save_path=os.path.join(FIGURES_DIR, "roc_curves.png"))
    plot_calibration(results, y_test,
                     save_path=os.path.join(FIGURES_DIR, "calibration_curves.png"))

    # Calibration with isotonic
    print("\nCalibration (isotonic) on test set:")
    X_train_feat = train[feature_cols]
    y_train = train["TARGET"].astype(int)

    calibrated_results = {}
    for name, model in models.items():
        X_tr = X_train_feat.copy()
        X_te = X_test.copy()
        if name == "logistic":
            X_tr = X_tr.fillna(X_train_feat.median())
            X_te = X_te.fillna(X_train_feat.median())
        cal = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
        cal.fit(X_tr, y_train)
        cal_probs = cal.predict_proba(X_te)[:, 1]
        calibrated_results[name + " (calibrated)"] = cal_probs
        m = compute_metrics(y_test, cal_probs)
        print(f"  {name:15s} calibrated – " +
              " | ".join(f"{k}={v}" for k, v in m.items()))

    plot_calibration(
        {**results, **calibrated_results}, y_test,
        save_path=os.path.join(FIGURES_DIR, "calibration_curves_with_isotonic.png")
    )

    print(f"\nFigures saved to {FIGURES_DIR}/")
    return all_metrics, results


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    evaluate_all()
