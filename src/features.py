"""
features.py – Feature engineering: classic ratios, alternative data selection,
WoE/IV for scorecard, train/val/test split.
"""

import os
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
SEED = 42

# ── Feature lists ────────────────────────────────────────────────────────────

CLASSIC_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_GOODS_RATIO",
    "AGE_YEARS",
    "EMPLOYMENT_YEARS",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
]

ALTERNATIVE_FEATURES = [
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    # Bureau aggregates
    "bureau_count",
    "bureau_active_count",
    "bureau_closed_count",
    "bureau_days_credit_mean",
    "bureau_amt_credit_sum",
    "bureau_amt_credit_sum_debt",
    "bureau_amt_credit_sum_overdue",
    "bureau_credit_day_overdue_max",
    # Previous application aggregates
    "prev_app_count",
    "prev_app_approved",
    "prev_app_refused",
    "prev_approval_rate",
    "prev_amt_application_mean",
    # Installment behaviour
    "inst_count",
    "inst_mean_delay",
    "inst_max_delay",
    "inst_late_count",
    "inst_late_ratio",
    "inst_mean_shortfall",
]

CATEGORICAL_FOR_ENCODE = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
]

ALL_FEATURES = CLASSIC_FEATURES + ALTERNATIVE_FEATURES


def engineer_features(df):
    """Add derived columns."""
    df = df.copy()
    df["AGE_YEARS"] = df["DAYS_BIRTH"] / 365.25
    df["EMPLOYMENT_YEARS"] = df["DAYS_EMPLOYED"] / 365.25
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / (df["AMT_GOODS_PRICE"] + 1)
    # Age group for fairness analysis
    df["AGE_GROUP"] = pd.cut(
        df["AGE_YEARS"],
        bins=[0, 30, 45, 60, 100],
        labels=["<30", "30-45", "45-60", "60+"],
    )
    return df


def compute_woe_iv(df, feature, target="TARGET", bins=10):
    """Compute Weight of Evidence and Information Value for a numeric feature."""
    df_tmp = df[[feature, target]].dropna()
    if df_tmp.empty:
        return pd.DataFrame(), 0.0

    try:
        df_tmp["bin"] = pd.qcut(df_tmp[feature], q=bins, duplicates="drop")
    except ValueError:
        df_tmp["bin"] = pd.cut(df_tmp[feature], bins=min(bins, 5), duplicates="drop")

    grouped = df_tmp.groupby("bin", observed=True)[target].agg(["sum", "count"])
    grouped.columns = ["bad", "total"]
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_bad = grouped["bad"].sum()
    total_good = grouped["good"].sum()

    if total_bad == 0 or total_good == 0:
        return pd.DataFrame(), 0.0

    grouped["bad_pct"] = grouped["bad"] / total_bad
    grouped["good_pct"] = grouped["good"] / total_good

    # Avoid log(0)
    eps = 1e-6
    grouped["bad_pct"] = grouped["bad_pct"].clip(lower=eps)
    grouped["good_pct"] = grouped["good_pct"].clip(lower=eps)

    grouped["woe"] = np.log(grouped["good_pct"] / grouped["bad_pct"])
    grouped["iv"] = (grouped["good_pct"] - grouped["bad_pct"]) * grouped["woe"]

    iv = grouped["iv"].sum()
    return grouped, iv


def select_features_by_iv(df, features, target="TARGET", iv_threshold=0.02):
    """Select features with IV > threshold."""
    results = []
    for feat in features:
        if feat not in df.columns:
            continue
        if df[feat].dtype in ["object", "category"]:
            continue
        _, iv = compute_woe_iv(df, feat, target)
        results.append({"feature": feat, "iv": iv})

    iv_df = pd.DataFrame(results).sort_values("iv", ascending=False)
    selected = iv_df[iv_df["iv"] >= iv_threshold]["feature"].tolist()
    return selected, iv_df


def encode_categoricals(df, categoricals=None):
    """Simple label encoding for categoricals (tree models handle this)."""
    df = df.copy()
    if categoricals is None:
        categoricals = CATEGORICAL_FOR_ENCODE
    for col in categoricals:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes.replace(-1, np.nan)
    return df


def prepare_splits(df=None, target="TARGET", test_size=0.15, val_size=0.15):
    """
    Load processed dataset, engineer features, split into train/val/test.
    Saves splits to data/processed/.
    """
    if df is None:
        df = pd.read_csv(os.path.join(PROCESSED, "dataset.csv"))

    df = engineer_features(df)
    df = encode_categoricals(df)

    # Determine available features
    available = [f for f in ALL_FEATURES if f in df.columns]
    # Add encoded categoricals
    cat_features = [c for c in CATEGORICAL_FOR_ENCODE if c in df.columns]
    feature_cols = available + cat_features

    # Keep only rows with target
    df = df.dropna(subset=[target])

    # Store sensitive attributes for fairness
    sensitive_cols = ["CODE_GENDER", "AGE_GROUP", "THIN_FILE"]

    # Split: stratified on target
    X = df[feature_cols + ["SK_ID_CURR"] + sensitive_cols].copy()
    y = df[target].astype(int)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev,
        test_size=val_size / (1 - test_size),
        random_state=SEED,
        stratify=y_dev,
    )

    # Save
    for name, Xs, ys in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        out = Xs.copy()
        out[target] = ys
        out.to_csv(os.path.join(PROCESSED, f"{name}.csv"), index=False)
        print(f"{name}: {out.shape[0]} rows, default rate = {ys.mean():.4f}")

    # Save feature list
    with open(os.path.join(PROCESSED, "feature_cols.txt"), "w") as f:
        f.write("\n".join(feature_cols))

    print(f"Features used: {len(feature_cols)}")
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_cols


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    prepare_splits()
