"""
data.py – Load and merge raw Home Credit data, define thin-file flag.
"""

import os
import pandas as pd
import numpy as np

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def load_application(path=None):
    """Load application_train.csv with basic type fixes."""
    if path is None:
        path = os.path.join(RAW, "application_train.csv")
    df = pd.read_csv(path)
    # Fix DAYS columns (negative in raw data = days before application)
    for col in ["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH"]:
        if col in df.columns:
            df[col] = df[col].abs()
    # DAYS_EMPLOYED 365243 is a sentinel for unemployed
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    return df


def load_bureau(path=None):
    """Load bureau.csv and compute per-applicant aggregates."""
    if path is None:
        path = os.path.join(RAW, "bureau.csv")
    bureau = pd.read_csv(path)

    agg = bureau.groupby("SK_ID_CURR").agg(
        bureau_count=("SK_ID_BUREAU", "count"),
        bureau_active_count=("CREDIT_ACTIVE", lambda x: (x == "Active").sum()),
        bureau_closed_count=("CREDIT_ACTIVE", lambda x: (x == "Closed").sum()),
        bureau_days_credit_mean=("DAYS_CREDIT", "mean"),
        bureau_days_credit_enddate_mean=("DAYS_CREDIT_ENDDATE", "mean"),
        bureau_amt_credit_sum=("AMT_CREDIT_SUM", "sum"),
        bureau_amt_credit_sum_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_amt_credit_sum_overdue=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        bureau_credit_day_overdue_max=("CREDIT_DAY_OVERDUE", "max"),
    )
    return agg


def load_previous_application(path=None):
    """Load previous_application.csv and compute per-applicant aggregates."""
    if path is None:
        path = os.path.join(RAW, "previous_application.csv")
    prev = pd.read_csv(path)

    agg = prev.groupby("SK_ID_CURR").agg(
        prev_app_count=("SK_ID_PREV", "count"),
        prev_app_approved=("NAME_CONTRACT_STATUS", lambda x: (x == "Approved").sum()),
        prev_app_refused=("NAME_CONTRACT_STATUS", lambda x: (x == "Refused").sum()),
        prev_amt_application_mean=("AMT_APPLICATION", "mean"),
        prev_amt_credit_mean=("AMT_CREDIT", "mean"),
        prev_days_decision_mean=("DAYS_DECISION", "mean"),
    )
    agg["prev_approval_rate"] = agg["prev_app_approved"] / agg["prev_app_count"]
    return agg


def load_installments(path=None):
    """Load installments_payments.csv and compute payment behaviour aggregates."""
    if path is None:
        path = os.path.join(RAW, "installments_payments.csv")
    inst = pd.read_csv(path)

    # Payment delay: positive = late
    inst["PAYMENT_DELAY"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    # Payment shortfall: positive = underpaid
    inst["PAYMENT_SHORTFALL"] = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]

    agg = inst.groupby("SK_ID_CURR").agg(
        inst_count=("SK_ID_PREV", "count"),
        inst_mean_delay=("PAYMENT_DELAY", "mean"),
        inst_max_delay=("PAYMENT_DELAY", "max"),
        inst_late_count=("PAYMENT_DELAY", lambda x: (x > 0).sum()),
        inst_mean_shortfall=("PAYMENT_SHORTFALL", "mean"),
        inst_max_shortfall=("PAYMENT_SHORTFALL", "max"),
    )
    agg["inst_late_ratio"] = agg["inst_late_count"] / agg["inst_count"]
    return agg


def build_dataset():
    """Merge all sources, create thin-file flag, save to processed/."""
    print("Loading application_train.csv ...")
    app = load_application()

    print("Loading bureau.csv aggregates ...")
    bureau_agg = load_bureau()

    print("Loading previous_application.csv aggregates ...")
    prev_agg = load_previous_application()

    print("Loading installments_payments.csv aggregates ...")
    inst_agg = load_installments()

    # Thin-file flag: applicants with NO bureau history
    ids_with_bureau = set(bureau_agg.index)
    app["THIN_FILE"] = (~app["SK_ID_CURR"].isin(ids_with_bureau)).astype(int)
    print(f"Thin-file borrowers: {app['THIN_FILE'].sum()} / {len(app)} "
          f"({app['THIN_FILE'].mean():.1%})")

    # Merge
    df = app.merge(bureau_agg, on="SK_ID_CURR", how="left")
    df = df.merge(prev_agg, on="SK_ID_CURR", how="left")
    df = df.merge(inst_agg, on="SK_ID_CURR", how="left")

    os.makedirs(PROCESSED, exist_ok=True)
    out_path = os.path.join(PROCESSED, "dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved merged dataset: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    return df


if __name__ == "__main__":
    build_dataset()
