"""
models.py – Train logistic scorecard, LightGBM and XGBoost.
"""

import os
import warnings
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
SEED = 42


def _load_splits():
    """Load train/val/test CSVs and feature list."""
    train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
    val = pd.read_csv(os.path.join(PROCESSED, "val.csv"))
    test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))

    with open(os.path.join(PROCESSED, "feature_cols.txt")) as f:
        feature_cols = [line.strip() for line in f if line.strip()]

    return train, val, test, feature_cols


def train_logistic(X_train, y_train, X_val, y_val):
    """Logistic Regression scorecard with scaling."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=0.1, max_iter=1000, random_state=SEED, solver="lbfgs"
        )),
    ])
    # Fill NaN with median for logistic
    X_tr = X_train.fillna(X_train.median())
    X_v = X_val.fillna(X_train.median())

    pipe.fit(X_tr, y_train)
    val_score = pipe.predict_proba(X_v)[:, 1]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_val, val_score)
    print(f"Logistic Regression – Val AUC: {auc:.4f}")
    return pipe


def train_lightgbm(X_train, y_train, X_val, y_val, n_trials=30):
    """LightGBM with Optuna tuning."""
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "n_jobs": -1,
            "random_state": SEED,
            "scale_pos_weight": scale_pos,
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "num_leaves": trial.suggest_int("num_leaves", 15, 80),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        preds = model.predict_proba(X_val)[:, 1]
        from sklearn.metrics import roc_auc_score
        return roc_auc_score(y_val, preds)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    best.update({
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "n_jobs": -1,
        "random_state": SEED,
        "scale_pos_weight": scale_pos,
    })
    model = lgb.LGBMClassifier(**best)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    preds = model.predict_proba(X_val)[:, 1]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_val, preds)
    print(f"LightGBM – Val AUC: {auc:.4f} (best trial: {study.best_value:.4f})")
    return model


def train_xgboost(X_train, y_train, X_val, y_val, n_trials=30):
    """XGBoost with Optuna tuning."""
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    def objective(trial):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "verbosity": 0,
            "n_jobs": -1,
            "random_state": SEED,
            "scale_pos_weight": scale_pos,
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = xgb.XGBClassifier(**params, enable_categorical=False)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        preds = model.predict_proba(X_val)[:, 1]
        from sklearn.metrics import roc_auc_score
        return roc_auc_score(y_val, preds)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    best.update({
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "verbosity": 0,
        "n_jobs": -1,
        "random_state": SEED,
        "scale_pos_weight": scale_pos,
    })
    model = xgb.XGBClassifier(**best, enable_categorical=False)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    preds = model.predict_proba(X_val)[:, 1]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_val, preds)
    print(f"XGBoost – Val AUC: {auc:.4f} (best trial: {study.best_value:.4f})")
    return model


def train_all():
    """Train all 3 models and save them."""
    train, val, test, feature_cols = _load_splits()

    X_train = train[feature_cols]
    y_train = train["TARGET"]
    X_val = val[feature_cols]
    y_val = val["TARGET"]

    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print("Training Logistic Regression ...")
    lr_model = train_logistic(X_train, y_train, X_val, y_val)

    print("=" * 60)
    print("Training LightGBM (30 Optuna trials) ...")
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val, n_trials=30)

    print("=" * 60)
    print("Training XGBoost (30 Optuna trials) ...")
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val, n_trials=30)

    # Save models
    for name, model in [("logistic", lr_model), ("lightgbm", lgb_model), ("xgboost", xgb_model)]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f)
        print(f"Saved {path}")

    return lr_model, lgb_model, xgb_model


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    train_all()
