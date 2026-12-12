"""Model builders and evaluation helpers for the late-delivery model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier


def make_logreg(numeric: list[str], categorical: list[str]) -> Pipeline:
    """Baseline: fill gaps, scale numbers, one-hot encode categories, balanced logistic regression."""
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), categorical),
    ])
    return Pipeline([("pre", pre),
                     ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))])


def make_xgb(numeric: list[str], categorical: list[str], scale_pos_weight: float, **params) -> Pipeline:
    """XGBoost: numbers as they are (it handles gaps itself), categories as integer codes."""
    pre = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), categorical),
    ], verbose_feature_names_out=False)
    defaults = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, min_child_weight=20, reg_lambda=10)
    defaults.update(params)
    model = XGBClassifier(**defaults, scale_pos_weight=scale_pos_weight,
                          eval_metric="aucpr", random_state=42, n_jobs=-1)
    return Pipeline([("pre", pre), ("model", model)])


def best_f1_threshold(y_true, proba) -> float:
    """Probability cut-off that maximises F1 (pick it on validation data, never on test)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def evaluate(y_true, proba, threshold: float) -> dict:
    """Threshold-free scores (PR-AUC, ROC-AUC) plus precision/recall/F1 at a given threshold."""
    pred = (proba >= threshold).astype(int)
    return {
        "PR-AUC": average_precision_score(y_true, proba),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "flagged_share": pred.mean(),
    }


def capture_at_top(y_true, proba, shares=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    """If we flag the riskiest X% of orders, what share of all late orders do we catch?"""
    y = np.asarray(y_true)
    order = np.argsort(-np.asarray(proba))
    rows = []
    for s in shares:
        k = int(round(len(y) * s))
        caught = y[order[:k]].sum()
        rows.append({"flag_top": s, "late_caught": caught / y.sum(), "precision": caught / k,
                     "threshold": float(np.asarray(proba)[order[k - 1]])})
    return pd.DataFrame(rows)
