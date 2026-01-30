from __future__ import annotations
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    f1_score, precision_score, recall_score,
    brier_score_loss
)

def pick_threshold_by_f1(y_true: np.ndarray, prob: np.ndarray) -> float:
    precis, rec, thr = precision_recall_curve(y_true, prob)
    # precision_recall_curve returns thresholds of length-1
    f1s = (2 * precis[:-1] * rec[:-1]) / (precis[:-1] + rec[:-1] + 1e-12)
    idx = int(np.nanargmax(f1s))
    return float(thr[idx])

def classification_report_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict:
    roc_auc = float(roc_auc_score(y_true, prob))
    pr_auc = float(average_precision_score(y_true, prob))
    thr = pick_threshold_by_f1(y_true, prob)
    pred = (prob >= thr).astype(int)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold_f1": float(thr),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
    }

def lift_at_k(y_true: np.ndarray, prob: np.ndarray, k: float) -> dict:
    """
    Lift@K%: how many churners captured in top K% scored vs random.
    """
    n = len(y_true)
    top_n = max(1, int(np.floor(k * n)))
    order = np.argsort(-prob)
    top_idx = order[:top_n]
    base_rate = y_true.mean()
    capture_rate = y_true[top_idx].mean() if top_n > 0 else 0.0
    lift = (capture_rate / base_rate) if base_rate > 0 else np.nan
    return {
        "k": k,
        "top_n": top_n,
        "base_rate": float(base_rate),
        "top_rate": float(capture_rate),
        "lift": float(lift),
        "churners_captured": int(y_true[top_idx].sum()),
        "total_churners": int(y_true.sum()),
        "capture_pct": float(y_true[top_idx].sum() / (y_true.sum() + 1e-12)),
    }

def lift_table(y_true: np.ndarray, prob: np.ndarray, ks=(0.05,0.10,0.20)) -> pd.DataFrame:
    rows = [lift_at_k(y_true, prob, k) for k in ks]
    return pd.DataFrame(rows)
