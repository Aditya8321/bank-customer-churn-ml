from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, precision_recall_curve

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_roc(y_true: np.ndarray, prob: np.ndarray, outpath: str):
    _ensure_dir(outpath)
    fpr, tpr, _ = roc_curve(y_true, prob)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1])
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def plot_pr(y_true: np.ndarray, prob: np.ndarray, outpath: str):
    _ensure_dir(outpath)
    p, r, _ = precision_recall_curve(y_true, prob)
    plt.figure()
    plt.plot(r, p)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def plot_roi_curve(roi_df: pd.DataFrame, outpath: str):
    _ensure_dir(outpath)
    plt.figure()
    plt.plot(roi_df["k"], roi_df["roi"])
    plt.title("Retention Campaign ROI vs Target Fraction")
    plt.xlabel("Top-K Fraction Targeted")
    plt.ylabel("ROI")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
