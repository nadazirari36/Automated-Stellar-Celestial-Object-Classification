"""
Evaluation metrics and scientific validation module for astronomical classification.
Provides rigorous multi-class astronomical performance metrics, confusion matrices,
calibration metrics, and slice-based analysis.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    log_loss,
)

logger = logging.getLogger(__name__)


def compute_astronomical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    classes: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics for astronomical evaluation.
    """
    if classes is None:
        classes = sorted(list(set(y_true)))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
    per_class_prec = precision_score(y_true, y_pred, average=None, labels=classes, zero_division=0)

    metrics = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "per_class": {
            cls: {
                "precision": float(per_class_prec[idx]),
                "recall": float(per_class_rec[idx]),
                "f1": float(per_class_f1[idx]),
            }
            for idx, cls in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "classes": classes,
    }

    if y_prob is not None:
        try:
            # Multi-class ROC-AUC (OvR macro and weighted)
            roc_macro = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            roc_weighted = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
            loss = float(log_loss(y_true, y_prob))
            metrics["roc_auc_macro"] = roc_macro
            metrics["roc_auc_weighted"] = roc_weighted
            metrics["log_loss"] = loss
        except Exception as e:
            logger.warning(f"Could not compute ROC-AUC / Log-Loss: {e}")
            metrics["roc_auc_macro"] = None
            metrics["roc_auc_weighted"] = None
            metrics["log_loss"] = None

    return metrics


def evaluate_by_magnitude_bin(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mag_col: str = "r",
    bins: Optional[List[float]] = None
) -> pd.DataFrame:
    """
    Evaluate classification performance as a function of apparent magnitude.
    Demonstrates model performance degradation toward survey faint limit.
    """
    if bins is None:
        bins = [14.0, 18.0, 19.5, 20.5, 21.5, 23.0]

    results = []
    mag_vals = df_test[mag_col].values
    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        mask = (mag_vals >= low) & (mag_vals < high)
        n_obs = int(mask.sum())
        if n_obs < 10:
            continue
        acc = float(accuracy_score(y_true[mask], y_pred[mask]))
        f1 = float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0))
        results.append({
            "mag_bin": f"{low:.1f} - {high:.1f}",
            "mag_min": low,
            "mag_max": high,
            "count": n_obs,
            "accuracy": acc,
            "macro_f1": f1
        })
    return pd.DataFrame(results)
