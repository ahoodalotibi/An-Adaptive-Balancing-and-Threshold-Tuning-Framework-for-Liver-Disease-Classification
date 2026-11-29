"""Metrics and ABTT threshold optimisation, copied from notebooks 02 and 03 (section 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)

HIGH_RECALL_TARGETS = [0.90, 0.88, 0.85, 0.83, 0.80]
MIN_SPECIFICITY = 0.40


def compute_metrics(y_true, y_proba, threshold=0.50):
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    recall = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    gmean = np.sqrt(recall * specificity)

    return {
        "Accuracy": accuracy,
        "Recall": recall,
        "Specificity": specificity,
        "Precision": precision,
        "F1": f1,
        "GMean": gmean,
        "MCC": mcc,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def optimize_threshold(
    y_val_true,
    y_val_proba,
    recall_targets=HIGH_RECALL_TARGETS,
    min_specificity=MIN_SPECIFICITY,
):
    """ABTT clinical threshold rule (identical in notebooks 02 and 03).

    Scan thresholds 0.05..0.90; take the first recall target that some threshold
    reaches while keeping specificity >= ``min_specificity``; among those pick the
    best by MCC -> GMean -> Specificity -> Recall. Fallback: max MCC -> GMean -> Recall.
    """
    thresholds = np.arange(0.05, 0.91, 0.01)

    rows = []
    for t in thresholds:
        m = compute_metrics(y_val_true, y_val_proba, threshold=t)
        rows.append(
            {
                "threshold": t,
                "Recall": m["Recall"],
                "Specificity": m["Specificity"],
                "GMean": m["GMean"],
                "MCC": m["MCC"],
                "F1": m["F1"],
                "Accuracy": m["Accuracy"],
            }
        )

    thr_df = pd.DataFrame(rows)

    selected = None
    selected_rule = None

    for rt in recall_targets:
        candidates = thr_df[(thr_df["Recall"] >= rt) & (thr_df["Specificity"] >= min_specificity)]
        if len(candidates) > 0:
            selected = candidates.sort_values(
                by=["MCC", "GMean", "Specificity", "Recall"], ascending=False
            ).iloc[0]
            selected_rule = f"Recall≥{rt:.2f}, Specificity≥{min_specificity:.2f}"
            break

    if selected is None:
        selected = thr_df.sort_values(by=["MCC", "GMean", "Recall"], ascending=False).iloc[0]
        selected_rule = "Fallback: Max MCC → GMean → Recall"

    return float(selected["threshold"]), selected_rule, thr_df
