"""ABTT – Adaptive Balancing and Threshold Tuning. Notebook 02, sections 8 and 9, ported unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from core.framework.settings import FrameworkSettings
from core.metrics import compute_metrics, optimize_threshold

optuna.logging.set_verbosity(optuna.logging.WARNING)

CANDIDATE_BALANCING_METHODS = ["NONE", "SMOTE", "ADASYN", "BORDERLINE_SMOTE", "SMOTETOMEK", "SMOTEENN"]


def get_sampler(method, random_state=42):
    if method == "NONE":
        return None
    if method == "SMOTE":
        return SMOTE(random_state=random_state, k_neighbors=5)
    if method == "ADASYN":
        return ADASYN(random_state=random_state, n_neighbors=5)
    if method == "BORDERLINE_SMOTE":
        return BorderlineSMOTE(random_state=random_state, k_neighbors=5, m_neighbors=10)
    if method == "SMOTETOMEK":
        return SMOTETomek(random_state=random_state)
    if method == "SMOTEENN":
        return SMOTEENN(random_state=random_state)
    raise ValueError(f"Unknown method: {method}")


@dataclass
class ABTTResult:
    comparison: pd.DataFrame
    balancing_method: str
    selection_rule: str
    rf_params: dict
    validation_threshold: float
    validation_threshold_rule: str
    validation_metrics: dict
    threshold_curve: pd.DataFrame


def run_abtt(X_train_sel, y_train_arr, X_val_sel, y_val_arr, s: FrameworkSettings, log=print) -> ABTTResult:
    RANDOM_STATE = s.random_state
    CV_FOLDS = s.cv_folds
    HIGH_RECALL_TARGETS, MIN_SPECIFICITY = s.high_recall_targets, s.min_specificity

    def build_rf_pipeline(params, balancing_method):
        rf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        sampler = get_sampler(balancing_method, RANDOM_STATE)
        if sampler is None:
            return rf
        return ImbPipeline([("sampler", sampler), ("model", rf)])

    def abtt_cv_score(params, balancing_method, X_data, y_data):
        X_np = np.asarray(X_data)
        y_np = np.asarray(y_data)
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_scores, fold_metrics = [], []
        for tr_idx, va_idx in cv.split(X_np, y_np):
            X_tr, X_va = X_np[tr_idx], X_np[va_idx]
            y_tr, y_va = y_np[tr_idx], y_np[va_idx]
            try:
                model = build_rf_pipeline(params, balancing_method)
                model.fit(X_tr, y_tr)
                proba = model.predict_proba(X_va)[:, 1]
                thr, rule, _ = optimize_threshold(y_va, proba, recall_targets=HIGH_RECALL_TARGETS, min_specificity=MIN_SPECIFICITY)
                m = compute_metrics(y_va, proba, threshold=thr)
                clinical_score = 0.35 * m["Recall"] + 0.30 * m["MCC"] + 0.20 * m["GMean"] + 0.15 * m["Specificity"]
                if m["Recall"] < 0.80:
                    clinical_score -= 0.10
                if m["Specificity"] < MIN_SPECIFICITY:
                    clinical_score -= 0.10
                fold_scores.append(clinical_score)
                fold_metrics.append({
                    "Recall": m["Recall"], "Specificity": m["Specificity"], "MCC": m["MCC"], "GMean": m["GMean"],
                    "Accuracy": m["Accuracy"], "Precision": m["Precision"], "F1": m["F1"],
                    "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"], "Threshold": thr,
                })
            except Exception:
                fold_scores.append(-1.0)
                fold_metrics.append({
                    "Recall": 0, "Specificity": 0, "MCC": -1, "GMean": 0, "Accuracy": 0, "Precision": 0,
                    "F1": 0, "ROC_AUC": 0, "PR_AUC": 0, "Threshold": 0.5,
                })
        fold_scores = np.array(fold_scores)
        metrics_df = pd.DataFrame(fold_metrics)
        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))
        abtt_score = mean_score - 0.05 * std_score
        summary = {
            "ABTT_Score": abtt_score,
            "CV_Objective_Mean": mean_score,
            "CV_Objective_STD": std_score,
            "CV_Recall": float(metrics_df["Recall"].mean()),
            "CV_Specificity": float(metrics_df["Specificity"].mean()),
            "CV_MCC": float(metrics_df["MCC"].mean()),
            "CV_GMean": float(metrics_df["GMean"].mean()),
            "CV_Accuracy": float(metrics_df["Accuracy"].mean()),
            "CV_Precision": float(metrics_df["Precision"].mean()),
            "CV_F1": float(metrics_df["F1"].mean()),
            "CV_ROC_AUC": float(metrics_df["ROC_AUC"].mean()),
            "CV_PR_AUC": float(metrics_df["PR_AUC"].mean()),
            "Mean_CV_Threshold": float(metrics_df["Threshold"].mean()),
        }
        return abtt_score, summary

    def tune_rf_for_balancing(balancing_method, X_data, y_data, n_trials):
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 700),
                "max_depth": trial.suggest_int("max_depth", 3, 18),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            }
            score, _ = abtt_cv_score(params, balancing_method, X_data, y_data)
            return score

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False, catch=(Exception,))
        best_params = study.best_params
        best_score, best_summary = abtt_cv_score(best_params, balancing_method, X_data, y_data)
        return best_score, best_summary, best_params

    abtt_records, abtt_params = [], []
    for method in CANDIDATE_BALANCING_METHODS:
        log(f"[ABTT] Evaluating balancing method {method} ({s.n_trials_rf} trials)")
        best_score, best_summary, best_params = tune_rf_for_balancing(method, X_train_sel, y_train_arr, s.n_trials_rf)
        abtt_records.append({"Balancing_Method": method, **best_summary})
        abtt_params.append({"Balancing_Method": method, "Best_Params": best_params})
        log(f"[ABTT] {method}: score={best_summary['ABTT_Score']:.4f}, recall={best_summary['CV_Recall']:.4f}, spec={best_summary['CV_Specificity']:.4f}")

    abtt_df = pd.DataFrame(abtt_records)

    eligible_abtt = abtt_df[(abtt_df["CV_Recall"] >= 0.85) & (abtt_df["CV_Specificity"] >= MIN_SPECIFICITY)].copy()
    if len(eligible_abtt) == 0:
        eligible_abtt = abtt_df[(abtt_df["CV_Recall"] >= 0.83) & (abtt_df["CV_Specificity"] >= MIN_SPECIFICITY)].copy()
    if len(eligible_abtt) == 0:
        eligible_abtt = abtt_df[(abtt_df["CV_Recall"] >= 0.80) & (abtt_df["CV_Specificity"] >= MIN_SPECIFICITY)].copy()
    if len(eligible_abtt) == 0:
        eligible_abtt = abtt_df.copy()
        abtt_selection_rule = "Fallback: no method met clinical eligibility"
    else:
        abtt_selection_rule = "Clinical eligibility applied"

    best_abtt_row = eligible_abtt.sort_values(
        by=["ABTT_Score", "CV_MCC", "CV_GMean", "CV_Recall", "CV_Specificity"], ascending=False
    ).iloc[0]
    best_balancing_method = best_abtt_row["Balancing_Method"]
    best_rf_params = {item["Balancing_Method"]: item["Best_Params"] for item in abtt_params}[best_balancing_method]
    log(f"[ABTT] Selected balancing method: {best_balancing_method} ({abtt_selection_rule})")

    # 9) Validation threshold for the ABTT-selected method
    final_abtt_model = build_rf_pipeline(best_rf_params, best_balancing_method)
    final_abtt_model.fit(np.asarray(X_train_sel), y_train_arr)
    y_val_proba = final_abtt_model.predict_proba(np.asarray(X_val_sel))[:, 1]
    best_threshold, threshold_rule, threshold_curve = optimize_threshold(
        y_val_arr, y_val_proba, recall_targets=HIGH_RECALL_TARGETS, min_specificity=MIN_SPECIFICITY
    )
    val_metrics = compute_metrics(y_val_arr, y_val_proba, threshold=best_threshold)

    return ABTTResult(
        comparison=abtt_df,
        balancing_method=str(best_balancing_method),
        selection_rule=abtt_selection_rule,
        rf_params=best_rf_params,
        validation_threshold=best_threshold,
        validation_threshold_rule=threshold_rule,
        validation_metrics=val_metrics,
        threshold_curve=threshold_curve,
    )
