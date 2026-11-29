"""Run the full 5C-HFS + ABTT framework on a cleaned, labelled dataset and write a model bundle.

Order of the stages = order of the notebooks:
  data intake (nb 04) -> split (nb 02 §2) -> preprocessing fitted on train (nb 02 §3 / nb 04 §6)
  -> 5C-HFS (nb 02 §5-7) -> ABTT (nb 02 §8-9) -> model tuning + evaluation (nb 03)
  -> CatBoost exported for the interface with its validation threshold (nb 03, interface export).
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.bundle import write_bundle
from core.constants import ORIGINAL_FEATURES
from core.framework.abtt import run_abtt
from core.framework.data_intake import split_like_notebook02
from core.framework.five_c_hfs import run_five_c_hfs
from core.framework.model_comparison import run_model_comparison
from core.framework.settings import FrameworkSettings
from core.metrics import compute_metrics
from core.preprocessing import Preprocessor

METRIC_KEYS = ["Accuracy", "Recall", "Specificity", "Precision", "F1", "GMean", "MCC", "ROC_AUC", "PR_AUC", "TN", "FP", "FN", "TP"]


def _clean_metrics(m: dict) -> dict:
    return {k: (int(m[k]) if k in ("TN", "FP", "FN", "TP") else float(m[k])) for k in METRIC_KEYS if k in m}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def check_dataset_size(df: pd.DataFrame, s: FrameworkSettings) -> None:
    pos, neg = int(df["target"].sum()), int((df["target"] == 0).sum())
    if min(pos, neg) < s.min_samples_per_class:
        raise ValueError(
            f"Each class needs at least {s.min_samples_per_class} patients after cleaning "
            f"(found {pos} liver / {neg} non-liver). This is a technical requirement of the splits and CV."
        )


def library_versions() -> dict:
    import catboost, imblearn, lightgbm, optuna, shap, sklearn, xgboost  # noqa: E401

    return {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
        "catboost": catboost.__version__, "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__,
        "optuna": optuna.__version__, "shap": shap.__version__,
    }


def run_framework(
    df: pd.DataFrame,
    s: FrameworkSettings,
    out_dir: Path,
    version_tag: str,
    dataset_name: str,
    clean_report: dict | None = None,
    legacy_medians: dict | None = None,
    log=print,
) -> dict:
    """``df``: standard columns (core.constants.ORIGINAL_FEATURES) + ``target`` (1 = liver disease)."""
    import shap

    out_dir = Path(out_dir)
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    check_dataset_size(df, s)

    X = df[ORIGINAL_FEATURES].copy()
    y = df["target"].astype(int).copy()
    sp = split_like_notebook02(X, y, s.test_size, s.val_size, s.random_state)
    log(f"[Split] train={len(sp.X_train_raw)} val={len(sp.X_val_raw)} test={len(sp.X_test_raw)}")

    pre = Preprocessor.fit(sp.X_train_raw, medians=legacy_medians)
    X_train_engineered = pre.transform(sp.X_train_raw)
    X_val_engineered = pre.transform(sp.X_val_raw)
    X_test_engineered = pre.transform(sp.X_test_raw)

    fs = run_five_c_hfs(X_train_engineered, sp.y_train, s, log=log)
    features = fs.selected_features
    fs.scores.to_csv(reports / "five_c_hfs_feature_scores.csv", index=False)
    fs.history.to_csv(reports / "five_c_hfs_selection_history.csv", index=False)

    ab = run_abtt(X_train_engineered[features], sp.y_train, X_val_engineered[features], sp.y_val, s, log=log)
    ab.comparison.to_csv(reports / "abtt_balancing_comparison.csv", index=False)
    ab.threshold_curve.to_csv(reports / "abtt_validation_threshold_curve.csv", index=False)

    cmp = run_model_comparison(
        X_train_engineered[features], sp.y_train, X_val_engineered[features], sp.y_val,
        X_test_engineered[features], sp.y_test, ab.balancing_method, features, s, log=log,
    )
    cmp.tuning.to_csv(reports / "model_tuning_summary.csv", index=False)
    cmp.results.to_csv(reports / "model_comparison_results.csv", index=False)

    deploy = s.deploy_model
    pipe = cmp.fitted_models[deploy]
    catboost_model = pipe.named_steps["model"] if hasattr(pipe, "named_steps") else pipe
    row = cmp.results[cmp.results["Model"] == deploy].iloc[0]
    threshold = float(row["Threshold"])

    # Sanity check: the exported CatBoost step alone gives the pipeline's test probabilities.
    p_pipe = pipe.predict_proba(np.asarray(X_test_engineered[features]))[:, 1]
    p_cat = catboost_model.predict_proba(np.asarray(X_test_engineered[features]))[:, 1]
    if not np.array_equal(p_pipe, p_cat):
        raise RuntimeError("Exported CatBoost step does not reproduce the pipeline output")

    p_val = catboost_model.predict_proba(np.asarray(X_val_engineered[features]))[:, 1]
    background = shap.sample(X_train_engineered[features], min(s.shap_background_size, len(X_train_engineered)), random_state=s.random_state)

    training_ranges = {}
    for col in ORIGINAL_FEATURES:
        if col == "Gender":
            continue
        r = {"min": float(sp.X_train_raw[col].min()), "max": float(sp.X_train_raw[col].max())}
        if col in pre.winsor_bounds:
            r["winsor_low"], r["winsor_high"] = map(float, pre.winsor_bounds[col])
        training_ranges[col] = r

    card = {
        "model_version": version_tag,
        "display_name": f"{dataset_name} ({'QUICK TEST' if s.quick_mode else 'full framework run'})",
        "source": "hospital",
        "quick_mode": bool(s.quick_mode),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": dataset_name, "rows": int(len(df)), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
            "train_rows": int(len(sp.X_train_raw)), "val_rows": int(len(sp.X_val_raw)), "test_rows": int(len(sp.X_test_raw)),
            "cleaning": clean_report or {},
        },
        "final_model": deploy,
        "catboost_params": _jsonable(catboost_model.get_params()),
        "balancing_method": ab.balancing_method,
        "balancing_selection_rule": ab.selection_rule,
        "threshold": threshold,
        "threshold_rule": str(row["Threshold_Rule"]),
        "threshold_selected_on": "validation split",
        "selected_features": features,
        "required_inputs": fs.required_inputs,
        "feature_selection": {"method": "5C-HFS", "rule": fs.final_subset_rule, "cv_profile": fs.cv_profile},
        "positive_class": "Liver disease (target = 1)",
        "score_note": "The score is the CatBoost positive-class output; it is compared with the threshold and is not a calibrated probability.",
        "training_ranges": training_ranges,
        "test_metrics": _clean_metrics(row.to_dict()),
        "validation_metrics": _clean_metrics(compute_metrics(sp.y_val, p_val, threshold=threshold)),
        "model_comparison": _jsonable(cmp.results[["Model", "Balancing", "Threshold", "Threshold_Rule"] + METRIC_KEYS].to_dict(orient="records")),
        "best_model_by_test_mcc": cmp.best_model_name,
        "shap": {"method": "shap.Explainer(predict_proba[:,1], background) – probability scale, as in notebook 03",
                 "background_rows": int(len(background)), "random_state": s.random_state},
        "framework_settings": s.to_dict(),
        "library_versions": library_versions(),
    }
    imputer_note = (
        "Notebook-02 legacy: medians of the whole dataset." if legacy_medians is not None
        else "Median of each column on the training split (notebook 04, SimpleImputer(strategy='median'))."
    )
    card = write_bundle(out_dir, catboost_model, pre, background, _jsonable(card), imputer_note)
    (reports / "summary.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    log(f"[Done] {version_tag}: features={features}, balancing={ab.balancing_method}, threshold={threshold:.2f}")
    return card
