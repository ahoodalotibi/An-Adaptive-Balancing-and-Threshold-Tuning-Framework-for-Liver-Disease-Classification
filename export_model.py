"""Export the trained ILPD model of the research notebooks as the app's built-in bundle.

Nothing is retrained. The script *loads* the artifacts that notebooks 02 and 03
saved (research/outputs/02_5c_hfs_abtt/ and research/outputs/03_final_models/)
and re-packages them:

    interface_final_catboost_pipeline.pkl  -> models/ilpd_v1/model.cbm   (the CatBoost step;
                                              SMOTE is only used during fit, never at prediction)
    02_scaler_engineered.pkl               -> models/ilpd_v1/scaler.joblib   (same fitted object)
    02_winsor_bounds.pkl                   -> models/ilpd_v1/winsor_bounds.json
    notebook-02 median imputation          -> models/ilpd_v1/imputer.json
    interface_config.json (threshold, feature order)
    03_final_summary.csv (reported metrics) -> models/ilpd_v1/model_card.json

Before writing, the script checks that
  * the raw ILPD file, split and preprocessed like notebook 02, gives exactly
    02_processed_test_engineered.csv;
  * the exported bundle gives exactly the same probabilities as the original pipeline;
  * the metrics recomputed from the bundle equal 03_final_summary.csv;
  * SHAP mean |values| recomputed like notebook 03 equal 03_shap_feature_importance.csv.
If any check fails, nothing is exported.

Usage:  python export_model.py [--out models/ilpd_v1]
"""

from __future__ import annotations

import argparse
import ast
import json
import platform
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.bundle import ModelBundle, write_bundle  # noqa: E402
from core.constants import required_inputs_for  # noqa: E402
from core.framework.data_intake import load_ilpd_notebook02, split_like_notebook02  # noqa: E402
from core.metrics import compute_metrics  # noqa: E402
from core.preprocessing import Preprocessor, compute_winsor_bounds  # noqa: E402

RESEARCH = ROOT / "research"
OUT02 = RESEARCH / "outputs" / "02_5c_hfs_abtt"   # notebook 02 outputs
OUT03 = RESEARCH / "outputs" / "03_final_models"  # notebook 03 outputs
RAW_ILPD = RESEARCH / "data" / "ilpd.csv"
METRIC_KEYS = ["Accuracy", "Recall", "Specificity", "Precision", "F1", "GMean", "MCC", "ROC_AUC", "PR_AUC", "TN", "FP", "FN", "TP"]


def library_versions() -> dict:
    import catboost
    import imblearn
    import shap
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "catboost": catboost.__version__,
        "shap": shap.__version__,
    }


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"EXPORT ABORTED – check failed: {msg}")
    print(f"  ✓ {msg}")


def training_ranges(X_train_raw: pd.DataFrame, bounds: dict) -> dict:
    out = {}
    for col in X_train_raw.columns:
        if col == "Gender":
            continue
        r = {"min": float(X_train_raw[col].min()), "max": float(X_train_raw[col].max())}
        if col in bounds:
            r["winsor_low"], r["winsor_high"] = float(bounds[col][0]), float(bounds[col][1])
        out[col] = r
    return out


def shap_sample(df: pd.DataFrame, n: int, random_state: int = 42) -> pd.DataFrame:
    import shap

    return shap.sample(df, min(n, len(df)), random_state=random_state)


def main(out_dir: Path) -> dict:
    print("Loading research artifacts …")
    pipeline = joblib.load(OUT03 / "interface_final_catboost_pipeline.pkl")
    scaler = joblib.load(OUT02 / "02_scaler_engineered.pkl")
    winsor = joblib.load(OUT02 / "02_winsor_bounds.pkl")
    iface = json.loads((OUT03 / "interface_config.json").read_text(encoding="utf-8"))
    fs_info = json.loads((OUT02 / "02_selected_features_five_c_hfs.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(OUT03 / "03_final_summary.csv").iloc[0]
    comparison = pd.read_csv(OUT03 / "03_final_multimodel_ensemble_comparison_results.csv")
    shap_ref = pd.read_csv(OUT03 / "03_shap_feature_importance.csv")
    processed = {s: pd.read_csv(OUT02 / f"02_processed_{s}_engineered.csv") for s in ("train", "val", "test")}

    features = list(iface["selected_features"])
    threshold = float(iface["threshold"])
    catboost_model = pipeline.named_steps["model"]

    print("Checking the saved artifacts against each other …")
    check(features == list(fs_info["selected_features"]), "interface_config features == 5C-HFS selected features")
    check(features == ast.literal_eval(summary["Selected_Features"]), "features == 03_final_summary features")
    check(abs(threshold - float(summary["Threshold"])) < 1e-12, f"threshold {threshold:.2f} == 03_final_summary threshold")
    check(iface["final_model"] == "CatBoost" == summary["Final_Model"], "final model is CatBoost")
    check(iface["balancing_method"] == "SMOTE" == summary["Balancing_Method"], "balancing method is SMOTE")
    check(type(pipeline.named_steps["sampler"]).__name__ == "SMOTE", "pipeline sampler step is SMOTE")
    check(sorted(required_inputs_for(features)) == sorted(fs_info["required_original_inputs"]), "required inputs match notebook 02")

    print("Rebuilding the notebook-02 split from the raw ILPD file …")
    X, y, medians = load_ilpd_notebook02(RAW_ILPD)
    sp = split_like_notebook02(X, y)
    check(len(sp.X_train_raw) == len(processed["train"]) and len(sp.X_test_raw) == len(processed["test"]), "split sizes match")
    check((sp.y_test == processed["test"]["target"].values).all(), "test labels match 02_processed_test_engineered.csv")
    recomputed = compute_winsor_bounds(sp.X_train_raw)
    check(all(np.allclose(recomputed[c], winsor[c]) for c in winsor), "winsor bounds == 1st/99th pct of the training split")

    pre = Preprocessor(medians=medians, winsor_bounds={k: tuple(v) for k, v in winsor.items()}, scaler=scaler)
    for split, Xr in (("train", sp.X_train_raw), ("val", sp.X_val_raw), ("test", sp.X_test_raw)):
        Xt = pre.transform(Xr)
        ref = processed[split]
        cols = [c for c in ref.columns if c != "target"]
        check(np.allclose(Xt[cols].values, ref[cols].values, rtol=0, atol=1e-9), f"raw → preprocess == 02_processed_{split}_engineered.csv")

    X_test = processed["test"][features]
    y_test = processed["test"]["target"].values
    p_orig = pipeline.predict_proba(np.asarray(X_test))[:, 1]

    X_bg = shap_sample(processed["train"][features], 100)

    meta = {
        "model_version": "ilpd-v1",
        "display_name": "ILPD research model (5C-HFS + ABTT + CatBoost)",
        "source": "builtin",
        "quick_mode": False,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "exported_from": {
            "pipeline": "research/outputs/03_final_models/interface_final_catboost_pipeline.pkl (notebook 03)",
            "scaler": "research/outputs/02_5c_hfs_abtt/02_scaler_engineered.pkl (notebook 02)",
            "winsor_bounds": "research/outputs/02_5c_hfs_abtt/02_winsor_bounds.pkl (notebook 02)",
            "metrics": "research/outputs/03_final_models/03_final_summary.csv (notebook 03)",
        },
        "dataset": {
            "name": "ILPD (Indian Liver Patient Dataset, UCI)",
            "rows": int(len(X)),
            "positives": int(y.sum()),
            "negatives": int((y == 0).sum()),
            "train_rows": int(len(sp.X_train_raw)),
            "val_rows": int(len(sp.X_val_raw)),
            "test_rows": int(len(sp.X_test_raw)),
        },
        "final_model": "CatBoost",
        "catboost_params": {k: v for k, v in catboost_model.get_params().items()},
        "balancing_method": iface["balancing_method"],
        "threshold": threshold,
        "threshold_rule": iface["threshold_rule"],
        "threshold_selected_on": "validation split",
        "selected_features": features,
        "required_inputs": required_inputs_for(features),
        "feature_selection": {
            "method": "5C-HFS",
            "rule": fs_info.get("final_subset_rule"),
            "cv_profile": fs_info.get("cv_profile"),
        },
        "positive_class": "Liver disease (ILPD Dataset == 1)",
        "score_note": (
            "The score is the CatBoost positive-class output of a model trained on SMOTE-balanced data. "
            "It is compared with the threshold; it is not a calibrated probability."
        ),
        "training_ranges": training_ranges(sp.X_train_raw, winsor),
        "shap": {"method": "shap.Explainer(predict_proba[:,1], background) – probability scale, as in notebook 03",
                 "background_rows": int(len(X_bg)), "random_state": 42},
        "library_versions": library_versions(),
    }

    print("Writing bundle to a temporary folder and verifying it …")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp) / "bundle"
        imputer_note = (
            "Notebook 02 fills missing values with the median of the whole ILPD dataset before the split "
            "(only Albumin_Globulin_Ratio had missing values; it is not a model feature). "
            "The app requires all model inputs, so imputation never affects a prediction."
        )
        card = write_bundle(tmp_dir, catboost_model, pre, X_bg, meta, imputer_note)
        bundle = ModelBundle.load(tmp_dir)

        p_new = bundle.predict_scores(bundle.model_matrix(sp.X_test_raw))
        check(np.array_equal(p_new, p_orig), "bundle probabilities are identical to the original pipeline (test set)")

        m = compute_metrics(y_test, p_new, threshold=bundle.threshold)
        for k in METRIC_KEYS:
            check(abs(float(m[k]) - float(summary[k])) < 1e-9, f"{k} = {m[k]:.4f} matches 03_final_summary.csv")

        X_shap = shap_sample(processed["test"][features], 120)
        exp = bundle.explainer(X_shap)
        mean_abs = pd.Series(np.abs(exp.values).mean(axis=0), index=features)
        ref = shap_ref.set_index("Feature")["Mean_Abs_SHAP"]
        check(np.allclose(mean_abs[ref.index].values, ref.values, atol=1e-9), "SHAP mean |value| == 03_shap_feature_importance.csv")

        p_val = bundle.predict_scores(bundle.model_matrix(sp.X_val_raw))
        card["test_metrics"] = {k: (int(m[k]) if k in ("TN", "FP", "FN", "TP") else float(m[k])) for k in METRIC_KEYS}
        card["validation_metrics"] = {
            k: (int(v) if k in ("TN", "FP", "FN", "TP") else float(v))
            for k, v in compute_metrics(sp.y_val, p_val, threshold=bundle.threshold).items()
        }
        card["model_comparison"] = (
            comparison[["Model", "Balancing", "Threshold", "Threshold_Rule"] + METRIC_KEYS].to_dict(orient="records")
        )
        card["shap"]["mean_abs_shap_test_sample"] = {f: float(mean_abs[f]) for f in features}
        (tmp_dir / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))

        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(tmp_dir, out_dir)

    ModelBundle.load(out_dir)
    print(f"\nExported {card['model_version']} to {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    return card


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "models" / "ilpd_v1"))
    args = ap.parse_args()
    main(Path(args.out).resolve())
