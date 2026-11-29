"""The exported bundle must reproduce the original research pipeline exactly."""

import ast

import joblib
import numpy as np
import pandas as pd
import pytest

from core.framework.data_intake import load_ilpd_notebook02, split_like_notebook02
from core.metrics import compute_metrics
from tests.conftest import RESEARCH, needs_research

OUT02 = RESEARCH / "outputs" / "02_5c_hfs_abtt"
OUT03 = RESEARCH / "outputs" / "03_final_models"
pytestmark = needs_research


@pytest.fixture(scope="module")
def raw_split():
    X, y, _ = load_ilpd_notebook02(RESEARCH / "data" / "ilpd.csv")
    return split_like_notebook02(X, y)


def test_model_card_matches_interface_config(bundle):
    import json

    iface = json.loads((OUT03 / "interface_config.json").read_text(encoding="utf-8"))
    assert bundle.features == iface["selected_features"]
    assert bundle.threshold == float(iface["threshold"])
    assert bundle.card["balancing_method"] == "SMOTE"
    assert bundle.card["final_model"] == "CatBoost"


def test_preprocessing_matches_notebook_output(bundle, raw_split):
    ref = pd.read_csv(OUT02 / "02_processed_test_engineered.csv")
    got = bundle.preprocessor.transform(raw_split.X_test_raw)
    cols = [c for c in ref.columns if c != "target"]
    np.testing.assert_allclose(got[cols].values, ref[cols].values, rtol=0, atol=1e-9)


def test_same_predictions_as_original_pipeline(bundle, raw_split):
    pipeline = joblib.load(OUT03 / "interface_final_catboost_pipeline.pkl")
    ref = pd.read_csv(OUT02 / "02_processed_test_engineered.csv")
    p_orig = pipeline.predict_proba(np.asarray(ref[bundle.features]))[:, 1]
    p_new = bundle.predict_scores(bundle.model_matrix(raw_split.X_test_raw))
    assert np.array_equal(p_new, p_orig)


def test_metrics_match_notebook_summary(bundle, raw_split):
    summary = pd.read_csv(OUT03 / "03_final_summary.csv").iloc[0]
    p = bundle.predict_scores(bundle.model_matrix(raw_split.X_test_raw))
    m = compute_metrics(raw_split.y_test, p, threshold=bundle.threshold)
    for k in ["Accuracy", "Recall", "Specificity", "Precision", "F1", "MCC", "ROC_AUC", "PR_AUC", "TN", "FP", "FN", "TP"]:
        assert m[k] == pytest.approx(float(summary[k]), abs=1e-9), k
    assert ast.literal_eval(summary["Selected_Features"]) == bundle.features
    for k, v in bundle.card["test_metrics"].items():
        assert v == pytest.approx(float(summary[k]), abs=1e-9)


def test_shap_importance_matches_notebook(bundle):
    import shap

    ref = pd.read_csv(OUT03 / "03_shap_feature_importance.csv").set_index("Feature")["Mean_Abs_SHAP"]
    test = pd.read_csv(OUT02 / "02_processed_test_engineered.csv")[bundle.features]
    sample = shap.sample(test, 120, random_state=42)
    vals = np.abs(bundle.explainer(sample).values).mean(axis=0)
    got = pd.Series(vals, index=bundle.features)[ref.index]
    np.testing.assert_allclose(got.values, ref.values, atol=1e-9)


def test_tampered_bundle_is_rejected(bundle, tmp_path):
    import shutil

    from core.bundle import BundleIntegrityError, ModelBundle

    shutil.copytree(bundle.path, tmp_path / "b")
    with open(tmp_path / "b" / "winsor_bounds.json", "a") as fh:
        fh.write(" ")
    with pytest.raises(BundleIntegrityError):
        ModelBundle.load(tmp_path / "b")
