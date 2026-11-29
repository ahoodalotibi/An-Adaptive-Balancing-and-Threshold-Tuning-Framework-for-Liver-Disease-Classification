import numpy as np
import pandas as pd
import pytest

from core.predictor import assess, build_raw_frame, explain_in_words
from tests.conftest import EXAMPLE


def test_single_patient_matches_batch_path(bundle):
    r = assess(bundle, EXAMPLE)
    batch = bundle.predict_scores(bundle.model_matrix(pd.DataFrame([EXAMPLE, {**EXAMPLE, "ALT": 20.0}])))
    assert r.score == batch[0]
    assert 0.0 <= r.score <= 1.0
    assert list(r.model_input_vector) == bundle.features


def test_prediction_does_not_depend_on_unused_inputs(bundle):
    a = assess(bundle, EXAMPLE).score
    b = assess(bundle, {**EXAMPLE, "Total_Proteins": 3.0, "Albumin_Globulin_Ratio": 2.5, "Gender": 0.0}).score
    c = assess(bundle, {k: v for k, v in EXAMPLE.items() if k not in ("Total_Proteins", "Albumin_Globulin_Ratio")}).score
    assert a == b == c


def test_missing_required_input_raises(bundle):
    with pytest.raises(ValueError):
        bundle.model_matrix(build_raw_frame({k: v for k, v in EXAMPLE.items() if k != "Albumin"}))


def test_shap_values_add_up_to_score(bundle):
    r = assess(bundle, EXAMPLE)
    assert r.base_value + sum(c.shap for c in r.contributions) == pytest.approx(r.score, abs=1e-6)
    assert [abs(c.shap) for c in r.contributions] == sorted([abs(c.shap) for c in r.contributions], reverse=True)


def test_plain_language_explanation(bundle):
    r = assess(bundle, EXAMPLE)
    lines = explain_in_words(r)
    assert len(lines) == len(bundle.features)
    top = r.contributions[0]
    assert top.display_name in lines[0] and f"{top.shap:+.3f}" in lines[0]
    assert ("increased" in lines[0]) == (top.shap > 0)


def test_engineered_features_reported_unscaled(bundle):
    r = assess(bundle, EXAMPLE)
    assert r.model_features_unscaled["Liver_Stress_Score"] == pytest.approx((100 + 64) / (3.2 + 1e-8))
    assert r.engineered_features["Globulin_Gap"] == pytest.approx(7.5 - 3.2)
