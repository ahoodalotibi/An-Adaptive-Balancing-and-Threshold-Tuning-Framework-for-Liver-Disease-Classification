import numpy as np
import pandas as pd
import pytest

from core.constants import EPS, FEATURE_SOURCES, required_inputs_for
from core.preprocessing import add_medical_features, compute_winsor_bounds, winsorize
from tests.conftest import EXAMPLE


def test_engineered_feature_formulas():
    out = add_medical_features(pd.DataFrame([EXAMPLE])).iloc[0]
    e = EXAMPLE
    assert out["Liver_Stress_Score"] == pytest.approx((e["AST"] + e["ALT"]) / (e["Albumin"] + EPS))
    assert out["Bilirubin_Ratio"] == pytest.approx(e["Direct_Bilirubin"] / (e["Total_Bilirubin"] + EPS))
    assert out["De_Ritis_Ratio"] == pytest.approx(e["AST"] / (e["ALT"] + EPS))
    assert out["Globulin_Gap"] == pytest.approx(e["Total_Proteins"] - e["Albumin"])
    assert out["ALBI_Proxy"] == pytest.approx(np.log10(e["Total_Bilirubin"] + EPS) - 0.66 * e["Albumin"])
    assert out["Liver_Enzyme_Load"] == pytest.approx(e["AST"] + e["ALT"] + e["Alkaline_Phosphotase"])


def test_selected_features_need_the_seven_documented_inputs():
    feats = ["Liver_Stress_Score", "Alkaline_Phosphotase", "ALT", "Age", "Bilirubin_Ratio"]
    assert required_inputs_for(feats) == sorted(
        ["Age", "ALT", "AST", "Albumin", "Alkaline_Phosphotase", "Direct_Bilirubin", "Total_Bilirubin"])
    assert FEATURE_SOURCES["Liver_Stress_Score"] == {"AST", "ALT", "Albumin"}


def test_winsorize_clips_to_bounds_only_listed_columns():
    df = pd.DataFrame({"ALT": [1.0, 50.0, 5000.0], "Other": [-1e9, 0, 1e9]})
    out = winsorize(df, {"ALT": (10.0, 1000.0)})
    assert out["ALT"].tolist() == [10.0, 50.0, 1000.0]
    assert out["Other"].tolist() == df["Other"].tolist()


def test_winsor_bounds_are_1st_and_99th_percentiles():
    df = pd.DataFrame({"Age": np.arange(1, 101, dtype=float)})
    lo, hi = compute_winsor_bounds(df, cols=["Age"])["Age"]
    assert (lo, hi) == (np.percentile(df["Age"], 1), np.percentile(df["Age"], 99))


def test_engineering_uses_winsorized_values(bundle):
    """Training order: winsorize raw columns, THEN compute ratios (notebook 02 §3)."""
    hi_alt = bundle.preprocessor.winsor_bounds["ALT"][1]
    raw = pd.DataFrame([{**EXAMPLE, "ALT": hi_alt * 3}])
    eng = bundle.preprocessor.engineer(raw).iloc[0]
    assert eng["ALT"] == pytest.approx(hi_alt)
    assert eng["Liver_Stress_Score"] == pytest.approx((EXAMPLE["AST"] + hi_alt) / (EXAMPLE["Albumin"] + EPS))
