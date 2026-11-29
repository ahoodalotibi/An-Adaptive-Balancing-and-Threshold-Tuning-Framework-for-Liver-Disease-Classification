"""End-to-end run of the ported framework in quick mode (several minutes): pytest -m slow"""

import pytest

from core.bundle import ModelBundle
from core.framework.data_intake import load_ilpd_notebook02
from core.framework.runner import run_framework
from core.framework.settings import FrameworkSettings
from core.predictor import assess
from tests.conftest import EXAMPLE, RESEARCH, needs_research


@pytest.mark.slow
@needs_research
def test_quick_framework_run_produces_a_loadable_bundle(tmp_path):
    X, y, medians = load_ilpd_notebook02(RESEARCH / "data" / "ilpd.csv")
    df = X.copy()
    df["target"] = y.values
    s = FrameworkSettings(cv_folds=3, n_trials_rf=1, n_trials_models=1, n_boot=5, quick_mode=True)
    card = run_framework(df, s, tmp_path / "b", "test-quick", "ILPD", log=lambda m: None)
    b = ModelBundle.load(tmp_path / "b")
    assert b.card["quick_mode"] is True and 4 <= len(b.features) <= 6
    assert 0.05 <= b.threshold <= 0.90
    r = assess(b, EXAMPLE)
    assert r.base_value + sum(c.shap for c in r.contributions) == pytest.approx(r.score, abs=1e-6)
