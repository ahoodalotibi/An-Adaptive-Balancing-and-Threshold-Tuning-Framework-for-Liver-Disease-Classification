import pytest

from core.constants import NEGATIVE_LABEL, POSITIVE_LABEL
from core.predictor import assess
from core.risk import HIGH, LOW, bands_for, classify, risk_level
from tests.conftest import EXAMPLE

T = 0.30000000000000004  # stored threshold of ilpd-v1


def test_threshold_is_the_exported_value(bundle):
    assert bundle.threshold == T
    assert round(bundle.threshold, 2) == 0.30


@pytest.mark.parametrize("score,label", [(0.0, NEGATIVE_LABEL), (0.2999, NEGATIVE_LABEL), (T, POSITIVE_LABEL), (0.31, POSITIVE_LABEL), (1.0, POSITIVE_LABEL)])
def test_classification_rule_is_score_ge_threshold(score, label):
    assert classify(score, T)[0] == label


def test_default_risk_levels_follow_the_threshold_only():
    assert risk_level(0.1, T) == LOW
    assert risk_level(T, T) == HIGH
    assert risk_level(1.0, T) == HIGH
    assert [b.label for b in bands_for(T)] == [LOW, HIGH]


def test_risk_level_always_agrees_with_classification():
    for s in [i / 100 for i in range(101)] + [T]:
        assert (risk_level(s, T) == HIGH) == (classify(s, T)[1] == 1)


def test_configured_bands():
    bands = [{"label": "A", "lower": 0.0, "upper": 0.5}, {"label": "B", "lower": 0.5, "upper": 1.0}]
    assert risk_level(0.49, T, bands) == "A" and risk_level(0.5, T, bands) == "B" and risk_level(1.0, T, bands) == "B"


@pytest.mark.parametrize("bad", [
    [{"label": "A", "lower": 0.1, "upper": 1.0}],
    [{"label": "A", "lower": 0.0, "upper": 0.4}, {"label": "B", "lower": 0.5, "upper": 1.0}],
    [{"label": "A", "lower": 0.0, "upper": 0.9}],
])
def test_invalid_bands_rejected(bad):
    with pytest.raises(ValueError):
        bands_for(T, bad)


def test_assess_uses_threshold(bundle):
    r = assess(bundle, EXAMPLE)
    assert r.threshold == T
    assert r.is_positive == int(r.score >= T)
