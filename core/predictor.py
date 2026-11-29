"""Single-patient assessment: raw inputs -> score, class, risk level, SHAP explanation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from core.bundle import ModelBundle
from core.constants import DISPLAY_NAMES, ENGINEERED_FEATURES, ORIGINAL_FEATURES
from core.risk import classify, risk_level


@dataclass
class Contribution:
    feature: str
    display_name: str
    value: float  # feature value the model saw before scaling (after winsorization)
    shap: float  # contribution to the risk score (probability scale)


@dataclass
class AssessmentResult:
    model_version: str
    score: float
    threshold: float
    predicted_class: str
    is_positive: int
    risk_level: str
    base_value: float
    contributions: list  # list[Contribution], sorted by |shap| descending
    engineered_features: dict  # all engineered features from the raw (winsorized) inputs
    model_features_unscaled: dict
    model_input_vector: dict  # scaled values actually fed to the model, in model order

    def to_dict(self) -> dict:
        d = asdict(self)
        d["contributions"] = [asdict(c) for c in self.contributions]
        return d


def build_raw_frame(values: dict) -> pd.DataFrame:
    row = {col: values.get(col, np.nan) for col in ORIGINAL_FEATURES}
    return pd.DataFrame([row], dtype=float)


def assess(bundle: ModelBundle, values: dict, extra_bands: list | None = None) -> AssessmentResult:
    """``values``: validated inputs (see core.validation) keyed by original column name."""
    X_raw = build_raw_frame(values)
    X_unscaled = bundle.preprocessor.engineer(X_raw)
    X_model = bundle.model_matrix(X_raw)

    score = float(bundle.predict_scores(X_model)[0])
    threshold = bundle.threshold
    label, positive = classify(score, threshold)

    exp = bundle.explainer(X_model)
    shap_vals = np.asarray(exp.values)[0]
    base_value = float(np.asarray(exp.base_values).reshape(-1)[0])

    contribs = [
        Contribution(
            feature=f,
            display_name=DISPLAY_NAMES.get(f, f),
            value=float(X_unscaled[f].iloc[0]),
            shap=float(s),
        )
        for f, s in zip(bundle.features, shap_vals)
    ]
    contribs.sort(key=lambda c: abs(c.shap), reverse=True)

    def _clean(v):
        v = float(v)
        return None if not np.isfinite(v) else v

    return AssessmentResult(
        model_version=bundle.version,
        score=score,
        threshold=threshold,
        predicted_class=label,
        is_positive=positive,
        risk_level=risk_level(score, threshold, extra_bands),
        base_value=base_value,
        contributions=contribs,
        engineered_features={f: _clean(X_unscaled[f].iloc[0]) for f in ENGINEERED_FEATURES},
        model_features_unscaled={f: _clean(X_unscaled[f].iloc[0]) for f in bundle.features},
        model_input_vector={f: float(X_model[f].iloc[0]) for f in bundle.features},
    )


def explain_in_words(result: AssessmentResult) -> list[str]:
    """Plain-language list, e.g. 'Liver Stress Score increased the risk score by +0.12'."""
    lines = []
    for c in result.contributions:
        verb = "increased" if c.shap > 0 else "decreased" if c.shap < 0 else "did not change"
        lines.append(f"{c.display_name} (value {c.value:,.4g}) {verb} the risk score by {c.shap:+.3f}")
    return lines
