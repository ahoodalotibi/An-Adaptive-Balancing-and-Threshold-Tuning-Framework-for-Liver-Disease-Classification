"""Decision rule and risk-level display.

* Classification is the framework's rule: ``score >= threshold`` -> Liver disease
  (notebook 03, ``compute_metrics``: ``y_pred = (y_proba >= threshold)``).
* The risk level uses only the model's own threshold, as notebook 04 does
  (``np.where(prob >= best_threshold, "High risk", "Low risk")``). No clinical
  cut-offs are invented here. Extra bands can be configured in ``config.yaml``
  (``risk_display.extra_bands``) once clinically agreed; by default there are none.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.constants import NEGATIVE_LABEL, POSITIVE_LABEL

LOW = "Low risk"
HIGH = "High risk"


@dataclass(frozen=True)
class Band:
    label: str
    lower: float  # inclusive
    upper: float  # exclusive (1.0 is inclusive for the last band)


def classify(score: float, threshold: float) -> tuple[str, int]:
    positive = int(score >= threshold)
    return (POSITIVE_LABEL if positive else NEGATIVE_LABEL), positive


def bands_for(threshold: float, extra_bands: list | None = None) -> list[Band]:
    """Default: two bands split at the model threshold. ``extra_bands`` overrides them."""
    if not extra_bands:
        return [Band(LOW, 0.0, threshold), Band(HIGH, threshold, 1.0)]
    bands = sorted(
        (Band(str(b["label"]), float(b["lower"]), float(b["upper"])) for b in extra_bands),
        key=lambda b: b.lower,
    )
    validate_bands(bands)
    return bands


def validate_bands(bands: list[Band]) -> None:
    if not bands or abs(bands[0].lower) > 1e-12 or abs(bands[-1].upper - 1.0) > 1e-12:
        raise ValueError("Risk bands must start at 0 and end at 1")
    for a, b in zip(bands, bands[1:]):
        if abs(a.upper - b.lower) > 1e-12:
            raise ValueError(f"Risk bands must be contiguous ({a.label} -> {b.label})")
    for b in bands:
        if b.upper <= b.lower:
            raise ValueError(f"Risk band {b.label} is empty")


def risk_level(score: float, threshold: float, extra_bands: list | None = None) -> str:
    bands = bands_for(threshold, extra_bands)
    for band in bands:
        if band.lower <= score < band.upper:
            return band.label
    return bands[-1].label  # score == 1.0
