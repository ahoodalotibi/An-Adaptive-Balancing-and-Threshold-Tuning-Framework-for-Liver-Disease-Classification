"""Input validation for a single assessment.

Errors block the prediction; warnings are shown but never block.

* Errors: a required input is missing, not a number, not finite, or negative.
  (These are data-entry checks, not clinical rules.)
* Warnings, all derived from the training data recorded in the model card:
    - value outside the min-max range seen in the training split;
    - value outside the winsorization bounds: the model will use the clipped
      bound instead of the entered value (this is how it was trained);
    - Direct Bilirubin greater than Total Bilirubin (direct bilirubin is a part
      of total bilirubin, so this usually indicates a typing error).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from core.constants import DISPLAY_NAMES, GENDER_CODES, ORIGINAL_FEATURES, UNITS


@dataclass
class ValidationResult:
    values: dict = field(default_factory=dict)  # cleaned numeric inputs (column -> float)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _to_float(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
        if value == "":
            return None
    return float(value)


def _fmt(x: float) -> str:
    return f"{x:,.4g}"


def validate_inputs(raw: dict, gender: str | None, required_inputs: list, training_ranges: dict) -> ValidationResult:
    """``raw`` maps original column names (e.g. ``"ALT"``) to entered values."""
    res = ValidationResult()

    for col in ORIGINAL_FEATURES:
        if col == "Gender":
            continue
        name = DISPLAY_NAMES.get(col, col)
        try:
            v = _to_float(raw.get(col))
        except (TypeError, ValueError):
            res.errors.append(f"{name}: '{raw.get(col)}' is not a number.")
            continue
        if v is None:
            if col in required_inputs:
                res.errors.append(f"{name} is required by the active model.")
            continue
        if not math.isfinite(v):
            res.errors.append(f"{name} must be a finite number.")
            continue
        if v < 0:
            res.errors.append(f"{name} cannot be negative.")
            continue
        res.values[col] = v

    if gender in GENDER_CODES:
        res.values["Gender"] = float(GENDER_CODES[gender])
    elif "Gender" in required_inputs:
        res.errors.append("The active model uses Gender; please record the patient as Male or Female.")

    for col, v in res.values.items():
        rng = training_ranges.get(col)
        if not rng or col == "Gender":
            continue
        name, unit = DISPLAY_NAMES.get(col, col), UNITS.get(col, "")
        if v < rng["min"] or v > rng["max"]:
            res.warnings.append(
                f"{name} = {_fmt(v)} {unit} is outside the range seen in the training data "
                f"({_fmt(rng['min'])}–{_fmt(rng['max'])} {unit}). The prediction is less reliable."
            )
        if "winsor_low" in rng and col in required_inputs:
            lo, hi = rng["winsor_low"], rng["winsor_high"]
            if v < lo or v > hi:
                used = lo if v < lo else hi
                res.warnings.append(
                    f"{name} = {_fmt(v)} {unit} is beyond the model's training bounds "
                    f"({_fmt(lo)}–{_fmt(hi)} {unit}); the model uses {_fmt(used)} {unit} for this value."
                )

    tb, db = res.values.get("Total_Bilirubin"), res.values.get("Direct_Bilirubin")
    if tb is not None and db is not None and db > tb:
        res.warnings.append("Direct Bilirubin is greater than Total Bilirubin. Please check the entered values.")

    return res
