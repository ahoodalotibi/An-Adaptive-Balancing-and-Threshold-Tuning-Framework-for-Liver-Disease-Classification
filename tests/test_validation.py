from core.validation import validate_inputs
from tests.conftest import EXAMPLE


def _labs(**over):
    d = {k: v for k, v in EXAMPLE.items() if k != "Gender"}
    d.update(over)
    return d


def test_valid_input(bundle):
    r = validate_inputs(_labs(), "Male", bundle.required_inputs, bundle.training_ranges)
    assert r.ok and r.warnings == []
    assert r.values["Gender"] == 1.0 and r.values["ALT"] == 64.0


def test_missing_required_is_error_optional_is_not(bundle):
    r = validate_inputs(_labs(Albumin=None, Total_Proteins=None), "Female", bundle.required_inputs, bundle.training_ranges)
    assert not r.ok and any("Albumin is required" in e for e in r.errors)
    assert not any("Total Proteins" in e for e in r.errors)


def test_non_numeric_negative_and_infinite_are_errors(bundle):
    r = validate_inputs(_labs(ALT="abc", AST=-5, Age=float("inf")), "Male", bundle.required_inputs, bundle.training_ranges)
    assert len(r.errors) == 3


def test_comma_decimal_accepted(bundle):
    r = validate_inputs(_labs(Albumin="3,2"), "Male", bundle.required_inputs, bundle.training_ranges)
    assert r.ok and r.values["Albumin"] == 3.2


def test_out_of_training_range_warns_but_does_not_block(bundle):
    rng = bundle.training_ranges["ALT"]
    r = validate_inputs(_labs(ALT=rng["max"] * 2), "Male", bundle.required_inputs, bundle.training_ranges)
    assert r.ok
    assert any("outside the range seen in the training data" in w for w in r.warnings)
    assert any("the model uses" in w for w in r.warnings)


def test_winsor_note_inside_minmax(bundle):
    rng = bundle.training_ranges["ALT"]
    v = (rng["winsor_high"] + rng["max"]) / 2
    r = validate_inputs(_labs(ALT=v), "Male", bundle.required_inputs, bundle.training_ranges)
    assert r.ok and len(r.warnings) == 1 and "the model uses" in r.warnings[0]


def test_direct_greater_than_total_bilirubin_warns(bundle):
    r = validate_inputs(_labs(Direct_Bilirubin=5, Total_Bilirubin=1), "Male", bundle.required_inputs, bundle.training_ranges)
    assert r.ok and any("Direct Bilirubin is greater" in w for w in r.warnings)


def test_gender_required_only_if_model_uses_it(bundle):
    assert validate_inputs(_labs(), "Other / not recorded", bundle.required_inputs, bundle.training_ranges).ok
    r = validate_inputs(_labs(), "Other / not recorded", bundle.required_inputs + ["Gender"], bundle.training_ranges)
    assert not r.ok
