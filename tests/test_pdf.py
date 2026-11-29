from app.pdf_report import build_pdf, rtl
from core.predictor import assess
from tests.conftest import EXAMPLE


def test_pdf_report_builds_with_arabic_text(bundle):
    r = assess(bundle, EXAMPLE)
    contribs = [{"feature": c.feature, "display_name": c.display_name, "value": c.value, "shap": c.shap} for c in r.contributions]
    pdf = build_pdf(
        patient={"full_name": "أحمد محمد", "record_number": "MRN-1", "gender": "Male", "dob_or_age": "62", "phone": None, "notes": "ملاحظة"},
        assessment={"id": 1, "created_at": "2026-01-01 10:00", "doctor": "Dr X", "model_version": "ilpd-v1",
                    "inputs": EXAMPLE, "risk_score": r.score, "threshold": r.threshold, "predicted_class": r.predicted_class,
                    "risk_level": r.risk_level, "shap_base_value": r.base_value, "warnings": ["w"], "clinical_notes": "n"},
        contributions=contribs, words=["line"], card=bundle.card,
        disclaimer="Proof-of-concept decision-support prototype, not a clinically validated diagnostic system.",
        low_label="Low risk", high_label="High risk",
    )
    assert pdf[:4] == b"%PDF" and len(pdf) > 20_000


def test_rtl_only_changes_arabic():
    assert rtl("Liver") == "Liver"
    assert rtl("أحمد") != "أحمد"
