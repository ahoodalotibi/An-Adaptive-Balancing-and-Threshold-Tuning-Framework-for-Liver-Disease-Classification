"""Result screen shared by 'New assessment' and 'Patient records'."""

from __future__ import annotations

import streamlit as st

from app.charts import gauge_chart, shap_chart
from app.pdf_report import build_pdf
from app.state import cfg
from core.constants import DISPLAY_NAMES, NEGATIVE_LABEL, POSITIVE_LABEL
from core.risk import bands_for
from db import repository as repo
from db.models import Assessment


def words_from(contributions: list[dict]) -> list[str]:
    out = []
    for c in sorted(contributions, key=lambda c: abs(c["shap"]), reverse=True):
        verb = "increased" if c["shap"] > 0 else "decreased" if c["shap"] < 0 else "did not change"
        out.append(f"{c['display_name']} (value {c['value']:,.4g}) {verb} the risk score by {c['shap']:+.3f}")
    return out


def view_model(a: Assessment) -> dict:
    """Plain data for the screen and the PDF (read inside an open session)."""
    p = a.patient
    if p.date_of_birth:
        dob_or_age = f"{p.date_of_birth:%Y-%m-%d}"
    elif p.age_at_registration is not None:
        dob_or_age = f"{p.age_at_registration:g} years (at registration)"
    else:
        dob_or_age = "—"
    return {
        "patient": {"id": p.id, "full_name": p.full_name, "record_number": p.record_number, "gender": p.gender,
                    "dob_or_age": dob_or_age, "phone": p.phone, "notes": p.notes},
        "assessment": {
            "id": a.id, "created_at": repo.iso(a.created_at), "doctor": a.doctor.full_name, "model_version": a.model_version_tag,
            "inputs": repo.assessment_inputs(a), "risk_score": a.risk_score, "threshold": a.threshold_used,
            "predicted_class": a.predicted_class, "risk_level": a.risk_level, "shap_base_value": a.shap_base_value,
            "warnings": a.input_warnings or [], "clinical_notes": a.clinical_notes,
            "engineered": a.engineered_features or {},
        },
        "contributions": a.shap_values,
        "card": a.model_version.model_card,
    }


def render_result(vm: dict, key: str) -> None:
    a, card = vm["assessment"], vm["card"]
    score, thr = a["risk_score"], a["threshold"]
    extra = cfg()["risk_display"].get("extra_bands") or []
    bands = bands_for(thr, extra)
    # Default: the two risk levels are the two sides of the threshold. With custom bands the
    # gauge still shows the decision zones, labelled by classification.
    low_label, high_label = (bands[0].label, bands[-1].label) if not extra else (NEGATIVE_LABEL, POSITIVE_LABEL)

    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model risk score", f"{score:.1%}", help=card.get("score_note"))
    c2.metric("Classification", a["predicted_class"], help=f"{POSITIVE_LABEL} if score ≥ {thr:.2f}, otherwise {NEGATIVE_LABEL}")
    c3.metric("Risk level", a["risk_level"])

    if a["predicted_class"] == POSITIVE_LABEL:
        st.error(f"**{POSITIVE_LABEL}** – the score {score:.1%} is at or above the model threshold {thr:.2f}.", icon="🔺")
    else:
        st.success(f"**{NEGATIVE_LABEL}** – the score {score:.1%} is below the model threshold {thr:.2f}.", icon="🔻")

    st.altair_chart(gauge_chart(score, thr, low_label, high_label), use_container_width=True)
    st.caption(
        f"How to read this: the line is the model's decision threshold ({thr:.2f}), chosen by the ABTT rule "
        f"“{card.get('threshold_rule')}” on the validation split. {card.get('score_note', '')}"
    )

    st.subheader("Why this result (SHAP)")
    st.altair_chart(shap_chart(vm["contributions"]), use_container_width=True)
    for line in words_from(vm["contributions"]):
        st.markdown(f"- {line}")
    st.caption(
        f"Contributions are on the risk-score scale and add up to the difference between this patient's score "
        f"({score:.3f}) and the average score of a reference sample of the training data ({a['shap_base_value']:.3f})."
    )

    if a["warnings"]:
        with st.expander(f"Input warnings ({len(a['warnings'])})", expanded=True):
            for w in a["warnings"]:
                st.markdown(f"- ⚠️ {w}")

    with st.expander("Inputs and engineered features"):
        rows = [{"Item": DISPLAY_NAMES.get(k, k), "Value": v} for k, v in a["inputs"].items() if k != "Gender"]
        rows += [{"Item": DISPLAY_NAMES.get(k, k) + " (engineered)", "Value": v} for k, v in a["engineered"].items() if v is not None]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption(f"Model {a['model_version']} uses: {', '.join(DISPLAY_NAMES.get(f, f) for f in card['selected_features'])}.")

    pdf = build_pdf(patient=vm["patient"], assessment=a, contributions=vm["contributions"], words=words_from(vm["contributions"]),
                    card=card, disclaimer=cfg()["app"]["disclaimer"], low_label=low_label, high_label=high_label)
    if st.download_button("⬇️ Download PDF report", data=pdf, file_name=f"assessment_{a['id']}_{vm['patient']['record_number']}.pdf",
                          mime="application/pdf", key=f"pdf_{key}"):
        from app.state import current_user
        from db.session import session_scope

        with session_scope() as s:
            repo.audit(s, current_user(), "export", "assessment_pdf", a["id"])
