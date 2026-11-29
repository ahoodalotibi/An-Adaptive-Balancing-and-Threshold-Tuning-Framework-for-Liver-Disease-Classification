"""Doctor interface – new assessment."""

from __future__ import annotations

from datetime import date

import streamlit as st

from app.components import render_result, view_model
from app.state import active_model, cfg, disclaimer, require_user
from core.constants import DISPLAY_NAMES, ORIGINAL_FEATURES, UNITS
from core.predictor import assess
from core.validation import validate_inputs
from db import repository as repo
from db.models import ModelVersion
from db.session import session_scope

user = require_user()
st.title("New assessment")
disclaimer()

mv, bundle = active_model()
if bundle is None:
    st.error("No model is active. An administrator must activate a model version.")
    st.stop()

required = bundle.required_inputs
ranges = bundle.training_ranges
st.caption(
    f"Active model **{mv.version_tag}** – uses {', '.join(DISPLAY_NAMES.get(f, f) for f in bundle.features)}. "
    f"Decision threshold {bundle.threshold:.2f}."
)

# --------------------------------------------------------------------- patient
st.header("1 · Patient")
pending = st.session_state.pop("na_pending", None)  # applied before the widgets are created
if pending:
    st.session_state.update(na_mode="Existing patient", na_search=pending["record_number"], na_patient=pending["id"])
mode = st.radio("Patient", ["Existing patient", "New patient"], horizontal=True, label_visibility="collapsed", key="na_mode")
patient_id = None

if mode == "Existing patient":
    q = st.text_input("Search by name or record number", key="na_search")
    with session_scope() as s:
        found = repo.search_patients(s, q, limit=50)
        options = {p.id: f"{p.full_name} · {p.record_number}" for p in found}
    if not options:
        st.info("No patients found. Switch to “New patient” to register one.")
        st.stop()
    patient_id = st.selectbox("Select patient", list(options), format_func=options.get,
                              index=list(options).index(st.session_state["na_patient"]) if st.session_state.get("na_patient") in options else 0)
else:
    with st.form("new_patient"):
        c1, c2 = st.columns(2)
        full_name = c1.text_input("Full name *")
        record_number = c2.text_input("National ID / medical record number *")
        c3, c4, c5 = st.columns(3)
        dob = c3.date_input("Date of birth", value=None, min_value=date(1900, 1, 1), max_value=date.today())
        age = c4.number_input("…or age (years)", min_value=0.0, max_value=130.0, value=None, step=1.0)
        gender = c5.selectbox("Gender *", repo.GENDERS)
        phone = st.text_input("Phone (optional)")
        notes = st.text_area("Notes (optional)")
        if st.form_submit_button("Register patient", type="primary"):
            try:
                with session_scope() as s:
                    p = repo.create_patient(s, user, full_name=full_name, record_number=record_number, gender=gender,
                                            date_of_birth=dob, age_at_registration=age if dob is None else None, phone=phone, notes=notes)
                    st.session_state["na_pending"] = {"id": p.id, "record_number": p.record_number}
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    st.stop()

with session_scope() as s:
    patient = repo.get_patient(s, patient_id)
    default_age = repo.age_on(patient)
    gender = patient.gender
    st.markdown(f"**{patient.full_name}** · {patient.record_number} · {patient.gender}"
                + (f" · {default_age:g} years" if default_age is not None else ""))

# ------------------------------------------------------------------------ labs
st.header("2 · Laboratory results")
st.caption("Fields marked * are required by the active model. Others are stored with the assessment but not used by it. "
           "Units must be the ones shown (the units of the training data).")

values = {}
cols = st.columns(3)
fields = [c for c in ORIGINAL_FEATURES if c != "Gender"]
fields.sort(key=lambda c: (c not in required, ORIGINAL_FEATURES.index(c)))
for i, col in enumerate(fields):
    r = ranges.get(col)
    label = f"{DISPLAY_NAMES[col]} ({UNITS[col]})" + (" *" if col in required else "")
    help_txt = f"Training data range: {r['min']:,.4g} – {r['max']:,.4g} {UNITS[col]}" if r else None
    default = default_age if col == "Age" else None
    with cols[i % 3]:
        values[col] = st.number_input(label, min_value=0.0, value=default, step=None, format="%.2f", help=help_txt,
                                      key=f"lab_{patient_id}_{col}")

check = validate_inputs(values, gender, required, ranges)
for w in check.warnings:
    st.warning(w, icon="⚠️")

notes = st.text_area("Clinical notes for this assessment (optional)", key=f"notes_{patient_id}")

if st.button("Run assessment", type="primary", disabled=False):
    check = validate_inputs(values, gender, required, ranges)
    if not check.ok:
        for e in check.errors:
            st.error(e)
        st.stop()
    result = assess(bundle, check.values, cfg()["risk_display"].get("extra_bands") or None)
    with session_scope() as s:
        p = repo.get_patient(s, patient_id)
        a = repo.create_assessment(s, user, p, s.get(ModelVersion, mv.id), check.values, result, check.warnings, notes)
        st.session_state["na_last_assessment"] = a.id

if st.session_state.get("na_last_assessment"):
    with session_scope() as s:
        try:
            a = repo.get_assessment(s, st.session_state["na_last_assessment"])
        except LookupError:
            st.stop()
        if a.patient_id == patient_id:
            vm = view_model(a)
            st.divider()
            st.success(f"Assessment #{a.id} saved for {vm['patient']['full_name']}.")
            render_result(vm, key=f"new_{a.id}")
