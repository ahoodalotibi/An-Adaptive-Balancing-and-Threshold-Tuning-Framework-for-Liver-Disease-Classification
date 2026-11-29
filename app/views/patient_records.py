"""Doctor interface – patient records: search, history + trend, edit, soft-delete."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from app.charts import trend_chart
from app.components import render_result, view_model
from app.state import disclaimer, require_user
from db import repository as repo
from db.session import session_scope

user = require_user()
st.title("Patient records")

q = st.text_input("Search by name or national/medical record number")
with session_scope() as s:
    patients = repo.search_patients(s, q)
    table = pd.DataFrame([{"id": p.id, "Name": p.full_name, "Record number": p.record_number, "Gender": p.gender,
                           "Assessments": len(p.assessments), "Registered (UTC)": repo.iso(p.created_at)} for p in patients])

if table.empty:
    st.info("No patients match.")
    st.stop()

sel = st.dataframe(table.drop(columns="id"), hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row")
rows = sel.selection.rows if sel and sel.selection else []
if not rows:
    st.caption("Select a patient in the table to open the record.")
    st.stop()
patient_id = int(table.iloc[rows[0]]["id"])

with session_scope() as s:
    p = repo.get_patient(s, patient_id)
    if st.session_state.get("viewed_patient") != patient_id:
        repo.audit(s, user, "view", "patient", patient_id)
        st.session_state["viewed_patient"] = patient_id
    history = repo.list_assessments(s, patient_id)
    hist_df = pd.DataFrame([{"id": a.id, "created_at": a.created_at, "risk_score": a.risk_score, "threshold": a.threshold_used,
                             "predicted_class": a.predicted_class, "risk_level": a.risk_level, "model_version": a.model_version_tag,
                             "doctor": a.doctor.username} for a in history])
    info = dict(full_name=p.full_name, record_number=p.record_number, gender=p.gender, date_of_birth=p.date_of_birth,
                age_at_registration=p.age_at_registration, phone=p.phone or "", notes=p.notes or "")

st.header(f"{info['full_name']} · {info['record_number']}")
tab_hist, tab_edit = st.tabs(["Assessment history", "Patient details"])

with tab_hist:
    disclaimer()
    if hist_df.empty:
        st.info("No assessments yet. Use “New assessment”.")
    else:
        st.altair_chart(trend_chart(hist_df), use_container_width=True)
        st.caption("Dashed line: decision threshold of the model used for each assessment.")
        show = hist_df.assign(Date=hist_df["created_at"].map(repo.iso), Score=hist_df["risk_score"].map(lambda v: f"{v:.1%}"))
        st.dataframe(show[["id", "Date", "Score", "predicted_class", "risk_level", "model_version", "doctor"]].rename(
            columns={"id": "Assessment", "predicted_class": "Classification", "risk_level": "Risk level", "model_version": "Model", "doctor": "Doctor"}),
            hide_index=True, use_container_width=True)
        choice = st.selectbox("Open assessment", hist_df["id"].tolist()[::-1],
                              format_func=lambda i: f"#{i} – {repo.iso(hist_df.set_index('id').loc[i, 'created_at'])}")
        with session_scope() as s:
            a = repo.get_assessment(s, int(choice))
            if st.session_state.get("viewed_assessment") != a.id:
                repo.audit(s, user, "view", "assessment", a.id)
                st.session_state["viewed_assessment"] = a.id
            vm = view_model(a)
        render_result(vm, key=f"hist_{choice}")

with tab_edit:
    with st.form(f"edit_{patient_id}"):
        c1, c2 = st.columns(2)
        full_name = c1.text_input("Full name *", info["full_name"])
        record_number = c2.text_input("National ID / medical record number *", info["record_number"])
        c3, c4, c5 = st.columns(3)
        dob = c3.date_input("Date of birth", value=info["date_of_birth"], min_value=date(1900, 1, 1), max_value=date.today())
        age = c4.number_input("…or age at registration", min_value=0.0, max_value=130.0, value=info["age_at_registration"], step=1.0)
        gender = c5.selectbox("Gender *", repo.GENDERS, index=repo.GENDERS.index(info["gender"]))
        phone = st.text_input("Phone", info["phone"])
        notes = st.text_area("Notes", info["notes"])
        if st.form_submit_button("Save changes", type="primary"):
            try:
                with session_scope() as s:
                    repo.update_patient(s, user, patient_id, full_name=full_name, record_number=record_number, gender=gender,
                                        date_of_birth=dob, age_at_registration=age if dob is None else None, phone=phone, notes=notes)
                st.success("Saved.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    st.divider()
    with st.expander("Delete patient"):
        st.write("The patient is hidden from searches, exports and the dashboard (soft delete). "
                 "Records are kept in the database and the deletion is recorded in the audit log.")
        reason = st.text_input("Reason (required)", key=f"del_reason_{patient_id}")
        confirm = st.checkbox(f"I confirm deleting {info['full_name']} ({info['record_number']})", key=f"del_ok_{patient_id}")
        if st.button("Delete patient", disabled=not (confirm and reason.strip())):
            with session_scope() as s:
                repo.soft_delete_patient(s, user, patient_id, reason.strip())
            st.success("Patient deleted.")
            st.rerun()
