"""Doctor interface – dashboard."""

from __future__ import annotations

import streamlit as st

from app.charts import count_bars
from app.state import active_model, require_user
from db import repository as repo
from db.session import session_scope

require_user()
st.title("Dashboard")

with session_scope() as s:
    stats = repo.dashboard_stats(s)
mv, bundle = active_model()

c1, c2, c3 = st.columns(3)
c1.metric("Assessments", stats["assessments"])
c2.metric("Patients", stats["patients"])
c3.metric("Active model", mv.version_tag if mv else "—")

if stats["assessments"] == 0:
    st.info("No assessments yet.")
else:
    left, right = st.columns(2)
    with left:
        st.subheader("Risk levels")
        st.altair_chart(count_bars(stats["by_level"], "Assessments"), use_container_width=True)
    with right:
        st.subheader("Classification")
        st.altair_chart(count_bars(stats["by_class"], "Assessments"), use_container_width=True)
    if len(stats["by_version"]) > 1:
        st.subheader("Assessments per model version")
        st.altair_chart(count_bars(stats["by_version"], "Assessments"), use_container_width=True)

if bundle is not None:
    card = bundle.card
    tm, ds = card.get("test_metrics", {}), card.get("dataset", {})
    st.subheader(f"Active model performance (held-out test set, {ds.get('test_rows', '?')} patients)")
    cols = st.columns(6)
    for col, key in zip(cols, ["Recall", "Specificity", "Accuracy", "F1", "MCC", "ROC_AUC"]):
        col.metric(key.replace("_", "-"), f"{tm[key]:.3f}" if key in tm else "—")
    st.caption(f"Values read from the model card of {card['model_version']} ({ds.get('name', '')}). "
               f"Confusion matrix: TN {tm.get('TN')}, FP {tm.get('FP')}, FN {tm.get('FN')}, TP {tm.get('TP')}.")
