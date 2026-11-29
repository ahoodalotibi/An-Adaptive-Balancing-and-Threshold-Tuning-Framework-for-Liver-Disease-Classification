"""Hospital interface – review model versions and choose the one doctors use."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.state import require_admin
from core.bundle import BundleIntegrityError, ModelBundle
from core.constants import DISPLAY_NAMES
from db import repository as repo
from db.bootstrap import resolve_path
from db.session import session_scope

user = require_admin()
st.title("Model versions")

with session_scope() as s:
    versions = repo.list_versions(s)
    for v in versions:
        s.expunge(v)

if not versions:
    st.info("No model versions registered.")
    st.stop()

st.dataframe(pd.DataFrame([{
    "Version": v.version_tag, "Status": v.status + (" (quick test)" if v.is_quick else ""), "Source": v.source,
    "Features": ", ".join(v.model_card.get("selected_features", [])), "Balancing": v.model_card.get("balancing_method"),
    "Threshold": round(v.model_card.get("threshold", 0), 2),
    "Test recall": round(v.model_card.get("test_metrics", {}).get("Recall", float("nan")), 3),
    "Test specificity": round(v.model_card.get("test_metrics", {}).get("Specificity", float("nan")), 3),
    "Test MCC": round(v.model_card.get("test_metrics", {}).get("MCC", float("nan")), 3),
    "Created (UTC)": repo.iso(v.created_at),
} for v in versions]), hide_index=True, use_container_width=True)

by_tag = {v.version_tag: v for v in versions}
tag = st.selectbox("Review version", list(by_tag))
v = by_tag[tag]
card = v.model_card
ds, tm, vm = card.get("dataset", {}), card.get("test_metrics", {}), card.get("validation_metrics", {})

st.header(f"{v.version_tag} – {card.get('display_name', '')}")
if v.is_quick:
    st.error("QUICK TEST model: trained with reduced settings to check the pipeline. It cannot be activated.")

c = st.columns(4)
c[0].metric("Patients used", ds.get("rows"))
c[1].metric("Liver / non-liver", f"{ds.get('positives')} / {ds.get('negatives')}")
c[2].metric("Balancing (ABTT)", card.get("balancing_method"))
c[3].metric("Threshold (ABTT)", f"{card.get('threshold', 0):.2f}")
st.markdown(
    f"**Selected features (5C-HFS):** {', '.join(DISPLAY_NAMES.get(f, f) for f in card.get('selected_features', []))}  \n"
    f"**Tests doctors must enter:** {', '.join(DISPLAY_NAMES.get(f, f) for f in card.get('required_inputs', []))}  \n"
    f"**Threshold rule:** {card.get('threshold_rule')} (selected on the validation split)  \n"
    f"**Split:** train {ds.get('train_rows')} · validation {ds.get('val_rows')} · held-out test {ds.get('test_rows')}"
)

st.subheader("Performance of the deployed model")
mt = pd.DataFrame({"Validation": vm, "Held-out test": tm}).T
st.dataframe(mt, use_container_width=True)
if card.get("model_comparison"):
    st.subheader("All models compared (notebook 03 procedure)")
    st.dataframe(pd.DataFrame(card["model_comparison"]), hide_index=True, use_container_width=True)
    st.caption(f"The interface always deploys {card.get('final_model', 'CatBoost')}, as in notebook 03's interface export.")

reports = resolve_path(v.path) / "reports"
if reports.exists():
    for fname, title in [("five_c_hfs_feature_scores.csv", "5C-HFS feature scores"), ("five_c_hfs_selection_history.csv", "5C-HFS greedy selection"),
                         ("abtt_balancing_comparison.csv", "ABTT balancing comparison")]:
        if (reports / fname).exists():
            with st.expander(title):
                st.dataframe(pd.read_csv(reports / fname), hide_index=True, use_container_width=True)
if ds.get("cleaning"):
    with st.expander("Data cleaning report"):
        st.json(ds["cleaning"])
with st.expander("Full model card (JSON)"):
    st.code(json.dumps(card, indent=2, ensure_ascii=False), language="json")

st.subheader("Activation")
if v.status == "active":
    st.success("This is the active model used by doctors.")
elif not v.is_quick:
    try:
        ModelBundle.load(resolve_path(v.path))
        ok_files = True
    except (BundleIntegrityError, FileNotFoundError) as e:
        ok_files = False
        st.error(f"The model files failed the integrity check: {e}")
    st.write("Activating changes the assessment form for all doctors to the tests this model needs. "
             "Earlier assessments keep the model version they were made with.")
    agree = st.checkbox("I have reviewed the data, the selected tests, the threshold and the test-set performance of this version.")
    if st.button("Activate for doctors", type="primary", disabled=not (agree and ok_files)):
        with session_scope() as s:
            repo.activate_version(s, user, v.id)
        st.success(f"{v.version_tag} is now active.")
        st.rerun()
