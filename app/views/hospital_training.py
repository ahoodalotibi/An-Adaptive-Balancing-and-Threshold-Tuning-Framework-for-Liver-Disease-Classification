"""Hospital interface – train the 5C-HFS + ABTT framework on the hospital's own labelled patients."""

from __future__ import annotations

import re
from dataclasses import asdict
from datetime import datetime

import pandas as pd
import streamlit as st

from app.state import cfg, require_admin
from core.constants import DISPLAY_NAMES, ORIGINAL_FEATURES, UNITS
from core.framework.data_intake import read_any_file, standardize_and_clean, suggest_mapping
from core.framework.settings import FrameworkSettings
from core.settings import upload_dir
from db import repository as repo
from db.bootstrap import stored_path
from db.session import session_scope
from jobs.launcher import mark_dead_jobs, start_job

user = require_admin()
st.title("Train on hospital data")
st.markdown(
    "Upload **previous patients with a confirmed diagnosis**. The framework then selects the tests (5C-HFS), "
    "the balancing method and the decision threshold (ABTT) for *this hospital's* patients, tunes and compares "
    "the models, and saves a new **candidate** model version. Doctors keep using the active model until an admin "
    "reviews the new version and activates it on the *Model versions* page."
)

with st.expander("Required data format"):
    st.markdown(
        "One row per patient, with these columns (any header names; you map them below) in the ILPD units:\n\n"
        + "\n".join(f"- **{DISPLAY_NAMES[c]}**" + (f" ({UNITS[c]})" if UNITS[c] else " (Male/Female)") for c in ORIGINAL_FEATURES)
        + "\n- **Diagnosis / label** (e.g. 1 = liver patient, 2 = non-liver, as in ILPD and LDPD)\n\n"
        "Rows without a label are dropped. As in notebook 04, rows whose inputs are identical but labels differ are removed, "
        "and exact duplicates are removed. Missing lab values are filled with medians learned on the training split only."
    )

s_full = FrameworkSettings.from_config(cfg())
up = st.file_uploader("Dataset (.csv or .xlsx)", type=["csv", "xlsx", "xls"])
if up is not None:
    key = f"{up.name}:{up.size}"
    if st.session_state.get("ht_key") != key:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", up.name)
        dest = upload_dir() / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(up.getvalue())
        st.session_state.update(ht_key=key, ht_path=str(dest))
    path = st.session_state["ht_path"]
    try:
        raw = read_any_file(path)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file: {e}")
        st.stop()

    st.subheader("1 · Preview")
    st.caption(f"{len(raw):,} rows × {raw.shape[1]} columns")
    st.dataframe(raw.head(10), use_container_width=True)

    st.subheader("2 · Map columns")
    suggested = suggest_mapping(raw.columns)
    cols = ["— not mapped —"] + list(raw.columns)
    mapping = {}
    grid = st.columns(3)
    for i, std in enumerate(ORIGINAL_FEATURES + ["target"]):
        label = "Diagnosis / label" if std == "target" else f"{DISPLAY_NAMES[std]}" + (f" ({UNITS[std]})" if UNITS[std] else "")
        default = cols.index(suggested[std]) if std in suggested else 0
        choice = grid[i % 3].selectbox(label, cols, index=default, key=f"map_{std}")
        if choice != cols[0]:
            mapping[std] = choice
    missing = [c for c in ORIGINAL_FEATURES + ["target"] if c not in mapping]
    if missing:
        st.warning("Map every column to continue: " + ", ".join("label" if c == "target" else DISPLAY_NAMES[c] for c in missing))
        st.stop()
    if len(set(mapping.values())) != len(mapping):
        st.error("Each uploaded column can be mapped only once.")
        st.stop()

    st.subheader("3 · Label values")
    label_values = sorted(raw[mapping["target"]].dropna().astype(str).str.strip().str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True).unique().tolist())
    c1, c2 = st.columns(2)
    pos = c1.multiselect("Values meaning **liver disease**", label_values, default=[v for v in label_values if v == "1"])
    neg = c2.multiselect("Values meaning **non-liver**", [v for v in label_values if v not in pos],
                         default=[v for v in label_values if v in ("2", "0") and v not in pos])
    if not pos or not neg:
        st.warning("Choose at least one value for each class.")
        st.stop()

    try:
        clean, report = standardize_and_clean(raw, mapping, pos, neg)
    except Exception as e:  # noqa: BLE001
        st.error(f"Cleaning failed: {e}")
        st.stop()
    rep = asdict(report)
    st.subheader("4 · Cleaning check")
    m = st.columns(5)
    m[0].metric("Rows uploaded", rep["initial_rows"])
    m[1].metric("Rows used", rep["final_rows"])
    m[2].metric("Liver disease", rep["positives"])
    m[3].metric("Non-liver", rep["negatives"])
    m[4].metric("Removed", rep["initial_rows"] - rep["final_rows"])
    st.caption(f"Dropped: missing label {rep['dropped_missing_target']}, unrecognised label {rep['dropped_unrecognised_target']}, "
               f"conflicting labels {rep['removed_conflicting_rows']}, exact duplicates {rep['removed_exact_duplicates']}. "
               f"Missing values (imputed): {rep['missing_values'] or 'none'}.")
    if min(rep["positives"], rep["negatives"]) < s_full.min_samples_per_class:
        st.error(f"Each class needs at least {s_full.min_samples_per_class} patients (technical minimum for the splits and CV).")
        st.stop()

    st.subheader("5 · Run")
    name = st.text_input("Dataset name (shown in the model card)", value=re.sub(r"\.[^.]+$", "", up.name))
    quick = st.checkbox("Quick test run (few trials/folds – checks the pipeline only; the result cannot be activated)")
    st.caption(
        "Full run = the notebook settings: "
        f"{s_full.cv_folds}-fold CV, {s_full.n_trials_rf} ABTT trials × 6 balancing methods, "
        f"{s_full.n_trials_models} trials × 5 models. It can take several hours on a small server."
    )
    if st.button("Start training", type="primary"):
        with session_scope() as s:
            job = repo.create_training_job(
                s, user, dataset_name=name.strip() or up.name, upload_path=stored_path(path), column_mapping=mapping,
                target_positive=pos, target_negative=neg, quick_mode=quick,
            )
            job_id = job.id
        pid = start_job(job_id)
        with session_scope() as s:
            from db.models import TrainingJob

            s.get(TrainingJob, job_id).pid = pid
        st.success(f"Training job #{job_id} started.")
        for k in ("ht_key", "ht_path"):
            st.session_state.pop(k, None)


@st.fragment(run_every=5)
def jobs_panel():
    st.subheader("Training jobs")
    with session_scope() as s:
        mark_dead_jobs(s)
        jobs = repo.list_training_jobs(s)
        rows = [{"Job": j.id, "Dataset": j.dataset_name, "Mode": "quick test" if j.quick_mode else "full", "Status": j.status,
                 "Started (UTC)": repo.iso(j.started_at), "Finished (UTC)": repo.iso(j.finished_at)} for j in jobs]
        logs = {j.id: (j.log or "", j.error) for j in jobs}
    if not rows:
        st.caption("No jobs yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    jid = st.selectbox("Show log of job", [r["Job"] for r in rows], key="ht_log_job")
    log, err = logs[jid]
    st.code("\n".join(log.strip().splitlines()[-40:]) or "(waiting for the worker …)", language=None)
    if err:
        with st.expander("Error details"):
            st.code(err, language=None)


jobs_panel()
