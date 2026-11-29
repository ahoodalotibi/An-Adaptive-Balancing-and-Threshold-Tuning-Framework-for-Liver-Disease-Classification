"""Doctor interface – CSV export of all assessments (PDF per assessment is on the result screen)."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from app.state import disclaimer, require_user
from db import repository as repo
from db.session import session_scope

user = require_user()
st.title("Export")
disclaimer()
st.write("CSV of all assessments of non-deleted patients: raw inputs, engineered features, risk score, class, risk level, "
         "SHAP values, model version, doctor and timestamp. PDF reports are downloaded from each assessment's result screen.")
st.warning("The file contains identifiable patient data. Store and share it according to your hospital's data-protection rules.")

with session_scope() as s:
    df = repo.assessments_dataframe(s)
st.metric("Assessments in export", len(df))
if not df.empty:
    with st.expander("Preview (first 20 rows)"):
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)
    if st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8-sig"),
                          file_name=f"assessments_{datetime.now():%Y%m%d_%H%M}.csv", mime="text/csv", type="primary"):
        with session_scope() as s:
            repo.audit(s, user, "export", "assessments_csv", None, {"rows": len(df)})
