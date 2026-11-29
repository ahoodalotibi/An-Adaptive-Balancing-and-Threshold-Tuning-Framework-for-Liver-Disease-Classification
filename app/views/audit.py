"""Hospital interface – audit log (who viewed, created, edited or deleted what, and when)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.state import require_admin
from db import repository as repo
from db.session import session_scope

require_admin()
st.title("Audit log")
limit = st.select_slider("Show last", [100, 500, 2000, 10000], value=500)
with session_scope() as s:
    rows = [{"Time (UTC)": repo.iso(e.timestamp), "User": e.username or "—", "Action": e.action, "Entity": e.entity_type,
             "Entity ID": e.entity_id, "Details": json.dumps(e.details, ensure_ascii=False) if e.details else ""}
            for e in repo.list_audit(s, limit)]
df = pd.DataFrame(rows)
if df.empty:
    st.info("No entries.")
    st.stop()
c1, c2 = st.columns(2)
actions = c1.multiselect("Action", sorted(df["Action"].unique()))
users = c2.multiselect("User", sorted(df["User"].unique()))
if actions:
    df = df[df["Action"].isin(actions)]
if users:
    df = df[df["User"].isin(users)]
st.dataframe(df, hide_index=True, use_container_width=True)
