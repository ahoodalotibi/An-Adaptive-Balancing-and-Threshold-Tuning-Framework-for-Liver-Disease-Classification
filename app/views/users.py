"""Hospital interface – doctor and admin accounts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.state import require_admin
from db import repository as repo
from db.models import ROLES
from db.session import session_scope

admin = require_admin()
st.title("Accounts")

with st.form("new_doctor", clear_on_submit=True):
    st.subheader("Create account")
    c1, c2 = st.columns(2)
    username = c1.text_input("Username *")
    full_name = c2.text_input("Full name *")
    c3, c4 = st.columns(2)
    password = c3.text_input("Initial password * (min. 10 characters)", type="password")
    role = c4.selectbox("Role", ROLES, index=ROLES.index("doctor"))
    if st.form_submit_button("Create", type="primary"):
        try:
            with session_scope() as s:
                repo.create_doctor(s, admin, username, full_name, password, role)
            st.success(f"Account '{username.strip().lower()}' created. Ask the user to change the password in “My account”.")
        except ValueError as e:
            st.error(str(e))

with session_scope() as s:
    docs = repo.list_doctors(s)
    table = pd.DataFrame([{"id": d.id, "Username": d.username, "Name": d.full_name, "Role": d.role, "Active": d.is_active,
                           "Last login (UTC)": repo.iso(d.last_login_at)} for d in docs])
st.subheader("Existing accounts")
st.dataframe(table.drop(columns="id"), hide_index=True, use_container_width=True)

ids = dict(zip(table["Username"], table["id"]))
who = st.selectbox("Manage account", list(ids))
c1, c2 = st.columns(2)
with c1:
    active = bool(table.set_index("Username").loc[who, "Active"])
    if st.button("Deactivate" if active else "Reactivate"):
        try:
            with session_scope() as s:
                repo.set_doctor_active(s, admin, int(ids[who]), not active)
            st.rerun()
        except ValueError as e:
            st.error(str(e))
with c2:
    with st.form("reset_pw", clear_on_submit=True):
        new_pw = st.text_input(f"New password for {who}", type="password")
        if st.form_submit_button("Reset password"):
            try:
                with session_scope() as s:
                    repo.reset_password(s, admin, int(ids[who]), new_pw)
                st.success("Password reset.")
            except ValueError as e:
                st.error(str(e))
