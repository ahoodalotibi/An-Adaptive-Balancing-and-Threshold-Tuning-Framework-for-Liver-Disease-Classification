"""Change own password."""

from __future__ import annotations

import streamlit as st

from app.state import require_user
from db import repository as repo
from db.auth import verify_password
from db.models import Doctor
from db.session import session_scope

user = require_user()
st.title("My account")
st.write(f"**{user.full_name}** · `{user.username}` · role: {user.role}")
with st.form("pw"):
    old = st.text_input("Current password", type="password")
    new = st.text_input("New password (min. 10 characters)", type="password")
    new2 = st.text_input("Repeat new password", type="password")
    if st.form_submit_button("Change password", type="primary"):
        with session_scope() as s:
            me = s.get(Doctor, user.id)
            if not verify_password(old, me.password_hash):
                st.error("Current password is wrong.")
            elif new != new2:
                st.error("The new passwords do not match.")
            else:
                try:
                    repo.reset_password(s, me, me.id, new)
                    st.success("Password changed.")
                except ValueError as e:
                    st.error(str(e))
