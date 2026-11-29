"""Streamlit entry point:  streamlit run app/main.py

Two interfaces behind one login:
  * Doctor interface   – new assessment, patient records, dashboard, export.
  * Hospital interface – (admin) train the framework on the hospital's own labelled
                         data, review and activate model versions, manage accounts, audit log.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.state import active_model, cfg, current_user, login, logout  # noqa: E402
from db import repository as repo  # noqa: E402
from db.auth import authenticate  # noqa: E402
from db.bootstrap import ensure_builtin_model  # noqa: E402
from db.models import ROLE_ADMIN  # noqa: E402
from db.session import session_scope  # noqa: E402

st.set_page_config(page_title=cfg()["app"]["title"], page_icon="🩺", layout="wide")


@st.cache_resource
def _startup() -> str:
    with session_scope() as s:
        return ensure_builtin_model(s)


try:
    _startup()
except Exception as exc:  # noqa: BLE001
    st.error(f"The database is not ready ({exc}). Run `alembic upgrade head` and `python -m db.bootstrap` first.")
    st.stop()


def login_page() -> None:
    st.title(cfg()["app"]["title"])
    st.warning(cfg()["app"]["disclaimer"], icon="⚠️")
    msg = st.session_state.pop("login_message", None)
    if msg:
        st.info(msg)
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        with session_scope() as s:
            user = authenticate(s, username, password)
            if user:
                repo.audit(s, user, "login", "doctor", user.id)
                s.flush()
                s.expunge(user)
            else:
                repo.audit(s, None, "login_failed", "doctor", None, {"username": username.strip().lower()[:64]})
        if user:
            login(user)
            st.rerun()
        else:
            st.error("Invalid username or password, or the account is inactive.")


user = current_user()
if user is None:
    st.navigation([st.Page(login_page, title="Sign in", icon="🔐")]).run()
    st.stop()

views = ROOT / "app" / "views"
doctor_pages = [
    st.Page(str(views / "new_assessment.py"), title="New assessment", icon="🧪", default=True),
    st.Page(str(views / "patient_records.py"), title="Patient records", icon="🗂️"),
    st.Page(str(views / "dashboard.py"), title="Dashboard", icon="📊"),
    st.Page(str(views / "export.py"), title="Export", icon="⬇️"),
    st.Page(str(views / "account.py"), title="My account", icon="👤"),
]
pages = {"Doctor interface": doctor_pages}
if user.role == ROLE_ADMIN:
    pages["Hospital interface"] = [
        st.Page(str(views / "hospital_training.py"), title="Train on hospital data", icon="🏥"),
        st.Page(str(views / "model_versions.py"), title="Model versions", icon="🧬"),
        st.Page(str(views / "users.py"), title="Accounts", icon="👥"),
        st.Page(str(views / "audit.py"), title="Audit log", icon="📜"),
    ]

with st.sidebar:
    st.markdown(f"**{user.full_name}**  \n`{user.username}` · {user.role}")
    mv, _ = active_model()
    if mv:
        st.caption(f"Active model: **{mv.version_tag}**")
    if st.button("Sign out", use_container_width=True):
        with session_scope() as s:
            repo.audit(s, user, "logout", "doctor", user.id)
        logout()
        st.rerun()

st.navigation(pages).run()
