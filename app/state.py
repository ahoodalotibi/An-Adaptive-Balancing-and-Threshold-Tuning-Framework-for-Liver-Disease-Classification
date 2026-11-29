"""Login state, session timeout, role checks and cached model loading (Streamlit side)."""

from __future__ import annotations

import time

import streamlit as st

from core.bundle import ModelBundle
from core.settings import load_config
from db import repository as repo
from db.bootstrap import resolve_path
from db.models import ROLE_ADMIN, Doctor, ModelVersion
from db.session import session_scope


def cfg() -> dict:
    return load_config()


def current_user() -> Doctor | None:
    """Re-read the user on every run so deactivation takes effect immediately."""
    uid = st.session_state.get("user_id")
    if uid is None:
        return None
    timeout = cfg()["app"].get("session_timeout_minutes", 30) * 60
    if time.time() - st.session_state.get("last_activity", 0) > timeout:
        logout(reason="Your session expired. Please sign in again.")
        return None
    st.session_state["last_activity"] = time.time()
    with session_scope() as s:
        user = s.get(Doctor, uid)
        if user is None or not user.is_active:
            logout()
            return None
        s.expunge(user)
        return user


def login(user: Doctor) -> None:
    st.session_state["user_id"] = user.id
    st.session_state["last_activity"] = time.time()


def logout(reason: str | None = None) -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if reason:
        st.session_state["login_message"] = reason


def require_user() -> Doctor:
    user = current_user()
    if user is None:
        st.stop()
    return user


def require_admin() -> Doctor:
    user = require_user()
    if user.role != ROLE_ADMIN:
        st.error("This page is only available to administrators.")
        st.stop()
    return user


@st.cache_resource(show_spinner="Loading model …")
def load_bundle(path: str, version_tag: str) -> ModelBundle:  # version_tag is part of the cache key
    return ModelBundle.load(resolve_path(path))


def active_model() -> tuple[ModelVersion | None, ModelBundle | None]:
    with session_scope() as s:
        mv = repo.get_active_version(s)
        if mv is None:
            return None, None
        s.expunge(mv)
    return mv, load_bundle(mv.path, mv.version_tag)


def bundle_for(mv: ModelVersion) -> ModelBundle:
    return load_bundle(mv.path, mv.version_tag)


def disclaimer() -> None:
    st.warning(cfg()["app"]["disclaimer"], icon="⚠️")
