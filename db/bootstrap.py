"""Idempotent start-up tasks (run by the Docker entrypoint and by the app):

1. create the first admin account from .env (ADMIN_USERNAME / ADMIN_PASSWORD / ADMIN_FULL_NAME)
   if no admin exists yet - credentials are never hard-coded;
2. register the built-in model bundle (models/ilpd_v1) and activate it if no model is active.

    python -m db.bootstrap
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.bundle import ModelBundle  # noqa: E402
from core.settings import PROJECT_ROOT, builtin_model_dir, load_config  # noqa: E402
from db import repository as repo  # noqa: E402
from db.models import ROLE_ADMIN, Doctor  # noqa: E402
from db.session import session_scope  # noqa: E402


def stored_path(path: Path) -> str:
    """Store paths inside the project relative to it, so the DB works locally and in Docker."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_path(stored: str) -> Path:
    p = Path(stored)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_admin(session) -> str:
    if session.scalar(select(Doctor).where(Doctor.role == ROLE_ADMIN)):
        return "admin exists"
    username, password = os.environ.get("ADMIN_USERNAME"), os.environ.get("ADMIN_PASSWORD")
    if not username or not password:
        return "no admin yet: set ADMIN_USERNAME and ADMIN_PASSWORD in .env and run `python -m db.bootstrap`"
    repo.create_doctor(session, None, username, os.environ.get("ADMIN_FULL_NAME", "Administrator"), password, ROLE_ADMIN)
    return f"admin '{username.lower()}' created"


def ensure_builtin_model(session) -> str:
    bundle = ModelBundle.load(builtin_model_dir())  # verifies file hashes
    mv = repo.register_model_version(session, None, bundle.card, Path(stored_path(builtin_model_dir())), "builtin")
    if repo.get_active_version(session) is None:
        repo.activate_version(session, None, mv.id)
        return f"model {mv.version_tag} registered and activated"
    return f"model {mv.version_tag} registered"


def main() -> None:
    load_config()
    with session_scope() as s:
        print("bootstrap:", ensure_admin(s))
        print("bootstrap:", ensure_builtin_model(s))


if __name__ == "__main__":
    main()
