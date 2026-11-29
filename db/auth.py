"""Password hashing (bcrypt) and authentication."""

from __future__ import annotations

import bcrypt
from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import Doctor, utcnow

MIN_PASSWORD_LENGTH = 10


def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be at most 72 bytes (bcrypt limit)")
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except ValueError:
        return False


_DUMMY_HASH = bcrypt.hashpw(b"timing-equaliser", bcrypt.gensalt(rounds=12)).decode("ascii")


def authenticate(session: Session, username: str, password: str) -> Doctor | None:
    user = session.scalar(select(Doctor).where(Doctor.username == username.strip().lower()))
    if user is None:
        verify_password(password, _DUMMY_HASH)  # same cost whether or not the user exists
        return None
    if not user.is_active or not verify_password(password, user.password_hash):
        return None
    user.last_login_at = utcnow()
    return user
