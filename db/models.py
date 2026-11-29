"""SQLAlchemy ORM models. The schema itself is created by Alembic (migrations/)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


ROLE_ADMIN = "admin"
ROLE_DOCTOR = "doctor"
ROLES = (ROLE_ADMIN, ROLE_DOCTOR)


class Doctor(Base):
    """Application users. ``role`` = admin (hospital interface + accounts) or doctor."""

    __tablename__ = "doctors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(100), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default=ROLE_DOCTOR)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("doctors.id"), nullable=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    record_number: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    date_of_birth: Mapped[datetime | None] = mapped_column(Date, nullable=True)
    age_at_registration: Mapped[float | None] = mapped_column(Float, nullable=True)
    gender: Mapped[str] = mapped_column(String(16), nullable=False)
    phone: Mapped[str | None] = mapped_column(String(32), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), nullable=False)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    updated_by_id: Mapped[int | None] = mapped_column(ForeignKey("doctors.id"), nullable=True)
    is_deleted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    deleted_by_id: Mapped[int | None] = mapped_column(ForeignKey("doctors.id"), nullable=True)

    assessments: Mapped[list["Assessment"]] = relationship(back_populates="patient", order_by="Assessment.created_at")


class ModelVersion(Base):
    """A trained bundle on disk. Exactly one version is active for doctors."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version_tag: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)  # builtin | hospital
    path: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="candidate")  # candidate | active | retired
    is_quick: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model_card: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("doctors.id"), nullable=True)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    activated_by_id: Mapped[int | None] = mapped_column(ForeignKey("doctors.id"), nullable=True)


class Assessment(Base):
    """One prediction. Immutable once written (a medical record)."""

    __tablename__ = "assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), nullable=False, index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), nullable=False)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), nullable=False)
    model_version_tag: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow, index=True)

    # Raw inputs (ILPD units). Optional ones may be NULL.
    age_years: Mapped[float | None] = mapped_column(Float)
    gender_code: Mapped[float | None] = mapped_column(Float)
    total_bilirubin: Mapped[float | None] = mapped_column(Float)
    direct_bilirubin: Mapped[float | None] = mapped_column(Float)
    alkaline_phosphotase: Mapped[float | None] = mapped_column(Float)
    alt: Mapped[float | None] = mapped_column(Float)
    ast: Mapped[float | None] = mapped_column(Float)
    total_proteins: Mapped[float | None] = mapped_column(Float)
    albumin: Mapped[float | None] = mapped_column(Float)
    albumin_globulin_ratio: Mapped[float | None] = mapped_column(Float)

    engineered_features: Mapped[dict] = mapped_column(JSON, nullable=False)
    model_input_vector: Mapped[dict] = mapped_column(JSON, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(32), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    shap_values: Mapped[list] = mapped_column(JSON, nullable=False)
    shap_base_value: Mapped[float] = mapped_column(Float, nullable=False)
    input_warnings: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    clinical_notes: Mapped[str | None] = mapped_column(Text)

    patient: Mapped[Patient] = relationship(back_populates="assessments")
    doctor: Mapped[Doctor] = relationship(foreign_keys=[doctor_id])
    model_version: Mapped[ModelVersion] = relationship()


# Original column name -> Assessment attribute.
INPUT_COLUMNS = {
    "Age": "age_years",
    "Gender": "gender_code",
    "Total_Bilirubin": "total_bilirubin",
    "Direct_Bilirubin": "direct_bilirubin",
    "Alkaline_Phosphotase": "alkaline_phosphotase",
    "ALT": "alt",
    "AST": "ast",
    "Total_Proteins": "total_proteins",
    "Albumin": "albumin",
    "Albumin_Globulin_Ratio": "albumin_globulin_ratio",
}


class TrainingJob(Base):
    """A framework run started from the hospital interface."""

    __tablename__ = "training_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("doctors.id"), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(200), nullable=False)
    upload_path: Mapped[str] = mapped_column(String(500), nullable=False)
    column_mapping: Mapped[dict] = mapped_column(JSON, nullable=False)
    target_positive: Mapped[list] = mapped_column(JSON, nullable=False)
    target_negative: Mapped[list] = mapped_column(JSON, nullable=False)
    quick_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")  # queued|running|succeeded|failed
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    pid: Mapped[int | None] = mapped_column(Integer)
    log: Mapped[str] = mapped_column(Text, nullable=False, default="")
    error: Mapped[str | None] = mapped_column(Text)
    clean_report: Mapped[dict | None] = mapped_column(JSON)
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))


class AuditLog(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow, index=True)
    doctor_id: Mapped[int | None] = mapped_column(ForeignKey("doctors.id"), nullable=True, index=True)
    username: Mapped[str | None] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # login, view, create, edit, delete, export ...
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict | None] = mapped_column(JSON)
