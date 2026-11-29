"""Database operations. Every write (and every view of patient data) goes through here
and is recorded in ``audit_log``."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from db.auth import hash_password
from db.models import (
    INPUT_COLUMNS,
    ROLES,
    Assessment,
    AuditLog,
    Doctor,
    ModelVersion,
    Patient,
    TrainingJob,
    utcnow,
)

GENDERS = ("Male", "Female", "Other / not recorded")


# ------------------------------------------------------------------------ audit
def audit(session: Session, actor: Doctor | None, action: str, entity_type: str, entity_id=None, details: dict | None = None) -> None:
    session.add(
        AuditLog(
            doctor_id=actor.id if actor else None,
            username=actor.username if actor else None,
            action=action,
            entity_type=entity_type,
            entity_id=None if entity_id is None else str(entity_id),
            details=details,
        )
    )


def list_audit(session: Session, limit: int = 500) -> list[AuditLog]:
    return list(session.scalars(select(AuditLog).order_by(AuditLog.timestamp.desc(), AuditLog.id.desc()).limit(limit)))


# ---------------------------------------------------------------------- doctors
def create_doctor(session: Session, actor: Doctor | None, username: str, full_name: str, password: str, role: str) -> Doctor:
    username = username.strip().lower()
    if not username or not full_name.strip():
        raise ValueError("Username and full name are required")
    if role not in ROLES:
        raise ValueError(f"Role must be one of {ROLES}")
    if session.scalar(select(Doctor).where(Doctor.username == username)):
        raise ValueError(f"Username '{username}' already exists")
    doc = Doctor(username=username, full_name=full_name.strip(), password_hash=hash_password(password), role=role,
                 created_by_id=actor.id if actor else None)
    session.add(doc)
    session.flush()
    audit(session, actor, "create", "doctor", doc.id, {"username": username, "role": role})
    return doc


def list_doctors(session: Session) -> list[Doctor]:
    return list(session.scalars(select(Doctor).order_by(Doctor.username)))


def set_doctor_active(session: Session, actor: Doctor, doctor_id: int, active: bool) -> None:
    doc = session.get(Doctor, doctor_id)
    if doc.id == actor.id and not active:
        raise ValueError("You cannot deactivate your own account")
    doc.is_active = active
    audit(session, actor, "edit", "doctor", doc.id, {"is_active": active})


def reset_password(session: Session, actor: Doctor, doctor_id: int, new_password: str) -> None:
    doc = session.get(Doctor, doctor_id)
    doc.password_hash = hash_password(new_password)
    audit(session, actor, "edit", "doctor", doc.id, {"password": "reset"})


# --------------------------------------------------------------------- patients
def _patient_fields(full_name, record_number, gender, date_of_birth, age_at_registration, phone, notes) -> dict:
    full_name, record_number = (full_name or "").strip(), (record_number or "").strip()
    if not full_name or not record_number:
        raise ValueError("Full name and national/medical record number are required")
    if gender not in GENDERS:
        raise ValueError(f"Gender must be one of {GENDERS}")
    if date_of_birth is None and age_at_registration is None:
        raise ValueError("Enter a date of birth or an age")
    if date_of_birth is not None and date_of_birth > date.today():
        raise ValueError("Date of birth cannot be in the future")
    return dict(full_name=full_name, record_number=record_number, gender=gender, date_of_birth=date_of_birth,
                age_at_registration=age_at_registration, phone=(phone or "").strip() or None, notes=(notes or "").strip() or None)


def create_patient(session: Session, actor: Doctor, *, full_name, record_number, gender, date_of_birth=None,
                   age_at_registration=None, phone=None, notes=None) -> Patient:
    fields = _patient_fields(full_name, record_number, gender, date_of_birth, age_at_registration, phone, notes)
    if session.scalar(select(Patient).where(Patient.record_number == fields["record_number"])):
        raise ValueError(f"A patient with record number {fields['record_number']} already exists")
    p = Patient(**fields, created_by_id=actor.id)
    session.add(p)
    session.flush()
    audit(session, actor, "create", "patient", p.id, {"record_number": p.record_number})
    return p


def update_patient(session: Session, actor: Doctor, patient_id: int, **kwargs) -> Patient:
    p = get_patient(session, patient_id)
    fields = _patient_fields(
        kwargs.get("full_name", p.full_name), kwargs.get("record_number", p.record_number), kwargs.get("gender", p.gender),
        kwargs.get("date_of_birth", p.date_of_birth), kwargs.get("age_at_registration", p.age_at_registration),
        kwargs.get("phone", p.phone), kwargs.get("notes", p.notes),
    )
    clash = session.scalar(select(Patient).where(Patient.record_number == fields["record_number"], Patient.id != p.id))
    if clash:
        raise ValueError(f"Record number {fields['record_number']} belongs to another patient")
    changes = {}
    for k, v in fields.items():
        old = getattr(p, k)
        if old != v:
            changes[k] = {"from": str(old) if old is not None else None, "to": str(v) if v is not None else None}
            setattr(p, k, v)
    if changes:
        p.updated_at, p.updated_by_id = utcnow(), actor.id
        audit(session, actor, "edit", "patient", p.id, changes)
    return p


def soft_delete_patient(session: Session, actor: Doctor, patient_id: int, reason: str = "") -> None:
    p = get_patient(session, patient_id)
    p.is_deleted, p.deleted_at, p.deleted_by_id = True, utcnow(), actor.id
    audit(session, actor, "delete", "patient", p.id, {"soft_delete": True, "reason": reason})


def get_patient(session: Session, patient_id: int, include_deleted: bool = False) -> Patient:
    p = session.get(Patient, patient_id)
    if p is None or (p.is_deleted and not include_deleted):
        raise LookupError("Patient not found")
    return p


def search_patients(session: Session, query: str = "", limit: int = 200) -> list[Patient]:
    stmt = select(Patient).where(Patient.is_deleted.is_(False))
    q = (query or "").strip()
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Patient.full_name.ilike(like), Patient.record_number.ilike(like)))
    return list(session.scalars(stmt.order_by(Patient.full_name).limit(limit)))


def age_on(patient: Patient, on: date | None = None) -> float | None:
    on = on or date.today()
    if patient.date_of_birth:
        dob = patient.date_of_birth
        return float(on.year - dob.year - ((on.month, on.day) < (dob.month, dob.day)))
    if patient.age_at_registration is not None:
        years = (on - patient.created_at.date()).days // 365
        return float(patient.age_at_registration + years)
    return None


# ------------------------------------------------------------------ assessments
def create_assessment(session: Session, actor: Doctor, patient: Patient, version: ModelVersion, values: dict,
                      result, warnings: list, clinical_notes: str = "") -> Assessment:
    """``values``: validated inputs; ``result``: core.predictor.AssessmentResult."""
    a = Assessment(
        patient_id=patient.id,
        doctor_id=actor.id,
        model_version_id=version.id,
        model_version_tag=version.version_tag,
        engineered_features=result.engineered_features,
        model_input_vector=result.model_input_vector,
        risk_score=result.score,
        threshold_used=result.threshold,
        predicted_class=result.predicted_class,
        risk_level=result.risk_level,
        shap_values=[{"feature": c.feature, "display_name": c.display_name, "value": c.value, "shap": c.shap} for c in result.contributions],
        shap_base_value=result.base_value,
        input_warnings=list(warnings),
        clinical_notes=(clinical_notes or "").strip() or None,
    )
    for col, attr in INPUT_COLUMNS.items():
        setattr(a, attr, values.get(col))
    session.add(a)
    session.flush()
    audit(session, actor, "create", "assessment", a.id, {"patient_id": patient.id, "model_version": version.version_tag,
                                                         "risk_score": round(result.score, 4), "class": result.predicted_class})
    return a


def assessment_inputs(a: Assessment) -> dict:
    return {col: getattr(a, attr) for col, attr in INPUT_COLUMNS.items() if getattr(a, attr) is not None}


def list_assessments(session: Session, patient_id: int) -> list[Assessment]:
    return list(session.scalars(select(Assessment).where(Assessment.patient_id == patient_id).order_by(Assessment.created_at)))


def get_assessment(session: Session, assessment_id: int) -> Assessment:
    a = session.get(Assessment, assessment_id)
    if a is None or a.patient.is_deleted:
        raise LookupError("Assessment not found")
    return a


def assessments_dataframe(session: Session, include_deleted_patients: bool = False) -> pd.DataFrame:
    stmt = select(Assessment, Patient, Doctor).join(Patient, Assessment.patient_id == Patient.id).join(Doctor, Assessment.doctor_id == Doctor.id)
    if not include_deleted_patients:
        stmt = stmt.where(Patient.is_deleted.is_(False))
    rows = []
    for a, p, d in session.execute(stmt.order_by(Assessment.created_at)):
        row = {
            "assessment_id": a.id, "created_at": a.created_at, "patient_id": p.id, "patient_name": p.full_name,
            "record_number": p.record_number, "gender": p.gender, "doctor": d.username, "model_version": a.model_version_tag,
        }
        for col, attr in INPUT_COLUMNS.items():
            row[col] = getattr(a, attr)
        for k, v in (a.engineered_features or {}).items():
            row[f"eng_{k}"] = v
        row.update({"risk_score": a.risk_score, "threshold": a.threshold_used, "predicted_class": a.predicted_class,
                    "risk_level": a.risk_level})
        for c in a.shap_values or []:
            row[f"shap_{c['feature']}"] = c["shap"]
        row["shap_base_value"] = a.shap_base_value
        row["warnings"] = " | ".join(a.input_warnings or [])
        rows.append(row)
    return pd.DataFrame(rows)


def dashboard_stats(session: Session) -> dict:
    live = select(Assessment).join(Patient).where(Patient.is_deleted.is_(False)).subquery()
    total = session.scalar(select(func.count()).select_from(live)) or 0
    by_level = dict(session.execute(select(live.c.risk_level, func.count()).group_by(live.c.risk_level)).all())
    by_class = dict(session.execute(select(live.c.predicted_class, func.count()).group_by(live.c.predicted_class)).all())
    by_version = dict(session.execute(select(live.c.model_version_tag, func.count()).group_by(live.c.model_version_tag)).all())
    patients = session.scalar(select(func.count()).select_from(Patient).where(Patient.is_deleted.is_(False))) or 0
    return {"assessments": total, "patients": patients, "by_level": by_level, "by_class": by_class, "by_version": by_version}


# --------------------------------------------------------------- model versions
def register_model_version(session: Session, actor: Doctor | None, card: dict, path: Path, source: str) -> ModelVersion:
    existing = session.scalar(select(ModelVersion).where(ModelVersion.version_tag == card["model_version"]))
    if existing:
        return existing
    mv = ModelVersion(version_tag=card["model_version"], display_name=card.get("display_name", card["model_version"]),
                      source=source, path=str(path), status="candidate", is_quick=bool(card.get("quick_mode")),
                      model_card=card, created_by_id=actor.id if actor else None)
    session.add(mv)
    session.flush()
    audit(session, actor, "create", "model_version", mv.id, {"version": mv.version_tag, "source": source})
    return mv


def get_active_version(session: Session) -> ModelVersion | None:
    return session.scalar(select(ModelVersion).where(ModelVersion.status == "active"))


def list_versions(session: Session) -> list[ModelVersion]:
    return list(session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())))


def activate_version(session: Session, actor: Doctor | None, version_id: int) -> ModelVersion:
    mv = session.get(ModelVersion, version_id)
    if mv is None:
        raise LookupError("Model version not found")
    if mv.is_quick:
        raise ValueError("Quick-test models cannot be activated for doctors")
    previous = get_active_version(session)
    if previous and previous.id != mv.id:
        previous.status = "retired"
    mv.status, mv.activated_at, mv.activated_by_id = "active", utcnow(), actor.id if actor else None
    audit(session, actor, "activate", "model_version", mv.id,
          {"version": mv.version_tag, "previous": previous.version_tag if previous else None})
    return mv


# ---------------------------------------------------------------- training jobs
def create_training_job(session: Session, actor: Doctor, **fields) -> TrainingJob:
    job = TrainingJob(created_by_id=actor.id, **fields)
    session.add(job)
    session.flush()
    audit(session, actor, "create", "training_job", job.id, {"dataset": job.dataset_name, "quick": job.quick_mode})
    return job


def list_training_jobs(session: Session) -> list[TrainingJob]:
    return list(session.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc())))


def iso(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%d %H:%M") if dt else ""
