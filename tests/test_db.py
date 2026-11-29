from datetime import date

import pytest
from sqlalchemy import select

from core.predictor import assess
from db import repository as repo
from db.auth import authenticate, hash_password, verify_password
from db.models import AuditLog, ModelVersion
from tests.conftest import EXAMPLE


@pytest.fixture()
def admin(session):
    a = repo.create_doctor(session, None, "Admin", "Dr Admin", "a-long-password", "admin")
    session.commit()
    return a


@pytest.fixture()
def version(session, bundle):
    mv = repo.register_model_version(session, None, bundle.card, bundle.path, "builtin")
    repo.activate_version(session, None, mv.id)
    session.commit()
    return mv


def actions(session):
    return [(a.action, a.entity_type) for a in session.scalars(select(AuditLog).order_by(AuditLog.id))]


def test_password_hashing():
    h = hash_password("correct horse battery")
    assert h.startswith("$2") and "correct" not in h
    assert verify_password("correct horse battery", h) and not verify_password("wrong", h)
    with pytest.raises(ValueError):
        hash_password("short")


def test_authenticate(session, admin):
    assert authenticate(session, "ADMIN ", "a-long-password").id == admin.id
    assert authenticate(session, "admin", "nope") is None
    assert authenticate(session, "ghost", "a-long-password") is None
    repo.create_doctor(session, admin, "doc", "Dr Doc", "doctor-password", "doctor")
    doc = authenticate(session, "doc", "doctor-password")
    repo.set_doctor_active(session, admin, doc.id, False)
    assert authenticate(session, "doc", "doctor-password") is None


def test_duplicate_username_rejected(session, admin):
    with pytest.raises(ValueError):
        repo.create_doctor(session, admin, "admin", "x", "another-password", "doctor")


def test_patient_crud_soft_delete_and_audit(session, admin):
    p = repo.create_patient(session, admin, full_name="سارة علي", record_number="MRN-1", gender="Female", date_of_birth=date(1980, 5, 1))
    with pytest.raises(ValueError):
        repo.create_patient(session, admin, full_name="X", record_number="MRN-1", gender="Male", age_at_registration=40)
    with pytest.raises(ValueError):
        repo.create_patient(session, admin, full_name="Y", record_number="MRN-2", gender="Male")  # no DOB/age
    assert [x.id for x in repo.search_patients(session, "سارة")] == [p.id]
    assert [x.id for x in repo.search_patients(session, "mrn-1")] == [p.id]
    repo.update_patient(session, admin, p.id, phone="0500000000")
    assert repo.get_patient(session, p.id).phone == "0500000000"
    repo.soft_delete_patient(session, admin, p.id, "duplicate record")
    assert repo.search_patients(session, "MRN-1") == []
    with pytest.raises(LookupError):
        repo.get_patient(session, p.id)
    assert repo.get_patient(session, p.id, include_deleted=True).is_deleted
    assert ("create", "patient") in actions(session) and ("edit", "patient") in actions(session) and ("delete", "patient") in actions(session)


def test_age_on():
    from types import SimpleNamespace
    from datetime import datetime

    p = SimpleNamespace(date_of_birth=date(1960, 6, 15), age_at_registration=None, created_at=datetime(2026, 1, 1))
    assert repo.age_on(p, date(2026, 6, 14)) == 65 and repo.age_on(p, date(2026, 6, 15)) == 66


def test_assessment_saved_with_everything(session, admin, version, bundle):
    p = repo.create_patient(session, admin, full_name="Test", record_number="R1", gender="Male", age_at_registration=62)
    result = assess(bundle, EXAMPLE)
    a = repo.create_assessment(session, admin, p, version, EXAMPLE, result, ["w1"], "note")
    session.commit()
    a = repo.get_assessment(session, a.id)
    assert a.alt == 64.0 and a.albumin == 3.2 and a.total_proteins == 7.5
    assert a.risk_score == result.score and a.threshold_used == bundle.threshold
    assert a.predicted_class == result.predicted_class and a.risk_level == result.risk_level
    assert {c["feature"] for c in a.shap_values} == set(bundle.features)
    assert a.engineered_features["Liver_Stress_Score"] == pytest.approx(result.engineered_features["Liver_Stress_Score"])
    assert a.model_version_tag == "ilpd-v1" and a.doctor_id == admin.id and a.input_warnings == ["w1"]
    df = repo.assessments_dataframe(session)
    assert len(df) == 1 and df.loc[0, "risk_score"] == result.score and "shap_ALT" in df.columns
    stats = repo.dashboard_stats(session)
    assert stats["assessments"] == 1 and stats["by_level"] == {result.risk_level: 1}
    repo.soft_delete_patient(session, admin, p.id)
    assert repo.dashboard_stats(session)["assessments"] == 0 and repo.assessments_dataframe(session).empty


def test_single_active_version_and_quick_cannot_activate(session, bundle, version):
    quick_card = {**bundle.card, "model_version": "hosp-quick", "quick_mode": True}
    q = repo.register_model_version(session, None, quick_card, bundle.path, "hospital")
    with pytest.raises(ValueError):
        repo.activate_version(session, None, q.id)
    other = repo.register_model_version(session, None, {**bundle.card, "model_version": "hosp-2"}, bundle.path, "hospital")
    repo.activate_version(session, None, other.id)
    active = session.scalars(select(ModelVersion).where(ModelVersion.status == "active")).all()
    assert [v.version_tag for v in active] == ["hosp-2"]
    assert session.get(ModelVersion, version.id).status == "retired"


def test_migration_matches_models(db_url):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from db.models import Base
    from db.session import get_engine

    with get_engine(db_url).connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []
