import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESEARCH = ROOT / "research"
HAS_RESEARCH = (RESEARCH / "outputs" / "03_final_models" / "interface_final_catboost_pipeline.pkl").exists()
needs_research = pytest.mark.skipif(not HAS_RESEARCH, reason="research/outputs not present")


@pytest.fixture(scope="session")
def bundle():
    from core.bundle import ModelBundle

    return ModelBundle.load(ROOT / "models" / "ilpd_v1")


@pytest.fixture()
def db_url(tmp_path):
    """Fresh database created with the Alembic migrations (not create_all), so migrations are tested too."""
    from alembic import command
    from alembic.config import Config

    url = f"sqlite:///{tmp_path / 'test.db'}"
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.attributes["database_url"] = url
    command.upgrade(cfg, "head")
    return url


@pytest.fixture()
def session(db_url):
    from db.session import get_sessionmaker

    s = get_sessionmaker(db_url)()
    yield s
    s.rollback()
    s.close()


# ILPD row 2 of the raw file (a liver patient): used as a realistic example.
EXAMPLE = {"Age": 62.0, "Gender": 1.0, "Total_Bilirubin": 10.9, "Direct_Bilirubin": 5.5, "Alkaline_Phosphotase": 699.0,
           "ALT": 64.0, "AST": 100.0, "Total_Proteins": 7.5, "Albumin": 3.2, "Albumin_Globulin_Ratio": 0.74}
