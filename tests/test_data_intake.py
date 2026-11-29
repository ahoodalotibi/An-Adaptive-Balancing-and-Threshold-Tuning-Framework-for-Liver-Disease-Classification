import pandas as pd
import pytest

from core.constants import ORIGINAL_FEATURES
from core.framework.data_intake import encode_gender, standardize_and_clean, suggest_mapping
from core.framework.runner import check_dataset_size
from core.framework.settings import FrameworkSettings

LDPD_HEADERS = ["Age of the patient", "Gender of the patient", "Total Bilirubin", "Direct Bilirubin", "\xa0Alkphos Alkaline Phosphotase",
                "\xa0Sgpt Alamine Aminotransferase", "Sgot Aspartate Aminotransferase", "Total Protiens", "\xa0ALB Albumin",
                "A/G Ratio Albumin and Globulin Ratio", "Result"]


def frame(rows):
    return pd.DataFrame(rows, columns=LDPD_HEADERS)


def test_suggest_mapping_recognises_ldpd_headers():
    m = suggest_mapping(LDPD_HEADERS)
    assert set(m) == set(ORIGINAL_FEATURES + ["target"])
    assert m["ALT"] == "\xa0Sgpt Alamine Aminotransferase"


def test_gender_encoding():
    assert encode_gender(pd.Series(["Male", " female", "M", "x"])).tolist()[:3] == [1, 0, 1]


def test_cleaning_like_notebook04():
    base = [40, "Male", 1, .3, 200, 30, 35, 7, 3.5, 1.0]
    rows = [
        base + [1], base + [1],                       # exact duplicate -> one removed
        [50, "Female", 1, .2, 180, 20, 22, 6.8, 3.4, 1.0, 1],
        [50, "Female", 1, .2, 180, 20, 22, 6.8, 3.4, 1.0, 2],  # conflicting label -> both removed
        [60, "Male", 2, 1, 300, 80, 90, 7, 3.0, None, 2],     # missing A/G kept (imputed later)
        [61, "Male", 2, 1, 300, 80, 90, 7, 3.0, 1.0, None],   # missing label dropped
        [62, "Male", 2, 1, 300, 80, 90, 7, 3.0, 1.0, 9],      # unrecognised label dropped
    ]
    df_raw = frame(rows)
    df, rep = standardize_and_clean(df_raw, suggest_mapping(df_raw.columns), ["1"], ["2"])
    assert rep.dropped_missing_target == 1 and rep.dropped_unrecognised_target == 1
    assert rep.removed_conflicting_rows == 2 and rep.removed_exact_duplicates == 1
    assert len(df) == 2 and sorted(df["target"].tolist()) == [0, 1]
    assert rep.missing_values == {"Albumin_Globulin_Ratio": 1}


def test_unmapped_columns_rejected():
    with pytest.raises(ValueError):
        standardize_and_clean(frame([]), {"Age": "Age of the patient"}, ["1"], ["2"])


def test_minimum_class_size():
    s = FrameworkSettings(min_samples_per_class=50)
    df = pd.DataFrame({"target": [1] * 100 + [0] * 10})
    with pytest.raises(ValueError):
        check_dataset_size(df, s)
