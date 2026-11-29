"""Reading and cleaning a labelled dataset, and the anti-leakage split.

* ``read_any_file`` / column clean-up / ``encode_gender`` / duplicate and
  conflicting-label removal come from notebook 04 (sections 2-4), which is the
  version of the framework written for a new, external dataset.
* ``split_like_notebook02`` is the split of notebook 02 section 2
  (sealed test 20 %, then validation 30 % of the rest, stratified, seed 42).
* ``load_ilpd_notebook02`` reproduces notebook 02 section 1 exactly, including its
  full-dataset median imputation, so the built-in model can be checked against it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from core.constants import ORIGINAL_FEATURES

ILPD_COLUMNS = ORIGINAL_FEATURES + ["Dataset"]

# Notebook 04 rename_map (Kaggle LDPD headers) + the standard names themselves.
KNOWN_HEADERS = {
    "Age of the patient": "Age",
    "Gender of the patient": "Gender",
    "Total Bilirubin": "Total_Bilirubin",
    "Direct Bilirubin": "Direct_Bilirubin",
    "Alkphos Alkaline Phosphotase": "Alkaline_Phosphotase",
    "Sgpt Alamine Aminotransferase": "ALT",
    "Sgot Aspartate Aminotransferase": "AST",
    "Total Protiens": "Total_Proteins",
    "ALB Albumin": "Albumin",
    "A/G Ratio Albumin and Globulin Ratio": "Albumin_Globulin_Ratio",
    "Result": "target",
    "Dataset": "target",
    "target": "target",
    **{c: c for c in ORIGINAL_FEATURES},
}


def clean_header(name) -> str:
    """Notebook 04: replace non-breaking spaces and strip (also drops a stray BOM / replacement char)."""
    s = str(name).replace("\xa0", " ").replace("﻿", "").replace("�", "")
    return re.sub(r"\s+", " ", s).strip()


def safe_read_csv(path_or_buffer, header="infer"):
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252", "ISO-8859-1"]
    last_error = None
    for enc in encodings:
        try:
            if hasattr(path_or_buffer, "seek"):
                path_or_buffer.seek(0)
            return pd.read_csv(path_or_buffer, header=header, encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e
    raise last_error


def read_any_file(path, header="infer") -> pd.DataFrame:
    lower = str(path).lower()
    if lower.endswith(".csv"):
        df = safe_read_csv(path, header=header)
    elif lower.endswith(".xlsx") or lower.endswith(".xls"):
        df = pd.read_excel(path, header=header)
    else:
        raise ValueError(f"Unsupported file type: {path} (use .csv or .xlsx)")
    df.columns = [clean_header(c) for c in df.columns]
    return df


def suggest_mapping(columns) -> dict:
    """Standard column -> uploaded column, for headers that are recognised."""
    mapping = {}
    for col in columns:
        std = KNOWN_HEADERS.get(clean_header(col))
        if std and std not in mapping:
            mapping[std] = col
    return mapping


def encode_gender(s: pd.Series) -> pd.Series:
    """Notebook 04 ``encode_gender`` (Male = 1, Female = 0)."""
    return s.astype(str).str.strip().str.lower().map({"male": 1, "female": 0, "m": 1, "f": 0, "1": 1, "0": 0})


@dataclass
class CleanReport:
    initial_rows: int = 0
    dropped_missing_target: int = 0
    dropped_unrecognised_target: int = 0
    removed_conflicting_rows: int = 0
    removed_exact_duplicates: int = 0
    final_rows: int = 0
    positives: int = 0
    negatives: int = 0
    missing_values: dict = field(default_factory=dict)


def standardize_and_clean(
    df_raw: pd.DataFrame, mapping: dict, positive_values: list, negative_values: list
) -> tuple[pd.DataFrame, CleanReport]:
    """Rename to the standard columns and clean as in notebook 04 section 4.

    ``mapping``: standard column (incl. ``"target"``) -> uploaded column.
    ``positive_values``: target values meaning "liver patient" (ILPD/LDPD use 1).
    ``negative_values``: target values meaning "non-liver" (ILPD/LDPD use 2).
    """
    missing = [c for c in ORIGINAL_FEATURES + ["target"] if c not in mapping]
    if missing:
        raise ValueError(f"Columns not mapped: {missing}")

    df = pd.DataFrame({std: df_raw[src] for std, src in mapping.items() if std in ORIGINAL_FEATURES + ["target"]})
    df = df[ORIGINAL_FEATURES + ["target"]]
    rep = CleanReport(initial_rows=len(df))

    before = len(df)
    df = df.dropna(subset=["target"]).copy()
    rep.dropped_missing_target = before - len(df)

    tgt = df["target"].astype(str).str.strip().str.lower()
    pos = {str(v).strip().lower() for v in positive_values}
    neg = {str(v).strip().lower() for v in negative_values}
    # Numeric labels like 1.0 should match "1".
    tgt = tgt.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
    known = tgt.isin(pos | neg)
    rep.dropped_unrecognised_target = int((~known).sum())
    df = df[known].copy()
    df["target"] = tgt[known].isin(pos).astype(int)

    df["Gender"] = encode_gender(df["Gender"])
    for col in ORIGINAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_cols = ORIGINAL_FEATURES
    conflict_counts = (
        df.groupby(feature_cols, dropna=False)["target"].nunique().reset_index(name="n_unique_targets")
    )
    conflicting = conflict_counts[conflict_counts["n_unique_targets"] > 1]
    if len(conflicting) > 0:
        keys = conflicting[feature_cols].copy()
        keys["_conflict"] = 1
        df = df.merge(keys, on=feature_cols, how="left")
        rep.removed_conflicting_rows = int((df["_conflict"] == 1).sum())
        df = df[df["_conflict"].isna()].drop(columns=["_conflict"]).copy()

    before = len(df)
    df = df.drop_duplicates().copy()
    rep.removed_exact_duplicates = before - len(df)

    df = df.reset_index(drop=True)
    rep.final_rows = len(df)
    rep.positives = int(df["target"].sum())
    rep.negatives = int((df["target"] == 0).sum())
    rep.missing_values = {c: int(n) for c, n in df[feature_cols].isna().sum().items() if n > 0}
    return df, rep


@dataclass
class Splits:
    X_train_raw: pd.DataFrame
    X_val_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def split_like_notebook02(X: pd.DataFrame, y: pd.Series, test_size=0.20, val_size=0.30, random_state=42) -> Splits:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(sss.split(X, y))
    X_tv, X_test_raw = X.iloc[train_val_idx].copy(), X.iloc[test_idx].copy()
    y_tv, y_test = y.iloc[train_val_idx].copy(), y.iloc[test_idx].copy()

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    tr_idx, val_idx = next(sss2.split(X_tv, y_tv))
    return Splits(
        X_train_raw=X_tv.iloc[tr_idx].copy(),
        X_val_raw=X_tv.iloc[val_idx].copy(),
        X_test_raw=X_test_raw,
        y_train=y_tv.iloc[tr_idx].values,
        y_val=y_tv.iloc[val_idx].values,
        y_test=y_test.values,
    )


def load_ilpd_notebook02(path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Notebook 02 section 1, verbatim behaviour. Returns X (imputed), y, medians used.

    Note: notebook 02 fills missing values with medians of the *whole* dataset
    before splitting (only Albumin_Globulin_Ratio has missing values in ILPD).
    """
    df = pd.read_csv(path, names=ILPD_COLUMNS, header=None)
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0, "male": 1, "female": 0, 1: 1, 2: 0})
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["target"] = (df["Dataset"] == 1).astype(int)
    df = df.drop("Dataset", axis=1)
    medians = {}
    for col in df.columns:
        if df[col].isnull().any():
            medians[col] = float(df[col].median())
            df[col] = df[col].fillna(df[col].median())
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y, medians
