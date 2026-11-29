"""Preprocessing exactly as in the research notebooks.

Order (notebook 02 section 3, notebook 04 section 6):
    1. median imputation        (values learned on the training split)
    2. winsorization            (1st/99th percentile bounds of the training split,
                                 applied to the raw continuous columns only)
    3. medical feature engineering, computed from the *winsorized* values
    4. z-score scaling          (StandardScaler fitted on the training split)

Nothing here is ever refitted at inference time: ``Preprocessor`` only holds
objects that were fitted during training and are loaded from disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from core.constants import ALL_CONT_ENGINEERED, CONTINUOUS_COLS, EPS, ORIGINAL_FEATURES


def winsorize(X_df: pd.DataFrame, winsor_bounds: dict) -> pd.DataFrame:
    """Notebook 02 ``winsorize``: clip each bounded column to its training bounds."""
    X_c = X_df.copy()
    for col, (lo, hi) in winsor_bounds.items():
        if col in X_c.columns:
            X_c[col] = X_c[col].clip(lo, hi)
    return X_c


def add_medical_features(X_df: pd.DataFrame) -> pd.DataFrame:
    """Notebook 02 ``add_medical_features`` (verbatim formulas)."""
    X_new = X_df.copy()
    X_new["De_Ritis_Ratio"] = X_new["AST"] / (X_new["ALT"] + EPS)
    X_new["Globulin_Gap"] = X_new["Total_Proteins"] - X_new["Albumin"]
    X_new["Bilirubin_Ratio"] = X_new["Direct_Bilirubin"] / (X_new["Total_Bilirubin"] + EPS)
    X_new["ALBI_Proxy"] = np.log10(X_new["Total_Bilirubin"] + EPS) - 0.66 * X_new["Albumin"]
    X_new["Liver_Stress_Score"] = (X_new["AST"] + X_new["ALT"]) / (X_new["Albumin"] + EPS)
    X_new["Liver_Enzyme_Load"] = X_new["AST"] + X_new["ALT"] + X_new["Alkaline_Phosphotase"]
    return X_new


def compute_winsor_bounds(X_train: pd.DataFrame, cols=CONTINUOUS_COLS) -> dict:
    """Notebook 02: 1st and 99th percentiles of each continuous training column."""
    return {
        col: (float(np.percentile(X_train[col], 1)), float(np.percentile(X_train[col], 99)))
        for col in cols
    }


def compute_train_medians(X_train: pd.DataFrame, cols=ORIGINAL_FEATURES) -> dict:
    """Notebook 04: ``SimpleImputer(strategy="median")`` fitted on the training split.

    ``fillna`` with these medians is identical to ``SimpleImputer.transform``.
    """
    return {col: float(X_train[col].median()) for col in cols if X_train[col].notna().any()}


@dataclass
class Preprocessor:
    """Fitted preprocessing objects (never refitted after training)."""

    medians: dict
    winsor_bounds: dict
    scaler: StandardScaler
    scaled_columns: list = field(default_factory=lambda: list(ALL_CONT_ENGINEERED))

    @classmethod
    def fit(cls, X_train_raw: pd.DataFrame, medians: dict | None = None) -> "Preprocessor":
        """Fit on the training split only. ``medians`` may be supplied (legacy notebook 02 mode)."""
        if medians is None:
            medians = compute_train_medians(X_train_raw)
        X_imp = X_train_raw.fillna(medians)
        bounds = compute_winsor_bounds(X_imp)
        X_eng = add_medical_features(winsorize(X_imp, bounds))
        scaler = StandardScaler()
        scaler.fit(X_eng[ALL_CONT_ENGINEERED])
        return cls(medians=medians, winsor_bounds=bounds, scaler=scaler)

    def impute(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        return X_raw.fillna({k: v for k, v in self.medians.items() if k in X_raw.columns})

    def engineer(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Steps 1-3: impute -> winsorize -> engineer (unscaled, clinically readable values)."""
        X = X_raw.copy()
        for col in ORIGINAL_FEATURES:
            if col not in X.columns:
                X[col] = np.nan
        X = X[ORIGINAL_FEATURES].astype(float)
        return add_medical_features(winsorize(self.impute(X), self.winsor_bounds))

    def transform(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Steps 1-4. Returns all original + engineered columns, scaled where trained."""
        X_eng = self.engineer(X_raw)
        cols = list(self.scaler.feature_names_in_)
        X_eng[cols] = self.scaler.transform(X_eng[cols])
        return X_eng
