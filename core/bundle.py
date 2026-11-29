"""A *model bundle* is one trained version of the framework, stored as a folder.

Layout (identical for the built-in ILPD model and for hospital-trained models)::

    model.cbm             CatBoost model (native format)
    scaler.joblib         fitted StandardScaler (all original + engineered columns)
    winsor_bounds.json    {column: [low, high]} learned on the training split
    imputer.json          {"medians": {column: value}, ...} learned on the training split
    shap_background.csv   reference sample for SHAP (scaled selected features)
    model_card.json       features (in model order), threshold, metrics, file hashes ...

The loader verifies every file against the SHA-256 recorded in the model card,
so a bundle cannot be silently modified after it was exported.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from core.preprocessing import Preprocessor

BUNDLE_FILES = [
    "model.cbm",
    "scaler.joblib",
    "winsor_bounds.json",
    "imputer.json",
    "shap_background.csv",
]


class BundleIntegrityError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bundle(
    out_dir: Path,
    catboost_model: CatBoostClassifier,
    preprocessor: Preprocessor,
    shap_background: pd.DataFrame,
    card: dict,
    imputer_note: str,
) -> dict:
    """Write all bundle files and return the completed model card."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    catboost_model.save_model(str(out_dir / "model.cbm"), format="cbm")
    joblib.dump(preprocessor.scaler, out_dir / "scaler.joblib")
    (out_dir / "winsor_bounds.json").write_text(
        json.dumps({k: [float(v[0]), float(v[1])] for k, v in preprocessor.winsor_bounds.items()}, indent=2)
    )
    (out_dir / "imputer.json").write_text(
        json.dumps({"strategy": "median", "note": imputer_note, "medians": preprocessor.medians}, indent=2)
    )
    shap_background.to_csv(out_dir / "shap_background.csv", index=False, float_format="%.17g")
    card = dict(card)
    card["files"] = {name: sha256_of(out_dir / name) for name in BUNDLE_FILES}
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    return card


@dataclass
class ModelBundle:
    path: Path
    card: dict
    model: CatBoostClassifier
    preprocessor: Preprocessor
    shap_background: pd.DataFrame

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path, verify: bool = True) -> "ModelBundle":
        path = Path(path)
        card = json.loads((path / "model_card.json").read_text())
        if verify:
            expected = card.get("files", {})
            for name in BUNDLE_FILES:
                if name not in expected:
                    raise BundleIntegrityError(f"{name} has no recorded hash in model_card.json")
                actual = sha256_of(path / name)
                if actual != expected[name]:
                    raise BundleIntegrityError(f"{name} does not match the hash in model_card.json")

        model = CatBoostClassifier()
        model.load_model(str(path / "model.cbm"), format="cbm")
        scaler = joblib.load(path / "scaler.joblib")
        bounds = {k: (float(v[0]), float(v[1])) for k, v in json.loads((path / "winsor_bounds.json").read_text()).items()}
        medians = json.loads((path / "imputer.json").read_text())["medians"]
        pre = Preprocessor(medians=medians, winsor_bounds=bounds, scaler=scaler)
        background = pd.read_csv(path / "shap_background.csv")
        return cls(path=path, card=card, model=model, preprocessor=pre, shap_background=background)

    # --------------------------------------------------------------- properties
    @property
    def version(self) -> str:
        return self.card["model_version"]

    @property
    def features(self) -> list:
        return list(self.card["selected_features"])

    @property
    def required_inputs(self) -> list:
        return list(self.card["required_inputs"])

    @property
    def threshold(self) -> float:
        return float(self.card["threshold"])

    @property
    def training_ranges(self) -> dict:
        return self.card.get("training_ranges", {})

    # ---------------------------------------------------------------- inference
    def model_matrix(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Raw inputs -> scaled selected features, in the order the model was trained on."""
        X = self.preprocessor.transform(X_raw)[self.features]
        if X.isna().any().any():
            missing = X.columns[X.isna().any()].tolist()
            raise ValueError(f"Model features could not be computed (missing inputs for {missing})")
        return X

    def predict_scores(self, X_model: pd.DataFrame) -> np.ndarray:
        # The training pipelines were fitted on np.asarray(...), so predict on arrays too.
        return self.model.predict_proba(np.asarray(X_model, dtype=float))[:, 1]

    @cached_property
    def explainer(self):
        import shap

        features = self.features
        model = self.model

        def predict_positive(X_input):
            return model.predict_proba(np.asarray(X_input, dtype=float))[:, 1]

        # Same construction as notebook 03 (SHAP section): probability-scale explainer
        # on a background sample of the training data.
        explainer = shap.Explainer(predict_positive, self.shap_background[features])
        return explainer
