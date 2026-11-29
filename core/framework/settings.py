"""Framework settings (defaults = notebooks 02/03), optionally in quick-test mode."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class FrameworkSettings:
    random_state: int = 42
    test_size: float = 0.20
    val_size: float = 0.30
    cv_folds: int = 10
    n_trials_rf: int = 25
    n_trials_models: int = 40
    min_features: int = 4
    max_features: int = 6
    n_boot: int = 80
    candidate_pool_size: int = 12
    high_recall_targets: list = field(default_factory=lambda: [0.90, 0.88, 0.85, 0.83, 0.80])
    min_specificity: float = 0.40
    deploy_model: str = "CatBoost"
    shap_background_size: int = 100
    min_samples_per_class: int = 50
    quick_mode: bool = False

    @classmethod
    def from_config(cls, cfg: dict, quick: bool = False) -> "FrameworkSettings":
        fw = dict(cfg.get("framework", {}))
        quick_over = fw.pop("quick_mode", {}) or {}
        known = {k: v for k, v in fw.items() if k in cls.__dataclass_fields__}
        s = cls(**known)
        if quick:
            for k, v in quick_over.items():
                if k in cls.__dataclass_fields__:
                    setattr(s, k, v)
            s.quick_mode = True
        return s

    def to_dict(self) -> dict:
        return asdict(self)
