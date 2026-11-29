"""Multi-model tuning and evaluation – notebook 03 (tuning, ensembles, validation
threshold + sealed test evaluation), ported unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from core.framework.abtt import get_sampler
from core.framework.settings import FrameworkSettings
from core.metrics import compute_metrics, optimize_threshold

optuna.logging.set_verbosity(optuna.logging.WARNING)


class HardVotingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.estimators_ = []
        for name, estimator in self.estimators:
            fitted = clone(estimator)
            fitted.fit(X, y)
            self.estimators_.append((name, fitted))
        return self

    def predict(self, X):
        votes = np.column_stack([est.predict(X) for _, est in self.estimators_])
        positive_votes = (votes == 1).mean(axis=1)
        return (positive_votes >= 0.50).astype(int)

    def predict_proba(self, X):
        votes = np.column_stack([est.predict(X) for _, est in self.estimators_])
        positive_vote_fraction = (votes == 1).mean(axis=1)
        return np.column_stack([1 - positive_vote_fraction, positive_vote_fraction])


@dataclass
class ComparisonResult:
    tuning: pd.DataFrame
    results: pd.DataFrame
    fitted_models: dict
    best_model_name: str


def run_model_comparison(X_train, y_train, X_val, y_val, X_test, y_test, abtt_method, selected_features,
                         s: FrameworkSettings, log=print) -> ComparisonResult:
    RANDOM_STATE = s.random_state
    CV_FOLDS = s.cv_folds
    N_TRIALS = s.n_trials_models
    MIN_SPECIFICITY = s.min_specificity

    def _opt(y_true, y_proba):
        return optimize_threshold(y_true, y_proba, recall_targets=s.high_recall_targets, min_specificity=MIN_SPECIFICITY)

    def make_pipeline(model, balancing_method):
        sampler = get_sampler(balancing_method, RANDOM_STATE)
        if sampler is None:
            return model
        return ImbPipeline([("sampler", sampler), ("model", model)])

    def cv_model_score(model, X_data, y_data, balancing_method):
        X_np = np.asarray(X_data)
        y_np = np.asarray(y_data)
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scores = []
        for tr_idx, va_idx in cv.split(X_np, y_np):
            X_tr, X_va = X_np[tr_idx], X_np[va_idx]
            y_tr, y_va = y_np[tr_idx], y_np[va_idx]
            try:
                pipe = make_pipeline(clone(model), balancing_method)
                pipe.fit(X_tr, y_tr)
                proba = pipe.predict_proba(X_va)[:, 1]
                thr, _, _ = _opt(y_va, proba)
                m = compute_metrics(y_va, proba, threshold=thr)
                score = 0.35 * m["Recall"] + 0.30 * m["MCC"] + 0.20 * m["GMean"] + 0.15 * m["Specificity"]
                if m["Recall"] < 0.80:
                    score -= 0.10
                if m["Specificity"] < MIN_SPECIFICITY:
                    score -= 0.10
                scores.append(score)
            except Exception:
                scores.append(-1.0)
        return float(np.mean(scores))

    def study():
        return optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))

    def tune_logistic():
        def objective(trial):
            model = LogisticRegression(
                C=trial.suggest_float("C", 0.001, 50.0, log=True), penalty="l2", solver="lbfgs", max_iter=5000,
                class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]), random_state=RANDOM_STATE,
            )
            return cv_model_score(model, X_train, y_train, abtt_method)
        st = study(); st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        p = st.best_params
        model = LogisticRegression(C=p["C"], penalty="l2", solver="lbfgs", max_iter=5000, class_weight=p["class_weight"], random_state=RANDOM_STATE)
        return model, st.best_value, p

    def tune_random_forest():
        def objective(trial):
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 200, 700),
                max_depth=trial.suggest_int("max_depth", 3, 20),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
                random_state=RANDOM_STATE, n_jobs=-1,
            )
            return cv_model_score(model, X_train, y_train, abtt_method)
        st = study(); st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        p = st.best_params
        model = RandomForestClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"], random_state=RANDOM_STATE, n_jobs=-1,
        )
        return model, st.best_value, p

    def tune_xgboost():
        def objective(trial):
            model = XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 150, 700),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 10),
                min_child_weight=trial.suggest_float("min_child_weight", 1.0, 10.0),
                subsample=trial.suggest_float("subsample", 0.60, 1.00),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.60, 1.00),
                gamma=trial.suggest_float("gamma", 0.0, 5.0),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
                eval_metric="logloss", verbosity=0, random_state=RANDOM_STATE,
            )
            return cv_model_score(model, X_train, y_train, abtt_method)
        st = study(); st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        p = st.best_params
        model = XGBClassifier(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
            min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
            gamma=p["gamma"], reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"],
            eval_metric="logloss", verbosity=0, random_state=RANDOM_STATE,
        )
        return model, st.best_value, p

    def tune_lightgbm():
        def objective(trial):
            model = lgb.LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", 150, 700),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 12),
                num_leaves=trial.suggest_int("num_leaves", 8, 80),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
                subsample=trial.suggest_float("subsample", 0.60, 1.00),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.60, 1.00),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
                random_state=RANDOM_STATE, verbose=-1,
            )
            return cv_model_score(model, X_train, y_train, abtt_method)
        st = study(); st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        p = st.best_params
        model = lgb.LGBMClassifier(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
            num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"], subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"], reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"],
            random_state=RANDOM_STATE, verbose=-1,
        )
        return model, st.best_value, p

    def tune_catboost():
        def objective(trial):
            model = CatBoostClassifier(
                iterations=trial.suggest_int("iterations", 150, 700),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
                depth=trial.suggest_int("depth", 3, 10),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
                random_strength=trial.suggest_float("random_strength", 0.1, 10.0),
                loss_function="Logloss", eval_metric="AUC", verbose=False, random_seed=RANDOM_STATE,
                allow_writing_files=False,
            )
            return cv_model_score(model, X_train, y_train, abtt_method)
        st = study(); st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        p = st.best_params
        model = CatBoostClassifier(
            iterations=p["iterations"], learning_rate=p["learning_rate"], depth=p["depth"],
            l2_leaf_reg=p["l2_leaf_reg"], random_strength=p["random_strength"],
            loss_function="Logloss", eval_metric="AUC", verbose=False, random_seed=RANDOM_STATE,
            allow_writing_files=False,
        )
        return model, st.best_value, p

    tuned_models, tuning_records = {}, []
    for model_name, tune_fn in [
        ("Logistic", tune_logistic), ("Random_Forest", tune_random_forest), ("XGBoost", tune_xgboost),
        ("LightGBM", tune_lightgbm), ("CatBoost", tune_catboost),
    ]:
        log(f"[Models] Tuning {model_name} ({N_TRIALS} trials)")
        model, score, params = tune_fn()
        tuned_models[model_name] = model
        tuning_records.append({"Model": model_name, "CV_Objective": score, "Best_Params": str(params)})
        log(f"[Models] {model_name} CV objective: {score:.4f}")

    base = [
        ("lr", clone(tuned_models["Logistic"])), ("rf", clone(tuned_models["Random_Forest"])),
        ("xgb", clone(tuned_models["XGBoost"])), ("lgbm", clone(tuned_models["LightGBM"])),
        ("cat", clone(tuned_models["CatBoost"])),
    ]
    ensembles = {
        "Hard_Voting": HardVotingEnsemble(base),
        "Stacking": StackingClassifier(
            estimators=base,
            final_estimator=LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
            stack_method="predict_proba", cv=5, n_jobs=-1, passthrough=False,
        ),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=RANDOM_STATE),
            n_estimators=300, max_samples=0.85, max_features=1.0, bootstrap=True, random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }
    for name, model in ensembles.items():
        tuned_models[name] = model
        tuning_records.append({"Model": name, "CV_Objective": np.nan, "Best_Params": "Built from tuned base models / fixed ensemble configuration"})

    results, fitted_models = [], {}
    for name, base_model in tuned_models.items():
        log(f"[Models] Training and evaluating {name}")
        pipe = make_pipeline(clone(base_model), abtt_method)
        pipe.fit(np.asarray(X_train), y_train)
        fitted_models[name] = pipe
        val_proba = pipe.predict_proba(np.asarray(X_val))[:, 1]
        best_thr, rule, _ = _opt(y_val, val_proba)
        test_proba = pipe.predict_proba(np.asarray(X_test))[:, 1]
        metrics = compute_metrics(y_test, test_proba, threshold=best_thr)
        row = {
            "Model": name, "Balancing": abtt_method, "Threshold": best_thr, "Threshold_Rule": rule,
            "Num_Features": len(selected_features), "Selected_Features": str(selected_features),
        }
        row.update(metrics)
        results.append(row)

    results_df = pd.DataFrame(results)
    best = results_df.sort_values(by=["MCC", "Recall", "GMean", "ROC_AUC"], ascending=False).iloc[0]
    return ComparisonResult(
        tuning=pd.DataFrame(tuning_records),
        results=results_df,
        fitted_models=fitted_models,
        best_model_name=str(best["Model"]),
    )
