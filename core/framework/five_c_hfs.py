"""5C-HFS feature selection – notebook 02, sections 5, 6 and 7, ported unchanged.

Only the notebook's global constants became parameters (``FrameworkSettings``);
weights, scoring formulas, penalties and selection rules are exactly the notebook's.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import ks_2samp, mannwhitneyu, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from core.constants import FEATURE_SOURCES
from core.framework.settings import FrameworkSettings
from core.metrics import compute_metrics, optimize_threshold


def normalize_series(s):
    s = pd.Series(s, dtype=float)
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


@dataclass
class FiveCHFSResult:
    scores: pd.DataFrame
    history: pd.DataFrame
    selected_features: list
    required_inputs: list
    final_subset_rule: str
    cv_profile: dict


def run_five_c_hfs(X_train_engineered: pd.DataFrame, y_train_arr: np.ndarray, s: FrameworkSettings, log=print) -> FiveCHFSResult:
    RANDOM_STATE = s.random_state
    CV_FOLDS = s.cv_folds
    MIN_FEATURES, MAX_FEATURES = s.min_features, s.max_features
    HIGH_RECALL_TARGETS, MIN_SPECIFICITY = s.high_recall_targets, s.min_specificity

    X_fs = X_train_engineered.copy()
    y_fs = y_train_arr.copy()
    feature_names = list(X_fs.columns)
    X_arr = X_fs.values

    # 5.1 Predictive view
    log("[5C-HFS 1/5] Predictive view")
    mi_target = mutual_info_classif(X_arr, y_fs, random_state=RANDOM_STATE)
    mi_target_s = pd.Series(mi_target, index=feature_names)

    lgb_imp_model = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=4, min_child_samples=10,
        random_state=RANDOM_STATE, verbose=-1,
    )
    lgb_imp_model.fit(X_arr, y_fs)
    lgb_imp_s = pd.Series(lgb_imp_model.feature_importances_, index=feature_names)

    rf_imp_model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1)
    rf_imp_model.fit(X_arr, y_fs)
    rf_imp_s = pd.Series(rf_imp_model.feature_importances_, index=feature_names)

    lr_imp_model = LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
    lr_imp_model.fit(X_arr, y_fs)
    lr_imp_s = pd.Series(np.abs(lr_imp_model.coef_[0]), index=feature_names)

    perm = permutation_importance(
        rf_imp_model, X_arr, y_fs, scoring="matthews_corrcoef", n_repeats=15,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_s = pd.Series(perm.importances_mean, index=feature_names)

    predictive_score = (
        0.25 * normalize_series(mi_target_s)
        + 0.25 * normalize_series(lgb_imp_s)
        + 0.20 * normalize_series(rf_imp_s)
        + 0.15 * normalize_series(lr_imp_s)
        + 0.15 * normalize_series(perm_s)
    )
    predictive_score.index = feature_names

    # 5.2 Class separation view
    log("[5C-HFS 2/5] Class separation view")
    shape_records = []
    for f in feature_names:
        x_pos = X_fs.loc[y_fs == 1, f].values
        x_neg = X_fs.loc[y_fs == 0, f].values
        try:
            ks_stat = ks_2samp(x_pos, x_neg).statistic
        except Exception:
            ks_stat = 0.0
        try:
            u_stat = mannwhitneyu(x_pos, x_neg, alternative="two-sided").statistic
            n1, n0 = len(x_pos), len(x_neg)
            auc_u = u_stat / (n1 * n0 + 1e-9)
            cliff_delta = abs(2 * auc_u - 1)
        except Exception:
            cliff_delta = 0.0
        shape_records.append({"feature": f, "ks_stat": ks_stat, "cliff_delta": cliff_delta})
    shape_df = pd.DataFrame(shape_records).set_index("feature")
    shape_score = 0.60 * normalize_series(shape_df["ks_stat"]) + 0.40 * normalize_series(shape_df["cliff_delta"])
    shape_score.index = feature_names

    # 5.3 Stability view
    log(f"[5C-HFS 3/5] Bootstrap stability view ({s.n_boot} rounds)")
    N_BOOT = s.n_boot
    TOP_K = max(6, int(0.45 * len(feature_names)))
    counts = pd.Series(0, index=feature_names)
    rng = np.random.RandomState(RANDOM_STATE)
    for b in range(N_BOOT):
        boot_idx = []
        for cls in [0, 1]:
            cls_idx = np.where(y_fs == cls)[0]
            boot_idx.extend(rng.choice(cls_idx, len(cls_idx), replace=True))
        Xb = X_arr[boot_idx]
        yb = y_fs[boot_idx]
        try:
            mi_b = mutual_info_classif(Xb, yb, random_state=RANDOM_STATE + b)
            lgb_b = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE + b, verbose=-1)
            lgb_b.fit(Xb, yb)
            score_b = 0.50 * normalize_series(pd.Series(mi_b, index=feature_names)) + 0.50 * normalize_series(
                pd.Series(lgb_b.feature_importances_, index=feature_names)
            )
            selected_b = score_b.sort_values(ascending=False).head(TOP_K).index
            counts.loc[selected_b] += 1
        except Exception:
            continue
    stability_score = counts / N_BOOT

    # 5.4 Linear + nonlinear redundancy
    log("[5C-HFS 4/5] Linear and nonlinear redundancy view")
    spearman_corr = X_fs[feature_names].corr(method="spearman").abs()
    linear_redundancy = {}
    for f in feature_names:
        others = spearman_corr.loc[f].drop(f)
        linear_redundancy[f] = others.sort_values(ascending=False).head(3).mean()
    linear_redundancy = pd.Series(linear_redundancy)

    nonlinear_matrix = pd.DataFrame(np.zeros((len(feature_names), len(feature_names))), index=feature_names, columns=feature_names)
    for target_f in feature_names:
        y_temp = X_fs[target_f].values
        try:
            y_bins = pd.qcut(rankdata(y_temp), q=5, duplicates="drop", labels=False)
        except Exception:
            y_bins = pd.Series(y_temp).rank().astype(int).values
        X_other = X_fs[feature_names].values
        try:
            mi_feat = mutual_info_classif(X_other, y_bins, random_state=RANDOM_STATE)
        except Exception:
            mi_feat = np.zeros(len(feature_names))
        nonlinear_matrix.loc[target_f, :] = mi_feat
    nonlinear_matrix = (nonlinear_matrix + nonlinear_matrix.T) / 2.0
    for f in feature_names:
        nonlinear_matrix.loc[f, f] = 0.0
    nonlinear_redundancy = {}
    for f in feature_names:
        others = nonlinear_matrix.loc[f].drop(f)
        nonlinear_redundancy[f] = others.sort_values(ascending=False).head(3).mean()
    nonlinear_redundancy = pd.Series(nonlinear_redundancy)
    redundancy_score = 0.50 * normalize_series(linear_redundancy) + 0.50 * normalize_series(nonlinear_redundancy)
    redundancy_score.index = feature_names

    # 5.5 Clinical burden
    log("[5C-HFS 5/5] Required tests view")
    feature_sources = FEATURE_SOURCES
    required_tests = pd.Series({f: len(feature_sources.get(f, {f})) for f in feature_names})
    required_tests_score = normalize_series(required_tests)
    required_tests_score.index = feature_names

    # 5.6 Final 5C-HFS feature score
    five_c_hfs_feature_score = (
        0.35 * predictive_score + 0.25 * shape_score + 0.20 * stability_score
        - 0.12 * redundancy_score - 0.03 * required_tests_score
    )
    five_c_hfs_df = pd.DataFrame({
        "feature": feature_names,
        "predictive": predictive_score.values,
        "class_separation": shape_score.values,
        "stability": stability_score.values,
        "linear_redundancy": linear_redundancy.values,
        "nonlinear_redundancy": nonlinear_redundancy.values,
        "redundancy_score": redundancy_score.values,
        "required_tests": required_tests.values,
        "5C-HFS_score": five_c_hfs_feature_score.values,
    }).sort_values("5C-HFS_score", ascending=False)

    # 6) Greedy subset search with soft redundancy + recall priority
    def get_required_sources(selected):
        sources = set()
        for f in selected:
            sources |= feature_sources.get(f, {f})
        return sources

    def subset_redundancy(selected):
        if len(selected) <= 1:
            return 0.0, 0.0
        corr_sub = spearman_corr.loc[selected, selected].copy()
        mask = np.triu(np.ones(corr_sub.shape), k=1).astype(bool)
        vals = corr_sub.where(mask).stack().values
        mean_red = float(np.mean(vals)) if len(vals) else 0.0
        max_red = float(np.max(vals)) if len(vals) else 0.0
        return mean_red, max_red

    def cv_subset_utility(selected_features, X_data, y_data):
        X_np = np.asarray(X_data[selected_features])
        y_np = np.asarray(y_data)
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_scores, fold_recalls, fold_specs, fold_mccs, fold_gmeans = [], [], [], [], []
        for tr_idx, va_idx in cv.split(X_np, y_np):
            X_tr, X_va = X_np[tr_idx], X_np[va_idx]
            y_tr, y_va = y_np[tr_idx], y_np[va_idx]
            try:
                model = ImbPipeline([
                    ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                    ("rf", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)),
                ])
                model.fit(X_tr, y_tr)
                proba = model.predict_proba(X_va)[:, 1]
                thr, _, _ = optimize_threshold(y_va, proba, recall_targets=HIGH_RECALL_TARGETS, min_specificity=MIN_SPECIFICITY)
                m = compute_metrics(y_va, proba, threshold=thr)
                mean_red, max_red = subset_redundancy(selected_features)
                required_tests_count = len(get_required_sources(selected_features))
                excess_mean_red = max(0.0, mean_red - 0.60)
                excess_max_red = max(0.0, max_red - 0.85)
                utility = (
                    0.35 * m["Recall"] + 0.30 * m["MCC"] + 0.20 * m["GMean"] + 0.15 * m["Specificity"]
                    - 0.04 * excess_mean_red - 0.04 * excess_max_red
                    - 0.004 * len(selected_features) - 0.002 * required_tests_count
                )
                if m["Recall"] < 0.80:
                    utility -= 0.08
                if m["Specificity"] < 0.40:
                    utility -= 0.08
                fold_scores.append(utility)
                fold_recalls.append(m["Recall"])
                fold_specs.append(m["Specificity"])
                fold_mccs.append(m["MCC"])
                fold_gmeans.append(m["GMean"])
            except Exception:
                fold_scores.append(-1.0)
                fold_recalls.append(0.0)
                fold_specs.append(0.0)
                fold_mccs.append(-1.0)
                fold_gmeans.append(0.0)
        return {
            "utility": float(np.mean(fold_scores)),
            "recall": float(np.mean(fold_recalls)),
            "specificity": float(np.mean(fold_specs)),
            "mcc": float(np.mean(fold_mccs)),
            "gmean": float(np.mean(fold_gmeans)),
        }

    candidate_pool = five_c_hfs_df["feature"].head(s.candidate_pool_size).tolist()
    log(f"[5C-HFS] Greedy subset search over {len(candidate_pool)} candidates")

    selected = []
    remaining = candidate_pool.copy()
    selection_history = []
    while len(selected) < MAX_FEATURES and len(remaining) > 0:
        best_candidate, best_eval, best_score = None, None, -999
        for f in remaining:
            trial_subset = selected + [f]
            mean_red, max_red = subset_redundancy(trial_subset)
            if len(trial_subset) > 1 and max_red > 0.98:
                continue
            eval_result = cv_subset_utility(trial_subset, X_train_engineered, y_train_arr)
            score = eval_result["utility"]
            if score > best_score:
                best_score, best_candidate, best_eval = score, f, eval_result
        if best_candidate is None:
            break
        selected.append(best_candidate)
        remaining.remove(best_candidate)
        mean_red, max_red = subset_redundancy(selected)
        required_sources = get_required_sources(selected)
        selection_history.append({
            "step": len(selected),
            "added_feature": best_candidate,
            "selected_features": selected.copy(),
            "utility": best_eval["utility"],
            "cv_recall": best_eval["recall"],
            "cv_specificity": best_eval["specificity"],
            "cv_mcc": best_eval["mcc"],
            "cv_gmean": best_eval["gmean"],
            "mean_redundancy": mean_red,
            "max_redundancy": max_red,
            "required_tests": len(required_sources),
            "required_sources": sorted(list(required_sources)),
        })
        log(f"[5C-HFS] Step {len(selected)}: added {best_candidate} (utility {best_eval['utility']:.4f})")

    # 7) Final adaptive subset selection
    history_df = pd.DataFrame(selection_history)
    valid_steps = history_df[(history_df["step"] >= MIN_FEATURES) & (history_df["step"] <= MAX_FEATURES)].copy()
    if len(valid_steps) == 0:
        raise ValueError("5C-HFS failed to select a valid subset.")

    eligible_steps = valid_steps[(valid_steps["cv_recall"] >= 0.85) & (valid_steps["cv_specificity"] >= 0.45)].copy()
    if len(eligible_steps) == 0:
        eligible_steps = valid_steps[(valid_steps["cv_recall"] >= 0.83) & (valid_steps["cv_specificity"] >= 0.45)].copy()
    if len(eligible_steps) == 0:
        eligible_steps = valid_steps[(valid_steps["cv_recall"] >= 0.80) & (valid_steps["cv_specificity"] >= 0.40)].copy()
    if len(eligible_steps) == 0:
        eligible_steps = valid_steps.copy()
        final_subset_rule = "Fallback: no subset met minimum recall/specificity condition"
    else:
        final_subset_rule = "Clinical screening constraint applied"

    eligible_steps["clinical_score"] = (
        0.35 * eligible_steps["cv_recall"] + 0.30 * eligible_steps["cv_mcc"]
        + 0.20 * eligible_steps["cv_gmean"] + 0.15 * eligible_steps["cv_specificity"]
    )
    eligible_steps["final_selection_score"] = (
        eligible_steps["clinical_score"]
        - 0.002 * eligible_steps["step"] - 0.001 * eligible_steps["required_tests"]
        - 0.010 * eligible_steps["mean_redundancy"] - 0.006 * eligible_steps["max_redundancy"]
    )
    best_step = eligible_steps.sort_values(
        by=["final_selection_score", "cv_recall", "cv_mcc", "cv_specificity", "cv_gmean"], ascending=False
    ).iloc[0]

    selected_features = list(best_step["selected_features"])
    log(f"[5C-HFS] Selected: {selected_features} ({final_subset_rule})")
    return FiveCHFSResult(
        scores=five_c_hfs_df,
        history=history_df,
        selected_features=selected_features,
        required_inputs=sorted(get_required_sources(selected_features)),
        final_subset_rule=final_subset_rule,
        cv_profile={
            "recall": float(best_step["cv_recall"]),
            "specificity": float(best_step["cv_specificity"]),
            "mcc": float(best_step["cv_mcc"]),
            "gmean": float(best_step["cv_gmean"]),
        },
    )
