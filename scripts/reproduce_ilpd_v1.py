"""Re-run the ported framework on ILPD and compare it with the built-in ilpd-v1 model.

This checks that the framework code used by the hospital interface is the same
method as the research notebooks. It uses notebook 02's legacy full-dataset
median imputation so the inputs are identical to the paper's run.

    python scripts/reproduce_ilpd_v1.py            # full run (notebook settings, slow)
    python scripts/reproduce_ilpd_v1.py --quick    # quick smoke run

Exact equality also depends on library versions (Optuna, LightGBM, XGBoost …)
matching the Colab session that produced the paper; the report lists what differs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.framework.data_intake import load_ilpd_notebook02  # noqa: E402
from core.framework.runner import run_framework  # noqa: E402
from core.framework.settings import FrameworkSettings  # noqa: E402
from core.settings import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "reproduction" / "ilpd_rerun"))
    args = ap.parse_args()

    s = FrameworkSettings.from_config(load_config(), quick=args.quick)
    X, y, medians = load_ilpd_notebook02(ROOT / "research" / "data" / "ilpd.csv")
    df = X.copy()
    df["target"] = y.values

    t0 = time.time()
    card = run_framework(df, s, Path(args.out), "ilpd-rerun", "ILPD rerun", legacy_medians=medians,
                         log=lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True))
    ref = json.loads((ROOT / "models" / "ilpd_v1" / "model_card.json").read_text())

    rows = [
        ("selected features", ref["selected_features"], card["selected_features"]),
        ("balancing method", ref["balancing_method"], card["balancing_method"]),
        ("threshold", round(ref["threshold"], 2), round(card["threshold"], 2)),
        ("threshold rule", ref["threshold_rule"], card["threshold_rule"]),
        ("CatBoost iterations", ref["catboost_params"].get("iterations"), card["catboost_params"].get("iterations")),
        ("CatBoost depth", ref["catboost_params"].get("depth"), card["catboost_params"].get("depth")),
    ] + [(f"test {k}", round(ref["test_metrics"][k], 4), round(card["test_metrics"][k], 4))
         for k in ["Accuracy", "Recall", "Specificity", "MCC", "ROC_AUC", "TN", "FP", "FN", "TP"]]

    print("\n=== ilpd-v1 (paper) vs. ported framework re-run ===")
    same_all = True
    for name, a, b in rows:
        same = a == b
        same_all &= same
        print(f"{'SAME' if same else 'DIFF'}  {name:22s} paper={a}  rerun={b}")
    print("\nResult:", "identical" if same_all else "differences listed above")
    print("Library versions used:", json.dumps(card["library_versions"]))
    (Path(args.out) / "comparison.json").write_text(json.dumps([{"item": n, "paper": a, "rerun": b} for n, a, b in rows], indent=2, default=str))


if __name__ == "__main__":
    main()
