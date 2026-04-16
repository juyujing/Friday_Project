"""
Quick evaluation of trained XGBoost models (model1-model4).
Loads saved models, evaluates on test set, and writes results to log files.

Usage:
    python test.py                  # evaluate all 4 models
    python test.py model1           # evaluate a single model
    python test.py model1 model3    # evaluate selected models
"""

import polars as pl
import numpy as np
import xgboost as xgb
import os
import sys
import json
import glob
import warnings
from datetime import datetime
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")

DATA_DIR = "processed_data"
LOG_DIR = "logs"

# Map prefix -> model file (auto-detect from existing files)
def find_model_path(prefix):
    pattern = f"xgboost_{prefix}_best_model_iter*.json"
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    return matches[-1]  # latest


def load_data(prefix, split):
    path = os.path.join(DATA_DIR, f"{prefix}_{split}.parquet")
    df = pl.read_parquet(path)
    id_cols = ["subject_id", "hadm_id", "stay_id", "charttime", "future_aki_label"]
    drop_cols = [c for c in id_cols if c in df.columns]
    feature_names = [c for c in df.columns if c not in id_cols]
    X = df.drop(drop_cols).to_numpy()
    y = df["future_aki_label"].to_numpy()
    return X, y, feature_names


def evaluate(prefix, threshold=0.54):
    """Evaluate a single model prefix. Returns result string for logging."""

    model_path = find_model_path(prefix)
    if model_path is None:
        msg = f"[{prefix}] No trained model found, skipping.\n"
        print(msg)
        return msg

    lines = []
    def log(text=""):
        print(text)
        lines.append(text)

    log("=" * 70)
    log(f"  {prefix.upper()} Evaluation")
    log(f"  Model file : {model_path}")
    log(f"  Threshold  : {threshold}")
    log(f"  Time       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 70)

    # Load model
    model = xgb.Booster()
    model.load_model(model_path)

    # Load params
    params_path = f"best_params_{prefix}.json"
    if os.path.exists(params_path):
        with open(params_path, "r") as f:
            best_params = json.load(f)
        log(f"\nBest params: {json.dumps(best_params, indent=2)}")

    # Load data
    results = {}
    for split in ["train", "tune", "test"]:
        X, y, feat_names = load_data(prefix, split)
        dmat = xgb.DMatrix(X, label=y)
        y_prob = model.predict(dmat)
        y_pred = (y_prob >= threshold).astype(int)

        auroc = roc_auc_score(y, y_prob)
        auprc = average_precision_score(y, y_prob)

        results[split] = {"auroc": auroc, "auprc": auprc, "n": len(y),
                          "pos": int(y.sum()), "neg": int(len(y) - y.sum())}

        if split == "test":
            # Find optimal threshold (max F1)
            prec, rec, thresholds = precision_recall_curve(y, y_prob)
            f1_scores = 2 * prec * rec / (prec + rec + 1e-8)
            optimal_thresh = thresholds[np.argmax(f1_scores)]
            y_pred_optimal = (y_prob >= optimal_thresh).astype(int)

    # Summary table
    log(f"\nFeatures ({len(feat_names)}): {feat_names}")
    log(f"\n{'Split':<8} {'N':>10} {'AKI':>10} {'No-AKI':>10} {'AUROC':>8} {'AUPRC':>8}")
    log("-" * 60)
    for split in ["train", "tune", "test"]:
        r = results[split]
        log(f"{split:<8} {r['n']:>10,} {r['pos']:>10,} {r['neg']:>10,} "
            f"{r['auroc']:>8.4f} {r['auprc']:>8.4f}")

    # Detailed test results
    X_test, y_test, _ = load_data(prefix, "test")
    dtest = xgb.DMatrix(X_test, label=y_test)
    y_prob_test = model.predict(dtest)

    log(f"\n--- Test Set @ threshold={threshold} ---")
    y_pred_fixed = (y_prob_test >= threshold).astype(int)
    log(classification_report(y_test, y_pred_fixed,
                              target_names=["No AKI (0)", "AKI (1)"]))
    cm = confusion_matrix(y_test, y_pred_fixed)
    log(f"Confusion Matrix:")
    log(f"  TN={cm[0][0]:>10,}  FP={cm[0][1]:>10,}")
    log(f"  FN={cm[1][0]:>10,}  TP={cm[1][1]:>10,}")

    log(f"\n--- Test Set @ optimal threshold={optimal_thresh:.4f} (max F1) ---")
    log(classification_report(y_test, y_pred_optimal,
                              target_names=["No AKI (0)", "AKI (1)"]))
    cm2 = confusion_matrix(y_test, y_pred_optimal)
    log(f"Confusion Matrix:")
    log(f"  TN={cm2[0][0]:>10,}  FP={cm2[0][1]:>10,}")
    log(f"  FN={cm2[1][0]:>10,}  TP={cm2[1][1]:>10,}")

    # Feature importance (top 15)
    importance = model.get_score(importance_type="gain")
    if importance:
        sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        log(f"\nTop feature importance (gain):")
        for i, (fname, gain) in enumerate(sorted_imp[:15]):
            # Map f0, f1, ... back to feature names
            if fname.startswith("f") and fname[1:].isdigit():
                idx = int(fname[1:])
                real_name = feat_names[idx] if idx < len(feat_names) else fname
            else:
                real_name = fname
            log(f"  {i+1:>2}. {real_name:<25s} {gain:.2f}")

    log("")
    return "\n".join(lines)


def run_comparison(prefixes):
    """Run evaluation for multiple models and produce a comparison summary."""
    all_results = {}
    full_log = []

    for prefix in prefixes:
        result_text = evaluate(prefix)
        full_log.append(result_text)

        # Parse AUROC/AUPRC from test split for comparison
        model_path = find_model_path(prefix)
        if model_path is None:
            continue
        model = xgb.Booster()
        model.load_model(model_path)
        X_test, y_test, feat_names = load_data(prefix, "test")
        dtest = xgb.DMatrix(X_test, label=y_test)
        y_prob = model.predict(dtest)
        all_results[prefix] = {
            "n_features": len(feat_names),
            "auroc": roc_auc_score(y_test, y_prob),
            "auprc": average_precision_score(y_test, y_prob),
        }

    # Comparison table
    comp_lines = []
    comp_lines.append("\n" + "=" * 70)
    comp_lines.append("  CROSS-MODEL COMPARISON (Test Set)")
    comp_lines.append("=" * 70)
    comp_lines.append(f"{'Model':<10} {'Features':>10} {'AUROC':>10} {'AUPRC':>10} {'dAUROC':>10} {'dAUPRC':>10}")
    comp_lines.append("-" * 62)

    baseline_auroc = None
    baseline_auprc = None
    for prefix in prefixes:
        if prefix not in all_results:
            continue
        r = all_results[prefix]
        if baseline_auroc is None:
            baseline_auroc = r["auroc"]
            baseline_auprc = r["auprc"]
            d_auroc = "--"
            d_auprc = "--"
        else:
            d_auroc = f"{r['auroc'] - baseline_auroc:+.4f}"
            d_auprc = f"{r['auprc'] - baseline_auprc:+.4f}"
        comp_lines.append(
            f"{prefix:<10} {r['n_features']:>10} {r['auroc']:>10.4f} "
            f"{r['auprc']:>10.4f} {d_auroc:>10} {d_auprc:>10}"
        )

    comp_text = "\n".join(comp_lines)
    print(comp_text)
    full_log.append(comp_text)

    return "\n".join(full_log)


if __name__ == "__main__":
    os.makedirs(LOG_DIR, exist_ok=True)

    if len(sys.argv) > 1:
        prefixes = sys.argv[1:]
    else:
        prefixes = ["model1", "model2", "model3", "model4"]

    full_output = run_comparison(prefixes)

    # Save log
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"eval_{timestamp}.log")
    with open(log_path, "w") as f:
        f.write(full_output)
    print(f"\nLog saved to: {log_path}")
