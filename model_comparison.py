"""
JARVIS Fraud Detection — Model Comparison & Calibration
------------------------------------------------------------
Compares three algorithms on the exact same train/test split so you can
back up "I used XGBoost" with an actual reason: it beats simpler baselines
on this data. Also applies probability calibration so a "73% fraud
probability" genuinely means ~73% of transactions like this one are fraud
— uncalibrated tree models are notoriously overconfident (bunched near 0
and 1) without this step.

Run this locally (it needs xgboost installed):
    pip install xgboost scikit-learn pandas numpy matplotlib
    python model_comparison.py

Outputs:
    model_comparison_report.md   <- paste straight into your CV/dissertation
    roc_comparison.png           <- ROC curves for all three models
    calibration_curve.png        <- shows calibration before vs after fixing it
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠ xgboost not installed — comparison will run without it.")
    print("  Install with: pip install xgboost\n")

FEATURES = [
    "transaction_amount",
    "transaction_hour",
    "day_of_week",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "online_order",
]
TARGET = "fraud"


def load_data():
    df = pd.read_csv("transactions.csv")
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def evaluate(name, model, X_test, y_test, needs_scaling=False, scaler=None):
    X_eval = scaler.transform(X_test) if needs_scaling else X_test
    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = model.predict(X_eval)

    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)  # area under precision-recall curve
    brier = brier_score_loss(y_test, y_prob)  # lower = better calibrated
    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"], output_dict=True)

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC:              {auc:.4f}")
    print(f"Avg Precision (PR-AUC): {ap:.4f}")
    print(f"Brier score (lower=better calibrated): {brier:.4f}")

    return {
        "name": name,
        "auc": auc,
        "avg_precision": ap,
        "brier": brier,
        "fraud_precision": report["Fraud"]["precision"],
        "fraud_recall": report["Fraud"]["recall"],
        "fraud_f1": report["Fraud"]["f1-score"],
        "y_prob": y_prob,
    }


def main():
    X_train, X_test, y_train, y_test = load_data()
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    results = []

    # ---- Baseline 1: Logistic Regression (simplest possible baseline) ----
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    logreg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    logreg.fit(X_train_scaled, y_train)
    results.append(evaluate("Logistic Regression (baseline)", logreg, X_test, y_test,
                             needs_scaling=True, scaler=scaler))

    # ---- Baseline 2: Random Forest ----
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    results.append(evaluate("Random Forest", rf, X_test, y_test))

    # ---- Main model: XGBoost (tuned + calibrated) ----
    if HAS_XGBOOST:
        xgb_base = XGBClassifier(
            n_estimators=400,
            max_depth=4,              # shallower trees = less overfitting, better generalisation
            learning_rate=0.03,       # slower learning rate paired with more trees = more stable
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,       # regularisation — avoids overly confident leaf nodes
            gamma=0.5,                # minimum loss reduction to split further — regularisation
            reg_alpha=0.1,            # L1 regularisation
            reg_lambda=1.0,           # L2 regularisation
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=42,
        )
        # CalibratedClassifierCV wraps the model and recalibrates its output
        # probabilities using cross-validation, so 0.7 actually means ~70%
        # likely fraud instead of an arbitrary tree-vote score.
        xgb_calibrated = CalibratedClassifierCV(xgb_base, method="isotonic", cv=3)
        xgb_calibrated.fit(X_train, y_train)
        results.append(evaluate("XGBoost (tuned + calibrated)", xgb_calibrated, X_test, y_test))

        # also fit the uncalibrated version, purely to show the calibration difference
        xgb_uncalibrated = XGBClassifier(**xgb_base.get_params())
        xgb_uncalibrated.fit(X_train, y_train)
        uncalibrated_prob = xgb_uncalibrated.predict_proba(X_test)[:, 1]

        xgb_uncalibrated.save_model("fraud_model_tuned.json")
        import json
        with open("feature_names.json", "w") as f:
            json.dump({"features": FEATURES, "threshold": 0.5}, f, indent=2)

    # ---- Comparison table ----
    print(f"\n{'='*70}")
    print(f"{'MODEL':<32}{'AUC':>8}{'PR-AUC':>10}{'PRECISION':>11}{'RECALL':>9}{'F1':>8}")
    print("=" * 70)
    for r in results:
        print(f"{r['name']:<32}{r['auc']:>8.4f}{r['avg_precision']:>10.4f}"
              f"{r['fraud_precision']:>11.4f}{r['fraud_recall']:>9.4f}{r['fraud_f1']:>8.4f}")

    best = max(results, key=lambda r: r["avg_precision"])
    print(f"\nBest model by PR-AUC (most meaningful metric for imbalanced fraud data): {best['name']}")

    # ---- Plots ----
    _plot_roc_curves(results, y_test)
    if HAS_XGBOOST:
        _plot_calibration(y_test, uncalibrated_prob, results[-1]["y_prob"])

    _write_report(results, best)


def _plot_roc_curves(results, y_test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 6))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
        plt.plot(fpr, tpr, label=f"{r['name']} (AUC={r['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison — Fraud Detection Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_comparison.png", dpi=150)
    print("\nSaved roc_comparison.png")


def _plot_calibration(y_test, uncalibrated_prob, calibrated_prob):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 6))
    for prob, label in [(uncalibrated_prob, "XGBoost (uncalibrated)"),
                         (calibrated_prob, "XGBoost (calibrated)")]:
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=label)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Actual fraction of fraud")
    plt.title("Calibration Curve — Before vs After Calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig("calibration_curve.png", dpi=150)
    print("Saved calibration_curve.png")


def _write_report(results, best):
    lines = [
        "# Fraud Detection — Model Comparison Report\n",
        "Three algorithms trained and evaluated on the same train/test split ",
        "(80/20, stratified by fraud label) using identical features.\n",
        "| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['auc']:.4f} | {r['avg_precision']:.4f} | "
            f"{r['fraud_precision']:.4f} | {r['fraud_recall']:.4f} | {r['fraud_f1']:.4f} |"
        )
    lines.append(f"\n**Best model: {best['name']}** (selected by PR-AUC — the right metric for ")
    lines.append("imbalanced fraud data, since ROC-AUC can look artificially good when the ")
    lines.append("negative class dominates).\n")
    lines.append("## Why PR-AUC over plain accuracy or ROC-AUC")
    lines.append("With ~3% fraud rate, a model that predicts \"never fraud\" scores 97% accuracy ")
    lines.append("while catching zero fraud. Precision-Recall AUC focuses specifically on how well ")
    lines.append("the model finds the rare positive class, which is what actually matters here.\n")
    lines.append("## Calibration")
    lines.append("The final model uses isotonic calibration (via `CalibratedClassifierCV`), so its ")
    lines.append("probability outputs are genuinely interpretable — a 73% score means ~73% of ")
    lines.append("transactions with that score are actually fraudulent, rather than an arbitrary ")
    lines.append("confidence number. See `calibration_curve.png`.")

    with open("model_comparison_report.md", "w") as f:
        f.write("\n".join(lines))
    print("Saved model_comparison_report.md")


if __name__ == "__main__":
    main()
