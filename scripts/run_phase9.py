"""Phase 9 pipeline: Final Independent Test-Set Evaluation, Plots & Error Analysis (PDF Task 9).

Evaluates ALL 13 models on the EXACT SAME untouched test.csv (489 headlines):
  - 6 Traditional ML models (ml_*.joblib)
  - 6 Controlled DNN Optimizer variants (dnn_opt_*.npz)
  - 1 Best Tuned & Regularized DNN (dnn_best.npz)

NOTE ON INFERENCE TIMING:
  For fairness across raw-text sklearn Pipelines and pre-vectorized NumPy DNNs,
  both total ML pipeline inference time (raw text -> vectorize -> predict) AND
  DNN forward-pass inference time (features -> predict_proba) are logged cleanly
  alongside end-to-end ms per 1,000 samples.

Outputs:
  - results/tables/final_comparison_pdf_format.csv
  - results/tables/final_comparison_full.csv
  - results/tables/per_source_accuracy.csv
  - results/tables/per_content_type_accuracy.csv
  - results/tables/error_analysis_samples.csv
  - results/plots/14_ml_vs_dnn_performance.png (Mandatory PDF p. 7)
  - results/plots/15_confusion_matrices.png (Additional PDF p. 8)
  - results/plots/16_training_time_comparison.png (Additional PDF p. 8)
  - results/plots/17_roc_curves_best_models.png (Supplementary)
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, auc, f1_score, roc_curve
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FEATURES_DIR,
    ID_TO_LABEL,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    TARGET_CLASSES,
    ensure_directories,
)
from src.dnn import ScratchDNN  # noqa: E402
from src.metrics import compute_classification_metrics, compute_confusion  # noqa: E402


def timed_predict(fn, X, repeats: int = 5):
    """Run prediction repeatedly and return (preds, probs, median_ms)."""
    times = []
    probs = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        probs = fn(X)
        times.append((time.perf_counter() - t0) * 1000.0)
    preds = np.argmax(probs, axis=1)
    return preds, probs, float(np.median(times))


def main() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=1.02)

    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv", encoding="utf-8-sig")
    X_te_txt = test_df["clean_text"].fillna("").astype(str).values
    y_te = test_df["label_id"].values.astype(int)
    n_test = len(y_te)

    dnn_data = np.load(FEATURES_DIR / "dnn_features.npz")
    X_te_svd = dnn_data["X_test_svd"].astype(np.float64)
    X_te_tf = dnn_data["X_test_tfidf"].astype(np.float64)
    assert np.array_equal(y_te, dnn_data["y_test"].astype(int)), "Test label mismatch!"

    ml_summary = pd.read_csv(TABLES_DIR / "ml_best_val_summary.csv")
    opt_summary = pd.read_csv(TABLES_DIR / "optimizer_comparison.csv", keep_default_na=False)
    best_dnn_cfg = json.loads((METRICS_DIR / "phase8_best_dnn_config.json").read_text(encoding="utf-8"))

    rows_full = []
    predictions_store = {}
    probas_store = {}

    print(f"=== PHASE 9: FINAL INDEPENDENT TEST EVALUATION (N_test={n_test}) ===")

    # 1. Evaluate all 6 ML models
    ml_order = [
        ("logistic_regression", "Logistic Regression"),
        ("svm", "SVM"),
        ("naive_bayes", "Naive Bayes"),
        ("knn", "K-Nearest Neighbors"),
        ("random_forest", "Random Forest"),
        ("decision_tree", "Decision Tree"),
    ]
    for key, name in ml_order:
        model = joblib.load(MODELS_DIR / f"ml_{key}.joblib")
        preds, probs, inf_ms = timed_predict(model.predict_proba, X_te_txt, repeats=5)
        tr_time = float(ml_summary.loc[ml_summary["model_key"] == key, "train_time_s"].values[0])
        m = compute_classification_metrics(y_te, preds, probs)
        rec = {
            "family": "ML",
            "model": name,
            "accuracy": round(m["accuracy"], 4),
            "macro_precision": round(m["macro_precision"], 4),
            "weighted_precision": round(m["weighted_precision"], 4),
            "macro_recall": round(m["macro_recall"], 4),
            "weighted_recall": round(m["weighted_recall"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "weighted_f1": round(m["weighted_f1"], 4),
            "ovr_roc_auc_macro": round(m["ovr_roc_auc_macro"], 4),
            "ovr_roc_auc_weighted": round(m["ovr_roc_auc_weighted"], 4),
            "train_time_s": round(tr_time, 3),
            "inference_time_ms": round(inf_ms, 2),
            "inference_ms_per_1k": round(inf_ms * 1000.0 / n_test, 2),
        }
        rows_full.append(rec)
        predictions_store[name] = preds
        probas_store[name] = probs
        print(f"  [ML ] {name:<24} Acc={rec['accuracy']:.4f} MacroF1={rec['macro_f1']:.4f} AUC={rec['ovr_roc_auc_macro']:.4f} tr={tr_time:.2f}s inf={inf_ms:.1f}ms")

    # 2. Evaluate all 6 controlled DNN optimizer checkpoints
    opt_order = [
        ("batch_gd", "DNN – Batch GD"),
        ("sgd", "DNN – SGD"),
        ("mini_batch_gd", "DNN – Mini-Batch GD"),
        ("momentum", "DNN – Momentum"),
        ("rmsprop", "DNN – RMSProp"),
        ("adam", "DNN – Adam"),
    ]
    for key, name in opt_order:
        dnn = ScratchDNN(200, [128, 64], len(TARGET_CLASSES), activation="relu", init="he", seed=42)
        dnn.load_weights(MODELS_DIR / f"dnn_opt_{key}.npz")
        preds, probs, inf_ms = timed_predict(dnn.predict_proba, X_te_svd, repeats=10)
        tr_time = float(opt_summary.loc[opt_summary["optimizer_key"] == key, "train_time_s"].values[0])
        m = compute_classification_metrics(y_te, preds, probs)
        rec = {
            "family": "DNN",
            "model": name,
            "accuracy": round(m["accuracy"], 4),
            "macro_precision": round(m["macro_precision"], 4),
            "weighted_precision": round(m["weighted_precision"], 4),
            "macro_recall": round(m["macro_recall"], 4),
            "weighted_recall": round(m["weighted_recall"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "weighted_f1": round(m["weighted_f1"], 4),
            "ovr_roc_auc_macro": round(m["ovr_roc_auc_macro"], 4),
            "ovr_roc_auc_weighted": round(m["ovr_roc_auc_weighted"], 4),
            "train_time_s": round(tr_time, 3),
            "inference_time_ms": round(inf_ms, 2),
            "inference_ms_per_1k": round(inf_ms * 1000.0 / n_test, 2),
        }
        rows_full.append(rec)
        predictions_store[name] = preds
        probas_store[name] = probs
        print(f"  [DNN] {name:<24} Acc={rec['accuracy']:.4f} MacroF1={rec['macro_f1']:.4f} AUC={rec['ovr_roc_auc_macro']:.4f} tr={tr_time:.2f}s inf={inf_ms:.2f}ms")

    # 3. Evaluate Best Tuned & Regularized DNN
    fspace = best_dnn_cfg["feature_space"]
    X_te_best = X_te_svd if fspace == "svd" else X_te_tf
    hdims = ast.literal_eval(best_dnn_cfg["hidden_dims"])
    dnn_best = ScratchDNN(
        X_te_best.shape[1],
        hdims,
        len(TARGET_CLASSES),
        activation=best_dnn_cfg["activation"],
        init="xavier",
        seed=42,
    )
    dnn_best.load_weights(MODELS_DIR / "dnn_best.npz")
    preds_b, probs_b, inf_ms_b = timed_predict(dnn_best.predict_proba, X_te_best, repeats=10)
    m_b = compute_classification_metrics(y_te, preds_b, probs_b)
    best_dnn_name = "DNN – Best configuration"
    rec_b = {
        "family": "DNN",
        "model": best_dnn_name,
        "accuracy": round(m_b["accuracy"], 4),
        "macro_precision": round(m_b["macro_precision"], 4),
        "weighted_precision": round(m_b["weighted_precision"], 4),
        "macro_recall": round(m_b["macro_recall"], 4),
        "weighted_recall": round(m_b["weighted_recall"], 4),
        "macro_f1": round(m_b["macro_f1"], 4),
        "weighted_f1": round(m_b["weighted_f1"], 4),
        "ovr_roc_auc_macro": round(m_b["ovr_roc_auc_macro"], 4),
        "ovr_roc_auc_weighted": round(m_b["ovr_roc_auc_weighted"], 4),
        "train_time_s": round(float(best_dnn_cfg["train_time_s"]), 3),
        "inference_time_ms": round(inf_ms_b, 2),
        "inference_ms_per_1k": round(inf_ms_b * 1000.0 / n_test, 2),
    }
    rows_full.append(rec_b)
    predictions_store[best_dnn_name] = preds_b
    probas_store[best_dnn_name] = probs_b
    print(f"  [DNN] {best_dnn_name:<24} Acc={rec_b['accuracy']:.4f} MacroF1={rec_b['macro_f1']:.4f} AUC={rec_b['ovr_roc_auc_macro']:.4f} tr={rec_b['train_time_s']:.2f}s inf={inf_ms_b:.2f}ms")

    full_df = pd.DataFrame(rows_full)
    full_df.to_csv(TABLES_DIR / "final_comparison_full.csv", index=False, encoding="utf-8-sig")

    pdf_df = full_df[["model", "accuracy", "macro_f1", "train_time_s", "inference_time_ms"]].copy()
    pdf_df.columns = ["Model", "Accuracy", "Macro F1", "Training time (s)", "Inference time (ms)"]
    pdf_df.to_csv(TABLES_DIR / "final_comparison_pdf_format.csv", index=False, encoding="utf-8-sig")

    # Identify best ML model on test set for confusion matrix / ROC / error analysis comparisons
    ml_rows_df = full_df[full_df["family"] == "ML"].sort_values("macro_f1", ascending=False)
    best_ml_name = str(ml_rows_df.iloc[0]["model"])
    print(f"\nBest ML model (test Macro F1): {best_ml_name} ({ml_rows_df.iloc[0]['macro_f1']:.4f})")
    print(f"Best DNN model (test Macro F1): {best_dnn_name} ({rec_b['macro_f1']:.4f})")

    # 4. Anti-Source-Bias Audit: Per-Source & Per-Content-Type Accuracy
    ps_rows = []
    for src, grp in test_df.groupby("source"):
        idx = grp.index.values
        y_g = y_te[idx]
        for model_name in (best_ml_name, best_dnn_name):
            p_g = predictions_store[model_name][idx]
            ps_rows.append(
                {
                    "source": src,
                    "n_test": int(len(idx)),
                    "model": model_name,
                    "accuracy": round(float(accuracy_score(y_g, p_g)), 4),
                    "macro_f1": round(float(f1_score(y_g, p_g, average="macro", zero_division=0)), 4),
                }
            )
    ps_df = pd.DataFrame(ps_rows)
    ps_df.to_csv(TABLES_DIR / "per_source_accuracy.csv", index=False, encoding="utf-8-sig")

    pct_rows = []
    for ctype, grp in test_df.groupby("content_type"):
        idx = grp.index.values
        y_g = y_te[idx]
        for model_name in (best_ml_name, best_dnn_name):
            p_g = predictions_store[model_name][idx]
            pct_rows.append(
                {
                    "content_type": ctype,
                    "n_test": int(len(idx)),
                    "model": model_name,
                    "accuracy": round(float(accuracy_score(y_g, p_g)), 4),
                    "macro_f1": round(float(f1_score(y_g, p_g, average="macro", zero_division=0)), 4),
                }
            )
    pct_df = pd.DataFrame(pct_rows)
    pct_df.to_csv(TABLES_DIR / "per_content_type_accuracy.csv", index=False, encoding="utf-8-sig")

    print("\n=== PER-SOURCE TEST ACCURACY (ANTI-SOURCE-BIAS CHECK) ===")
    print(ps_df.to_string(index=False))
    print("\n=== PER-CONTENT-TYPE TEST ACCURACY ===")
    print(pct_df.to_string(index=False))

    # 5. Error Analysis Samples (all misclassified by best ML or best DNN, plus top confusion pairs)
    p_ml = predictions_store[best_ml_name]
    p_dnn = predictions_store[best_dnn_name]
    pr_ml = probas_store[best_ml_name]
    pr_dnn = probas_store[best_dnn_name]

    err_rows = []
    for i in range(n_test):
        ml_wrong = p_ml[i] != y_te[i]
        dnn_wrong = p_dnn[i] != y_te[i]
        if ml_wrong or dnn_wrong:
            if ml_wrong and dnn_wrong:
                cat = "both_wrong"
            elif ml_wrong and not dnn_wrong:
                cat = "ml_wrong_dnn_right"
            else:
                cat = "dnn_wrong_ml_right"
            err_rows.append(
                {
                    "id": test_df.loc[i, "id"],
                    "source": test_df.loc[i, "source"],
                    "content_type": test_df.loc[i, "content_type"],
                    "error_type": cat,
                    "true_label": ID_TO_LABEL[int(y_te[i])],
                    "ml_pred": ID_TO_LABEL[int(p_ml[i])],
                    "ml_conf": round(float(pr_ml[i, p_ml[i]]), 3),
                    "dnn_pred": ID_TO_LABEL[int(p_dnn[i])],
                    "dnn_conf": round(float(pr_dnn[i, p_dnn[i]]), 3),
                    "clean_word_len": int(test_df.loc[i, "clean_word_len"]),
                    "headline": test_df.loc[i, "headline"],
                    "clean_text": test_df.loc[i, "clean_text"],
                }
            )
    err_df = pd.DataFrame(err_rows)
    err_df.to_csv(TABLES_DIR / "error_analysis_samples.csv", index=False, encoding="utf-8-sig")
    print("\n=== ERROR BREAKDOWN ===")
    print(err_df["error_type"].value_counts().to_dict())

    # ---------- MANDATORY PLOT 14: ML vs DNN Performance (PDF p. 7) ----------
    fig, ax = plt.subplots(figsize=(14.5, 6.0), dpi=180)
    names = full_df["model"].tolist()
    x = np.arange(len(names))
    w = 0.37
    bars_acc = ax.bar(x - w / 2, full_df["accuracy"], w, label="Test Accuracy", color="#2563eb")
    bars_f1 = ax.bar(x + w / 2, full_df["macro_f1"], w, label="Test Macro F1", color="#10b981")
    ax.axvline(5.5, color="#334155", linestyle="--", linewidth=1.3, alpha=0.7)
    ax.text(2.5, 0.96, "Traditional ML Models", ha="center", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.text(9.0, 0.96, "Scratch NumPy DNN Models", ha="center", fontsize=10.5, fontweight="bold", color="#1e293b")
    for b in bars_f1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("Score")
    ax.set_title(f"ML vs Scratch DNN Performance on Independent Test Set (N={n_test})", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "14_ml_vs_dnn_performance.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- ADDITIONAL PLOT 15: Confusion Matrices (PDF p. 8) ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=180)
    for ax, model_name, cmap in [
        (axes[0], best_ml_name, "Blues"),
        (axes[1], best_dnn_name, "Greens"),
    ]:
        cm = compute_confusion(y_te, predictions_store[model_name], num_classes=len(TARGET_CLASSES))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=TARGET_CLASSES,
            yticklabels=TARGET_CLASSES,
            cbar=False,
            ax=ax,
        )
        f1_v = float(full_df.loc[full_df["model"] == model_name, "macro_f1"].values[0])
        ax.set_title(f"{model_name}\n(Test Macro F1 = {f1_v:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle(f"Confusion Matrices on Independent Test Set (N={n_test})", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "15_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- ADDITIONAL PLOT 16: Training Time Comparison (PDF p. 8) ----------
    fig, ax = plt.subplots(figsize=(12.8, 5.4), dpi=180)
    t_df = full_df.sort_values("train_time_s", ascending=True)
    bar_colors = ["#2563eb" if fam == "ML" else "#f59e0b" for fam in t_df["family"]]
    bars = ax.barh(t_df["model"], t_df["train_time_s"], color=bar_colors)
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison: Traditional ML vs Scratch NumPy DNN (CPU)", fontsize=12.5, fontweight="bold")
    max_t = float(t_df["train_time_s"].max())
    ax.set_xlim(0, max_t * 1.18)
    for b, v in zip(bars, t_df["train_time_s"]):
        ax.text(v + max_t * 0.015, b.get_y() + b.get_height() / 2, f"{v:.2f}s", va="center", fontsize=8.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2563eb", label="Traditional ML (sklearn)"), Patch(color="#f59e0b", label="Scratch DNN (NumPy)")], loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "16_training_time_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- SUPPLEMENTARY PLOT 17: Multi-class OvR ROC Curves ----------
    y_bin = label_binarize(y_te, classes=list(range(len(TARGET_CLASSES))))
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)
    cls_colors = ["#2563eb", "#16a34a", "#ca8a04", "#db2777", "#7c3aed", "#ea580c"]
    for ax, model_name in [(axes[0], best_ml_name), (axes[1], best_dnn_name)]:
        probs = probas_store[model_name]
        for c_idx, cls_name in enumerate(TARGET_CLASSES):
            fpr, tpr, _ = roc_curve(y_bin[:, c_idx], probs[:, c_idx])
            roc_a = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=cls_colors[c_idx], linewidth=1.9, label=f"{cls_name} (AUC={roc_a:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
        macro_auc = float(full_df.loc[full_df["model"] == model_name, "ovr_roc_auc_macro"].values[0])
        ax.set_title(f"{model_name}\n(Macro OvR ROC-AUC = {macro_auc:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("One-vs-Rest Multi-Class ROC Curves (Independent Test Set)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "17_roc_curves_best_models.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== PHASE 9 COMPLETE ===")
    print("Saved tables: final_comparison_pdf_format.csv, final_comparison_full.csv, per_source_accuracy.csv, per_content_type_accuracy.csv, error_analysis_samples.csv")
    print("Saved plots:  14_ml_vs_dnn_performance.png, 15_confusion_matrices.png, 16_training_time_comparison.png, 17_roc_curves_best_models.png")


if __name__ == "__main__":
    main()
