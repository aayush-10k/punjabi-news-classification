"""Phase 8 pipeline: Regularization & Generalization Analysis (PDF Task 8).

Uses the 1,500-dim Word TF-IDF matrix (data/features/dnn_features.npz) to clearly
observe underfitting vs. overfitting vs. regularization using pure NumPy:
  - Underfitting baseline: small capacity (1500->16->6, low LR)
  - Unregularized baseline: 1500->128->64->6, Adam lr=0.001, 50 epochs
  - L1 regularization: lambda in [0.01, 0.05, 0.1] (scaled by N_train!)
  - L2 regularization: lambda in [0.1, 0.5, 1.0, 2.0] (scaled by N_train!)
  - Inverted dropout: p in [0.2, 0.3, 0.5]
  - Early stopping: patience=8, restores best weights
  - Combined: best L2 + best Dropout + Early Stopping

Also tests a regularized Word+Char SVD-200 model on val.csv and saves the overall
best validation DNN checkpoint to results/models/dnn_best.npz (test.csv UNTOUCHED!).

Outputs:
  - results/tables/regularization_comparison.csv
  - results/metrics/phase8_best_dnn_config.json
  - results/models/dnn_best.npz
  - results/plots/12_overfitting_analysis.png (Mandatory PDF p. 7)
  - results/plots/13_regularization_comparison.png (Additional PDF p. 8)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FEATURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    SEED,
    TABLES_DIR,
    TARGET_CLASSES,
    ensure_directories,
)
from src.dnn import ScratchDNN  # noqa: E402
from src.optimizers import make_optimizer  # noqa: E402
from src.regularization import EarlyStopping  # noqa: E402

EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001


def run_exp(
    label: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden_dims,
    l1: float = 0.0,
    l2: float = 0.0,
    dropout: float = 0.0,
    use_es: bool = False,
    lr: float = LR,
    epochs: int = EPOCHS,
    activation: str = "relu",
    init: str = "he",
    feature_space: str = "tfidf",
    shared_init=None,
):
    model = ScratchDNN(
        input_dim=X_tr.shape[1],
        hidden_dims=hidden_dims,
        output_dim=len(TARGET_CLASSES),
        activation=activation,
        init=init,
        l1_lambda=l1,
        l2_lambda=l2,
        dropout_rate=dropout,
        seed=SEED,
        dtype=np.float64,
    )
    if shared_init is not None:
        model.set_params(shared_init)

    es = EarlyStopping(patience=8, min_delta=1e-4) if use_es else None
    hist = model.fit(
        X_tr,
        y_tr,
        X_val=X_va,
        y_val=y_va,
        optimizer=make_optimizer("adam", lr=lr),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        early_stopping=es,
        verbose=False,
    )

    # Evaluate final (or early-stopped restored) weights cleanly on train & val
    va_probs = model.predict_proba(X_va)
    tr_probs = model.predict_proba(X_tr)
    va_prep = model._prepare_targets(y_va)
    tr_prep = model._prepare_targets(y_tr)
    eval_tr_loss = model.compute_loss(tr_prep, tr_probs, n_train=X_tr.shape[0], include_reg=False)
    eval_va_loss = model.compute_loss(va_prep, va_probs, n_train=X_tr.shape[0], include_reg=False)
    eval_tr_acc = float(np.mean(np.argmax(tr_probs, axis=1) == y_tr))
    eval_va_acc = float(np.mean(np.argmax(va_probs, axis=1) == y_va))

    from src.dnn import _macro_f1_numpy
    eval_va_f1 = _macro_f1_numpy(y_va, np.argmax(va_probs, axis=1), len(TARGET_CLASSES))
    gen_gap = eval_va_loss - eval_tr_loss
    sparsity = model.weight_sparsity(threshold=1e-3) * 100.0

    rec = {
        "experiment": label,
        "feature_space": feature_space,
        "hidden_dims": str(hidden_dims),
        "activation": activation,
        "l1_lambda": l1,
        "l2_lambda": l2,
        "dropout_rate": dropout,
        "early_stopping": use_es,
        "epochs_run": len(hist["train_loss"]),
        "best_epoch": int(model.best_epoch),
        "train_time_s": round(float(model.total_train_time_s), 2),
        "final_train_data_loss": round(eval_tr_loss, 4),
        "final_val_loss": round(eval_va_loss, 4),
        "gen_gap_loss": round(gen_gap, 4),
        "final_train_acc": round(eval_tr_acc, 4),
        "final_val_acc": round(eval_va_acc, 4),
        "final_val_macro_f1": round(eval_va_f1, 4),
        "best_val_loss_curve": round(float(min(hist["val_loss"])), 4),
        "best_val_f1_curve": round(float(max(hist["val_macro_f1"])), 4),
        "weight_sparsity_pct": round(sparsity, 2),
    }
    print(
        f"  {label:<28} ep={rec['epochs_run']:2d}(best={rec['best_epoch']:2d}) "
        f"| tr_L={eval_tr_loss:.4f} va_L={eval_va_loss:.4f} gap={gen_gap:+.4f} "
        f"| va_F1={eval_va_f1:.4f} | sp={sparsity:5.1f}% ({rec['train_time_s']:.2f}s)"
    )
    return model, hist, rec


def main() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=1.05)

    data = np.load(FEATURES_DIR / "dnn_features.npz")
    X_tr_tf = data["X_train_tfidf"].astype(np.float64)
    X_va_tf = data["X_val_tfidf"].astype(np.float64)
    X_tr_sv = data["X_train_svd"].astype(np.float64)
    X_va_sv = data["X_val_svd"].astype(np.float64)
    y_tr = data["y_train"].astype(int)
    y_va = data["y_val"].astype(int)

    # Shared initial weights for controlled TF-IDF [128, 64] regularization comparisons
    base_tf = ScratchDNN(X_tr_tf.shape[1], [128, 64], len(TARGET_CLASSES), activation="relu", init="he", seed=SEED, dtype=np.float64)
    shared_tf_init = base_tf.get_params_copy()

    records = []
    print("=== PHASE 8: REGULARIZATION & GENERALIZATION (TF-IDF 1,500-dim, N_train=2279) ===")

    # 1. Underfitting example (too small + low LR)
    _, h_under, r_under = run_exp("Underfit [16] lr=1e-4", X_tr_tf, y_tr, X_va_tf, y_va, [16], lr=0.0001, epochs=EPOCHS)
    records.append(r_under)

    # 2. Unregularized overfitting baseline
    _, h_none, r_none = run_exp("None (Unregularized)", X_tr_tf, y_tr, X_va_tf, y_va, [128, 64], shared_init=shared_tf_init)
    records.append(r_none)

    # 3. L1 sweep (lambda scaled by N_train!)
    best_l1_rec, best_l1_val, best_l1_hist = None, -1.0, None
    for lam in (0.01, 0.05, 0.1):
        _, h, r = run_exp(f"L1 (lam={lam})", X_tr_tf, y_tr, X_va_tf, y_va, [128, 64], l1=lam, shared_init=shared_tf_init)
        records.append(r)
        if r["final_val_macro_f1"] > best_l1_val:
            best_l1_val, best_l1_rec, best_l1_hist = r["final_val_macro_f1"], r, h

    # 4. L2 sweep (lambda scaled by N_train!)
    best_l2_rec, best_l2_val, best_l2_hist = None, -1.0, None
    for lam in (0.1, 0.5, 1.0, 2.0):
        _, h, r = run_exp(f"L2 (lam={lam})", X_tr_tf, y_tr, X_va_tf, y_va, [128, 64], l2=lam, shared_init=shared_tf_init)
        records.append(r)
        if r["final_val_macro_f1"] > best_l2_val:
            best_l2_val, best_l2_rec, best_l2_hist = r["final_val_macro_f1"], r, h

    # 5. Inverted Dropout sweep
    best_do_rec, best_do_val, best_do_hist = None, -1.0, None
    for p in (0.2, 0.3, 0.5):
        _, h, r = run_exp(f"Dropout (p={p})", X_tr_tf, y_tr, X_va_tf, y_va, [128, 64], dropout=p, shared_init=shared_tf_init)
        records.append(r)
        if r["final_val_macro_f1"] > best_do_val:
            best_do_val, best_do_rec, best_do_hist = r["final_val_macro_f1"], r, h

    # 6. Early Stopping only
    m_es, h_es, r_es = run_exp("Early Stopping (p=8)", X_tr_tf, y_tr, X_va_tf, y_va, [128, 64], use_es=True, shared_init=shared_tf_init)
    records.append(r_es)

    # 7. Combined (best L2 + best Dropout + Early Stopping) on TF-IDF 1500
    best_l2_lam = float(best_l2_rec["l2_lambda"])
    best_do_p = float(best_do_rec["dropout_rate"])
    m_comb_tf, h_comb_tf, r_comb_tf = run_exp(
        f"Combined TF-IDF (L2={best_l2_lam},DO={best_do_p},ES)",
        X_tr_tf, y_tr, X_va_tf, y_va, [128, 64],
        l2=best_l2_lam, dropout=best_do_p, use_es=True, shared_init=shared_tf_init,
    )
    records.append(r_comb_tf)

    # 8. Also evaluate regularized best SVD-200 candidates for final DNN model selection (val set!)
    print("\n=== CANDIDATE REGULARIZED SVD-200 MODELS (VAL SELECTION) ===")
    m_svd_1, h_svd_1, r_svd_1 = run_exp(
        "SVD-200 [128,64] L2+DO+ES",
        X_tr_sv, y_tr, X_va_sv, y_va, [128, 64],
        l2=1.0, dropout=0.3, use_es=True, activation="relu", init="he", feature_space="svd",
    )
    records.append(r_svd_1)

    m_svd_2, h_svd_2, r_svd_2 = run_exp(
        "SVD-200 [128,64] Sig L2+DO+ES",
        X_tr_sv, y_tr, X_va_sv, y_va, [128, 64],
        l2=0.5, dropout=0.2, use_es=True, activation="sigmoid", init="xavier", feature_space="svd",
    )
    records.append(r_svd_2)

    m_svd_3, h_svd_3, r_svd_3 = run_exp(
        "SVD-200 [32x4] Tanh L2+DO+ES",
        X_tr_sv, y_tr, X_va_sv, y_va, [32, 32, 32, 32],
        l2=0.5, dropout=0.2, use_es=True, activation="tanh", init="xavier", feature_space="svd",
    )
    records.append(r_svd_3)

    # Select overall best regularized DNN strictly on VALIDATION Macro F1 (tie-break: lower val loss)
    candidates = [
        (m_comb_tf, r_comb_tf),
        (m_es, r_es),
        (m_svd_1, r_svd_1),
        (m_svd_2, r_svd_2),
        (m_svd_3, r_svd_3),
    ]
    best_model, best_rec = max(candidates, key=lambda pair: (pair[1]["final_val_macro_f1"], -pair[1]["final_val_loss"]))
    best_model.save_weights(MODELS_DIR / "dnn_best.npz")
    (METRICS_DIR / "phase8_best_dnn_config.json").write_text(
        json.dumps(best_rec, indent=2), encoding="utf-8"
    )
    print(f"\n=> SAVED BEST DNN (VAL F1={best_rec['final_val_macro_f1']:.4f}, VAL LOSS={best_rec['final_val_loss']:.4f}): {best_rec['experiment']} -> results/models/dnn_best.npz")

    # Save CSV table
    reg_df = pd.DataFrame(records)
    reg_df.to_csv(TABLES_DIR / "regularization_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------- MANDATORY PLOT 12: Overfitting Analysis (PDF p. 7) ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=180)
    ep_none = np.arange(1, len(h_none["train_loss"]) + 1)
    ep_reg = np.arange(1, len(h_comb_tf["train_loss"]) + 1)

    # Left: Unregularized overfitting vs Underfitting
    axes[0].plot(ep_none, h_none["train_data_loss"], label="Train Loss (Unregularized)", color="#2563eb", linewidth=2.2)
    axes[0].plot(ep_none, h_none["val_loss"], label="Val Loss (Unregularized)", color="#ef4444", linewidth=2.2)
    axes[0].plot(np.arange(1, len(h_under["val_loss"]) + 1), h_under["val_loss"], label="Val Loss (Underfit [16])", color="#94a3b8", linestyle="--", linewidth=1.8)
    min_ep = int(np.argmin(h_none["val_loss"]) + 1)
    axes[0].axvline(min_ep, color="#ef4444", linestyle=":", alpha=0.7, label=f"Best Val Ep ({min_ep})")
    axes[0].set_title("Before Regularization: Overfitting vs Underfitting")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss (Data)")
    axes[0].legend(loc="center right", fontsize=8.5)

    # Right: After Combined Regularization (L2 + Inverted Dropout + Early Stopping)
    axes[1].plot(ep_reg, h_comb_tf["train_data_loss"], label="Train Loss (Regularized)", color="#2563eb", linewidth=2.2)
    axes[1].plot(ep_reg, h_comb_tf["val_loss"], label="Val Loss (Regularized)", color="#10b981", linewidth=2.2)
    axes[1].axvline(r_comb_tf["best_epoch"], color="#10b981", linestyle=":", alpha=0.8, label=f"Restored Ep ({r_comb_tf['best_epoch']})")
    axes[1].set_title(f"After Regularization (L2={best_l2_lam}, Dropout={best_do_p}, ES)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss (Data)")
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Overfitting Analysis: Training Loss vs Validation Loss (TF-IDF 1,500-dim)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "12_overfitting_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- ADDITIONAL PLOT 13: Regularization Comparison (PDF p. 8) ----------
    summary_items = [
        ("None", r_none),
        (f"L1\n(λ={best_l1_rec['l1_lambda']})", best_l1_rec),
        (f"L2\n(λ={best_l2_rec['l2_lambda']})", best_l2_rec),
        (f"Dropout\n(p={best_do_rec['dropout_rate']})", best_do_rec),
        ("Early\nStopping", r_es),
        ("Combined\n(L2+DO+ES)", r_comb_tf),
    ]
    labels = [x[0] for x in summary_items]
    va_f1s = [x[1]["final_val_macro_f1"] for x in summary_items]
    va_ls = [x[1]["final_val_loss"] for x in summary_items]
    gaps = [x[1]["gen_gap_loss"] for x in summary_items]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)
    x = np.arange(len(labels))
    colors = ["#64748b", "#8b5cf6", "#2563eb", "#f59e0b", "#0ea5e9", "#10b981"]

    bars = axes[0].bar(x, va_f1s, color=colors, width=0.62)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Validation Macro F1")
    axes[0].set_ylim(0.75, 0.92)
    axes[0].set_title("Validation Macro F1 by Regularization Technique")
    for b, v in zip(bars, va_f1s):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    w = 0.36
    axes[1].bar(x - w / 2, va_ls, w, label="Val Loss", color="#ef4444")
    axes[1].bar(x + w / 2, gaps, w, label="Generalization Gap (Val−Train)", color="#1d4ed8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Loss / Gap")
    axes[1].set_ylim(0, 1.18)
    axes[1].set_title("Validation Loss & Overfitting Gap (Lower is Better)")
    axes[1].axhline(0.0, color="#334155", linewidth=0.8)
    axes[1].legend(loc="upper center", ncol=2, frameon=True, fontsize=9)

    fig.suptitle("Regularization Technique Comparison (TF-IDF 1,500-dim, Arch: 1500→128→64→6)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "13_regularization_comparison.png", bbox_inches="tight")
    plt.close(fig)

    print("\nSaved table -> results/tables/regularization_comparison.csv")
    print("Saved plots -> 12_overfitting_analysis.png & 13_regularization_comparison.png")


if __name__ == "__main__":
    main()
