"""Phase 6 pipeline: Controlled 6-Optimizer Comparison in Pure NumPy (PDF Task 6).

Compares all 6 scratch optimizers from src/optimizers.py under STRICTLY controlled conditions:
  - Identical architecture: 200 -> 128 -> 64 -> 6 (ReLU, He init, Softmax + CCE)
  - Identical deep-copied initial weights & biases across all 6 runs
  - Identical train/val partitions (Word+Char TruncatedSVD 200-dim; test.csv UNTOUCHED)
  - Identical epoch budget (60 epochs)

Reports all 6 PDF comparison criteria:
  convergence rate, training time, parameter updates, train/val loss,
  classification performance (Val Acc, Macro F1), and stability (loss diff std).

Outputs:
  - results/models/dnn_opt_<key>.npz (all 6 trained models for Phase 9 test eval)
  - results/tables/optimizer_comparison.csv
  - results/metrics/phase6_optimizer_histories.json
  - results/plots/06_optimizer_comparison_mandatory.png (Mini-Batch GD, Momentum, Adam)
  - results/plots/07_optimizer_comparison_all6.png (all 6 optimizers)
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

EPOCHS = 60
HIDDEN_DIMS = [128, 64]
ACTIVATION = "relu"
INIT = "he"
TARGET_VAL_LOSS = 0.60


def main() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=1.05)

    data = np.load(FEATURES_DIR / "dnn_features.npz")
    X_tr = data["X_train_svd"].astype(np.float64)
    y_tr = data["y_train"].astype(int)
    X_va = data["X_val_svd"].astype(np.float64)
    y_va = data["y_val"].astype(int)
    n_train, input_dim = X_tr.shape
    num_classes = len(TARGET_CLASSES)

    # Single shared initial parameter snapshot (identical starting point for all 6 optimizers!)
    base = ScratchDNN(
        input_dim=input_dim,
        hidden_dims=HIDDEN_DIMS,
        output_dim=num_classes,
        activation=ACTIVATION,
        init=INIT,
        seed=SEED,
        dtype=np.float64,
    )
    shared_init_params = base.get_params_copy()

    configs = [
        {"key": "batch_gd", "display": "Batch GD", "lr": 0.1, "batch_size": n_train, "kwargs": {}},
        {"key": "sgd", "display": "SGD (B=1)", "lr": 0.002, "batch_size": 1, "kwargs": {}},
        {"key": "mini_batch_gd", "display": "Mini-Batch GD", "lr": 0.05, "batch_size": 32, "kwargs": {}},
        {"key": "momentum", "display": "Momentum", "lr": 0.05, "batch_size": 32, "kwargs": {"beta": 0.9}},
        {"key": "rmsprop", "display": "RMSProp", "lr": 0.001, "batch_size": 32, "kwargs": {"rho": 0.9, "eps": 1e-8}},
        {"key": "adam", "display": "Adam", "lr": 0.001, "batch_size": 32, "kwargs": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}},
    ]

    rows = []
    histories = {}

    print(
        f"=== PHASE 6: CONTROLLED 6-OPTIMIZER COMPARISON "
        f"(arch={input_dim}->{HIDDEN_DIMS}->{num_classes}, epochs={EPOCHS}, shared init seed={SEED}) ==="
    )

    for cfg in configs:
        model = ScratchDNN(
            input_dim=input_dim,
            hidden_dims=HIDDEN_DIMS,
            output_dim=num_classes,
            activation=ACTIVATION,
            init=INIT,
            seed=SEED,  # identical shuffle seed per epoch!
            dtype=np.float64,
        )
        model.set_params(shared_init_params)

        opt = make_optimizer(cfg["key"], lr=cfg["lr"], **cfg["kwargs"])
        hist = model.fit(
            X_tr,
            y_tr,
            X_val=X_va,
            y_val=y_va,
            optimizer=opt,
            epochs=EPOCHS,
            batch_size=cfg["batch_size"],
            shuffle=True,
            verbose=False,
        )

        # Save weights for Phase 9 independent test evaluation
        model.save_weights(MODELS_DIR / f"dnn_opt_{cfg['key']}.npz")

        val_losses = np.array(hist["val_loss"])
        tr_losses = np.array(hist["train_loss"])
        val_f1s = np.array(hist["val_macro_f1"])
        val_accs = np.array(hist["val_acc"])

        # Convergence rate: first epoch reaching val_loss <= TARGET_VAL_LOSS
        hits = np.where(val_losses <= TARGET_VAL_LOSS)[0]
        ep_to_target = int(hits[0] + 1) if len(hits) > 0 else None
        best_ep = int(np.argmin(val_losses) + 1)
        val_diffs = np.diff(val_losses)
        stability_std = float(np.std(val_diffs)) if len(val_diffs) else 0.0
        max_spike = float(np.max(val_diffs)) if len(val_diffs) else 0.0

        rec = {
            "optimizer_key": cfg["key"],
            "optimizer": cfg["display"],
            "learning_rate": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "extra_params": json.dumps(cfg["kwargs"]),
            "epochs": EPOCHS,
            "total_updates": int(model.total_updates),
            "train_time_s": round(float(model.total_train_time_s), 3),
            "final_train_loss": round(float(tr_losses[-1]), 4),
            "final_val_loss": round(float(val_losses[-1]), 4),
            "best_val_loss": round(float(val_losses.min()), 4),
            "best_val_epoch": best_ep,
            "epoch_to_val_loss_0_60": ep_to_target if ep_to_target is not None else "Not reached",
            "final_val_acc": round(float(val_accs[-1]), 4),
            "best_val_acc": round(float(val_accs.max()), 4),
            "final_val_macro_f1": round(float(val_f1s[-1]), 4),
            "best_val_macro_f1": round(float(val_f1s.max()), 4),
            "val_loss_diff_std": round(stability_std, 4),
            "max_val_loss_spike": round(max_spike, 4),
        }
        rows.append(rec)
        histories[cfg["key"]] = {
            "display": cfg["display"],
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "train_loss": [round(float(x), 6) for x in tr_losses],
            "val_loss": [round(float(x), 6) for x in val_losses],
            "train_acc": [round(float(x), 6) for x in hist["train_acc"]],
            "val_acc": [round(float(x), 6) for x in val_accs],
            "val_macro_f1": [round(float(x), 6) for x in val_f1s],
            "total_updates": int(model.total_updates),
            "train_time_s": round(float(model.total_train_time_s), 3),
        }
        print(
            f"  {cfg['display']:<15} lr={cfg['lr']:<6} B={cfg['batch_size']:<4} "
            f"upd={model.total_updates:<6} t={model.total_train_time_s:5.2f}s "
            f"| tr_L={tr_losses[-1]:.4f} va_L={val_losses[-1]:.4f} (best={val_losses.min():.4f}@{best_ep}) "
            f"| va_F1={val_f1s[-1]:.4f} (best={val_f1s.max():.4f}) | stab={stability_std:.4f}"
        )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(TABLES_DIR / "optimizer_comparison.csv", index=False, encoding="utf-8-sig")
    (METRICS_DIR / "phase6_optimizer_histories.json").write_text(
        json.dumps(
            {
                "config": {
                    "features": "Word+Char TF-IDF TruncatedSVD (d=200)",
                    "architecture": f"{input_dim}->{HIDDEN_DIMS}->{num_classes}",
                    "activation": ACTIVATION,
                    "init": INIT,
                    "seed": SEED,
                    "epochs": EPOCHS,
                },
                "histories": histories,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    epochs_axis = np.arange(1, EPOCHS + 1)

    # ---------- MANDATORY PLOT 6: Mini-Batch GD vs Momentum vs Adam (PDF p. 7) ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=180)
    mand_keys = [
        ("mini_batch_gd", "Mini-Batch GD (lr=0.05)", "#2563eb"),
        ("momentum", "Momentum (lr=0.05, β=0.9)", "#f59e0b"),
        ("adam", "Adam (lr=0.001)", "#10b981"),
    ]
    for key, label, color in mand_keys:
        h = histories[key]
        axes[0].plot(epochs_axis, h["train_loss"], label=label, color=color, linewidth=2.2)
        axes[1].plot(epochs_axis, h["val_loss"], label=label, color=color, linewidth=2.2)

    axes[0].set_title("Training Loss (Mandatory Optimizer Comparison)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0].legend(loc="upper right")

    axes[1].set_title("Validation Loss (Mandatory Optimizer Comparison)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy Loss")
    axes[1].legend(loc="upper right")

    fig.suptitle(
        f"Optimizer Comparison: Mini-Batch GD vs Momentum vs Adam (Arch: 200→128→64→6, B=32, {EPOCHS} Epochs)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_optimizer_comparison_mandatory.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- SUPPLEMENTARY PLOT 7: All 6 Optimizers ----------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180)
    palette = {
        "batch_gd": "#64748b",
        "sgd": "#ef4444",
        "mini_batch_gd": "#2563eb",
        "momentum": "#f59e0b",
        "rmsprop": "#8b5cf6",
        "adam": "#10b981",
    }
    for cfg in configs:
        k = cfg["key"]
        h = histories[k]
        lbl = f"{cfg['display']} (lr={cfg['lr']})"
        axes[0].plot(epochs_axis, h["train_loss"], label=lbl, color=palette[k], linewidth=1.9)
        axes[1].plot(epochs_axis, h["val_loss"], label=lbl, color=palette[k], linewidth=1.9)
        axes[2].plot(epochs_axis, h["val_macro_f1"], label=lbl, color=palette[k], linewidth=1.9)

    axes[0].set_title("Training Loss (All 6 Optimizers)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")

    axes[1].set_title("Validation Loss (All 6 Optimizers)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")

    axes[2].set_title("Validation Macro F1 (All 6 Optimizers)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].legend(loc="lower right", fontsize=8)

    fig.suptitle(
        f"Controlled Comparison of All 6 Scratch Optimizers (Identical Init Weights, {EPOCHS} Epochs)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "07_optimizer_comparison_all6.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved table -> {TABLES_DIR / 'optimizer_comparison.csv'}")
    print(f"Saved histories -> {METRICS_DIR / 'phase6_optimizer_histories.json'}")
    print("Saved plots -> 06_optimizer_comparison_mandatory.png & 07_optimizer_comparison_all6.png")


if __name__ == "__main__":
    main()
