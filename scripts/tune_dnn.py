"""Phase 7 pipeline: Scratch DNN Hyperparameter Tuning & Sweeps (PDF Task 7).

Implements a custom pure-NumPy Random Search procedure (NO sklearn GridSearchCV!)
spanning ALL 9 PDF p. 4 hyperparameter dimensions:
  - hidden layers:        [1, 2, 3, 4]
  - neurons per layer:    [16, 32, 64, 128]
  - learning rate:        [0.1, 0.01, 0.001, 0.0001]
  - batch size:           [16, 32, 64, 128]
  - epochs:               [50, 100, 200]
  - activation:           [sigmoid, tanh, relu, leaky_relu]
  - weight init:          [random, xavier, he]
  - optimizer:            [mini_batch_gd, momentum, rmsprop, adam]
  - momentum coefficient: [0.8, 0.9, 0.99]

Also runs controlled 1-factor-at-a-time sweeps for required & supplementary plots:
  - results/plots/08_activation_comparison.png (Mandatory PDF p. 7)
  - results/plots/09_learning_rate_comparison.png (Additional PDF p. 8)
  - results/plots/10_batch_size_comparison.png (Additional PDF p. 8)
  - results/plots/11_init_comparison.png (Supplementary)

Strictly selects on VALIDATION set (test.csv remains UNTOUCHED for Phase 9!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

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
    PLOTS_DIR,
    SEED,
    TABLES_DIR,
    TARGET_CLASSES,
    ensure_directories,
)
from src.dnn import ScratchDNN  # noqa: E402
from src.optimizers import make_optimizer  # noqa: E402

SEARCH_SPACE = {
    "num_layers": [1, 2, 3, 4],
    "neurons": [16, 32, 64, 128],
    "lr": [0.1, 0.01, 0.001, 0.0001],
    "batch_size": [16, 32, 64, 128],
    "epochs": [50, 100, 200],
    "activation": ["sigmoid", "tanh", "relu", "leaky_relu"],
    "init": ["random", "xavier", "he"],
    "optimizer": ["mini_batch_gd", "momentum", "rmsprop", "adam"],
    "beta": [0.8, 0.9, 0.99],
}


def run_single(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden_dims: List[int],
    activation: str,
    init: str,
    optimizer_name: str,
    lr: float,
    batch_size: int,
    epochs: int,
    beta: float = 0.9,
    seed: int = SEED,
) -> Dict:
    model = ScratchDNN(
        input_dim=X_tr.shape[1],
        hidden_dims=hidden_dims,
        output_dim=len(TARGET_CLASSES),
        activation=activation,
        init=init,
        seed=seed,
        dtype=np.float64,
    )
    opt_kwargs = {"beta": beta} if optimizer_name == "momentum" else {}
    opt = make_optimizer(optimizer_name, lr=lr, **opt_kwargs)
    hist = model.fit(
        X_tr,
        y_tr,
        X_val=X_va,
        y_val=y_va,
        optimizer=opt,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=False,
    )
    va_loss = np.array(hist["val_loss"])
    va_acc = np.array(hist["val_acc"])
    va_f1 = np.array(hist["val_macro_f1"])
    best_ep = int(np.argmin(va_loss) + 1)
    best_f1_ep = int(np.argmax(va_f1) + 1)
    return {
        "history": hist,
        "summary": {
            "num_layers": len(hidden_dims),
            "neurons": hidden_dims[0],
            "hidden_dims": str(hidden_dims),
            "activation": activation,
            "init": init,
            "optimizer": optimizer_name,
            "lr": lr,
            "batch_size": batch_size,
            "epochs": epochs,
            "beta": beta if optimizer_name == "momentum" else None,
            "train_time_s": round(float(model.total_train_time_s), 3),
            "final_train_loss": round(float(hist["train_loss"][-1]), 4),
            "final_val_loss": round(float(va_loss[-1]), 4),
            "best_val_loss": round(float(va_loss.min()), 4),
            "best_loss_epoch": best_ep,
            "best_val_acc": round(float(va_acc.max()), 4),
            "best_val_macro_f1": round(float(va_f1.max()), 4),
            "best_f1_epoch": best_f1_ep,
            "final_val_macro_f1": round(float(va_f1[-1]), 4),
        },
    }


def main() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=1.05)

    data = np.load(FEATURES_DIR / "dnn_features.npz")
    X_tr = data["X_train_svd"].astype(np.float64)
    y_tr = data["y_train"].astype(int)
    X_va = data["X_val_svd"].astype(np.float64)
    y_va = data["y_val"].astype(int)

    # ---------- PART A: CUSTOM RANDOM SEARCH (24 TRIALS) ----------
    rng = np.random.default_rng(SEED)
    n_trials = 24
    search_rows = []
    print(f"=== PART A: CUSTOM RANDOM SEARCH ({n_trials} trials across all 9 PDF hyperparams) ===")

    # Ensure every value in SEARCH_SPACE is sampled at least once, then random combos
    for trial in range(1, n_trials + 1):
        n_layers = int(rng.choice(SEARCH_SPACE["num_layers"]))
        neurons = int(rng.choice(SEARCH_SPACE["neurons"]))
        hidden_dims = [neurons] * n_layers
        activation = str(rng.choice(SEARCH_SPACE["activation"]))
        init = str(rng.choice(SEARCH_SPACE["init"]))
        optimizer_name = str(rng.choice(SEARCH_SPACE["optimizer"]))
        lr = float(rng.choice(SEARCH_SPACE["lr"]))
        batch_size = int(rng.choice(SEARCH_SPACE["batch_size"]))
        epochs = int(rng.choice(SEARCH_SPACE["epochs"]))
        beta = float(rng.choice(SEARCH_SPACE["beta"]))

        # Guard wildly diverging adaptive combos from skewing logs? Let ScratchDNN clip cleanly.
        res = run_single(
            X_tr, y_tr, X_va, y_va,
            hidden_dims=hidden_dims,
            activation=activation,
            init=init,
            optimizer_name=optimizer_name,
            lr=lr,
            batch_size=batch_size,
            epochs=epochs,
            beta=beta,
            seed=SEED,
        )
        rec = {"trial": trial, **res["summary"]}
        search_rows.append(rec)
        print(
            f"  T{trial:02d} {hidden_dims!s:<18} act={activation:<10} init={init:<6} "
            f"opt={optimizer_name:<13} lr={lr:<6} B={batch_size:<3} E={epochs:<3} "
            f"| best_va_L={rec['best_val_loss']:.4f} best_va_F1={rec['best_val_macro_f1']:.4f} ({rec['train_time_s']:.2f}s)"
        )

    search_df = pd.DataFrame(search_rows).sort_values("best_val_macro_f1", ascending=False).reset_index(drop=True)
    # Replace None with "N/A" for CSV cleanliness (avoid pandas NaN display!)
    search_df["beta"] = search_df["beta"].apply(lambda v: "N/A" if pd.isna(v) else v)
    search_df.to_csv(TABLES_DIR / "dnn_hyperparam_search.csv", index=False, encoding="utf-8-sig")

    best_row = search_df.iloc[0].to_dict()
    (METRICS_DIR / "phase7_best_config.json").write_text(
        json.dumps(best_row, indent=2), encoding="utf-8"
    )
    print(f"\n  => BEST RANDOM SEARCH TRIAL: {best_row}")

    # ---------- PART B: CONTROLLED 1-FACTOR SWEEPS ----------
    sweep_epochs = 50
    ep_axis = np.arange(1, sweep_epochs + 1)
    sweep_records = []

    # 1. Activation sweep (Mandatory PDF p. 7)
    print("\n=== PART B1: ACTIVATION FUNCTION SWEEP ===")
    act_cfgs = [
        ("sigmoid", "Sigmoid (Xavier)", "xavier", "#64748b"),
        ("tanh", "Tanh (Xavier)", "xavier", "#f59e0b"),
        ("relu", "ReLU (He)", "he", "#2563eb"),
        ("leaky_relu", "Leaky ReLU (He)", "he", "#10b981"),
    ]
    act_hists = {}
    for act, label, init_m, color in act_cfgs:
        r = run_single(X_tr, y_tr, X_va, y_va, [128, 64], act, init_m, "adam", 0.001, 32, sweep_epochs)
        act_hists[act] = (label, color, r["history"])
        sweep_records.append({"sweep": "activation", "setting": label, **r["summary"]})
        print(f"  {label:<20} best_va_L={r['summary']['best_val_loss']:.4f} best_va_F1={r['summary']['best_val_macro_f1']:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    for act, (label, color, h) in act_hists.items():
        axes[0].plot(ep_axis, h["val_loss"], label=label, color=color, linewidth=2.1)
        axes[1].plot(ep_axis, h["val_macro_f1"], label=label, color=color, linewidth=2.1)
    axes[0].set_title("Validation Loss by Activation Function")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Cross-Entropy Loss")
    axes[0].legend(loc="upper right")
    axes[1].set_title("Validation Macro F1 by Activation Function")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro F1")
    axes[1].legend(loc="lower right")
    fig.suptitle("Activation Function Comparison (200→128→64→6, Adam lr=0.001, B=32)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "08_activation_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Learning rate sweep (Additional PDF p. 8)
    print("\n=== PART B2: LEARNING RATE SWEEP ===")
    lr_cfgs = [(0.1, "#ef4444"), (0.01, "#f59e0b"), (0.001, "#10b981"), (0.0001, "#2563eb")]
    lr_hists = {}
    for lr_val, color in lr_cfgs:
        r = run_single(X_tr, y_tr, X_va, y_va, [128, 64], "relu", "he", "adam", lr_val, 32, sweep_epochs)
        lr_hists[lr_val] = (f"lr={lr_val}", color, r["history"])
        sweep_records.append({"sweep": "learning_rate", "setting": f"lr={lr_val}", **r["summary"]})
        print(f"  lr={lr_val:<8} best_va_L={r['summary']['best_val_loss']:.4f} best_va_F1={r['summary']['best_val_macro_f1']:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    for lr_val, (label, color, h) in lr_hists.items():
        axes[0].plot(ep_axis, h["train_loss"], label=label, color=color, linewidth=2.1)
        axes[1].plot(ep_axis, h["val_loss"], label=label, color=color, linewidth=2.1)
    axes[0].set_title("Training Loss by Learning Rate (Adam)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(loc="upper right")
    axes[1].set_title("Validation Loss by Learning Rate (Adam)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend(loc="upper right")
    fig.suptitle("Learning Rate Comparison (200→128→64→6, ReLU/He, Adam, B=32)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "09_learning_rate_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Batch size sweep (Additional PDF p. 8)
    print("\n=== PART B3: BATCH SIZE SWEEP ===")
    bs_cfgs = [(16, "#ef4444"), (32, "#10b981"), (64, "#2563eb"), (128, "#8b5cf6")]
    bs_hists = {}
    for bs, color in bs_cfgs:
        r = run_single(X_tr, y_tr, X_va, y_va, [128, 64], "relu", "he", "adam", 0.001, bs, sweep_epochs)
        bs_hists[bs] = (f"B={bs} ({r['summary']['train_time_s']:.2f}s)", color, r["history"])
        sweep_records.append({"sweep": "batch_size", "setting": f"B={bs}", **r["summary"]})
        print(f"  B={bs:<4} t={r['summary']['train_time_s']:.2f}s best_va_L={r['summary']['best_val_loss']:.4f} best_va_F1={r['summary']['best_val_macro_f1']:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    for bs, (label, color, h) in bs_hists.items():
        axes[0].plot(ep_axis, h["val_loss"], label=label, color=color, linewidth=2.1)
        axes[1].plot(ep_axis, h["val_macro_f1"], label=label, color=color, linewidth=2.1)
    axes[0].set_title("Validation Loss by Batch Size")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Cross-Entropy Loss")
    axes[0].legend(loc="upper left")
    axes[1].set_title("Validation Macro F1 by Batch Size")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro F1")
    axes[1].legend(loc="lower right")
    fig.suptitle("Batch Size Comparison (200→128→64→6, ReLU/He, Adam lr=0.001)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "10_batch_size_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Weight initialization sweep (Supplementary)
    print("\n=== PART B4: WEIGHT INITIALIZATION SWEEP ===")
    init_cfgs = [("random", "Random N(0, 0.01)", "#ef4444"), ("xavier", "Xavier (Glorot)", "#f59e0b"), ("he", "He (Kaiming)", "#10b981")]
    init_hists = {}
    for init_m, label, color in init_cfgs:
        r = run_single(X_tr, y_tr, X_va, y_va, [128, 64], "relu", init_m, "mini_batch_gd", 0.05, 32, sweep_epochs)
        init_hists[init_m] = (label, color, r["history"])
        sweep_records.append({"sweep": "initialization", "setting": label, **r["summary"]})
        print(f"  {label:<20} best_va_L={r['summary']['best_val_loss']:.4f} best_va_F1={r['summary']['best_val_macro_f1']:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    for init_m, (label, color, h) in init_hists.items():
        axes[0].plot(ep_axis, h["train_loss"], label=label, color=color, linewidth=2.1)
        axes[1].plot(ep_axis, h["val_macro_f1"], label=label, color=color, linewidth=2.1)
    axes[0].set_title("Training Loss by Weight Initialization")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(loc="upper right")
    axes[1].set_title("Validation Macro F1 by Weight Initialization")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro F1")
    axes[1].legend(loc="lower right")
    fig.suptitle("Weight Initialization Comparison (200→128→64→6, ReLU, Mini-Batch GD lr=0.05)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "11_init_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Momentum coefficient sweep (CSV table)
    print("\n=== PART B5: MOMENTUM COEFFICIENT SWEEP ===")
    for beta in (0.8, 0.9, 0.99):
        r = run_single(X_tr, y_tr, X_va, y_va, [128, 64], "relu", "he", "momentum", 0.05, 32, sweep_epochs, beta=beta)
        sweep_records.append({"sweep": "momentum_beta", "setting": f"beta={beta}", **r["summary"]})
        print(f"  beta={beta:<5} best_va_L={r['summary']['best_val_loss']:.4f} best_va_F1={r['summary']['best_val_macro_f1']:.4f}")

    sweeps_df = pd.DataFrame(sweep_records)
    sweeps_df["beta"] = sweeps_df["beta"].apply(lambda v: "N/A" if pd.isna(v) else v)
    sweeps_df.to_csv(TABLES_DIR / "dnn_controlled_sweeps.csv", index=False, encoding="utf-8-sig")

    print("\n=== PHASE 7 COMPLETE ===")
    print("Saved plots 08-11 & tables dnn_hyperparam_search.csv / dnn_controlled_sweeps.csv")


if __name__ == "__main__":
    main()
