"""Phase 2 pipeline: Cleaning, EDA, Gurmukhi plots, and stratified train/val/test splits.

Produces:
  - data/processed/punjabi_news_cleaned.csv
  - data/processed/train.csv, val.csv, test.csv (70/15/15 stratified, SEED=42)
  - data/processed/preprocessing_stats.json
  - results/plots/01_class_distribution.png
  - results/plots/02_headline_length_distribution.png
  - results/plots/03_top_tokens_per_class.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLEANED_CSV_PATH,
    LABEL_TO_ID,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_CSV_PATH,
    SEED,
    TABLES_DIR,
    TARGET_CLASSES,
    ensure_directories,
)
from src.preprocessing import ALL_STOPWORDS, preprocess_headline  # noqa: E402


def configure_plotting() -> str:
    """Configure Matplotlib with Gurmukhi font support on Windows."""
    import matplotlib.font_manager as fm

    candidates = ["Nirmala UI", "Raavi", "Noto Sans Gurmukhi", "Lohit Gurmukhi"]
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen = next((f for f in candidates if f in installed), "DejaVu Sans")
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams["font.family"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def main() -> None:
    ensure_directories()
    font_used = configure_plotting()
    print(f"Using Matplotlib font: {font_used}")

    # 1. Load raw data (kept strictly unmodified!)
    df_raw = pd.read_csv(RAW_CSV_PATH, encoding="utf-8-sig")
    raw_count = len(df_raw)
    stats = {
        "seed": SEED,
        "font_used": font_used,
        "raw_rows": int(raw_count),
        "raw_null_headlines": int(df_raw["headline"].isna().sum() + (df_raw["headline"].astype(str).str.strip() == "").sum()),
        "raw_null_labels": int(df_raw["label"].isna().sum()),
        "raw_exact_dupes": int(df_raw["headline"].duplicated().sum()),
        "raw_class_counts": {k: int(v) for k, v in df_raw["label"].value_counts().reindex(TARGET_CLASSES, fill_value=0).items()},
        "stopwords_count": len(ALL_STOPWORDS),
    }

    # 2. Drop nulls/blanks and invalid labels
    df = df_raw.copy()
    df = df.dropna(subset=["headline", "label"])
    df["headline"] = df["headline"].astype(str).str.strip()
    df = df[df["headline"] != ""]
    df = df[df["label"].isin(TARGET_CLASSES)]
    after_null_count = len(df)

    # 3. Clean & tokenize headlines
    processed = df["headline"].apply(preprocess_headline)
    df["normalized_text"] = processed.apply(lambda t: t[0])
    df["clean_text"] = processed.apply(lambda t: t[1])
    df["clean_text_gurmukhi"] = processed.apply(lambda t: t[2])
    df["raw_word_len"] = df["headline"].apply(lambda s: len(s.split()))
    df["raw_char_len"] = df["headline"].apply(len)
    df["clean_word_len"] = df["clean_text"].apply(lambda s: len(s.split()) if s else 0)
    df["clean_gurmukhi_len"] = df["clean_text_gurmukhi"].apply(lambda s: len(s.split()) if s else 0)
    df["label_id"] = df["label"].map(LABEL_TO_ID)

    # 4. Drop empty/ultra-short headlines after cleaning (< 2 tokens)
    before_short = len(df)
    df = df[df["clean_word_len"] >= 2].copy()
    dropped_short = before_short - len(df)

    # 5. Drop normalized duplicates (check multi-label conflicts first!)
    label_conflicts = (
        df.groupby("clean_text")["label"].nunique()
    )
    conflict_texts = set(label_conflicts[label_conflicts > 1].index)
    n_conflict_rows = int(df["clean_text"].isin(conflict_texts).sum())
    if conflict_texts:
        # Remove ambiguous conflicting-label duplicates cleanly
        df = df[~df["clean_text"].isin(conflict_texts)].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
    dropped_dupes = before_dedup - len(df)

    # 6. Check publisher leakage remnants post-cleaning
    abp_rem = int(df["clean_text"].str.contains(r"\babp\b|\bsanjha\b", case=False, regex=True).sum())
    tv9_rem = int(df["clean_text"].str.contains(r"\btv9\b", case=False, regex=True).sum())
    fb_rem = int(df["clean_text"].str.contains(r"facebook|tumblr", case=False, regex=True).sum())

    # 7. Stratified 70 / 15 / 15 train / val / test split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["label"],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Verify zero overlap across splits
    t_set = set(train_df["clean_text"])
    v_set = set(val_df["clean_text"])
    e_set = set(test_df["clean_text"])
    assert len(t_set & v_set) == 0, "Leakage between train and val!"
    assert len(t_set & e_set) == 0, "Leakage between train and test!"
    assert len(v_set & e_set) == 0, "Leakage between val and test!"

    # Save cleaned dataset and splits
    save_cols = [
        "id",
        "headline",
        "normalized_text",
        "clean_text",
        "clean_text_gurmukhi",
        "label",
        "label_id",
        "content_type",
        "source",
        "url",
        "raw_word_len",
        "raw_char_len",
        "clean_word_len",
        "clean_gurmukhi_len",
    ]
    df[save_cols].to_csv(CLEANED_CSV_PATH, index=False, encoding="utf-8-sig")
    train_df[save_cols].to_csv(PROCESSED_DATA_DIR / "train.csv", index=False, encoding="utf-8-sig")
    val_df[save_cols].to_csv(PROCESSED_DATA_DIR / "val.csv", index=False, encoding="utf-8-sig")
    test_df[save_cols].to_csv(PROCESSED_DATA_DIR / "test.csv", index=False, encoding="utf-8-sig")

    # Save source x class crosstab table
    crosstab = pd.crosstab(df["label"], df["source"], margins=True).reindex(TARGET_CLASSES + ["All"])
    crosstab.to_csv(TABLES_DIR / "eda_source_x_class.csv", encoding="utf-8-sig")

    # Vocabulary stats
    all_tokens = [tok for s in df["clean_text"] for tok in s.split()]
    gur_tokens = [tok for s in df["clean_text_gurmukhi"] for tok in s.split()]
    vocab_all = Counter(all_tokens)
    vocab_gur = Counter(gur_tokens)
    cls_counts = df["label"].value_counts().reindex(TARGET_CLASSES, fill_value=0)
    imbalance_ratio = float(cls_counts.max() / cls_counts.min())

    stats.update(
        {
            "after_null_rows": int(after_null_count),
            "dropped_short_rows": int(dropped_short),
            "dropped_conflicting_label_rows": int(n_conflict_rows),
            "dropped_normalized_dupes": int(dropped_dupes),
            "cleaned_rows": int(len(df)),
            "cleaned_class_counts": {k: int(v) for k, v in cls_counts.items()},
            "imbalance_ratio": round(imbalance_ratio, 3),
            "imbalance_strategy": (
                "Mild imbalance (ratio < 2.0). Keep natural stratified distribution in train/val/test; "
                "report Macro F1 alongside Accuracy and compare class-weighted vs unweighted loss where relevant."
            ),
            "split_sizes": {
                "train": int(len(train_df)),
                "val": int(len(val_df)),
                "test": int(len(test_df)),
            },
            "split_overlap_check": {"train_val": 0, "train_test": 0, "val_test": 0},
            "publisher_remnants_after_cleaning": {
                "abp_or_sanjha": abp_rem,
                "tv9": tv9_rem,
                "facebook_or_tumblr": fb_rem,
            },
            "text_stats": {
                "raw_word_len_mean": round(float(df["raw_word_len"].mean()), 2),
                "raw_word_len_median": float(df["raw_word_len"].median()),
                "raw_word_len_max": int(df["raw_word_len"].max()),
                "raw_char_len_mean": round(float(df["raw_char_len"].mean()), 2),
                "clean_word_len_mean": round(float(df["clean_word_len"].mean()), 2),
                "clean_word_len_median": float(df["clean_word_len"].median()),
                "total_tokens_cleaned": int(len(all_tokens)),
                "vocab_size_cleaned": int(len(vocab_all)),
                "type_token_ratio": round(len(vocab_all) / max(len(all_tokens), 1), 4),
                "vocab_size_gurmukhi_only": int(len(vocab_gur)),
                "english_token_share_pct": round(
                    100.0 * (len(all_tokens) - len(gur_tokens)) / max(len(all_tokens), 1), 2
                ),
            },
            "content_type_by_class": {
                lbl: {k: int(v) for k, v in df[df["label"] == lbl]["content_type"].value_counts().items()}
                for lbl in TARGET_CLASSES
            },
        }
    )
    (PROCESSED_DATA_DIR / "preprocessing_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---------- PLOTS ----------
    # Plot 1: Class Distribution (Raw vs Cleaned vs Splits)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    x = np.arange(len(TARGET_CLASSES))
    w = 0.36
    raw_vals = [stats["raw_class_counts"][c] for c in TARGET_CLASSES]
    clean_vals = [stats["cleaned_class_counts"][c] for c in TARGET_CLASSES]
    axes[0].bar(x - w / 2, raw_vals, w, label="Raw", color="#94a3b8")
    axes[0].bar(x + w / 2, clean_vals, w, label="Cleaned", color="#2563eb")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(TARGET_CLASSES, rotation=20, ha="right")
    axes[0].set_ylabel("Number of Headlines")
    axes[0].set_ylim(0, max(raw_vals) * 1.18)
    axes[0].set_title(f"Class Distribution: Raw ({raw_count}) vs Cleaned ({len(df)})")
    axes[0].legend(loc="upper center", ncol=2, frameon=True)
    for i, v in enumerate(clean_vals):
        axes[0].text(i + w / 2, v + 8, str(v), ha="center", va="bottom", fontsize=9)

    tr_vals = [int((train_df["label"] == c).sum()) for c in TARGET_CLASSES]
    va_vals = [int((val_df["label"] == c).sum()) for c in TARGET_CLASSES]
    te_vals = [int((test_df["label"] == c).sum()) for c in TARGET_CLASSES]
    axes[1].bar(x, tr_vals, width=0.58, label=f"Train ({len(train_df)}, 70%)", color="#1d4ed8")
    axes[1].bar(x, va_vals, width=0.58, bottom=tr_vals, label=f"Val ({len(val_df)}, 15%)", color="#f59e0b")
    bot2 = [tr_vals[i] + va_vals[i] for i in range(len(TARGET_CLASSES))]
    axes[1].bar(x, te_vals, width=0.58, bottom=bot2, label=f"Test ({len(test_df)}, 15%)", color="#10b981")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(TARGET_CLASSES, rotation=20, ha="right")
    axes[1].set_ylabel("Number of Headlines")
    axes[1].set_title(f"Stratified Splits (Imbalance Ratio = {imbalance_ratio:.2f})")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Headline Length Distribution (Raw vs Cleaned + By Class)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    axes[0].hist(df["raw_word_len"], bins=28, alpha=0.65, label=f"Raw (mean={df['raw_word_len'].mean():.1f})", color="#64748b")
    axes[0].hist(df["clean_word_len"], bins=28, alpha=0.75, label=f"Cleaned (mean={df['clean_word_len'].mean():.1f})", color="#0ea5e9")
    axes[0].set_xlabel("Words per Headline")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Headline Length Distribution (Before vs After Cleaning)")
    axes[0].legend()

    sns.boxplot(
        data=df,
        x="label",
        y="clean_word_len",
        order=TARGET_CLASSES,
        hue="label",
        palette="tab10",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Cleaned Word Count")
    axes[1].set_title("Cleaned Headline Length by Class")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_headline_length_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Top 10 Gurmukhi Tokens per Class (using Nirmala UI!)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=180)
    colors = ["#2563eb", "#16a34a", "#ca8a04", "#db2777", "#7c3aed", "#ea580c"]
    for idx, (lbl, ax) in enumerate(zip(TARGET_CLASSES, axes.ravel())):
        toks = [t for s in train_df[train_df["label"] == lbl]["clean_text_gurmukhi"] for t in s.split()]
        top = Counter(toks).most_common(10)
        words = [w for w, _ in reversed(top)]
        counts = [c for _, c in reversed(top)]
        ax.barh(words, counts, color=colors[idx], alpha=0.88)
        ax.set_title(f"{lbl} (Train set)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frequency")
        ax.tick_params(axis="y", labelsize=10)
    fig.suptitle("Top 10 Most Frequent Gurmukhi Tokens per Class (After Stopword Removal)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_top_tokens_per_class.png", bbox_inches="tight")
    plt.close(fig)

    print("=== PHASE 2 COMPLETE ===")
    print(f"Raw: {raw_count} -> Cleaned: {len(df)} (short dropped={dropped_short}, conflicts={n_conflict_rows}, dupes={dropped_dupes})")
    print(f"Splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)} (0 overlap)")
    print(f"Vocab (all cleaned): {len(vocab_all)} | Vocab (Gurmukhi only): {len(vocab_gur)} | English share: {stats['text_stats']['english_token_share_pct']}%")
    print(f"Remnants -> ABP/Sanjha: {abp_rem}, TV9: {tv9_rem}, FB/Tumblr: {fb_rem}")
    print(f"Imbalance ratio: {imbalance_ratio:.2f}")
    print("Saved plots to results/plots/01-03_*.png")


if __name__ == "__main__":
    main()
