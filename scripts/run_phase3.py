"""Phase 3 pipeline: Feature Extraction & Dimensionality Reduction (PDF Task 3).

IMPORTANT GURMUKHI TOKENIZER NOTE:
  scikit-learn's default token_pattern r'(?u)\\b\\w\\w+\\b' splits Gurmukhi words
  at combining vowel signs (matras/bindi/nukta). Because train/val/test clean_text
  is already pre-tokenized by src/preprocessing.py, we MUST pass
  token_pattern=r'[^\\s]+' so whole Gurmukhi tokens stay intact!

Fits ALL vectorizers, feature selectors, and TruncatedSVD strictly on train.csv.
Compares BoW, Word TF-IDF, Char n-gram TF-IDF, Combined Word+Char TF-IDF,
Gurmukhi-only Word TF-IDF ablation, Chi-square, Mutual Information, and Truncated SVD.

Outputs:
  - results/tables/feature_comparison.csv
  - results/tables/svd_explained_variance.csv
  - results/plots/04_svd_explained_variance.png
  - results/plots/05_feature_extraction_comparison.png
  - data/features/*.joblib & dnn_features.npz (for Phases 4-8)
"""

from __future__ import annotations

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
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FEATURES_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    SEED,
    TABLES_DIR,
    ensure_directories,
)

# Keeps whole pre-tokenized Gurmukhi + ASCII tokens intact!
WHOLE_TOKEN_PATTERN = r"[^\s]+"


def evaluate_matrix(
    rep_name: str,
    reduction_name: str,
    X_tr,
    X_va,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    non_negative: bool = True,
) -> list[dict]:
    """Evaluate fast linear baselines + MultinomialNB (non-negative only) on val set."""
    models = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, C=2.0, random_state=SEED)),
        ("LinearSVC", LinearSVC(C=0.5, random_state=SEED, max_iter=3000)),
    ]
    if non_negative:
        models.append(("MultinomialNB", MultinomialNB(alpha=0.5)))

    rows = []
    n_feat = int(X_tr.shape[1])
    for m_name, clf in models:
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        preds = clf.predict(X_va)
        rows.append(
            {
                "representation": rep_name,
                "reduction": reduction_name,
                "n_features": n_feat,
                "non_negative": non_negative,
                "model": m_name,
                "val_accuracy": round(float(accuracy_score(y_va, preds)), 4),
                "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
                "fit_time_ms": round(fit_ms, 2),
            }
        )
    return rows


def main() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=1.05)

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv", encoding="utf-8-sig")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv", encoding="utf-8-sig")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv", encoding="utf-8-sig")

    X_tr_txt = train_df["clean_text"].fillna("").astype(str).values
    X_va_txt = val_df["clean_text"].fillna("").astype(str).values
    X_te_txt = test_df["clean_text"].fillna("").astype(str).values

    # Note: clean_text_gurmukhi has 1 empty row (pn_00562) -> fillna("") prevents NaN error
    X_tr_gur = train_df["clean_text_gurmukhi"].fillna("").astype(str).values
    X_va_gur = val_df["clean_text_gurmukhi"].fillna("").astype(str).values

    y_tr = train_df["label_id"].values.astype(int)
    y_va = val_df["label_id"].values.astype(int)
    y_te = test_df["label_id"].values.astype(int)

    # Sanity check: Gurmukhi token pattern keeps a real Gurmukhi word intact!
    sample_tok = next(t for s in X_tr_txt for t in s.split() if any("\u0A00" <= ch <= "\u0A7F" for ch in t))
    probe_vec = CountVectorizer(token_pattern=WHOLE_TOKEN_PATTERN)
    probe_vec.fit([sample_tok])
    assert sample_tok in probe_vec.vocabulary_, f"Tokenizer broke Gurmukhi token: {sample_tok}"
    print(f"Tokenizer check OK — kept whole Gurmukhi token: {sample_tok!r}")

    # 1. Fit feature extractors on TRAIN ONLY
    bow_vec = CountVectorizer(
        ngram_range=(1, 2), min_df=2, token_pattern=WHOLE_TOKEN_PATTERN
    )
    tfidf_word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        token_pattern=WHOLE_TOKEN_PATTERN,
    )
    tfidf_char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=3,
    )
    tfidf_gur_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        token_pattern=WHOLE_TOKEN_PATTERN,
    )

    X_tr_bow = bow_vec.fit_transform(X_tr_txt)
    X_va_bow = bow_vec.transform(X_va_txt)
    X_te_bow = bow_vec.transform(X_te_txt)

    X_tr_w = tfidf_word_vec.fit_transform(X_tr_txt)
    X_va_w = tfidf_word_vec.transform(X_va_txt)
    X_te_w = tfidf_word_vec.transform(X_te_txt)

    X_tr_c = tfidf_char_vec.fit_transform(X_tr_txt)
    X_va_c = tfidf_char_vec.transform(X_va_txt)
    X_te_c = tfidf_char_vec.transform(X_te_txt)

    X_tr_wc = hstack([X_tr_w, X_tr_c]).tocsr()
    X_va_wc = hstack([X_va_w, X_va_c]).tocsr()
    X_te_wc = hstack([X_te_w, X_te_c]).tocsr()

    X_tr_g = tfidf_gur_vec.fit_transform(X_tr_gur)
    X_va_g = tfidf_gur_vec.transform(X_va_gur)

    print(
        f"Shapes (train) -> BoW: {X_tr_bow.shape}, Word TF-IDF: {X_tr_w.shape}, "
        f"Char TF-IDF: {X_tr_c.shape}, Word+Char: {X_tr_wc.shape}, Gur-only: {X_tr_g.shape}"
    )

    # 2. Baseline evaluations (WITHOUT feature selection / dimensionality reduction)
    results = []
    results += evaluate_matrix("BoW (1-2g)", "No reduction", X_tr_bow, X_va_bow, y_tr, y_va, non_negative=True)
    results += evaluate_matrix("Word TF-IDF (1-2g)", "No reduction", X_tr_w, X_va_w, y_tr, y_va, non_negative=True)
    results += evaluate_matrix("Char TF-IDF (3-5g)", "No reduction", X_tr_c, X_va_c, y_tr, y_va, non_negative=True)
    results += evaluate_matrix("Word+Char TF-IDF", "No reduction", X_tr_wc, X_va_wc, y_tr, y_va, non_negative=True)
    results += evaluate_matrix("Word TF-IDF (Gur-only)", "No reduction", X_tr_g, X_va_g, y_tr, y_va, non_negative=True)

    # 3. Feature Selection on Word TF-IDF & Word+Char TF-IDF (non-negative -> NB compatible!)
    for k in (500, 1000, 1500, 2000):
        k_eff = min(k, X_tr_w.shape[1])
        sel = SelectKBest(chi2, k=k_eff)
        Xtr_s = sel.fit_transform(X_tr_w, y_tr)
        Xva_s = sel.transform(X_va_w)
        results += evaluate_matrix("Word TF-IDF (1-2g)", f"Chi2 (k={k_eff})", Xtr_s, Xva_s, y_tr, y_va, non_negative=True)

    # Compute exact Mutual Information once using binary term presence (fast & mathematically sound)
    X_tr_w_bin = (X_tr_w > 0).astype(np.int32)
    mi_scores = mutual_info_classif(X_tr_w_bin, y_tr, discrete_features=True, random_state=SEED)
    mi_order = np.argsort(mi_scores)[::-1]
    for k in (500, 1000, 1500):
        k_eff = min(k, X_tr_w.shape[1])
        top_idx = mi_order[:k_eff]
        Xtr_s = X_tr_w[:, top_idx]
        Xva_s = X_va_w[:, top_idx]
        results += evaluate_matrix("Word TF-IDF (1-2g)", f"MutualInfo (k={k_eff})", Xtr_s, Xva_s, y_tr, y_va, non_negative=True)

    # Also Chi2 k=1500 on Word+Char TF-IDF (strong candidate for DNN!)
    chi2_wc_sel = SelectKBest(chi2, k=1500)
    X_tr_wc_chi = chi2_wc_sel.fit_transform(X_tr_wc, y_tr)
    X_va_wc_chi = chi2_wc_sel.transform(X_va_wc)
    results += evaluate_matrix("Word+Char TF-IDF", "Chi2 (k=1500)", X_tr_wc_chi, X_va_wc_chi, y_tr, y_va, non_negative=True)

    # Also BoW with Chi2 k=1500
    chi2_bow_sel = SelectKBest(chi2, k=min(1500, X_tr_bow.shape[1]))
    X_tr_bow_chi = chi2_bow_sel.fit_transform(X_tr_bow, y_tr)
    X_va_bow_chi = chi2_bow_sel.transform(X_va_bow)
    results += evaluate_matrix("BoW (1-2g)", "Chi2 (k=1500)", X_tr_bow_chi, X_va_bow_chi, y_tr, y_va, non_negative=True)

    # 4. Dimensionality Reduction via TruncatedSVD on Word TF-IDF (note: NOT non-negative!)
    svd_rows = []
    svd_max = 300
    svd_full = TruncatedSVD(n_components=svd_max, random_state=SEED)
    X_tr_svd_full = svd_full.fit_transform(X_tr_w)
    X_va_svd_full = svd_full.transform(X_va_w)
    X_te_svd_full = svd_full.transform(X_te_w)
    cum_var = np.cumsum(svd_full.explained_variance_ratio_)

    for n_comp in (50, 100, 200, 300):
        results += evaluate_matrix(
            "Word TF-IDF (1-2g)",
            f"TruncatedSVD (d={n_comp})",
            X_tr_svd_full[:, :n_comp],
            X_va_svd_full[:, :n_comp],
            y_tr,
            y_va,
            non_negative=False,
        )
        svd_rows.append(
            {
                "n_components": n_comp,
                "cumulative_explained_variance": round(float(cum_var[n_comp - 1]), 4),
            }
        )

    # Also TruncatedSVD (d=200) on Word+Char TF-IDF
    svd_wc = TruncatedSVD(n_components=200, random_state=SEED)
    X_tr_wc_svd = svd_wc.fit_transform(X_tr_wc)
    X_va_wc_svd = svd_wc.transform(X_va_wc)
    X_te_wc_svd = svd_wc.transform(X_te_wc)
    results += evaluate_matrix(
        "Word+Char TF-IDF",
        "TruncatedSVD (d=200)",
        X_tr_wc_svd,
        X_va_wc_svd,
        y_tr,
        y_va,
        non_negative=False,
    )

    # Save tables
    res_df = pd.DataFrame(results)
    res_df.to_csv(TABLES_DIR / "feature_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(svd_rows).to_csv(TABLES_DIR / "svd_explained_variance.csv", index=False, encoding="utf-8-sig")

    # Save fitted transformers + cached matrices for Phases 4-8
    joblib.dump(bow_vec, FEATURES_DIR / "bow_vectorizer.joblib")
    joblib.dump(tfidf_word_vec, FEATURES_DIR / "tfidf_word_vectorizer.joblib")
    joblib.dump(tfidf_char_vec, FEATURES_DIR / "tfidf_char_vectorizer.joblib")
    joblib.dump(chi2_wc_sel, FEATURES_DIR / "chi2_wc_1500.joblib")
    joblib.dump(svd_wc, FEATURES_DIR / "svd_wc_200.joblib")

    # Save dense Word TF-IDF top-1500 (max_features) for natural high-dim scratch DNN overfitting in Phase 8
    # (No label-supervised feature selection leak; purely train-vocab TF-IDF!)
    tfidf_dnn_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=1500,
        token_pattern=WHOLE_TOKEN_PATTERN,
    )
    X_tr_dnn = tfidf_dnn_vec.fit_transform(X_tr_txt).toarray().astype(np.float32)
    X_va_dnn = tfidf_dnn_vec.transform(X_va_txt).toarray().astype(np.float32)
    X_te_dnn = tfidf_dnn_vec.transform(X_te_txt).toarray().astype(np.float32)
    joblib.dump(tfidf_dnn_vec, FEATURES_DIR / "tfidf_dnn_1500.joblib")

    np.savez_compressed(
        FEATURES_DIR / "dnn_features.npz",
        X_train_tfidf=X_tr_dnn,
        X_val_tfidf=X_va_dnn,
        X_test_tfidf=X_te_dnn,
        X_train_svd=X_tr_wc_svd.astype(np.float32),
        X_val_svd=X_va_wc_svd.astype(np.float32),
        X_test_svd=X_te_wc_svd.astype(np.float32),
        y_train=y_tr,
        y_val=y_va,
        y_test=y_te,
    )

    # Save summary metadata
    summary = {
        "seed": SEED,
        "token_pattern": WHOLE_TOKEN_PATTERN,
        "vocab_sizes": {
            "bow": int(X_tr_bow.shape[1]),
            "word_tfidf": int(X_tr_w.shape[1]),
            "char_tfidf": int(X_tr_c.shape[1]),
            "word_plus_char_tfidf": int(X_tr_wc.shape[1]),
            "word_tfidf_gurmukhi_only": int(X_tr_g.shape[1]),
            "dnn_tfidf_max1500": int(X_tr_dnn.shape[1]),
            "dnn_svd_wc": int(X_tr_wc_svd.shape[1]),
        },
        "svd_word_tfidf_cum_var": {str(r["n_components"]): r["cumulative_explained_variance"] for r in svd_rows},
        "svd_word_char_200_cum_var": round(float(svd_wc.explained_variance_ratio_.sum()), 4),
        "pca_note": (
            "Dense PCA is omitted on raw sparse TF-IDF matrices because mean-centering destroys "
            "sparsity and increases memory cost; TruncatedSVD (LSA) is used instead."
        ),
    }
    (FEATURES_DIR / "feature_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # ---------- PLOTS ----------
    # Plot 4: TruncatedSVD Cumulative Explained Variance
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=180)
    comps = np.arange(1, svd_max + 1)
    ax.plot(comps, cum_var * 100.0, color="#2563eb", linewidth=2.2, label="Word TF-IDF (1–2g)")
    for n_comp in (50, 100, 200, 300):
        val = cum_var[n_comp - 1] * 100.0
        ax.scatter([n_comp], [val], color="#dc2626", zorder=5, s=42)
        ax.annotate(f"d={n_comp}\n({val:.1f}%)", (n_comp, val), textcoords="offset points", xytext=(-10, 10), fontsize=8.5, ha="center")
    ax.set_xlabel("Number of TruncatedSVD Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("TruncatedSVD Explained Variance Curve (Word TF-IDF on Train Set)")
    ax.set_ylim(0, max(cum_var[-1] * 100.0 * 1.22, 45))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_svd_explained_variance.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 5: Feature Representation & Reduction Comparison (Val Macro F1)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=180)

    # Left panel: Feature representations WITHOUT reduction
    base_df = res_df[res_df["reduction"] == "No reduction"].copy()
    rep_order = [
        "BoW (1-2g)",
        "Word TF-IDF (1-2g)",
        "Char TF-IDF (3-5g)",
        "Word+Char TF-IDF",
        "Word TF-IDF (Gur-only)",
    ]
    sns.barplot(
        data=base_df,
        x="representation",
        y="val_macro_f1",
        hue="model",
        order=rep_order,
        palette="Set2",
        ax=axes[0],
    )
    axes[0].set_title("Feature Representations (No Reduction)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Validation Macro F1")
    axes[0].set_ylim(0.75, 0.93)
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].legend(title="Baseline", loc="upper center", ncol=3, fontsize=8.5, frameon=True)

    # Right panel: Word TF-IDF WITH vs WITHOUT feature selection / SVD
    red_df = res_df[
        (res_df["representation"] == "Word TF-IDF (1-2g)")
        & (res_df["reduction"].isin(["No reduction", "Chi2 (k=1000)", "Chi2 (k=1500)", "MutualInfo (k=1000)", "TruncatedSVD (d=100)", "TruncatedSVD (d=200)"]))
    ].copy()
    red_order = [
        "No reduction",
        "Chi2 (k=1000)",
        "Chi2 (k=1500)",
        "MutualInfo (k=1000)",
        "TruncatedSVD (d=100)",
        "TruncatedSVD (d=200)",
    ]
    sns.barplot(
        data=red_df,
        x="reduction",
        y="val_macro_f1",
        hue="model",
        order=red_order,
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("Word TF-IDF: With vs Without Selection / SVD")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Validation Macro F1")
    axes[1].set_ylim(0.75, 0.93)
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend(title="Baseline", loc="upper center", ncol=3, fontsize=8.5, frameon=True)

    fig.suptitle("Phase 3: Feature Extraction & Dimensionality Reduction Comparison (Val Set)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_feature_extraction_comparison.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== PHASE 3 TOP RESULTS (Validation Macro F1) ===")
    print(res_df.sort_values("val_macro_f1", ascending=False).head(12).to_string(index=False))
    print("\n=== SVD EXPLAINED VARIANCE ===")
    print(pd.DataFrame(svd_rows).to_string(index=False))
    print(f"\nWord+Char SVD (200) explained variance: {summary['svd_word_char_200_cum_var']:.4f}")
    print(f"Saved DNN features to {FEATURES_DIR / 'dnn_features.npz'}")


if __name__ == "__main__":
    main()
