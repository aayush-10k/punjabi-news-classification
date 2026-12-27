"""Phase 4 pipeline: Traditional ML Models & 5-Fold Stratified CV Tuning (PDF Task 4).

Implements ALL 6 models (reconciling PDF p. 2 AND p. 5):
  1. K-Nearest Neighbors (KNN)
  2. Decision Tree
  3. Random Forest
  4. Naive Bayes (MultinomialNB — non-negative features ONLY!)
  5. Logistic Regression
  6. SVM (LinearSVC wrapped with CalibratedClassifierCV for OvR ROC-AUC probabilities)

Uses sklearn Pipeline + FeatureUnion inside GridSearchCV so vectorizers never leak
across CV folds. Strictly fits on train.csv, selects & logs on val.csv, and leaves
test.csv UNTOUCHED for Phase 9 final evaluation!

Outputs:
  - results/models/ml_<model_key>.joblib (6 best tuned pipelines)
  - results/tables/ml_tuning_results.csv (full grid summary across representations)
  - results/tables/ml_best_val_summary.csv (best tuned config per model on val.csv)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    SEED,
    TABLES_DIR,
    ensure_directories,
)

# Keeps whole pre-tokenized Gurmukhi + ASCII tokens intact!
WHOLE_TOKEN_PATTERN = r"[^\s]+"


def make_vectorizer(rep_key: str):
    if rep_key == "bow":
        return CountVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=WHOLE_TOKEN_PATTERN)
    if rep_key == "word_tfidf":
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            token_pattern=WHOLE_TOKEN_PATTERN,
        )
    if rep_key == "char_tfidf":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=3,
        )
    if rep_key == "word_char_tfidf":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=2,
                        token_pattern=WHOLE_TOKEN_PATTERN,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=3,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown representation: {rep_key}")


def build_model_specs():
    """Return configs for all 6 traditional ML models with CV hyperparameter grids."""
    return [
        {
            "key": "knn",
            "name": "K-Nearest Neighbors",
            "reps": ["word_tfidf", "char_tfidf", "word_char_tfidf"],
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "clf__n_neighbors": [3, 5, 7, 11],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["cosine"],
            },
        },
        {
            "key": "decision_tree",
            "name": "Decision Tree",
            "reps": ["bow", "word_tfidf", "char_tfidf"],
            "estimator": DecisionTreeClassifier(random_state=SEED),
            "param_grid": {
                "clf__max_depth": [15, 30, 50, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__criterion": ["gini", "entropy"],
            },
        },
        {
            "key": "random_forest",
            "name": "Random Forest",
            "reps": ["word_tfidf", "char_tfidf", "word_char_tfidf"],
            "estimator": RandomForestClassifier(random_state=SEED, n_jobs=-1),
            "param_grid": {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [30, None],
                "clf__min_samples_leaf": [1, 2],
            },
        },
        {
            "key": "naive_bayes",
            "name": "Naive Bayes",
            "reps": ["bow", "word_tfidf", "char_tfidf", "word_char_tfidf"],  # non-negative ONLY!
            "estimator": MultinomialNB(),
            "param_grid": {
                "clf__alpha": [0.1, 0.25, 0.5, 1.0],
                "clf__fit_prior": [True, False],
            },
        },
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "reps": ["bow", "word_tfidf", "char_tfidf", "word_char_tfidf"],
            "estimator": LogisticRegression(max_iter=1500, random_state=SEED),
            "param_grid": {
                "clf__C": [0.5, 1.0, 2.0, 5.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        {
            "key": "svm",
            "name": "SVM",
            "reps": ["bow", "word_tfidf", "char_tfidf", "word_char_tfidf"],
            "estimator": CalibratedClassifierCV(
                estimator=LinearSVC(random_state=SEED, max_iter=4000),
                cv=3,
                method="sigmoid",
            ),
            "param_grid": {
                "clf__estimator__C": [0.1, 0.3, 0.5, 1.0],
                "clf__estimator__class_weight": [None, "balanced"],
            },
        },
    ]


def main() -> None:
    ensure_directories()

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv", encoding="utf-8-sig")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv", encoding="utf-8-sig")

    X_train = train_df["clean_text"].fillna("").astype(str).values
    y_train = train_df["label_id"].values.astype(int)
    X_val = val_df["clean_text"].fillna("").astype(str).values
    y_val = val_df["label_id"].values.astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_rows = []
    best_per_model = []

    print("=== PHASE 4: 5-FOLD STRATIFIED CV TUNING (TRAIN ONLY) ===")
    for spec in build_model_specs():
        best_score = -1.0
        best_record = None
        best_estimator = None

        print(f"\n--- {spec['name']} ---")
        for rep in spec["reps"]:
            pipe = Pipeline(
                [
                    ("vec", make_vectorizer(rep)),
                    ("clf", spec["estimator"]),
                ]
            )
            grid = GridSearchCV(
                estimator=pipe,
                param_grid=spec["param_grid"],
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
                error_score="raise",
            )
            t0 = time.perf_counter()
            grid.fit(X_train, y_train)
            cv_time_s = time.perf_counter() - t0

            # Measure clean standalone refit time on best config + val inference time
            best_est = grid.best_estimator_
            t_fit0 = time.perf_counter()
            best_est.fit(X_train, y_train)
            fit_time_s = time.perf_counter() - t_fit0

            t_inf0 = time.perf_counter()
            val_preds = best_est.predict(X_val)
            val_probs = best_est.predict_proba(X_val)
            inf_time_ms = (time.perf_counter() - t_inf0) * 1000.0

            val_acc = float(accuracy_score(y_val, val_preds))
            val_p = float(precision_score(y_val, val_preds, average="macro", zero_division=0))
            val_r = float(recall_score(y_val, val_preds, average="macro", zero_division=0))
            val_f1_m = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
            val_f1_w = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))
            val_auc = float(roc_auc_score(y_val, val_probs, multi_class="ovr", average="macro"))

            cv_std = float(grid.cv_results_["std_test_score"][grid.best_index_])
            rec = {
                "model_key": spec["key"],
                "model": spec["name"],
                "representation": rep,
                "best_params": json.dumps(grid.best_params_, sort_keys=True),
                "cv_macro_f1_mean": round(float(grid.best_score_), 4),
                "cv_macro_f1_std": round(cv_std, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_precision": round(val_p, 4),
                "val_macro_recall": round(val_r, 4),
                "val_macro_f1": round(val_f1_m, 4),
                "val_weighted_f1": round(val_f1_w, 4),
                "val_ovr_roc_auc": round(val_auc, 4),
                "cv_search_time_s": round(cv_time_s, 2),
                "train_time_s": round(fit_time_s, 4),
                "val_inference_time_ms": round(inf_time_ms, 2),
            }
            all_rows.append(rec)
            print(
                f"  {rep:<16} CV_F1={rec['cv_macro_f1_mean']:.4f}±{rec['cv_macro_f1_std']:.4f} "
                f"| Val_Acc={val_acc:.4f} Val_F1={val_f1_m:.4f} AUC={val_auc:.4f} "
                f"| fit={fit_time_s:.3f}s"
            )

            # Select best representation STRICTLY by CV Macro F1 on train folds!
            if rec["cv_macro_f1_mean"] > best_score:
                best_score = rec["cv_macro_f1_mean"]
                best_record = rec
                best_estimator = best_est

        # Bonus SVD sanity check for KNN (compare sparse cosine vs SVD-200)
        if spec["key"] == "knn":
            svd_pipe = Pipeline(
                [
                    ("vec", make_vectorizer("word_char_tfidf")),
                    ("svd", TruncatedSVD(n_components=200, random_state=SEED)),
                    ("clf", KNeighborsClassifier()),
                ]
            )
            svd_grid = GridSearchCV(
                svd_pipe,
                {"clf__n_neighbors": [5, 7, 11], "clf__weights": ["distance"], "clf__metric": ["cosine"]},
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            t0 = time.perf_counter()
            svd_grid.fit(X_train, y_train)
            cv_t = time.perf_counter() - t0
            est = svd_grid.best_estimator_
            tf = time.perf_counter()
            est.fit(X_train, y_train)
            ft = time.perf_counter() - tf
            ti = time.perf_counter()
            vp = est.predict(X_val)
            vpr = est.predict_proba(X_val)
            it = (time.perf_counter() - ti) * 1000.0
            rec_svd = {
                "model_key": "knn",
                "model": "K-Nearest Neighbors",
                "representation": "word_char_svd200",
                "best_params": json.dumps(svd_grid.best_params_, sort_keys=True),
                "cv_macro_f1_mean": round(float(svd_grid.best_score_), 4),
                "cv_macro_f1_std": round(float(svd_grid.cv_results_["std_test_score"][svd_grid.best_index_]), 4),
                "val_accuracy": round(float(accuracy_score(y_val, vp)), 4),
                "val_macro_precision": round(float(precision_score(y_val, vp, average="macro", zero_division=0)), 4),
                "val_macro_recall": round(float(recall_score(y_val, vp, average="macro", zero_division=0)), 4),
                "val_macro_f1": round(float(f1_score(y_val, vp, average="macro", zero_division=0)), 4),
                "val_weighted_f1": round(float(f1_score(y_val, vp, average="weighted", zero_division=0)), 4),
                "val_ovr_roc_auc": round(float(roc_auc_score(y_val, vpr, multi_class="ovr", average="macro")), 4),
                "cv_search_time_s": round(cv_t, 2),
                "train_time_s": round(ft, 4),
                "val_inference_time_ms": round(it, 2),
            }
            all_rows.append(rec_svd)
            print(
                f"  {'word_char_svd200':<16} CV_F1={rec_svd['cv_macro_f1_mean']:.4f}±{rec_svd['cv_macro_f1_std']:.4f} "
                f"| Val_Acc={rec_svd['val_accuracy']:.4f} Val_F1={rec_svd['val_macro_f1']:.4f} AUC={rec_svd['val_ovr_roc_auc']:.4f} "
                f"| fit={ft:.3f}s"
            )
            if rec_svd["cv_macro_f1_mean"] > best_score:
                best_score = rec_svd["cv_macro_f1_mean"]
                best_record = rec_svd
                best_estimator = est

        # Save best pipeline for this model
        model_path = MODELS_DIR / f"ml_{spec['key']}.joblib"
        joblib.dump(best_estimator, model_path)
        best_per_model.append(best_record)
        print(f"  => SAVED BEST: {best_record['representation']} (CV_F1={best_record['cv_macro_f1_mean']:.4f}) -> {model_path.name}")

    all_df = pd.DataFrame(all_rows)
    best_df = pd.DataFrame(best_per_model).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)

    all_df.to_csv(TABLES_DIR / "ml_tuning_results.csv", index=False, encoding="utf-8-sig")
    best_df.to_csv(TABLES_DIR / "ml_best_val_summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== BEST TUNED ML MODELS (SELECTED BY 5-FOLD CV, SHOWN ON VAL SET) ===")
    cols = ["model", "representation", "cv_macro_f1_mean", "val_accuracy", "val_macro_f1", "val_ovr_roc_auc", "train_time_s", "val_inference_time_ms"]
    print(best_df[cols].to_string(index=False))
    print("\nSaved all 6 tuned models to results/models/ml_*.joblib")
    print("NOTE: test.csv remains completely untouched for Phase 9!")


if __name__ == "__main__":
    main()
