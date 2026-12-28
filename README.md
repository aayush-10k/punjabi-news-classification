# UCS551 Mini Project — Punjabi News Classification (Short Headlines)

End-to-end data science pipeline comparing **six traditional Machine Learning models** against a **Deep Neural Network (DNN) implemented strictly from scratch in pure NumPy** on real, ethically scraped **Punjabi (Gurmukhi)** news headlines.

- **Course:** UCS551 — Conversational AI: Accelerated Data Science
- **Assignment Spec:** [`Lab Assignment-Mini Project-UCS551.pdf`](Lab%20Assignment-Mini%20Project-UCS551.pdf)
- **Final Report (Deliverable #9):** [`report/project_report.md`](report/project_report.md)
- **Master Context & Phase Log:** [`PROJECT_PLAN.md`](PROJECT_PLAN.md)
- **Status:** **ALL PHASES (0–10) COMPLETE — ALL 9 PDF DELIVERABLES READY**

---

## Final Test-Set Highlights (`N = 489`, untouched until Phase 9)

| Rank | Model | Test Accuracy | Test Macro F1 | OvR ROC-AUC | Train Time |
|---:|---|---:|---:|---:|---:|
| 1 | **SVM** *(calibrated LinearSVC, `word_char_tfidf`)* | **`0.9100`** | **`0.9063`** | **`0.9875`** | `0.370s` |
| 2 | **Logistic Regression** *(`word_char_tfidf`)* | `0.8916` | `0.8889` | `0.9863` | `0.735s` |
| 3 | **DNN – Best configuration** *(pure NumPy, `SVD-200`)* | **`0.8834`** | **`0.8815`** | **`0.9828`** | `0.690s` |
| 4 | **Naive Bayes** *(`MultinomialNB`, `word_char_tfidf`)* | `0.8773` | `0.8748` | `0.9854` | `0.239s` |
| 5 | **K-Nearest Neighbors** *(`word_char_tfidf`)* | `0.8609` | `0.8589` | `0.9798` | `0.232s` |
| 6 | **Random Forest** *(`word_char_tfidf`)* | `0.8221` | `0.8219` | `0.9733` | `1.313s` |
| 7 | **Decision Tree** *(`bow`)* | `0.7689` | `0.7706` | `0.8575` | `0.210s` |

*(Full 13-model table including all 6 controlled DNN optimizer variants: [`results/tables/final_comparison_full.csv`](results/tables/final_comparison_full.csv).)*

---

## Repository Map (9 PDF Deliverables)

| # | PDF Deliverable | Path |
|---:|---|---|
| 1 | Raw dataset & metadata | `data/raw/` (`punjabi_news_raw.csv`, `source_metadata.json`, `annotation_guide.md`, `spot_check_100.csv`) |
| 2 | Processed dataset & splits | `data/processed/` (`punjabi_news_cleaned.csv`, `train.csv`, `val.csv`, `test.csv`, `preprocessing_stats.json`) |
| 3 | Data collection code | `scripts/collect_data.py` (+ `scripts/audit_raw_data.py`) |
| 4 | Preprocessing / EDA / Features NB | `notebooks/01_preprocessing_eda_features.ipynb` |
| 5 | Traditional ML & CV tuning NB | `notebooks/02_ml_models.ipynb` |
| 6 | Scratch NumPy DNN & Eval NB | `notebooks/03_dnn_scratch_experiments.ipynb` |
| 7 | Standalone optimization module | `src/optimizers.py` (+ `src/dnn.py`, `activations.py`, `losses.py`, `initializers.py`, `regularization.py`, `metrics.py`, `grad_check.py`) |
| 8 | Experimental results & 18 plots | `results/tables/`, `results/metrics/`, `results/models/`, `results/plots/` |
| 9 | Final project report | `report/project_report.md` |

---

## Reproduction Commands (Windows PowerShell)

```powershell
# 1. Install dependencies (pure NumPy for DNN — no TF/PyTorch/JAX!)
python -m pip install -r requirements.txt
python scripts/check_environment.py

# 2. (Optional) Re-collect raw headlines from robots.txt-allowed portals
python scripts/collect_data.py --collect --target-per-class 600
python scripts/audit_raw_data.py

# 3. Run full pipeline end-to-end
python scripts/preprocess_eda.py      # Cleaning, EDA, plots 01-03, stratified 70/15/15 splits
python scripts/extract_features.py    # BoW/TF-IDF, Chi2/MI/SVD, plots 04-05, dnn_features.npz
python scripts/train_ml_models.py     # 6 ML models + 5-fold Stratified CV tuning
python -m src.grad_check              # 9/9 float64 finite-difference gradient checks
python scripts/compare_optimizers.py  # Controlled 6-optimizer comparison, plots 06-07
python scripts/tune_dnn.py            # 24-trial Random Search + 5 sweeps, plots 08-11
python scripts/regularize_dnn.py      # L1/L2/Dropout/EarlyStopping, plots 12-13, dnn_best.npz
python scripts/evaluate_models.py     # Final test-set eval (13 models), plots 14-17, error analysis

# 4. Build single submission ZIP containing all 9 deliverables
python scripts/package_submission.py
```
