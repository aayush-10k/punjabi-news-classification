# PROJECT_PLAN.md — UCS551 Mini Project Master Context & Phase Tracker

> **Purpose of this file:** Single source of truth for any developer or AI agent working on this repository. Read this file **first** before writing code or modifying anything. It contains the full assignment context, chosen project rationale, hard rules, every requirement from the PDF, phased implementation plan, exact current status, traceability checklists, and a handoff log.
>
> **Last updated:** 2026-12-27  
> **Overall status:** `PROJECT 100% COMPLETE (PHASES 0–10) — All 9 PDF deliverables built, audited & packaged into UCS551_Punjabi_News_Classification_Submission.zip`

---

## 1. Assignment Overview & Context

- **Course:** UCS551 — Conversational AI: Accelerated Data Science
- **Assignment:** Lab Assignment / Mini Project — *End-to-End Data Science Pipeline using Machine Learning and Deep Neural Networks*
- **Source Specification:** `./Lab Assignment-Mini Project-UCS551.pdf` (8 pages)
- **Workspace Root:** `f:\Work\SEM5\Convo AI\Project`
- **OS / Shell Environment:** Windows (PowerShell 5.1 — do **not** assume bash utilities or `&&`/`||` chaining)
- **Core Objective:** Do not chase accuracy alone. Investigate how design choices (features, dimensionality reduction, traditional ML vs. scratch DNN, weight initialization, activation functions, optimization algorithms, hyperparameters, and regularization) affect **classification performance, convergence rate, computational efficiency, stability, and generalization capability**.

### Selected Project
- **Idea #1 (PDF p. 5 & p. 6):** **Punjabi News Classification (Short Headlines)**
- **Modality / Language:** Text classification in **Punjabi (Gurmukhi script)** — explicitly listed first in the PDF problem statement and first in Section 4 (*Recommended projects for regional language research*).
- **Why #1 was selected (over the other 17 ideas):**
  - Cleanest, real, native Gurmukhi text with **no API key bottleneck**, **no PII**, and **no manual labeling bottleneck** (editorial categories act as ground-truth labels).
  - Using **short headlines (not full articles)** keeps difficulty genuinely **moderate**: sparse 8–12 word inputs cause realistic category overlap (e.g., *Politics vs. Agriculture*, *Politics vs. Business*, *Business vs. Agriculture*, *Education vs. Politics*), realistic overfitting in high-dimensional BoW/TF-IDF space, visible optimizer/regularization curves, and rich error analysis.
  - Directly aligns with the PDF Section 4 recommendation: *3,000–5,000 Punjabi news headlines* comparing **word-level vs. character-level TF-IDF** using ML and scratch DNN models.
  - **Why #4 (IndicCMix code-mixed LID) was rejected:** Mixing Gurmukhi and Latin scripts lets models hit ~99–100% accuracy via Unicode script detection alone, making Tasks 6–9 flat and uninformative.
  - **Why #2 (`IndicVarna-100k`) was not picked as #1:** Machine-translated via Google Translate from English `dair-ai/emotion` rather than native Punjabi text.

### Decisions Status (Locked & Completed)
> **Status:** Core technical decisions were locked before Phase 1 and executed across Phases 0–10. Only author/group submission metadata remains for the user to fill in.

| Decision | Selected Choice | Alternative / Outside Benchmark | Confirmed? |
|---|---|---|---|
| **Data Source** | **Own ethical web scraping** from 6 `robots.txt`-allowed Punjabi news portals (`abp_punjabi`, `tv9_punjabi`, `punjabi_tribune`, `punjabi_jagran`, `jagbani`, `ptc_news`). Satisfies *"collect and annotate"* directly. | Optional external benchmark (`L3Cube-IndicNews` SHC Punjabi in `data/external/`) — not used as primary data. | `[x] DONE` |
| **Target Classes** | **PDF's exact 6 classes (p. 5):** `Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`. | Verified across live portals in Phase 1. | `[x] DONE` |
| **Dataset Size** | **3,260 raw / 3,257 cleaned** headlines (matches PDF p. 6 target range 3,000–5,000; fast CPU NumPy runs including SGD). | Actual per-class counts logged in `data/raw/source_metadata.json`. | `[x] DONE` |
| **Report Metadata** | Group members, roll numbers, instructor, submission date (line 7 placeholder in `report/project_report.md`). | — | `[ ] PENDING` *(user fill before submitting)* |

---

## 2. Current Project Status & Workspace Snapshot

### Current Files on Disk (All Phases 0–10 Complete)
All deliverables laid out in Section 4 exist on disk and are packaged into `UCS551_Punjabi_News_Classification_Submission.zip` (`86` files, `20.26 MB`, CRC OK, `18` PNG plots). See `README.md` for the full deliverable map and reproduction commands.

### Phase Progress Tracker
Legend: `[ ]` Not Started · `[~]` In Progress · `[x]` Completed · `[!]` Blocked / Waiting on User

| Phase | Name | PDF Mapping | Status | Completion |
|---|---|---|---|---|
| **0** | Scope Lock, Design & Environment Setup | Problem Statement | `[x]` | 100% (Python 3.9.13, `Nirmala UI` font, 12-core CPU checked, folders & config created) |
| **1** | Data Collection & Annotation | Task 1 (p. 1) | `[x]` | 100% (3,260 raw rows, 6 portals, 0 dupes/nulls/bad URLs, 100-row spot-check done) |
| **2** | EDA & Text Preprocessing | Task 2 (p. 1) | `[x]` | 100% (3,257 cleaned, `70/15/15` splits, 0 leakage, 3 PNG plots, executed notebook) |
| **3** | Feature Extraction & Dimensionality Reduction | Task 3 (p. 2) | `[x]` | 100% (5 reps, Chi2/MI/SVD, 2 plots, `dnn_features.npz`, executed NB01) |
| **4** | Traditional ML Models & Hyperparameter Tuning | Task 4 (p. 2, p. 5) | `[x]` | 100% (6 models, 5-fold CV, `ml_*.joblib`, executed NB02) |
| **5** | Scratch NumPy DNN Core & Gradient Check | Task 5 (pp. 2–3) | `[x]` | 100% (8 pure-NumPy modules, 9/9 grad checks `≤ 1.16e-8`, smoke tests OK) |
| **6** | Scratch Optimization Algorithms & Comparison | Task 6 (p. 3) | `[x]` | 100% (6 controlled runs, `.npz` saved, plots `06` & `07` verified) |
| **7** | Scratch DNN Hyperparameter Tuning | Task 7 (p. 4) | `[x]` | 100% (24-trial Random Search + 5 sweeps, plots `08`–`11` verified) |
| **8** | Regularization & Generalization Analysis | Task 8 (p. 4) | `[x]` | 100% (L1/L2/Dropout/ES + underfit/overfit, `dnn_best.npz`, plots `12`–`13`) |
| **9** | Final Test Evaluation, Plots & Error Analysis | Task 9 & Sec. 5 (pp. 4–5, 7–8) | `[x]` | 100% (13 models on `test.csv`, 18/18 plots, error/source audit, executed NB03) |
| **10** | Final Report, README & ZIP Packaging | Sec. 6 (p. 8) | `[x]` | 100% (`report/project_report.md`, `README.md`, verified `20.26 MB` ZIP) |

### Immediate Next Action (Manual User Step Only)
1. Fill in group member names, roll numbers, instructor, and submission date on line 7 of `report/project_report.md` (and optionally export to `report/project_report.pdf`).
2. Re-run `python scripts/package_submission.py` if you edit `report/project_report.md` or add a PDF export.
3. Optional: commit and push Phases 2–10 to GitHub if desired.

---

## 3. Hard Constraints & Critical Gotchas (MUST FOLLOW)

1. **Pure NumPy Only for DNN (Tasks 5–8):**  
   **STRICTLY FORBIDDEN** for the scratch DNN: `TensorFlow`, `Keras`, `PyTorch`, `JAX`, `sklearn.neural_network.MLPClassifier`, or any automatic differentiation library. All forward passes, loss computations, backward gradients, optimizers, and regularizers must be written manually in NumPy.
2. **Standalone Optimization Module (PDF p. 8 Deliverable #7):**  
   The 6 optimization algorithms must live in a dedicated Python module (`src/optimizers.py`), imported by the DNN notebook — **not** buried only inside notebook cells.
3. **Task 4 Model Reconciliation (PDF p. 2 vs. p. 5):**  
   - Page 2 requires **at least 4** algorithms: `K-Nearest Neighbors`, `Decision Tree`, `Random Forest`, `Naive Bayes`.
   - Page 5 suggested reporting table lists: `Logistic Regression`, `Decision Tree`, `Random Forest`, `SVM`.
   - **Rule:** Implement **all 6** (`KNN`, `Decision Tree`, `Random Forest`, `Naive Bayes`, `Logistic Regression`, `SVM`) so both pages are 100% satisfied.
4. **Naive Bayes + Truncated SVD Incompatibility:**  
   `MultinomialNB` requires non-negative feature matrices; `TruncatedSVD` produces negative values. Run `MultinomialNB` only on non-negative representations (`BoW`, `Word TF-IDF`, `Char TF-IDF`, `Chi-square`, `Mutual Information`). Do **not** pass SVD output directly to `MultinomialNB` (use `TruncatedSVD` with KNN, DT, RF, LR, SVM, and DNN).
5. **Zero Data Leakage:**  
   - Fit tokenizers/vectorizers, Chi-square/MI selectors, `TruncatedSVD`, scalers, and any class-imbalance resampling strictly on the **training split only**.
   - Use the **validation split** for hyperparameter tuning, feature/model comparisons, and early stopping.
   - Touch the **independent test split** **only** once in Phase 9 for final evaluation of all models.
6. **Controlled Optimizer Comparison (PDF p. 3):**  
   All 6 optimizers in Phase 6 must use the **exact same**: network architecture, **deep-copied initial weights/biases**, train/val/test partitions, and documented computational budget. Explicitly report learning rate, batch size, epochs, and total parameter updates for every optimizer.
7. **Gradient Verification Mandatory:**  
   Before trusting full training runs, run numerical finite-difference gradient checking (using `float64` on a tiny synthetic batch) verifying analytical backprop for: all 4 hidden activations, Softmax + CCE, Sigmoid + BCE, L1, L2, and multi-layer networks (max relative error `< 1e-6`).
8. **Gurmukhi Font Rendering in Matplotlib:**  
   Matplotlib's default `DejaVu Sans` renders Gurmukhi script as blank boxes (`□□□`). Configure a Gurmukhi-capable Windows font (e.g., `Nirmala UI`, `Raavi`, or `Noto Sans Gurmukhi`) whenever plotting Punjabi words/tokens, keep axis titles & class names in English, and visually inspect generated PNGs.
9. **No Fabricated Results or Placeholder Plots (PDF p. 8):**  
   Every metric, table cell, chart, and error-analysis example must be generated from real executed runs. Do **not** force the illustrative plot ordering shown in the PDF.
10. **Reproducibility:**  
    Use a single global seed (`SEED = 42`) in `src/config.py`. Log Python version, library versions, CPU model, and dataset checksums/counts.
11. **Ethical Collection & Primary-Dataset Rule (PDF Task 1):**  
    Respect `robots.txt`, rate limits, and source terms. Collect public news headlines only (zero PII / user comments / private data). **Our own scraped dataset is the primary dataset** (with documented collection & annotation procedure + manual spot-check). Do **not** substitute a pre-labeled corpus like `L3Cube-IndicNews` as the main dataset — keep external corpora strictly separate for optional benchmarking only.
12. **Note on `L3Cube-IndicNews` (Outside Benchmark Only):**  
    Verified Punjabi labels in `L3Cube-IndicNews` (`l3cube-pune/punjabi-topic-all-doc` / arXiv:2401.02254) are `Lifestyle`, `Sports`, `Education`, `Religious`, `Health`, `World`, `Transfer & Appointments`, `National`, `Crime`, `Literature`. This taxonomy differs from the PDF's 6 classes — **do not** use it as the primary class schema; document any label mismatch explicitly if used as an external benchmark (e.g., evaluating only overlapping classes like `Sports` & `Education`).
13. **Regularization Scaling Must Use `N_train`, Never Batch Size `B`:**  
    Define `N_train` as the **total training set size** and `B` as the **mini-batch size**. Average data loss/gradients over `B`, but scale L1/L2 penalties and gradients by `λ / N_train` (L2 loss `λ / (2 * N_train)`). Scaling by `λ / B` makes regularization artificially `N_train`× stronger for SGD (`B=1`) than for Batch GD (`B=N_train`), breaking Task 6 optimizer and Task 7 batch-size comparisons!
14. **Anti-Source-Bias Safeguard (Confounding Check):**  
    If one news portal supplies most headlines for one class and a different portal supplies another, models (especially **char n-grams**) can learn *publisher style* instead of *topic*. Collect every class from **at least two portals** where possible with a similar source mix across classes, strip source names and recurring site-specific prefixes/suffixes during preprocessing, and report **per-source accuracy** in Phase 9 error analysis.

---

## 4. Target Repository Layout (Maps 1-to-1 to PDF Section 6 Deliverables)

```text
f:\Work\SEM5\Convo AI\Project\
├── Lab Assignment-Mini Project-UCS551.pdf   # Original assignment spec
├── PROJECT_PLAN.md                          # Master context & live tracker (this file)
├── README.md                                # Setup, reproduction steps & summary
├── requirements.txt                         # Pinned Python dependencies
│
├── data/
│   ├── raw/                                 # [Deliverable 1] Raw dataset + source info
│   │   ├── punjabi_news_raw.csv             # Unmodified collected headlines & labels
│   │   ├── source_metadata.json             # URLs, license, timestamps, counts, SHA256
│   │   └── annotation_guide.md              # Label definitions & manual spot-check notes
│   ├── processed/                           # [Deliverable 2] Cleaned & split dataset
│   │   ├── punjabi_news_cleaned.csv         # Normalized, deduplicated, labeled dataset
│   │   ├── train.csv                        # Stratified training split
│   │   ├── val.csv                          # Stratified validation split
│   │   ├── test.csv                         # Stratified independent test split
│   │   └── preprocessing_stats.json         # Rows removed per step, vocab stats, etc.
│   ├── external/                            # Optional outside benchmark ONLY (e.g., L3Cube-IndicNews)
│   └── features/                            # Optional cached vectorizers & sparse/SVD arrays
│
├── scripts/
│   ├── collect_data.py                      # [Deliverable 3] API/download or scraping script
│   ├── check_environment.py                 # Python/libs/font/CPU verification helper
│   └── package_submission.py                # Builds clean single ZIP of all 9 deliverables
│
├── src/                                     # Reusable pure-Python/NumPy modules
│   ├── __init__.py
│   ├── config.py                            # Paths, SEED, class maps, default constants
│   ├── preprocessing.py                     # Gurmukhi normalization, tokenizer, stopwords
│   ├── initializers.py                      # Random, Xavier (Glorot), He initialization
│   ├── activations.py                       # Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax (+ grads)
│   ├── losses.py                            # Binary & Categorical Cross-Entropy (+ grads)
│   ├── regularization.py                    # L1, L2, Inverted Dropout, Early Stopping
│   ├── optimizers.py                        # [Deliverable 7] Batch GD, SGD, Mini-Batch GD,
│   │                                        #                 Momentum, RMSProp, Adam
│   ├── dnn.py                               # Configurable NumPy DNN class + train loop
│   ├── grad_check.py                        # Numerical finite-difference gradient checker
│   └── metrics.py                           # Accuracy, P/R/F1, CM, OvR ROC-AUC, timing
│
├── notebooks/
│   ├── 01_preprocessing_eda_features.ipynb  # [Deliverable 4] Cleaning, EDA, BoW/TF-IDF, FS/SVD
│   ├── 02_ml_models.ipynb                   # [Deliverable 5] 6 ML models + CV tuning
│   └── 03_dnn_scratch_experiments.ipynb     # [Deliverable 6] DNN, optimizers, tuning, reg,
│                                            #                 final comparison & error analysis
│
├── results/                                 # [Deliverable 8] Tables, metrics & plots
│   ├── tables/                              # CSV/Markdown result tables
│   ├── metrics/                             # JSON histories (loss/acc curves per run)
│   ├── models/                              # Saved ML pickles + best DNN NumPy `.npz` weights
│   └── plots/                               # High-DPI PNGs for all mandatory & extra plots
│
└── report/                                  # [Deliverable 9] Final project report
    ├── project_report.md                    # Complete written report (embedded plots)
    └── project_report.pdf                   # Optional rendered PDF/DOCX export for submission
```

---

## 5. Detailed Phase-by-Phase Execution Plan

---

### Phase 0 — Scope Lock, Design & Environment Setup
- **Status:** `[x] Completed`
- **PDF Mapping:** Problem Statement (p. 1)
- **Tasks:**
  - [x] Read all 8 pages of `Lab Assignment-Mini Project-UCS551.pdf`.
  - [x] Audit all 18 suggested project ideas and select **#1 Punjabi News Classification (Short Headlines)**.
  - [x] Confirm full coverage of Tasks 1–9, Section 5 mandatory plots, and Section 6 deliverables.
  - [x] Create `PROJECT_PLAN.md`.
  - [x] Confirm final target Punjabi news portals & dataset size (3k–5k) — aligned to **own scrape + PDF's 6 classes** (`Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`), 3,260 raw rows collected.
  - [x] Check Python version, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyter`, `beautifulsoup4`/`requests`, `lxml`, `joblib`, and `nbconvert` (all installed).
  - [x] Verify available Gurmukhi fonts on Windows for Matplotlib rendering (`Nirmala UI` found).
  - [x] Record CPU model/RAM/OS for computational efficiency reporting (`Windows-10-10.0.26300-SP0`, 12-core Intel CPU, Python `3.9.13`).
  - [x] Create full folder layout (Section 4), `requirements.txt`, `src/__init__.py`, and `src/config.py`.
- **Exit Criteria:** All folders exist, dependencies install cleanly (note: no TF/PyTorch/JAX needed), font test renders Punjabi script without `□`, decisions logged in Section 1 & Section 10.

---

### Phase 1 — Data Collection & Annotation (PDF Task 1)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 1 (p. 1), Deliverable 1 (`data/raw/`), Deliverable 3 (`scripts/collect_data.py`)
- **Tasks:**
  - [x] Define clear problem statement, business/NLP objectives (automated regional news categorization & conversational triage), and success criteria.
  - [x] Check `robots.txt` and headline archive depth across regional Punjabi news portals for all 6 PDF classes (`abp_punjabi`, `tv9_punjabi`, `punjabi_tribune`, `punjabi_jagran`, `jagbani`, `ptc_news` allowed; `news18_punjabi` skipped on 403).
  - [x] **Anti-source-bias rule:** Collected every class from **at least two portals** (`source × class` cross-tab logged in `source_metadata.json`; note `Politics` skew of `98.3%` `abp_punjabi` / `96.5%` `video` explicitly flagged for Phase 2 & 9).
  - [x] Write reproducible `scripts/collect_data.py` with polite 1–2s rate limiting, `robots.txt` checks, strict URL whitelisting, clean headline extraction (no badge leak), and `content_type` tracking.
  - [x] Save unmodified raw data to `data/raw/punjabi_news_raw.csv` (`3,260` rows; `id`, `headline`, `label`, `content_type`, `raw_section`, `source`, `url`, `collected_at`).
  - [x] Write `data/raw/source_metadata.json` (source URLs, `robots.txt` check log, collection window, raw/class/source/`content_type` counts, cross-tab, SHA-256 hash).
  - [x] Write `data/raw/annotation_guide.md` and complete manual 100-headline spot-check (`data/raw/spot_check_100.csv`: `93` yes, `5` borderline, `2` no → `93%` strict / `98%` broad agreement).
  - [ ] *(Optional outside benchmark only)* Download `L3Cube-IndicNews` SHC Punjabi into `data/external/` strictly for optional external benchmarking on overlapping classes (`Sports`, `Education`, etc.) — **never** merge it into `data/raw/punjabi_news_raw.csv` or claim it as primary collected data.
  - [x] Verify ethical/privacy compliance: zero PII, public news headlines only, source attribution and rate-limiting documented.
- **Exit Criteria:** `scripts/collect_data.py` runs cleanly and produces `data/raw/punjabi_news_raw.csv`, `source_metadata.json`, and `annotation_guide.md`; spot-check findings documented.

---

### Phase 2 — Exploratory Data Analysis & Preprocessing (PDF Task 2)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 2 (p. 1), Deliverable 2 (`data/processed/`), Deliverable 4 (`notebooks/01_preprocessing_eda_features.ipynb`), Plot: **Class distribution**
- **Tasks:**
  - [x] Implement reusable text utilities in `src/preprocessing.py`: Unicode NFC normalization, ZWSP-to-space / ZWJ-ZWNJ-BOM-HTML-URL-email cleanup, Jagbani social-share suffix removal, pipe-delimited video metadata & publisher stripping (`ABP Sanjha`, `TV9`/`ਭਾਰਤਵਰਸ਼`, etc.), section-prefix stripping, danda/punct/digit cleanup, Gurmukhi (+ code-mixed English) tokenization, deduplicated Punjabi + ordinal suffix + minimal English stopword list (`255` unique stopwords: `206` Punjabi + `49` English).
  - [x] Perform data quality audit (logged to `data/processed/preprocessing_stats.json`): `0` nulls, `0` conflicts, `3` normalized dupes removed, `0` publisher remnants (`abp`/`sanjha`/`tv9`/`facebook`/`tumblr`).
  - [x] Analyze class distribution & statistical properties (`source × class` cross-tab, `content_type` breakdown, raw vs cleaned lengths, vocab size `7,490` all / `6,219` Gurmukhi-only, `12.58%` English token share, top 10 tokens/class).
  - [x] **Class imbalance analysis:** ratio `1.74` (mild); keep natural stratified splits and report Macro F1 alongside Accuracy.
  - [x] Generate & visually inspect EDA plots (`results/plots/01_class_distribution.png`, `02_headline_length_distribution.png`, `03_top_tokens_per_class.png` rendered with `Nirmala UI` Gurmukhi font — zero tofu boxes!).
  - [x] Perform **stratified** `70/15/15` split (`train`: 2,279, `val`: 489, `test`: 489; `SEED=42`; verified `0` overlap across splits).
  - [x] Save `punjabi_news_cleaned.csv`, `train.csv`, `val.csv`, `test.csv`, `preprocessing_stats.json`, `results/tables/eda_source_x_class.csv`, and executed `notebooks/01_preprocessing_eda_features.ipynb` (Part 1).
- **Exit Criteria:** Notebook `01_preprocessing_eda_features.ipynb` executes cleanly (Part 1: EDA & Preprocessing); zero nulls/dupes/cross-split leakage; Gurmukhi plot text renders cleanly.

---

### Phase 3 — Feature Extraction & Dimensionality Reduction (PDF Task 3)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 3 (p. 2), Sec. 4 recommendation (word vs. char TF-IDF, p. 6), Deliverable 4 (`01_preprocessing_eda_features.ipynb`)
- **Tasks:**
  - [x] Fit feature extractors **on `train.csv` ONLY** (`scripts/extract_features.py`), using `token_pattern=r"[^\s]+"` so Gurmukhi combining vowel marks stay intact (verified whole token `'ਜਨਵਰੀ'`): BoW (`4,481`), Word TF-IDF (`4,481`), Char n-gram TF-IDF (`17,455`), Word+Char TF-IDF (`21,936`), and Gurmukhi-only Word TF-IDF ablation (`3,843`, using `.fillna("")`).
  - [x] Implement & compare **Chi-square** (`k=500, 1000, 1500, 2000`), **Mutual Information** (exact discrete MI on binary term presence, `k=500, 1000, 1500`), and **Truncated SVD** (`d=50, 100, 200, 300`; cum. variance `14.05% → 44.19%`; Word+Char `d=200` `37.27%`). Documented why dense PCA is omitted on raw sparse matrices.
  - [x] Compare **with vs. without** reduction on `val.csv` using `LogisticRegression`, `LinearSVC`, and `MultinomialNB` (non-negative only!). Best: **`Char TF-IDF (3-5g)` + `LinearSVC` = `0.8834` Acc / `0.8768` Macro F1**.
  - [x] Save `results/tables/feature_comparison.csv`, `svd_explained_variance.csv`, `04_svd_explained_variance.png`, and `05_feature_extraction_comparison.png` (visually verified).
  - [x] Save cached transformers (`data/features/*.joblib`) and `data/features/dnn_features.npz` (`1,500`-dim Word TF-IDF + `200`-dim Word+Char SVD) for Phases 4–8.
  - [x] Append and execute Phase 3 section in `notebooks/01_preprocessing_eda_features.ipynb` (all 15 cells clean).
- **Exit Criteria:** All 3 representations + Chi2 + MI + Truncated SVD compared with & without reduction on validation set; no leakage; saved artifacts ready for Phase 4 & Phase 5.

---

### Phase 4 — Traditional Machine Learning Models & Tuning (PDF Task 4)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 4 (p. 2), Task 9 Table (p. 5), Deliverable 5 (`notebooks/02_ml_models.ipynb`)
- **Tasks:**
  - [x] Implemented & tuned **all 6** traditional ML classifiers in `scripts/train_ml_models.py` (`KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MultinomialNB` non-negative only, `LogisticRegression`, `CalibratedClassifierCV(LinearSVC)` for OvR ROC-AUC probabilities).
  - [x] Used `sklearn.pipeline.Pipeline` + `FeatureUnion` inside `GridSearchCV` (`StratifiedKFold(5)`, scoring=`f1_macro`, `train.csv` only — zero leakage across CV folds; `test.csv` untouched!).
  - [x] Compared across BoW, Word TF-IDF, Char TF-IDF, Word+Char TF-IDF (+ KNN `TruncatedSVD` ablation): `word_char_tfidf` won 5/6 models (`bow` won DT). Top CV: **LogReg `0.8953 ± 0.0074`**, **SVM `0.8949 ± 0.0060`**, **MultinomialNB `0.8797 ± 0.0075`** (Val winner: **NB `0.8853` Macro F1 / `0.9854` AUC** in `0.239s`).
  - [x] Saved all 6 pipelines to `results/models/ml_*.joblib`, full summary to `results/tables/ml_tuning_results.csv` & `ml_best_val_summary.csv`, plot `ml_cv_vs_val_comparison.png`, and executed `notebooks/02_ml_models.ipynb` cleanly.
- **Exit Criteria:** `02_ml_models.ipynb` runs top-to-bottom cleanly; all 6 tuned models saved with CV tables and timing recorded; zero leakage verified.

---

### Phase 5 — Scratch NumPy DNN Core & Gradient Verification (PDF Task 5)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 5 (pp. 2–3), Deliverable 6 (`03_dnn_scratch_experiments.ipynb` — created in Phases 6–9), Deliverable 7 (`src/optimizers.py`)
- **Required Components Checklist (Every single row of PDF pp. 2–3 table):**
  - [x] `src/initializers.py` — `random`, `xavier` (Glorot normal), `he` (Kaiming normal), zero biases.
  - [x] `src/activations.py` — `sigmoid`, `tanh`, `relu`, `leaky_relu` (+ derivatives), `sigmoid` & numerically stable `softmax` outputs.
  - [x] `src/losses.py` — `binary_cross_entropy`, `categorical_cross_entropy` (`eps=1e-12`), combined output gradients averaged over batch size `B`.
  - [x] `src/regularization.py` — L1, L2 (scaled by **`N_train`**, never `B`!), inverted dropout (train-only mask), `EarlyStopping` (restores best weights).
  - [x] `src/optimizers.py` — Standalone Deliverable #7 implementing all 6 optimizers: `BatchGD`, `SGD`, `MiniBatchGD`, `MomentumGD`, `RMSProp`, `Adam`.
  - [x] `src/dnn.py` — Configurable pure-NumPy `ScratchDNN` (`hidden_dims`, forward/backprop, mini-batch shuffling, `get_params_copy`/`set_params`, `predict_proba`/`predict`, history tracking, `save_weights`/`load_weights`, pure-NumPy macro F1).
  - [x] `src/metrics.py` — Shared evaluation helper for Phase 9 (Accuracy, Macro/Weighted P/R/F1, OvR ROC-AUC, confusion matrix).
  - [x] `src/grad_check.py` — **9/9 finite-difference checks passed in `float64`** (`max_rel_err` `5.05e-10` to `1.16e-08`, tolerance `1.0e-06`), including `N_train=50 != B=5` L1/L2 scaling and fixed-mask inverted dropout. Smoke test verified all 6 optimizers, update counts, weight save/load, and `EarlyStopping`.
- **Exit Criteria:** Gradient checks pass (`< 1e-6`) for every activation/loss/layer combo; smoke test overfits a tiny synthetic dataset to confirm learning works; **zero** DL frameworks imported anywhere.

---

### Phase 6 — Scratch Optimization Algorithms & Controlled Comparison (PDF Task 6)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 6 (p. 3), Sec. 5 Mandatory Optimizer Plot (p. 7), Deliverable 7 (`src/optimizers.py`)
- **Tasks:**
  - [x] Standalone `src/optimizers.py` verified for all 6 optimizers (`BatchGD`, `SGD`, `MiniBatchGD`, `MomentumGD`, `RMSProp`, `Adam`).
  - [x] Ran strictly controlled comparison in `scripts/compare_optimizers.py` (`200→128→64→6`, ReLU, He init, identical deep-copied initial weights, identical splits, `60` epochs, Word+Char SVD-200; `test.csv` untouched).
  - [x] Logged all 6 PDF comparison criteria to `results/tables/optimizer_comparison.csv` & `results/metrics/phase6_optimizer_histories.json`, and saved all 6 `.npz` weights (`results/models/dnn_opt_*.npz`).
  - [x] Generated & visually verified `06_optimizer_comparison_mandatory.png` (Mini-Batch GD vs Momentum vs Adam) and `07_optimizer_comparison_all6.png` (all 6 optimizers).
- **Exit Criteria:** `src/optimizers.py` cleanly unit-tested and standalone; all 6 optimizer runs completed with identical initial weights & splits; both plots and metrics table generated.

---

### Phase 7 — Scratch DNN Hyperparameter Tuning (PDF Task 7)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 7 (p. 4), Sec. 5 Activation Plot (p. 7), Sec. 5 LR & Batch Size Plots (p. 8)
- **Tasks:**
  - [x] Implemented custom pure-NumPy Random Search (`24` trials, `SEED=42`) in `scripts/tune_dnn.py` spanning all **9** PDF p. 4 hyperparameters (`layers`, `neurons`, `lr`, `batch_size`, `epochs`, `activation`, `init`, `optimizer`, `beta`). Best trial: **T08** `[32, 32, 32, 32]`, `tanh`, `he`, `momentum (lr=0.1, β=0.8)`, `B=32` → **`0.8712` Val Acc / `0.8626` Val Macro F1**.
  - [x] Completed all controlled 1-factor sweeps: Activation (`Sigmoid 0.8576` best val F1 / `0.3896` loss), Learning Rate (`lr=0.0001` lowest loss `0.3958`; `lr=0.1` oscillates), Batch Size (`B=128` 2.1× faster than `B=16`), Weight Init (`Random N(0,0.01)` collapsed to `0.1238` vs `He 0.8637` / `Xavier 0.8635`), Momentum `β` (`β=0.8` lowest loss `0.3846`).
  - [x] Saved `dnn_hyperparam_search.csv`, `dnn_controlled_sweeps.csv`, `phase7_best_config.json`, and visually verified `08_activation_comparison.png`, `09_learning_rate_comparison.png`, `10_batch_size_comparison.png`, and `11_init_comparison.png`.
- **Exit Criteria:** Full search log saved; all 9 PDF hyperparameter dimensions explored; activation, LR, and batch-size plots generated from actual runs.

---

### Phase 8 — Regularization & Generalization Analysis (PDF Task 8)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 8 (p. 4), Sec. 5 Overfitting Analysis Plot (p. 7), Sec. 5 Regularization Comparison Plot (p. 8)
- **Tasks:**
  - [x] Verified scratch L1, L2 (`N_train`-scaled), inverted dropout, and early stopping in `src/regularization.py` + `src/grad_check.py`.
  - [x] Ran controlled TF-IDF-1500 experiments in `scripts/regularize_dnn.py`: Underfit `[16]` (`va_F1=0.7561`), Unregularized `None` (`tr_L=0.0033`, `va_L=0.9724`, gap `+0.9691`, `va_F1=0.8207`), L1 (`λ=0.05`: **`65.9%` sparsity**, `va_L=0.7979`; `λ=0.1`: `69.1%`), L2 (`λ=2.0`: `va_L=0.6047`, −38%!), Inverted Dropout (`p=0.3`: `va_F1=0.8296`), Early Stopping (`va_L=0.4241`, **`va_F1=0.8493`**, 4.7× faster), Combined TF-IDF (`va_L=0.4308`, `va_F1=0.8430`).
  - [x] Selected & saved overall best validation DNN to `results/models/dnn_best.npz` (**`SVD-200 [32,32,32,32] Tanh + L2(0.5) + Dropout(0.2) + ES`**, **`0.8576` Val Macro F1**, `0.4088` val loss, `0.69s`!) + `phase8_best_dnn_config.json`.
  - [x] Saved `regularization_comparison.csv` and visually verified `12_overfitting_analysis.png` & `13_regularization_comparison.png`.
- **Exit Criteria:** All 4 regularizers implemented from scratch, gradient-checked, compared cleanly; overfitting & regularization plots generated.

---

### Phase 9 — Final Evaluation, Mandatory Visualizations & Error Analysis (PDF Task 9 + Sec. 5)
- **Status:** `[x] Completed`
- **PDF Mapping:** Task 9 (pp. 4–5), Sec. 5 (pp. 7–8), Deliverable 6 (`03_dnn_scratch_experiments.ipynb`), Deliverable 8 (`results/`)
- **Tasks:**
  - [x] Evaluated **all 13 models** on the exact same untouched `test.csv` (`N=489`) in `scripts/evaluate_models.py`: 6 ML + 6 DNN optimizers + `DNN – Best configuration`.
  - [x] Computed all required metrics: Accuracy, Macro/Weighted P/R/F1, Confusion Matrices, Multi-class OvR ROC-AUC (Macro & Weighted), Train Time (s), Inference Time (ms & ms/1k).
  - [x] Saved `final_comparison_pdf_format.csv`, `final_comparison_full.csv`, `per_source_accuracy.csv`, `per_content_type_accuracy.csv`, and `error_analysis_samples.csv` (verified zero NaNs & exact error-count cross-checks: SVM `44` errs = `0.9100`, DNN `57` errs = `0.8834`).
  - [x] Generated & visually verified `14_ml_vs_dnn_performance.png`, `15_confusion_matrices.png`, `16_training_time_comparison.png`, and `17_roc_curves_best_models.png`.
  - [x] Completed anti-source-bias audit (`abp_punjabi`: `0.9218`/`0.8980`, `tv9_punjabi`: `0.8994`/`0.8876`, `ptc_news`: `2/2` both!) and error complementarity analysis (`31` both wrong, `26` SVM-only right, `13` DNN-only right).
  - [x] Built & executed `notebooks/03_dnn_scratch_experiments.ipynb` (all 7/7 code cells, `0` errors, `0` missing IDs, `0` NaN displays).
- **Exit Criteria:** All tables & plots generated from real test-set predictions; error analysis grounded in real misclassified examples; visual checklist (Section 6) 100% checked.

---

### Phase 10 — Final Report, README & Submission ZIP Packaging (PDF Sec. 6)
- **Status:** `[x] Completed`
- **PDF Mapping:** Sec. 6 Submission Requirements (p. 8), Deliverable 9 (`report/`)
- **Tasks:**
  - [x] Wrote complete `report/project_report.md` (12 sections: Abstract, Problem Statement, Data/Ethics/Spot-Check, EDA/Preprocessing, Features/Dim Reduction, 6 ML Models, Scratch DNN Math & 9/9 Gradient Checks, 6 Optimizers, Hyperparameter Sweeps, Regularization/Overfitting, Final 13-Model Test Table + Anti-Source-Bias Audit + Real Gurmukhi Error Analysis with English glosses, Limitations/Future Work/Conclusion, References) with **all 18/18 embedded plot links verified (`0` broken)**.
  - [x] Finalized `README.md` with exact PowerShell reproduction commands, 9-deliverable map, and summary table.
  - [x] Built & ran `scripts/package_submission.py` → `UCS551_Punjabi_News_Classification_Submission.zip` (`86` files, `20.26 MB`, **CRC OK, `21/21` required deliverable checks PASSED**).
  - [ ] *(User step before submitting)* Fill in group member names, roll numbers, instructor, and submission date on the header line of `report/project_report.md` (and optionally export to PDF).
- **Exit Criteria:** Single validated ZIP exists, extracts cleanly, contains all 9 PDF deliverables, and README matches actual files/commands.

---

## 6. Complete Visualization Checklist (PDF Section 5, pp. 7–8)

| # | Visualization | PDF Status | Planned Filename (`results/plots/`) | Phase | Done? |
|---|---|---|---|---|---|
| 1 | **Optimizer comparison** (Mini-batch GD, Momentum, Adam) | **Mandatory (p. 7)** | `06_optimizer_comparison_mandatory.png` | 6 | `[x]` |
| 2 | **Overfitting analysis** (Training loss vs. Validation loss) | **Mandatory (p. 7)** | `12_overfitting_analysis.png` | 8 | `[x]` |
| 3 | **Activation function comparison** (Sigmoid, Tanh, ReLU, Leaky ReLU) | **Mandatory (p. 7)** | `08_activation_comparison.png` | 7 | `[x]` |
| 4 | **ML vs. DNN performance** (Accuracy & Macro F1) | **Mandatory (p. 7)** | `14_ml_vs_dnn_performance.png` | 9 | `[x]` |
| 5 | Learning rate comparison (`0.1, 0.01, 0.001, 0.0001`) | Additional (p. 8) | `09_learning_rate_comparison.png` | 7 | `[x]` |
| 6 | Batch size comparison (`16, 32, 64, 128`) | Additional (p. 8) | `10_batch_size_comparison.png` | 7 | `[x]` |
| 7 | Confusion matrices (best ML & best DNN) | Additional (p. 8) | `15_confusion_matrices.png` | 9 | `[x]` |
| 8 | Class distribution (raw, cleaned, splits) | Additional (p. 8) | `01_class_distribution.png` | 2 | `[x]` |
| 9 | Regularization comparison (None, L1, L2, Dropout, ES, Combined) | Additional (p. 8) | `13_regularization_comparison.png` | 8 | `[x]` |
| 10 | Training time comparison (ML + DNN optimizers) | Additional (p. 8) | `16_training_time_comparison.png` | 9 | `[x]` |
| 11 | All 6 optimizers comparison (Task 6 full curve) | Supplementary | `07_optimizer_comparison_all6.png` | 6 | `[x]` |
| 12 | Headline length distribution & top tokens per class | Supplementary | `02_headline_length_distribution.png`, `03_top_tokens_per_class.png` | 2 | `[x]` |
| 13 | SVD explained variance & feature representation comparison | Supplementary | `04_svd_explained_variance.png`, `05_feature_extraction_comparison.png` | 3 | `[x]` |
| 14 | Weight initialization comparison (Random, Xavier, He) | Supplementary | `11_init_comparison.png` | 7 | `[x]` |
| 15 | Multi-class OvR ROC curves (best ML & best DNN) | Supplementary | `17_roc_curves_best_models.png` | 9 | `[x]` |

---

## 7. Submission ZIP Deliverables Checklist (PDF Section 6, p. 8)

| # | PDF Deliverable | Description | Repo Path | Ready? |
|---|---|---|---|---|
| 1 | Raw dataset | Original collected data with source info | `data/raw/` | `[x]` |
| 2 | Processed dataset | Cleaned and annotated dataset (+ splits) | `data/processed/` | `[x]` |
| 3 | Data collection code | Scripts for API access or web scraping | `scripts/collect_data.py` | `[x]` |
| 4 | Preprocessing notebook | Data cleaning, EDA, feature extraction | `notebooks/01_preprocessing_eda_features.ipynb` | `[x]` |
| 5 | ML notebook | ML implementation & hyperparameter tuning | `notebooks/02_ml_models.ipynb` | `[x]` |
| 6 | DNN notebook | Complete scratch neural network & experiments | `notebooks/03_dnn_scratch_experiments.ipynb` | `[x]` |
| 7 | Optimization module | Scratch implementation of optimization algorithms | `src/optimizers.py` (+ `src/` helpers) | `[x]` |
| 8 | Experimental results | Tables, graphs and comparative analysis | `results/` | `[x]` |
| 9 | Project report | Methodology, experiments, observations, conclusions | `report/project_report.md` (and PDF) | `[x]` |

---

## 8. Final Reporting Table Schema (PDF p. 5 + Full Task 9 Metrics)

Measured on untouched independent `test.csv` (`N = 489` headlines, verified in `results/tables/final_comparison_full.csv`):

| Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | OvR ROC-AUC | Train Time (s) | Inference Time (ms) |
|---|---|---|---|---|---|---|---|---|
| K-Nearest Neighbors | `0.8609` | `0.8660` | `0.8549` | `0.8589` | `0.8610` | `0.9798` | `0.232` | `63.64` |
| Decision Tree | `0.7689` | `0.7894` | `0.7617` | `0.7706` | `0.7723` | `0.8575` | `0.210` | `5.49` |
| Random Forest | `0.8221` | `0.8541` | `0.8100` | `0.8219` | `0.8248` | `0.9733` | `1.313` | `93.65` |
| Naive Bayes (`MultinomialNB`) | `0.8773` | `0.8777` | `0.8736` | `0.8748` | `0.8768` | `0.9854` | `0.239` | `30.34` |
| Logistic Regression | `0.8916` | `0.8954` | `0.8850` | `0.8889` | `0.8919` | `0.9863` | `0.735` | `29.35` |
| **SVM** *(calibrated LinearSVC)* | **`0.9100`** | **`0.9141`** | **`0.9018`** | **`0.9063`** | **`0.9096`** | **`0.9875`** | `0.370` | `32.10` |
| DNN – Batch GD | `0.4151` | `0.3889` | `0.3836` | `0.3541` | `0.3809` | `0.7478` | `1.335` | `0.87` |
| DNN – SGD | `0.8834` | `0.8850` | `0.8768` | `0.8802` | `0.8837` | `0.9828` | `22.738` | `0.64` |
| DNN – Mini-Batch GD | `0.8773` | `0.8824` | `0.8667` | `0.8724` | `0.8774` | `0.9832` | `1.567` | `0.62` |
| DNN – Momentum | `0.8814` | `0.8776` | `0.8751` | `0.8761` | `0.8808` | `0.9836` | `1.660` | `0.73` |
| DNN – RMSProp | `0.8609` | `0.8625` | `0.8584` | `0.8600` | `0.8609` | `0.9794` | `1.922` | `0.75` |
| DNN – Adam | `0.8671` | `0.8728` | `0.8641` | `0.8677` | `0.8673` | `0.9788` | `2.557` | `0.66` |
| **DNN – Best configuration** | **`0.8834`** | **`0.8892`** | **`0.8767`** | **`0.8815`** | **`0.8839`** | **`0.9828`** | `0.690` | `0.81` |

---

## 9. Math Quick-Reference for Scratch NumPy DNN (`src/`)

- **Symbol Definitions (CRITICAL — do NOT conflate `B` and `N_train`):**
  - `B` = current mini-batch size (`1` for SGD, `k` for Mini-Batch GD, `N_train` for Batch GD)
  - `N_train` = total number of samples in `train.csv` (fixed constant for L1/L2 regularization scaling)
  - `D` = input feature dimension
- **Shapes (row-major batch convention):** `X: (B, D)`, `W_l: (d_{l-1}, d_l)`, `b_l: (1, d_l)`, `Z_l = A_{l-1} @ W_l + b_l`, `A_l = g_l(Z_l)`.
- **Initializations:**
  - Random: `N(0, scale)` (small, e.g., `0.01`)
  - Xavier (Glorot normal): `N(0, sqrt(2 / (fan_in + fan_out)))`
  - He (Kaiming normal): `N(0, sqrt(2 / fan_in))`
- **Activations & Derivatives:**
  - Sigmoid: `σ(z) = 1 / (1 + e^-z)`, `σ'(z) = σ(z)(1 - σ(z))` (clip `z` to `[-500, 500]`)
  - Tanh: `tanh'(z) = 1 - tanh²(z)`
  - ReLU: `max(0, z)`, derivative `1[z > 0]`
  - Leaky ReLU: `z` if `z > 0` else `αz`, derivative `1` if `z > 0` else `α`
  - Softmax: `e^(z - max(z)) / Σ e^(z - max(z))` (row-wise stability)
- **Combined Output Gradients (averaged over mini-batch size `B`):**
  - Softmax + Categorical CE: `dZ_L = (Y_hat - Y_onehot) / B`
  - Sigmoid + Binary CE: `dZ_L = (Y_hat - Y) / B`
- **Hidden Layer Backprop:**
  - `dW_l = A_{l-1}^T @ dZ_l` (+ reg gradient)
  - `db_l = Σ_rows dZ_l` (keepdims `shape=(1, d_l)`)
  - `dA_{l-1} = dZ_l @ W_l^T`
  - If inverted dropout applied at layer `l-1`: `dA_{l-1} = (dA_{l-1} * mask_{l-1}) / (1 - p)`
  - `dZ_{l-1} = dA_{l-1} * g'_{l-1}(Z_{l-1})`
- **Regularization Terms (do NOT regularize biases `b_l`; scale by `N_train`, NOT `B`!):**
  - L1: loss `+ (λ / N_train) * Σ|W|`, grad `+ (λ / N_train) * sign(W)`
  - L2: loss `+ (λ / (2 * N_train)) * ΣW²`, grad `+ (λ / N_train) * W`
  - Inverted Dropout: train `A *= (rand > p) / (1 - p)`; eval/test identity (no scaling needed!).
  - *Why `N_train`?* The unbiased mini-batch objective is `(1/B) Σ_{i∈B} L_i + R(W)/N_train`. Using `B` instead of `N_train` makes the same `λ` regularize `N_train`× harder at `B=1` than at full batch, skewing optimizer & batch-size comparisons. In `grad_check.py`, pass the exact `n_train` used in the loss.
- **Optimizer Update Equations (step `t` starts at 1 for Adam):**
  - GD / SGD / Mini-Batch GD: `θ ← θ - η * g`
  - Momentum: `v ← β v + (1 - β) g` (or `v ← β v + g`), `θ ← θ - η * v` *(state choice clearly!)*
  - RMSProp: `s ← ρ s + (1 - ρ) g²`, `θ ← θ - η * g / (√s + ε)`
  - Adam: `m ← β₁ m + (1 - β₁) g`, `v ← β₂ v + (1 - β₂) g²`, `m̂ = m / (1 - β₁^t)`, `v̂ = v / (1 - β₂^t)`, `θ ← θ - η * m̂ / (√v̂ + ε)`

---

## 10. Handoff Protocol & Progress Log (Append-Only)

> **Instructions for every AI agent updating this project:**
> 1. Read Sections 1–3 before making changes.
> 2. Never skip updating the **Phase Progress Tracker** (Section 2), checklists (Sections 5–7), and the log below whenever you complete a phase, change a design decision, or hit a blocker.
> 3. Log exact file paths, dataset counts, winning hyperparameters, seed, and verified metrics — never leave ambiguous "done" notes.

### Progress Log
- **2026-12-23 | Phase 0 (Planning)** — Read full 8-page `Lab Assignment-Mini Project-UCS551.pdf`. Audited all 18 suggested project ideas against verified open datasets and PDF Tasks 1–9. Selected **#1 Punjabi News Classification (Short Headlines)** (retracted earlier #4 `IndicCMix` idea due to Unicode script leakage making Tasks 6–9 trivial). Identified 5 key traps (p. 2 vs. p. 5 ML models, NB vs. SVD non-negativity, standalone `src/optimizers.py`, Gurmukhi matplotlib font, CPU speed & reproducible data-collection script). Created `PROJECT_PLAN.md`. **Blocker / Next:** Awaiting user confirmation on data source (open corpus vs. live scraping/RSS), class count (6 vs. 10), and sample size (3k–5k).
- **2026-12-24 | Phase 0 (Plan Review Fixes)** — Applied 3 review fixes to `PROJECT_PLAN.md`: (1) Switched primary data source to **own ethical web scraping / RSS collection** (directly fulfilling *"collect and annotate"*); moved `L3Cube-IndicNews` strictly to optional outside benchmark (`data/external/`). (2) Aligned target classes to **PDF p. 5's exact 6 classes** (`Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`), pending Phase 1 check of headline availability per section across portals. (3) Separated `B` (mini-batch size, used to average data loss/gradients) from `N_train` (total training set size, used to scale L1/L2 penalties & gradients `λ / N_train`) so regularization strength remains invariant across optimizers and batch-size sweeps. **Next:** Confirm target Punjabi news portals/size and begin Phase 0 env check + Phase 1.
- **2026-12-26 | Phase 1 Complete (v2 Clean Multi-Portal Scrape + Audit + Spot-Check)** — Audited v1 (1,804 rows) and caught 5 bugs (ABP `story-labels` badge leakage, `jagbani` sidebar noise, Telegram promo link, single-portal skew, size <3k). Discovered 3 more `robots.txt`-allowed pure Gurmukhi portals (`tv9_punjabi`, `punjabi_jagran`, `ptc_news`). Rewrote `scripts/collect_data.py` with strict URL whitelisting, clean `pagination-story-wrap` / `<h3>` extraction, balanced per-portal caps, and `content_type` tracking. Collected **3,260 clean raw headlines** (`Politics`: 600, `Sports`: 583, `Agriculture`: 344, `Entertainment`: 533, `Business`: 600, `Education`: 600) across **6 portals** (`abp_punjabi`: 1,959, `tv9_punjabi`: 1,138, `punjabi_tribune`: 85, `punjabi_jagran`: 40, `jagbani`: 28, `ptc_news`: 10). Installed all packages in `requirements.txt`. Created `scripts/audit_raw_data.py` & `data/raw/spot_check_100.csv`: **0 nulls, 0 dupes, 0 bad URLs, 0 promo links, 0 badge leaks**. Completed 100-headline spot-check (**93% strict / 98% broad agreement**, 5 borderline, 2 mislabels).
- **2026-12-26 | Phase 2 Complete (Preprocessing, EDA, Gurmukhi Plots & Splits)** — Built `src/preprocessing.py` (NFC norm, zero-width/HTML/URL cleanup, Jagbani social-share stripping, pipe-delimited video tag & publisher stripping, section-prefix removal, curated Punjabi + ordinal suffix + minimal English stopwords), `scripts/preprocess_eda.py`, and executed `notebooks/01_preprocessing_eda_features.ipynb` (Part 1). Cleaned **3,260 → 3,257** rows (`0` nulls, `0` conflicts, `3` normalized dupes removed, `0` publisher remnants). Stratified `70/15/15` split (`train`: 2,279, `val`: 489, `test`: 489; `0` cross-split overlap). Vocab: `7,490` all cleaned / `6,219` Gurmukhi-only (`12.58%` English share). Visually verified `01_class_distribution.png`, `02_headline_length_distribution.png`, `03_top_tokens_per_class.png` (`Nirmala UI`, no tofu boxes; caught & fixed legend overlap and stray `ਵੀਂ`/`ਵਾਂ`/`ਵੇਂ` ordinal suffixes). Noted `Politics` median cleaned length is ~7 words vs. 11–12 words in other classes due to video-tag stripping. **Next:** Phase 3 (Feature Extraction & Dimensionality Reduction: BoW, Word TF-IDF, Char n-gram TF-IDF, Chi-square, MI, Truncated SVD).
- **2026-12-27 | Phase 3 Complete (Feature Extraction & Dim Reduction)** — Built `scripts/extract_features.py` (using `token_pattern=r"[^\s]+"` so Gurmukhi combining vowel marks stay intact). Fitted strictly on `train.csv`: BoW (`4,481`), Word TF-IDF (`4,481`), Char TF-IDF (`17,455`), Word+Char TF-IDF (`21,936`), Gurmukhi-only ablation (`3,843`), Chi-square, exact binary Mutual Information, and TruncatedSVD (`d=50–300`, cum. var `14.05%–44.19%`; Word+Char `d=200` `37.27%`). Top val result: **`Char TF-IDF (3-5g)` + `LinearSVC` = `0.8834` Acc / `0.8768` Macro F1**. Dropping English tokens lowered F1 by ~2.0–3.1 pts; `Chi2 (k=500)` beat full Word TF-IDF for `LinearSVC` (`0.8676` vs `0.8637`). Saved `feature_comparison.csv`, `04_svd_explained_variance.png`, `05_feature_extraction_comparison.png`, `data/features/dnn_features.npz` (`1,500`-dim Word TF-IDF + `200`-dim Word+Char SVD), and executed all 15 cells of `notebooks/01_preprocessing_eda_features.ipynb`. **Next:** Phase 4 (6 Traditional ML Models + 5-fold Stratified CV Tuning).
- **2026-12-27 | Phase 4 Complete (6 Traditional ML Models + 5-Fold CV)** — Built `scripts/train_ml_models.py` tuning KNN, Decision Tree, Random Forest, MultinomialNB (non-negative only), Logistic Regression, and calibrated Linear SVM via leak-free `Pipeline`/`FeatureUnion` + 5-fold `StratifiedKFold` `GridSearchCV` on `train.csv` (`test.csv` untouched). Best CV Macro F1: LogReg `0.8953 ± 0.0074` (`word_char_tfidf`), SVM `0.8949 ± 0.0060`, MultinomialNB `0.8797 ± 0.0075` (Val Acc `0.8896`, F1 `0.8853`, AUC `0.9854` in `0.239s`), KNN `0.8586 ± 0.0065` (beat SVD-200 `0.8453`), RF `0.8265 ± 0.0090`, DT `0.7586 ± 0.0188` (`bow`). Saved `results/models/ml_*.joblib`, `ml_tuning_results.csv`, `ml_best_val_summary.csv`, `ml_cv_vs_val_comparison.png`, and executed `notebooks/02_ml_models.ipynb` (Deliverable #5). **Next:** Phase 5 (Scratch NumPy DNN core + finite-difference gradient check).
- **2026-12-27 | Phase 5 Complete (Pure NumPy Scratch DNN Core & Gradient Check)** — Built `src/initializers.py`, `src/activations.py`, `src/losses.py`, `src/regularization.py` (L1/L2 scaled strictly by `N_train`, never `B`), standalone `src/optimizers.py` (Deliverable #7: `BatchGD`, `SGD`, `MiniBatchGD`, `MomentumGD`, `RMSProp`, `Adam`), `src/dnn.py`, `src/metrics.py`, and `src/grad_check.py`. Zero DL frameworks imported. **9/9 finite-difference gradient checks passed** (`5.05e-10` to `1.16e-08`, tol `1e-6`), including `N_train=50 != B=5` and fixed-mask inverted dropout. Smoke test verified all 6 optimizers, exact update counts, `.npz` round-trip, and `EarlyStopping`. **Next:** Phase 6 (Controlled 6-optimizer comparison & plots).
- **2026-12-27 | Phase 6 Complete (Controlled 6-Optimizer Comparison)** — Ran `scripts/compare_optimizers.py` (`200→128→64→6`, ReLU, He init, identical deep-copied initial weights, 60 epochs, `SEED=42`, Word+Char SVD-200). Results (final / best val loss / best val F1 / time / updates): `Batch GD` (`1.7231` / `1.7231@60` / `0.3591` / `1.33s` / `60`), `SGD (B=1)` (`0.4812` / `0.3875@29` / `0.8655` / `22.74s` / `136,740`), `Mini-Batch GD` (`0.4489` / `0.3907@34` / `0.8637` / `1.57s` / `4,320`), `Momentum` (`0.4466` / **`0.3860@29`** / `0.8566` / `1.66s` / `4,320`, smoother `stab=0.0478`), `RMSProp` (`1.5526` / `0.3885@6` / `0.8641` / `1.92s` / `4,320`, severe late overfitting), `Adam` (`0.8943` / `0.4120@6` / `0.8506` / `2.56s` / `4,320`, fast convergence + overfitting). Saved `optimizer_comparison.csv`, `phase6_optimizer_histories.json`, `dnn_opt_*.npz`, and visually verified `06_optimizer_comparison_mandatory.png` & `07_optimizer_comparison_all6.png`. **Next:** Phase 7 (Scratch DNN hyperparameter tuning + activation/LR/batch-size/init plots).
- **2026-12-27 | Phase 7 Complete (Hyperparameter Tuning & Controlled Sweeps)** — Built & ran `scripts/tune_dnn.py`: 24-trial pure-NumPy Random Search across all 9 PDF hyperparams (best **T08**: `[32,32,32,32]`, `tanh`, `he`, `momentum`, `lr=0.1`, `β=0.8`, `B=32` → `0.8712` Val Acc / `0.8626` Macro F1) + 5 controlled 1-factor sweeps (`activation`, `lr`, `batch_size`, `init`, `beta`). Key findings: `Sigmoid (Xavier)` best loss (`0.3896`), `Random N(0,0.01)` collapsed (`0.1238` F1 vs `He 0.8637`), `B=128` 2.1× faster than `B=16`, `lr=0.0001` lowest loss (`0.3958`), `β=0.8` best momentum (`0.3846`). Saved CSVs, `phase7_best_config.json`, and verified plots `08`–`11`. **Next:** Phase 8 (L1, L2, inverted dropout, early stopping + overfitting/regularization plots `12`–`13`).
- **2026-12-27 | Phase 8 Complete (Regularization & Generalization)** — Ran `scripts/regularize_dnn.py` on TF-IDF-1500 (`N_train=2,279` scaling). Unregularized `[128,64]` overfit sharply (`tr_L=0.0033`, `va_L=0.9724`, gap `+0.9691`, `va_F1=0.8207`). L1 (`λ=0.05`) achieved `65.9%` sparsity (`va_L=0.7979`); L2 (`λ=2.0`) cut val loss 38% (`0.6047`); Inverted Dropout (`p=0.3`) raised F1 to `0.8296`; Early Stopping cut val loss 56% (`0.4241`, `va_F1=0.8493`, 4.7× faster). Best overall val DNN saved to `results/models/dnn_best.npz`: **`SVD-200 [32,32,32,32] Tanh + L2(0.5) + DO(0.2) + ES`** (**`0.8576` Val Macro F1**, `0.4088` val loss, `0.69s`). Verified `12_overfitting_analysis.png` & `13_regularization_comparison.png`. **Next:** Phase 9 (Independent test-set evaluation of ALL 6 ML + 6 DNN optimizers + best DNN, plots `14`–`17`, error analysis + per-source/per-content-type accuracy, and executed `03_dnn_scratch_experiments.ipynb`).
- **2026-12-27 | Phase 9 Complete (Final Test Evaluation, Plots 14–17, Error Analysis & NB03)** — Ran `scripts/evaluate_models.py` on untouched `test.csv` (`N=489`) across all 13 models. Top overall: **SVM `0.9100` Acc / `0.9063` Macro F1 / `0.9875` AUC**; #2 **LogReg `0.8889` F1**; #3 **`DNN – Best configuration` `0.8834` Acc / `0.8815` Macro F1 / `0.9828` AUC** (`0.69s` train, `0.81 ms` inf — beat NB, KNN, RF, DT!). Per-source check: `abp_punjabi` (`0.9218`/`0.8980`) vs `tv9_punjabi` (`0.8994`/`0.8876`), `ptc_news` `2/2` both! Errors: `31` both wrong, `26` SVM-only right, `13` DNN-only right. Built & executed `notebooks/03_dnn_scratch_experiments.ipynb` (Deliverable #6: `7/7` code cells, `0` errors). Full audit PASSED (`18/18` plots, `0` NaNs, `0` banned DL imports, exact error-count matches). **Next:** Phase 10 (Final written report `report/project_report.md`, final `README.md`, and clean ZIP submission packager).
- **2026-12-27 | Phase 10 Complete (Final Report, README & Submission ZIP)** — Wrote complete 12-section `report/project_report.md` (Deliverable #9; **18/18** image links verified, real Gurmukhi error examples with English glosses, exact measured tables), finalized `README.md`, and built `scripts/package_submission.py`. Created & CRC-audited `UCS551_Punjabi_News_Classification_Submission.zip` (`86` files, `20.26 MB`, `21/21` required deliverable checks PASSED). **Project 100% complete** — user only needs to fill group/author metadata line in `report/project_report.md` (and optionally export PDF) before submitting.
- **2026-12-27 | Final Forensic Audit & Precision Fixes** — Ran end-to-end audit across all 22 `.py` files (`py_compile` + AST zero banned DL imports), raw SHA-256 (`2b5b1839...`), splits (`0` overlap), `src.grad_check` (`9/9` pass `≤ 1.16e-8`), all 3 notebooks (`0` errors/stderr/NaN/missing IDs), all CSVs, saved model test errors (SVM `44`, Best DNN `57`), links, and ZIP CRC/byte-match. Fixed 6 minor precision/text mismatches in `report/project_report.md` (cleaned word len `10.45`/median `11` → `10.16`/median `10`, other-class medians `11–12` → `10–12`, Gurmukhi-only F1 drop `~2.0–3.1` → `~1.6–3.1`, RF train time `1.314s` → `1.313s` matching `final_comparison_full.csv` & `README.md`, `abp` vs `tv9` gap `~1–2` → `~1.0–2.2` pts, missing trailing token `ਖਾਸੀਅਤ` in `pn_01283`), fixed `~2.0–3.1` → `~1.6–3.1` in `notebooks/01_preprocessing_eda_features.ipynb`, updated stale Phase 0/1 wording in `PROJECT_PLAN.md` and `data/raw/annotation_guide.md`, and rebuilt `UCS551_Punjabi_News_Classification_Submission.zip`. *(Note: historical log entries above originally cited `11–12` word medians and `~2.0–3.1` pt Gurmukhi-only drops; exact verified figures are `10–12` words and `1.62–3.08` pts.)*
