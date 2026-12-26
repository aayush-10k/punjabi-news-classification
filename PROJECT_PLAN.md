# PROJECT_PLAN.md — UCS551 Mini Project Master Context & Phase Tracker

> **Purpose of this file:** Single source of truth for any developer or AI agent working on this repository. Read this file **first** before writing code or modifying anything. It contains the full assignment context, chosen project rationale, hard rules, every requirement from the PDF, phased implementation plan, exact current status, traceability checklists, and a handoff log.
>
> **Last updated:** 2026-12-26  
> **Overall status:** `PHASE 1 COMPLETE — 3,260 clean Gurmukhi headlines collected across 6 portals & verified (93% strict / 98% broad spot-check agreement)`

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

### Open Decisions Requiring User Confirmation (Before Phase 1 Starts)
> **Agent note:** Do **not** silently guess these if the user has not confirmed them yet. Ask briefly before starting Phase 1 data collection.

| Decision | Recommended Default | Alternative / Outside Benchmark | Confirmed? |
|---|---|---|---|
| **Data Source** | **Own ethical web scraping / RSS collection** from regional Punjabi news portals (e.g., Punjabi Tribune, Jagbani, Ajit, Rozana Spokesman, BBC Punjabi; run outside sandbox with internet). Satisfies *"collect and annotate"* directly. | Use `L3Cube-IndicNews` SHC Punjabi (`l3cube-pune/indic-nlp`) **strictly as an outside benchmark** (kept separate in `data/external/` — **not** the primary dataset!). | `[ ] PENDING` *(default locked to own scrape)* |
| **Target Classes** | **PDF's exact 6 classes (p. 5):** `Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education` — verify target news sites have enough headlines in each during Phase 1 before full scraping. | Only if a PDF category lacks sufficient scraped headlines after checking multiple portals, document the shortfall & either handle as imbalance or agree on a replacement class with the user. | `[ ] PENDING` *(default locked to PDF's 6)* |
| **Dataset Size** | **3,000–5,000** headlines total (~500–830/class target; matches PDF p. 6; fast CPU NumPy runs including SGD) | Smaller/larger count depending on live archive depth (document actual counts per class) | `[ ] PENDING` |
| **Report Metadata** | Group members, roll numbers, instructor, submission date | — | `[ ] PENDING` |

---

## 2. Current Project Status & Workspace Snapshot

### Current Files on Disk
```text
f:\Work\SEM5\Convo AI\Project\
├── Lab Assignment-Mini Project-UCS551.pdf   (500 KB — original assignment spec)
└── PROJECT_PLAN.md                          (this file)
```

### Phase Progress Tracker
Legend: `[ ]` Not Started · `[~]` In Progress · `[x]` Completed · `[!]` Blocked / Waiting on User

| Phase | Name | PDF Mapping | Status | Completion |
|---|---|---|---|---|
| **0** | Scope Lock, Design & Environment Setup | Problem Statement | `[x]` | 100% (Python 3.9.13, `Nirmala UI` font, 12-core CPU checked, folders & config created) |
| **1** | Data Collection & Annotation | Task 1 (p. 1) | `[x]` | 100% (3,260 raw rows, 6 portals, 0 dupes/nulls/bad URLs, 100-row spot-check done) |
| **2** | EDA & Text Preprocessing | Task 2 (p. 1) | `[ ]` | 0% |
| **3** | Feature Extraction & Dimensionality Reduction | Task 3 (p. 2) | `[ ]` | 0% |
| **4** | Traditional ML Models & Hyperparameter Tuning | Task 4 (p. 2, p. 5) | `[ ]` | 0% |
| **5** | Scratch NumPy DNN Core & Gradient Check | Task 5 (pp. 2–3) | `[ ]` | 0% |
| **6** | Scratch Optimization Algorithms & Comparison | Task 6 (p. 3) | `[ ]` | 0% |
| **7** | Scratch DNN Hyperparameter Tuning | Task 7 (p. 4) | `[ ]` | 0% |
| **8** | Regularization & Generalization Analysis | Task 8 (p. 4) | `[ ]` | 0% |
| **9** | Final Test Evaluation, Plots & Error Analysis | Task 9 & Sec. 5 (pp. 4–5, 7–8) | `[ ]` | 0% |
| **10** | Final Report, README & ZIP Packaging | Sec. 6 (p. 8) | `[ ]` | 0% |

### Immediate Next Action for Incoming Agent
1. Confirm the target Punjabi news portals (and report metadata later) with the user — **default is locked to our own scrape targeting the PDF's 6 classes** (`Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`) with `L3Cube-IndicNews` reserved strictly as an outside benchmark.
2. Inspect the local Python environment (Python version, installed packages, CPU specs, available Gurmukhi fonts on Windows).
3. Create the target folder layout (Section 4), `requirements.txt`, and `src/config.py`, then execute **Phase 1**.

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
- **Status:** `[~] In Progress` (Project #1 selected & master plan written; environment check & folder setup pending)
- **PDF Mapping:** Problem Statement (p. 1)
- **Tasks:**
  - [x] Read all 8 pages of `Lab Assignment-Mini Project-UCS551.pdf`.
  - [x] Audit all 18 suggested project ideas and select **#1 Punjabi News Classification (Short Headlines)**.
  - [x] Confirm full coverage of Tasks 1–9, Section 5 mandatory plots, and Section 6 deliverables.
  - [x] Create `PROJECT_PLAN.md`.
  - [ ] Confirm final target Punjabi news portals & dataset size (3k–5k) with user (default already aligned to **own scrape + PDF's 6 classes**: `Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`).
  - [ ] Check Python version, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyter`, `beautifulsoup4`/`requests`/`datasets`, and `nbconvert`.
  - [ ] Verify available Gurmukhi fonts on Windows for Matplotlib rendering (e.g., `Nirmala UI`).
  - [ ] Record CPU model/RAM/OS for computational efficiency reporting.
  - [ ] Create full folder layout (Section 4), `requirements.txt`, `src/__init__.py`, and `src/config.py`.
- **Exit Criteria:** All folders exist, dependencies install cleanly (note: no TF/PyTorch/JAX needed), font test renders Punjabi script without `□`, decisions logged in Section 1 & Section 10.

---

### Phase 1 — Data Collection & Annotation (PDF Task 1)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 1 (p. 1), Deliverable 1 (`data/raw/`), Deliverable 3 (`scripts/collect_data.py`)
- **Tasks:**
  - [ ] Define clear problem statement, business/NLP objectives (e.g., automated regional news categorization & conversational triage), and success criteria.
  - [ ] Check `robots.txt` and headline archive depth across multiple regional Punjabi news portals (e.g., Punjabi Tribune, Jagbani, Ajit, Rozana Spokesman, BBC Punjabi) **for all 6 PDF classes** (`Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`) before scaling the scrape. Confirm each class has enough unique headlines (flag shortfalls early!).
  - [ ] **Anti-source-bias rule:** Collect each class from **at least two portals** where possible, keeping a similar source mix across classes (record the `source × class` cross-tab in `source_metadata.json` so publisher style does not confound topic labels, especially for char n-grams!).
  - [ ] Write reproducible `scripts/collect_data.py`:
    - Primary collection: polite live web scraping / RSS fetching (custom User-Agent, `robots.txt` compliance check, 1–2s sleep delay, retries, pagination across section URLs, parse headline + mapped section label + source + URL + publication date + scrape timestamp).
    - Note: live network requests must run outside the sandbox / on a networked environment.
  - [ ] Save unmodified raw data to `data/raw/punjabi_news_raw.csv` (include `id`, `headline`, `label`, `raw_section`, `source`, `url`, `published_at`, `collected_at`).
  - [ ] Write `data/raw/source_metadata.json` (source URLs, `robots.txt` check date/summary, collection window, raw row count, per-class & per-source counts, SHA-256 hash).
  - [ ] Write `data/raw/annotation_guide.md`: document the section-to-label mapping rules, edge-case guidelines, ambiguity resolution, and perform a **manual spot-check / human verification** (e.g., inspect 100–200 random headlines across all 6 classes, correcting clear mislabels or reporting observed agreement / label-noise rate!).
  - [ ] *(Optional outside benchmark only)* Download `L3Cube-IndicNews` SHC Punjabi into `data/external/` strictly for optional external benchmarking on overlapping classes (`Sports`, `Education`, etc.) — **never** merge it into `data/raw/punjabi_news_raw.csv` or claim it as primary collected data.
  - [ ] Verify ethical/privacy compliance: zero PII, public news headlines only, source attribution and rate-limiting documented.
- **Exit Criteria:** `scripts/collect_data.py` runs cleanly and produces `data/raw/punjabi_news_raw.csv`, `source_metadata.json`, and `annotation_guide.md`; spot-check findings documented.

---

### Phase 2 — Exploratory Data Analysis & Preprocessing (PDF Task 2)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 2 (p. 1), Deliverable 2 (`data/processed/`), Deliverable 4 (`notebooks/01_preprocessing_eda_features.ipynb`), Plot: **Class distribution**
- **Tasks:**
  - [ ] Implement reusable text utilities in `src/preprocessing.py`:
    - Unicode **NFC normalization** for Gurmukhi (standardizes composed vs. decomposed characters/nukta forms).
    - Strip zero-width joiners/non-joiners (`\u200b`, `\u200c`, `\u200d`), BOM, HTML tags/entities, URLs, emails, extra whitespace.
    - **Strip source names & recurring site-specific prefixes/suffixes** (e.g., portal names, trailing `| ...`, `- ...`, section tags, datelines/city prefixes that leak publisher identity).
    - Normalize Gurmukhi danda (`।`, `॥`), punctuation, quotes, digits (ASCII & Gurmukhi `੦-੯`). Decide & document whether to retain loanword ASCII tokens or drop them (compare impact or justify clearly).
    - Whitespace/regex Gurmukhi tokenization.
    - Curated **Punjabi stopword list** (common Gurmukhi function words: `ਹੈ`, `ਹਨ`, `ਦਾ`, `ਦੇ`, `ਦੀ`, `ਦੀਆਂ`, `ਨੂੰ`, `ਵਿੱਚ`, `ਅਤੇ`, `ਤੋਂ`, `ਨੇ`, `ਇਹ`, `ਉਹ`, `ਕਿ`, `ਕਰ`, `ਕੀਤਾ`, `ਗਿਆ`, `ਹੋ`, `ਲਈ`, `ਨਾਲ`, `ਪਰ`, `ਵੀ`, `ਇੱਕ`, `ਜਾਂ`, `ਕੋਈ`, etc.) — store transparently in `src/preprocessing.py` and document source/curation.
    - Drop very short / empty headlines after cleaning (e.g., `< 2` tokens).
  - [ ] Perform data quality audit (log exact counts before & after each step into `data/processed/preprocessing_stats.json`):
    - Missing/null values
    - Exact duplicates & normalized duplicates
    - Near-duplicates / conflicting labels (same headline assigned to >1 category!)
    - Non-Punjabi / corrupted / encoding-error rows
  - [ ] Analyze class distribution & statistical properties:
    - Raw & cleaned sample counts + percentages per class *(plus `source × class` cross-tab check to verify balanced source mix!)*
    - Headline length stats (mean, median, std, min, max, IQR in chars and words — before & after stopword removal)
    - Vocabulary size, type-token ratio, OOV observations, top 15–20 tokens per class (with English glosses where helpful)
  - [ ] **Class imbalance analysis:** Compute imbalance ratio (`max_class / min_class`). Decide & document strategy (stratified splits + class weights / train-only oversampling if heavily skewed; keep val/test untouched!).
  - [ ] Generate & save EDA plots (`results/plots/`):
    - `01_class_distribution.png` *(Required additional plot — raw vs. cleaned vs. split counts)*
    - `02_headline_length_distribution.png` *(histograms/boxplots per class)*
    - `03_top_tokens_per_class.png` *(rendered with Gurmukhi font!)*
  - [ ] Perform **stratified** train / validation / test split (e.g., `70% / 15% / 15%` or `80% / 10% / 10%`, matching `SEED = 42`). Verify zero duplicate headline overlap across splits!
  - [ ] Save `punjabi_news_cleaned.csv`, `train.csv`, `val.csv`, `test.csv`, and `preprocessing_stats.json`.
- **Exit Criteria:** Notebook `01_preprocessing_eda_features.ipynb` executes cleanly (Part 1: EDA & Preprocessing); zero nulls/dupes/cross-split leakage; Gurmukhi plot text renders cleanly.

---

### Phase 3 — Feature Extraction & Dimensionality Reduction (PDF Task 3)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 3 (p. 2), Sec. 4 recommendation (word vs. char TF-IDF, p. 6), Deliverable 4 (`01_preprocessing_eda_features.ipynb`)
- **Tasks:**
  - [ ] Fit feature extractors **on `train.csv` ONLY**, transform `val.csv` and `test.csv`:
    1. **Bag of Words (BoW):** `CountVectorizer` (unigrams + bigrams, e.g., `ngram_range=(1, 2)`, `min_df=2`, tuned `max_features`).
    2. **Word-level TF-IDF:** `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2)`.
    3. **Character-level TF-IDF:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3)` *(excellent for Gurmukhi morphology & loanwords — directly addresses PDF p. 6!)*.
    4. *(Optional bonus)* Combined Word + Char TF-IDF (`scipy.sparse.hstack`).
  - [ ] Implement & compare **feature selection** and **dimensionality reduction** (fit on `train.csv` only):
    - **Chi-square (`SelectKBest(chi2, k=...)`)** — non-negative! Compatible with `MultinomialNB`.
    - **Mutual Information (`SelectKBest(mutual_info_classif, k=...)`)** — non-negative! Compatible with `MultinomialNB`.
    - **Truncated SVD (`TruncatedSVD(n_components=...)`)** — report **cumulative explained variance ratio** (e.g., 50, 100, 200, 300 dims); explain why dense `PCA` is avoided on sparse high-dim text (memory/centering destroys sparsity), and optionally verify PCA on an already-dense reduced matrix if desired.
  - [ ] Compare model performance **with vs. without** feature selection / dimensionality reduction using validation Macro F1 & Accuracy + feature count + runtime (e.g., Logistic Regression / Linear SVM / MultinomialNB on non-negative sets).
  - [ ] Save comparison table (`results/tables/feature_comparison.csv`), explained-variance plot (`04_svd_explained_variance.png`), and feature comparison bar plot (`05_feature_extraction_comparison.png`).
  - [ ] Select & document the exact feature matrices passed to:
    - Phase 4 ML models (test BoW, Word TF-IDF, Char TF-IDF, Chi2/MI, SVD)
    - Phase 5–8 Scratch NumPy DNN (pick a clean matrix fast enough for CPU NumPy & SGD while preserving realistic overfitting behavior — e.g., **Word TF-IDF top `k` via Chi-square or `max_features=1500–2500`** OR **`TruncatedSVD(n_components=200–300)`** — and document the accuracy/overfitting/runtime trade-off clearly! Note: if SVD underfits and rarely overfits, keep a sparse/top-K TF-IDF variant like `1000–2000` dims for the Phase 8 overfitting demonstration!).
  - [ ] Persist fitted transformers/matrices cleanly in `data/features/`.
- **Exit Criteria:** All 3 representations + Chi2 + MI + Truncated SVD compared with & without reduction on validation set; no leakage; saved artifacts ready for Phase 4 & Phase 5.

---

### Phase 4 — Traditional Machine Learning Models & Tuning (PDF Task 4)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 4 (p. 2), Task 9 Table (p. 5), Deliverable 5 (`notebooks/02_ml_models.ipynb`)
- **Tasks:**
  - [ ] Implement **all 6** traditional ML classifiers (satisfies both p. 2 & p. 5!):
    1. **K-Nearest Neighbors (`KNeighborsClassifier`)** — e.g., `n_neighbors`, `weights`, `metric` (`cosine`/`euclidean`).
    2. **Decision Tree (`DecisionTreeClassifier`)** — e.g., `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`.
    3. **Random Forest (`RandomForestClassifier`)** — e.g., `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`.
    4. **Naive Bayes (`MultinomialNB` / `ComplementNB`)** — e.g., `alpha`, `fit_prior` *(non-negative features ONLY!)*.
    5. **Logistic Regression (`LogisticRegression`)** — e.g., `C`, `solver`, `max_iter`.
    6. **Support Vector Machine (`SVC` or `LinearSVC` + `CalibratedClassifierCV`)** — e.g., `C`, `kernel` (`linear`/`rbf`) *(ensure probability scores exist for multi-class ROC-AUC!)*.
  - [ ] Run **hyperparameter tuning** using `GridSearchCV` or `RandomizedSearchCV` with `StratifiedKFold(n_splits=5)` on **`train.csv` ONLY** (scoring=`f1_macro`).
  - [ ] Use `sklearn.pipeline.Pipeline` inside CV so vectorization/selection/SVD never leaks across folds!
  - [ ] Compare ML models across the feature representations from Phase 3 (at minimum: BoW vs. Word TF-IDF vs. Char TF-IDF, plus with vs. without Chi2/SVD) and log best hyperparams, mean CV Macro F1 ± std, validation metrics, **training time**, and **inference time**.
  - [ ] Save best tuned estimator pipelines to `results/models/ml_*.joblib` and results table to `results/tables/ml_tuning_results.csv`.
  - [ ] Save final test-set evaluation for Phase 9 (same test loop across ML and DNN for strict fairness).
- **Exit Criteria:** `02_ml_models.ipynb` runs top-to-bottom cleanly; all 6 tuned models saved with CV tables and timing recorded; zero leakage verified.

---

### Phase 5 — Scratch NumPy DNN Core & Gradient Verification (PDF Task 5)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 5 (pp. 2–3), Deliverable 6 (`03_dnn_scratch_experiments.ipynb`), modules in `src/`
- **Required Components Checklist (Every single row of PDF pp. 2–3 table):**
  - [ ] `src/initializers.py` — Weight initialization:
    - `random` (small Gaussian, e.g., `N(0, 0.01)` or configurable `scale`)
    - `xavier` (Glorot uniform / normal: `std = sqrt(2 / (fan_in + fan_out))`)
    - `he` (Kaiming normal: `std = sqrt(2 / fan_in)`)
    - Biases initialized to zeros.
  - [ ] `src/activations.py` — Forward & derivative functions:
    - Hidden: `sigmoid`, `tanh`, `relu`, `leaky_relu` (configurable `alpha=0.01`)
    - Output: `sigmoid` (binary) and numerically stable `softmax` (subtract row max before `exp`)
  - [ ] `src/losses.py` — Loss & output gradients:
    - `binary_cross_entropy` (with epsilon clipping `1e-12` for stability)
    - `categorical_cross_entropy` (one-hot or integer labels, epsilon clipping)
    - Support adding L1/L2 regularization penalty terms cleanly.
  - [ ] `src/dnn.py` — Configurable `ScratchDNN` class (pure NumPy):
    - Arbitrary hidden layer architecture via list, e.g., `hidden_dims=[128, 64]` (supports 1, 2, 3, 4+ layers without rewriting code!)
    - Matrix-based forward propagation caching `(Z, A, dropout_mask)` per layer
    - Manual backward propagation computing `dW_l, db_l` for every layer (including L1/L2/dropout terms when enabled)
    - Parameter update hook delegating to any optimizer from `src/optimizers.py`
    - Mini-batch generation with epoch shuffling (handles full batch `B=N_train`, SGD `B=1`, mini-batch `B=k`)
    - `predict_proba(X)` and `predict(X)` on unseen data (dropout **disabled**!)
    - Epoch history tracking: `train_loss`, `val_loss`, `train_acc`, `val_acc`, `val_macro_f1`, `num_updates`, `elapsed_time`
    - `get_params_copy()` / `set_params()` so Phase 6 resets **identical initial weights** across all optimizers!
    - Weight saving/loading via `np.savez`.
  - [ ] `src/grad_check.py` — **Numerical finite-difference gradient checker**:
    - Central difference `(L(θ + ε) - L(θ - ε)) / (2ε)` with `ε = 1e-5` in `float64`
    - Verify **all 4** hidden activations (`sigmoid`, `tanh`, `relu`, `leaky_relu`), **both** `softmax + CCE` and `sigmoid + BCE`, multi-layer depth (e.g., 3 hidden layers), and later L1/L2/Dropout (with fixed mask)
    - Assert relative error `< 1e-6` (use smooth/non-kink inputs for ReLU/L1 checks!).
- **Exit Criteria:** Gradient checks pass (`< 1e-6`) for every activation/loss/layer combo; smoke test overfits a tiny synthetic dataset to confirm learning works; **zero** DL frameworks imported anywhere.

---

### Phase 6 — Scratch Optimization Algorithms & Controlled Comparison (PDF Task 6)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 6 (p. 3), Sec. 5 Mandatory Optimizer Plot (p. 7), Deliverable 7 (`src/optimizers.py`)
- **Tasks:**
  - [ ] Implement standalone `src/optimizers.py` with clean base interface (`update(params, grads)`, `reset()`) for **all 6 optimizers**:
    1. **Batch Gradient Descent (`BatchGD`)** — full dataset per update (`batch_size = N_train`)
    2. **Stochastic Gradient Descent (`SGD`)** — single sample per update (`batch_size = 1`)
    3. **Mini-Batch Gradient Descent (`MiniBatchGD`)** — configurable `batch_size`
    4. **Gradient Descent with Momentum (`MomentumGD`)** — velocity `v = β * v + (1 - β) * g` (or classical `v = β * v - lr * g`; document exact formula used!)
    5. **RMSProp (`RMSProp`)** — `s = ρ * s + (1 - ρ) * g²`, update `lr * g / (sqrt(s) + ε)`
    6. **Adam (`Adam`)** — first & second moments `m, v`, **bias correction** `m̂ = m / (1 - β₁^t)`, `v̂ = v / (1 - β₂^t)`, update `lr * m̂ / (sqrt(v̂) + ε)`
  - [ ] Run **strictly controlled comparison** in `03_dnn_scratch_experiments.ipynb`:
    - Identical architecture (e.g., `[128, 64]`, `ReLU` + `He` init, `Softmax + CCE`)
    - **Identical deep-copied initial weights** across all 6 runs
    - Identical train/val partitions
    - Same epoch budget (and note differences in **number of parameter updates**: Batch GD = `E`, Mini-Batch = `E * ceil(N_train / B)`, SGD = `E * N_train`!)
    - Document exact **learning rate, batch size, hyperparameters (`β`, `ρ`, `β₁`, `β₂`, `ε`), and computational budget** used for each optimizer.
    - *(Important fairness note: also note if SGD needs a smaller LR such as `0.001` vs. Batch GD `0.1` for stability — either show fixed-LR + tuned-LR comparison clearly labeled!)*
  - [ ] Measure & record all 6 PDF comparison criteria:
    - Convergence rate (epochs / updates to reach target val loss threshold)
    - Training time (wall-clock seconds)
    - Number of parameter updates
    - Final & best training and validation loss
    - Classification performance (Val Accuracy, Macro F1; Test metrics evaluated in Phase 9!)
    - Training stability (epoch-to-epoch loss variance / oscillation / spikes / divergence)
  - [ ] Generate plots & tables:
    - `06_optimizer_comparison_mandatory.png` — **Mini-Batch GD vs. Momentum vs. Adam** (PDF p. 7 mandatory 3-curve view!)
    - `07_optimizer_comparison_all6.png` — All 6 optimizers (train & val loss curves + stability)
    - `results/tables/optimizer_comparison.csv`
- **Exit Criteria:** `src/optimizers.py` cleanly unit-tested and standalone; all 6 optimizer runs completed with identical initial weights & splits; both plots and metrics table generated.

---

### Phase 7 — Scratch DNN Hyperparameter Tuning (PDF Task 7)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 7 (p. 4), Sec. 5 Activation Plot (p. 7), Sec. 5 LR & Batch Size Plots (p. 8)
- **Suggested Search Space from PDF p. 4 (Cover ALL 9 hyperparameters!):**
  - Number of hidden layers: `[1, 2, 3, 4]`
  - Neurons per hidden layer: `[16, 32, 64, 128]`
  - Learning rate: `[0.1, 0.01, 0.001, 0.0001]`
  - Batch size: `[16, 32, 64, 128]`
  - Number of epochs: `[50, 100, 200]`
  - Activation function: `[Sigmoid, Tanh, ReLU, Leaky ReLU]`
  - Weight initialization: `[Random, Xavier, He]`
  - Optimization algorithm: `[Mini-Batch GD, Momentum, RMSProp, Adam]`
  - Momentum coefficient: `[0.8, 0.9, 0.99]`
- **Tasks:**
  - [ ] Write custom **Random Search** (e.g., 25–40 budgeted configurations on validation set, fixed seed) **plus** clean **controlled 1-factor-at-a-time sweeps** for required plots:
    - Activation sweep: `Sigmoid` vs. `Tanh` vs. `ReLU` vs. `Leaky ReLU` (same arch, init matched or fixed — explain Xavier for Sigmoid/Tanh vs. He for ReLU/Leaky ReLU or test both!)
    - Weight init sweep: `Random` vs. `Xavier` vs. `He`
    - Learning rate sweep: `0.1`, `0.01`, `0.001`, `0.0001`
    - Batch size sweep: `16`, `32`, `64`, `128`
    - Momentum coeff sweep: `0.8`, `0.9`, `0.99`
  - [ ] Log every trial (hyperparams, best val loss, best val acc, best val macro F1, best epoch, runtime) to `results/tables/dnn_hyperparam_search.csv`.
  - [ ] Select best base configuration strictly on **validation** performance (never test!).
  - [ ] Generate plots:
    - `08_activation_comparison.png` *(Mandatory p. 7)*
    - `09_learning_rate_comparison.png` *(Additional p. 8)*
    - `10_batch_size_comparison.png` *(Additional p. 8)*
    - *(Optional bonus)* `11_init_comparison.png` (Random vs. Xavier vs. He)
- **Exit Criteria:** Full search log saved; all 9 PDF hyperparameter dimensions explored; activation, LR, and batch-size plots generated from actual runs.

---

### Phase 8 — Regularization & Generalization Analysis (PDF Task 8)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 8 (p. 4), Sec. 5 Overfitting Analysis Plot (p. 7), Sec. 5 Regularization Comparison Plot (p. 8)
- **Tasks:**
  - [ ] Implement from scratch in `src/regularization.py` (integrated into `src/dnn.py`), using **`N_train` = total training set size** (NOT mini-batch size `B`) so regularization strength stays fixed across Batch GD, Mini-Batch GD, SGD, and all batch-size sweeps:
    1. **L1 Regularization:** Loss penalty `+(λ / N_train) * Σ|W|`, gradient `+(λ / N_train) * sign(W)` *(also track sparsity % — fraction of near-zero weights!)*.
    2. **L2 Regularization (Weight Decay):** Loss penalty `+(λ / (2 * N_train)) * ΣW²`, gradient `+(λ / N_train) * W`.
    3. **Inverted Dropout:** During **training only**, sample mask `M ~ Bernoulli(1 - p)` and scale `A_drop = (A * M) / (1 - p)` (same mask in backprop!). Disabled completely at val/test inference!
    4. **Early Stopping:** Monitor `val_loss` with configurable `patience` and `min_delta`; track & restore **best weights** (`deepcopy`).
  - [ ] Verify L1 & L2 loss+gradients with `src/grad_check.py` (passing the same `n_train` used in the loss function!).
  - [ ] Deliberately establish an **unregularized baseline** (sufficient capacity + enough epochs on sparse headline features) so train vs. validation overfitting clearly appears — *and also inspect an underfit small model (e.g., 1 layer, 16 neurons) for complete underfitting vs. overfitting discussion!*
  - [ ] Run controlled comparisons (same arch, init, optimizer, splits):
    - None (unregularized baseline)
    - L1 (test 2–3 `λ` values)
    - L2 (test 2–3 `λ` values)
    - Inverted Dropout (test e.g., `p = 0.2, 0.3, 0.5`)
    - Early Stopping (e.g., `patience = 10`)
    - Best Combined Regularization (e.g., best L2 + Dropout + Early Stopping → **DNN – Best configuration**)
  - [ ] Save best DNN weights to `results/models/dnn_best.npz` and metrics to `results/tables/regularization_comparison.csv`.
  - [ ] Generate plots:
    - `12_overfitting_analysis.png` *(Mandatory p. 7 — train loss vs. val loss clearly showing generalization gap before vs. after!)*
    - `13_regularization_comparison.png` *(Additional p. 8 — bar/curve comparison of None, L1, L2, Dropout, Early Stopping, Combined)*
- **Exit Criteria:** All 4 regularizers implemented from scratch, gradient-checked, compared cleanly; overfitting & regularization plots generated.

---

### Phase 9 — Final Evaluation, Mandatory Visualizations & Error Analysis (PDF Task 9 + Sec. 5)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Task 9 (pp. 4–5), Sec. 5 (pp. 7–8), Deliverable 8 (`results/`)
- **Tasks:**
  - [ ] Evaluate **every model on the exact same untouched `test.csv`** using `src/metrics.py`:
    - 6 Traditional ML models: `KNN`, `Decision Tree`, `Random Forest`, `Naive Bayes`, `Logistic Regression`, `SVM`
    - 6 Controlled DNN Optimizer variants: `DNN – Batch GD`, `DNN – SGD`, `DNN – Mini-Batch GD`, `DNN – Momentum`, `DNN – RMSProp`, `DNN – Adam`
    - Best tuned & regularized DNN: `DNN – Best configuration`
  - [ ] Compute **all** required metrics (Task 9 pp. 4–5):
    - Accuracy
    - Precision (Macro & Weighted)
    - Recall (Macro & Weighted)
    - F1-score (Macro & Weighted)
    - Confusion Matrix (raw counts & normalized)
    - **ROC-AUC** (Multi-class **One-vs-Rest** Macro & Weighted using predicted probabilities)
    - Training Time (s) & Inference Time (s / ms per 1,000 samples)
  - [ ] Export master tables:
    - `results/tables/final_comparison_pdf_format.csv` *(matches PDF p. 5 columns: `Model, Accuracy, Macro F1, Training time, Inference time`)*
    - `results/tables/final_comparison_full.csv` *(includes Precision, Recall, Macro & Weighted F1, OvR ROC-AUC, Train/Inference time)*
  - [ ] Generate remaining required plots:
    - `14_ml_vs_dnn_performance.png` *(Mandatory p. 7 — grouped Accuracy & Macro F1 chart across ML & DNN models)*
    - `15_confusion_matrices.png` *(Additional p. 8 — side-by-side best ML model vs. best scratch DNN)*
    - `16_training_time_comparison.png` *(Additional p. 8 — all ML models + all 6 DNN optimizers)*
    - *(Bonus)* `17_roc_curves_best_models.png` *(per-class OvR ROC curves for best ML & best DNN)*
  - [ ] Perform thorough **Error Analysis** (`results/tables/error_analysis_samples.csv` + notebook markdown discussion):
    - Extract 15–25 real misclassified test-set headlines (focusing on top confusion pairs and comparing ML vs. DNN errors — cases where DNN succeeds & ML fails, and vice versa).
    - **Report test-set accuracy (and Macro F1) per news source** to verify models learned *topic* rather than *publisher writing style* (especially checking char n-gram TF-IDF vs. word-level TF-IDF).
    - Categorize root causes: short/ambiguous headlines, overlapping topic vocabulary (e.g., *Politics vs. Agriculture*, *Politics vs. Business*, *Business vs. Agriculture*, *Education vs. Politics*), English loanwords/transliteration, rare/OOV tokens, stopword loss, or genuine editorial label noise.
    - Include English translations/glosses alongside Gurmukhi headlines for readability in the report!
- **Exit Criteria:** All tables & plots generated from real test-set predictions; error analysis grounded in real misclassified examples; visual checklist (Section 6) 100% checked.

---

### Phase 10 — Final Report, README & Submission ZIP Packaging (PDF Sec. 6)
- **Status:** `[ ] Not Started`
- **PDF Mapping:** Sec. 6 Submission Requirements (p. 8), Deliverable 9 (`report/`)
- **Tasks:**
  - [ ] Write `report/project_report.md` (and optionally convert to PDF/DOCX for submission) covering:
    1. Title page / metadata & Abstract
    2. Problem Statement, Objectives & Real-World Relevance
    3. Dataset Collection, Annotation Procedure, Ethics & Privacy (Task 1)
    4. EDA & Punjabi Text Preprocessing (Task 2 + EDA plots)
    5. Feature Extraction & Dimensionality Reduction Analysis (Task 3)
    6. Traditional ML Models & CV Tuning (Task 4)
    7. Scratch NumPy DNN Architecture, Math & Gradient Check (Task 5)
    8. Optimization Algorithms & Controlled Comparison (Task 6)
    9. Hyperparameter Tuning Procedure & Sweeps (Task 7)
    10. Regularization, Overfitting & Underfitting Analysis (Task 8)
    11. Final Evaluation, Comparative Tables, Plots & Error Analysis (Task 9)
    12. Key Observations, Limitations, Future Work & Conclusions
    13. References (assignment PDF, dataset paper/repo, Python/NumPy/Scikit-learn docs)
  - [ ] Write `README.md` with exact PowerShell setup & run instructions, folder map, and reproduction commands.
  - [ ] Re-run all 3 notebooks cleanly from top to bottom (save executed outputs inside `.ipynb` files so graders see all results immediately!).
  - [ ] Audit against **every single checkbox** in Sections 6 & 7 below (no forbidden imports, no broken paths, no missing plots, no tofu font boxes).
  - [ ] Write & run `scripts/package_submission.py` to build a single clean ZIP file containing all 9 deliverables (exclude `__pycache__`, `.ipynb_checkpoints`, temp files, oversized caches).
- **Exit Criteria:** Single validated ZIP exists, extracts cleanly, contains all 9 PDF deliverables, and README matches actual files/commands.

---

## 6. Complete Visualization Checklist (PDF Section 5, pp. 7–8)

| # | Visualization | PDF Status | Planned Filename (`results/plots/`) | Phase | Done? |
|---|---|---|---|---|---|
| 1 | **Optimizer comparison** (Mini-batch GD, Momentum, Adam) | **Mandatory (p. 7)** | `06_optimizer_comparison_mandatory.png` | 6 | `[ ]` |
| 2 | **Overfitting analysis** (Training loss vs. Validation loss) | **Mandatory (p. 7)** | `12_overfitting_analysis.png` | 8 | `[ ]` |
| 3 | **Activation function comparison** (Sigmoid, Tanh, ReLU, Leaky ReLU) | **Mandatory (p. 7)** | `08_activation_comparison.png` | 7 | `[ ]` |
| 4 | **ML vs. DNN performance** (Accuracy & Macro F1) | **Mandatory (p. 7)** | `14_ml_vs_dnn_performance.png` | 9 | `[ ]` |
| 5 | Learning rate comparison (`0.1, 0.01, 0.001, 0.0001`) | Additional (p. 8) | `09_learning_rate_comparison.png` | 7 | `[ ]` |
| 6 | Batch size comparison (`16, 32, 64, 128`) | Additional (p. 8) | `10_batch_size_comparison.png` | 7 | `[ ]` |
| 7 | Confusion matrices (best ML & best DNN) | Additional (p. 8) | `15_confusion_matrices.png` | 9 | `[ ]` |
| 8 | Class distribution (raw, cleaned, splits) | Additional (p. 8) | `01_class_distribution.png` | 2 | `[ ]` |
| 9 | Regularization comparison (None, L1, L2, Dropout, ES, Combined) | Additional (p. 8) | `13_regularization_comparison.png` | 8 | `[ ]` |
| 10 | Training time comparison (ML + DNN optimizers) | Additional (p. 8) | `16_training_time_comparison.png` | 9 | `[ ]` |
| 11 | All 6 optimizers comparison (Task 6 full curve) | Supplementary | `07_optimizer_comparison_all6.png` | 6 | `[ ]` |
| 12 | Headline length distribution & top tokens per class | Supplementary | `02_headline_length_distribution.png`, `03_top_tokens_per_class.png` | 2 | `[ ]` |
| 13 | SVD explained variance & feature representation comparison | Supplementary | `04_svd_explained_variance.png`, `05_feature_extraction_comparison.png` | 3 | `[ ]` |
| 14 | Weight initialization comparison (Random, Xavier, He) | Supplementary | `11_init_comparison.png` | 7 | `[ ]` |
| 15 | Multi-class OvR ROC curves (best ML & best DNN) | Supplementary | `17_roc_curves_best_models.png` | 9 | `[ ]` |

---

## 7. Submission ZIP Deliverables Checklist (PDF Section 6, p. 8)

| # | PDF Deliverable | Description | Repo Path | Ready? |
|---|---|---|---|---|
| 1 | Raw dataset | Original collected data with source info | `data/raw/` | `[ ]` |
| 2 | Processed dataset | Cleaned and annotated dataset (+ splits) | `data/processed/` | `[ ]` |
| 3 | Data collection code | Scripts for API access or web scraping | `scripts/collect_data.py` | `[ ]` |
| 4 | Preprocessing notebook | Data cleaning, EDA, feature extraction | `notebooks/01_preprocessing_eda_features.ipynb` | `[ ]` |
| 5 | ML notebook | ML implementation & hyperparameter tuning | `notebooks/02_ml_models.ipynb` | `[ ]` |
| 6 | DNN notebook | Complete scratch neural network & experiments | `notebooks/03_dnn_scratch_experiments.ipynb` | `[ ]` |
| 7 | Optimization module | Scratch implementation of optimization algorithms | `src/optimizers.py` (+ `src/` helpers) | `[ ]` |
| 8 | Experimental results | Tables, graphs and comparative analysis | `results/` | `[ ]` |
| 9 | Project report | Methodology, experiments, observations, conclusions | `report/project_report.md` (and PDF) | `[ ]` |

---

## 8. Final Reporting Table Schema (PDF p. 5 + Full Task 9 Metrics)

Fill **only** with actual measured test-set results in Phase 9 (never pre-fill estimates!):

| Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | OvR ROC-AUC | Train Time (s) | Inference Time (ms) |
|---|---|---|---|---|---|---|---|---|
| K-Nearest Neighbors | — | — | — | — | — | — | — | — |
| Decision Tree | — | — | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — | — | — |
| Naive Bayes (`MultinomialNB`) | — | — | — | — | — | — | — | — |
| Logistic Regression | — | — | — | — | — | — | — | — |
| SVM | — | — | — | — | — | — | — | — |
| DNN – Batch GD | — | — | — | — | — | — | — | — |
| DNN – SGD | — | — | — | — | — | — | — | — |
| DNN – Mini-Batch GD | — | — | — | — | — | — | — | — |
| DNN – Momentum | — | — | — | — | — | — | — | — |
| DNN – RMSProp | — | — | — | — | — | — | — | — |
| DNN – Adam | — | — | — | — | — | — | — | — |
| DNN – Best configuration | — | — | — | — | — | — | — | — |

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
- **2026-12-26 | Phase 1 Complete (v2 Clean Multi-Portal Scrape + Audit + Spot-Check)** — Audited v1 (1,804 rows) and caught 5 bugs (ABP `story-labels` badge leakage, `jagbani` sidebar noise, Telegram promo link, single-portal skew, size <3k). Discovered 3 more `robots.txt`-allowed pure Gurmukhi portals (`tv9_punjabi`, `punjabi_jagran`, `ptc_news`). Rewrote `scripts/collect_data.py` with strict URL whitelisting, clean `pagination-story-wrap` / `<h3>` extraction, balanced per-portal caps, and `content_type` tracking. Collected **3,260 clean raw headlines** (`Politics`: 600, `Sports`: 583, `Agriculture`: 344, `Entertainment`: 533, `Business`: 600, `Education`: 600) across **6 portals** (`abp_punjabi`: 1,959, `tv9_punjabi`: 1,138, `punjabi_tribune`: 85, `punjabi_jagran`: 40, `jagbani`: 28, `ptc_news`: 10). Installed all packages in `requirements.txt` (`pandas`, `scikit-learn`, `seaborn`, `jupyter`, `nbconvert`, `beautifulsoup4`, `requests`, `joblib`). Created `scripts/audit_raw_data.py` & `data/raw/spot_check_100.csv`: **0 nulls, 0 dupes, 0 bad URLs, 0 promo links, 0 badge leaks**. Completed 100-headline spot-check (**93% strict / 98% broad agreement**, 5 borderline, 2 mislabels — reconciled row-by-row in `data/raw/spot_check_100.csv` & `annotation_guide.md`) and logged Phase 2 cleaning rules (`| ABP Sanjha` tags: 349 pipe / 166 `| ABP`, `TV9` mentions, 6 `jagbani` social-share suffixes, 1 punct-stripped dupe, `Politics` video-title confound: `579/600` video vs. `0%` other classes). **Next:** Phase 2 (`src/preprocessing.py`, EDA, cleaning, Gurmukhi plots, stratified `train/val/test` splits).
