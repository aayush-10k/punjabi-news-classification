# End-to-End Punjabi News Headline Classification: Traditional Machine Learning vs. Deep Neural Network from Scratch

**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**Assignment:** Lab Assignment / Mini Project (End-to-End Data Science Pipeline using ML and DNN)  
**Selected Project:** Idea #1 — *Punjabi News Classification (Short Headlines)*  
**Target Classes (6, exact PDF p. 5):** `Politics`, `Sports`, `Agriculture`, `Entertainment`, `Business`, `Education`  
**Group / Author Metadata:** *\<Add Group Member Names, Roll Numbers, Instructor, Submission Date\>*

---

## Abstract

We present a complete, reproducible, leak-free classification pipeline for **Punjabi (Gurmukhi) news headlines** across the six categories defined in the UCS551 assignment specification. Rather than relying on a pre-labeled external corpus, we built a polite, `robots.txt`-compliant multi-portal scraper collecting **3,260 raw headlines** (`3,257` after cleaning) from **six independent regional news portals** (`abp_punjabi`, `tv9_punjabi`, `punjabi_tribune`, `punjabi_jagran`, `jagbani`, and `ptc_news`). After Gurmukhi Unicode normalization, stopword curation, anti-source-bias metadata stripping, and a stratified `70/15/15` split, we systematically compared **Bag of Words**, **Word TF-IDF**, **Character n-gram TF-IDF**, **Combined Word+Char TF-IDF**, a **Gurmukhi-only ablation**, **Chi-square**, **Mutual Information**, and **Truncated SVD**. We then tuned **six traditional ML models** via 5-fold stratified cross-validation and built a **configurable Deep Neural Network (DNN) strictly from scratch in pure NumPy** (zero deep learning frameworks or autograd), verified by **9/9 finite-difference gradient checks** (`max_rel_err ≤ 1.16e-8`). On the untouched independent test set (`N = 489`), **calibrated Linear SVM (`word_char_tfidf`)** led overall (**`0.9100` Accuracy, `0.9063` Macro F1, `0.9875` OvR ROC-AUC**), while our best regularized **scratch NumPy DNN** (`SVD-200`, `[32, 32, 32, 32]`, `Tanh`, `L2 + Inverted Dropout + Early Stopping`) achieved **`0.8834` Accuracy, `0.8815` Macro F1, and `0.9828` OvR ROC-AUC** in just **`0.69s` training** and **`0.81 ms` inference** — outperforming Naive Bayes, KNN, Random Forest, and Decision Tree.

---

## 1. Problem Statement & Objectives

Short news headlines in Indian regional languages present a practical, moderately difficult NLP problem directly relevant to Conversational AI (e.g., routing regional user queries, news digests, and content feeds). Unlike full news articles, cleaned Punjabi headlines average **~10 words** and contain rich cross-domain overlap (`ਕਿਸਾਨਾਂ`/farmers in both *Politics* and *Agriculture*, `ਸਰਕਾਰ`/government in *Politics*, *Agriculture*, and *Education*, `ਰੁਪਏ`/rupees in *Business* and *Agriculture*), plus ~12.6% English code-mixed tokens (`CBSE`, `NEET`, `IPL`, `RBI`, `GST`).

Our objectives go beyond maximizing accuracy:
1. Collect, document, and spot-check an original, ethically scraped multi-portal Gurmukhi headline dataset.
2. Quantify the impact of feature representations (`BoW`, word vs. char `TF-IDF`, code-mixed vs. Gurmukhi-only) and dimensionality reduction (`Chi-square`, `Mutual Information`, `Truncated SVD`).
3. Benchmark all **six traditional ML classifiers** (reconciling PDF p. 2 and p. 5) with leak-free cross-validation.
4. Implement and verify a configurable **pure-NumPy DNN** from scratch, comparing **six optimizers**, **nine hyperparameter dimensions**, and **four regularization techniques**.
5. Perform **fair test-set evaluation**, **anti-source-bias auditing**, and **qualitative error analysis** on real misclassified headlines.

---

## 2. Data Collection, Annotation & Ethics (Task 1)

### 2.1 Multi-Portal Ethical Scraping
Using `scripts/collect_data.py`, we checked `robots.txt` prior to fetching every portal, applied a descriptive academic `User-Agent`, enforced polite `1–2s` randomized delays, and collected **publicly accessible news headlines only** (zero PII, zero user comments). Portals returning `403` on `robots.txt` (`news18_punjabi`) were skipped respectfully.

| Source Portal | Politics | Sports | Agriculture | Entertainment | Business | Education | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `abp_punjabi` | 590 | 290 | 205 | 300 | 279 | 295 | **1,959** |
| `tv9_punjabi` | — | 236 | 104 | 233 | 270 | 295 | **1,138** |
| `punjabi_tribune` | — | 30 | 25 | — | 30 | — | **85** |
| `punjabi_jagran` | — | 10 | 10 | — | 10 | 10 | **40** |
| `jagbani` | — | 17 | — | — | 11 | — | **28** |
| `ptc_news` | 10 | — | — | — | — | — | **10** |
| **Total Raw** | **600** | **583** | **344** | **533** | **600** | **600** | **3,260** |

*Integrity:* Raw CSV (`data/raw/punjabi_news_raw.csv`) is preserved unmodified with SHA-256 verification and full collection metadata in `data/raw/source_metadata.json`.

### 2.2 Quality Fixes During Collection & Manual Spot-Check
An initial audit caught and eliminated card badge concatenation on ABP Punjabi (`div.story-labels` glued onto headlines — switched to `div.pagination-story-wrap`), sidebar/menu leaks on Jagbani (added strict URL whitelisting), photo/web-story/blog pages, and promo links (e.g., *Join Telegram*).

We performed a stratified **100-headline manual spot-check** (`data/raw/spot_check_100.csv`, `SEED=42`), documented in `data/raw/annotation_guide.md`:
- **Strict agreement (`yes`):** **`93 / 100` (`93%`)**
- **Borderline cross-domain/editorial (`borderline`):** **`5 / 100` (`5%`)** (`pn_00031`, `pn_00143`, `pn_00518`, `pn_00695`, `pn_00990`)
- **Broad agreement (`yes + borderline`):** **`98 / 100` (`98%`)**
- **Clear mislabels / off-topic (`no`):** **`2 / 100` (`2%`)** (`pn_00224` Chandigarh building collapse in Politics; `pn_03235` PM personal secretary appointment in Education)

### 2.3 Disclosed Source & Format Confound
While 5 of 6 classes are balanced across 2–5 portals (`46.5%–59.6%` top-portal share) and **100% `article`**, **`Politics`** is **`98.3%` `abp_punjabi`** and **`96.5%` `video` titles** (`579/600` raw). We mitigated this via aggressive video-tag/publisher stripping (Phase 2) and explicit per-source and per-`content_type` accuracy auditing (Phase 9).

---

## 3. Exploratory Data Analysis & Preprocessing (Task 2)

Implemented in `src/preprocessing.py` and executed via `scripts/preprocess_eda.py` + `notebooks/01_preprocessing_eda_features.ipynb`:
- **Unicode NFC normalization** to unify Gurmukhi nukta/composed forms.
- **Zero-width & noise cleanup:** ZWSP (`\u200b`) → space; ZWJ/ZWNJ/BOM/HTML/URLs/emails stripped.
- **Anti-source-bias stripping:** removed `jagbani` social-share suffixes (`Facebook Tumblr Linkedin Twitter`), pipe-delimited video metadata (`| Abp Sanjha`, English tag segments whenever Gurmukhi text exists), explicit publisher mentions (`ABP`, `Sanjha`, `TV9`, `ਭਾਰਤਵਰਸ਼`, `Punjabi Tribune`, `Jagbani`, `PTC News`, `Punjabi Jagran`), and generic label prefixes (`Sports News:`, `Farming News:`).
- **Punctuation & digit removal:** stripped Gurmukhi danda (`।`, `॥`), punctuation, curly quotes, standalone digits (`0–9`, `੦–੯`).
- **Stopword removal:** deduplicated curated list of **`255` unique stopwords** (`206` Gurmukhi function words + stray ordinal suffixes `ਵੀਂ`, `ਵਾਂ`, `ਵੇਂ` left after digit removal + `49` common English function words).

**Cleaning & Split Summary:**
- `3,260` raw → **`3,257` cleaned** (`0` nulls, `0` label conflicts, `3` normalized duplicates removed, **`0` publisher remnants**).
- Vocabulary: **`7,490`** unique tokens (cleaned code-mixed) / **`6,219`** Gurmukhi-only (`12.58%` English share).
- Mean length: `17.2` raw words → `10.16` cleaned words (median `10`). **Notable EDA finding:** `Politics` cleaned median is **7 words** vs. **10–12 words** in the other five classes after stripping video metadata.
- **Imbalance ratio:** `1.74` (`Agriculture`: `344` vs. `Business`/`Education`: `600`). Handled via stratified splitting and reporting **Macro F1** alongside Accuracy.
- **Stratified `70/15/15` split (`SEED=42`):** `train`: **`2,279`**, `val`: **`489`**, `test`: **`489`** (**`0`** text or ID overlap across splits).

![Class Distribution](../results/plots/01_class_distribution.png)
![Headline Length Distribution](../results/plots/02_headline_length_distribution.png)
![Top Gurmukhi Tokens per Class](../results/plots/03_top_tokens_per_class.png)

*(Gurmukhi rendered via Windows `Nirmala UI` with zero tofu boxes; note minor Matplotlib limitation lacking HarfBuzz complex-script reordering for pre-base `ਿ` matras.)*

---

## 4. Feature Extraction & Dimensionality Reduction (Task 3)

A critical Gurmukhi engineering detail: scikit-learn's default `token_pattern=r'(?u)\b\w\w+\b'` breaks Gurmukhi words at combining vowel signs (matras/bindi/nukta). Because `src/preprocessing.py` pre-tokenizes text, we used **`token_pattern=r"[^\s]+"`** across all word vectorizers (verified keeping whole words like `'ਜਨਵਰੀ'` and `'ਪੰਜਾਬ'`). All vectorizers, selectors, and `TruncatedSVD` were fit **strictly on `train.csv`**.

| Representation | Reduction | Features | Model | Val Acc | Val Macro F1 |
|---|---|---:|---|---:|---:|
| **Char TF-IDF (3–5g)** | No reduction | 17,455 | LinearSVC | **0.8834** | **0.8768** |
| **Word+Char TF-IDF** | No reduction | 21,936 | LinearSVC | 0.8793 | 0.8734 |
| **Word+Char TF-IDF** | No reduction | 21,936 | LogisticRegression | 0.8773 | 0.8705 |
| **Word+Char TF-IDF** | No reduction | 21,936 | MultinomialNB | 0.8753 | 0.8695 |
| **BoW (1–2g)** | No reduction | 4,481 | MultinomialNB | 0.8732 | 0.8693 |
| **Word TF-IDF (1–2g)** | Chi2 (`k=500`) | 500 | LinearSVC | 0.8691 | 0.8676 |
| **Word TF-IDF (1–2g)** | No reduction | 4,481 | LinearSVC | 0.8712 | 0.8637 |
| **Word TF-IDF (1–2g)** | TruncatedSVD (`d=300`) | 300 | LinearSVC | 0.8650 | 0.8610 |
| **Word TF-IDF (Gur-only)** | No reduction | 3,843 | LinearSVC | 0.8507 | 0.8432 |

**Key Observations:**
- **Character n-grams beat word-level features**, confirming PDF p. 6's hypothesis for morphologically rich Gurmukhi text and loanwords.
- **Code-mixed ablation:** Removing the `12.58%` English tokens (`Gur-only`) dropped Macro F1 by **~1.6–3.1 points** across all three baselines (`LinearSVC`: `0.8637 → 0.8432`, `LogReg`: `0.8550 → 0.8388`, `MultinomialNB`: `0.8547 → 0.8239`).
- **Feature selection (`Chi2` vs. `MutualInfo`):** `Chi2 (k=500)` **slightly beat** full Word TF-IDF for `LinearSVC` (`0.8676` vs. `0.8637`) with **89% fewer features**, whereas `MultinomialNB` degraded under aggressive pruning (`0.8547 → 0.7990`).
- **PCA vs. TruncatedSVD:** Dense PCA is omitted on raw sparse matrices because mean-centering destroys sparsity and inflates memory; `TruncatedSVD` (`d=50→300`) explained `14.05%→44.19%` variance (`Word+Char d=200`: `37.27%`) and preserved `0.8610` Macro F1 with 93% fewer features. `MultinomialNB` was run **only** on non-negative representations (never SVD).
- Two matrices were cached in `data/features/dnn_features.npz`: `1,500`-dim Word TF-IDF (for observing overfitting & regularization) and `200`-dim Word+Char SVD (for fast CPU optimizer & tuning sweeps).

![TruncatedSVD Explained Variance](../results/plots/04_svd_explained_variance.png)
![Feature Extraction Comparison](../results/plots/05_feature_extraction_comparison.png)

---

## 5. Traditional Machine Learning Models & CV Tuning (Task 4)

To satisfy both **PDF p. 2** (`KNN`, `Decision Tree`, `Random Forest`, `Naive Bayes`) and **PDF p. 5** (`Logistic Regression`, `SVM`), we implemented **all six models** inside leak-free scikit-learn `Pipeline`/`FeatureUnion` objects tuned via 5-fold `StratifiedKFold` `GridSearchCV` (`scoring="f1_macro"`, strictly on `train.csv`; `test.csv` untouched).

| Model | Best Rep | Best Hyperparameters | CV Macro F1 | Val Acc | Val Macro F1 | Val AUC | Train Time |
|---|---|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | `word_char_tfidf` | `C=2.0, class_weight="balanced"` | **`0.8953 ± 0.0074`** | 0.8773 | 0.8726 | 0.9852 | 0.735s |
| **SVM** *(Calibrated LinearSVC)* | `word_char_tfidf` | `C=1.0, class_weight=None` | **`0.8949 ± 0.0060`** | 0.8753 | 0.8704 | 0.9851 | 0.370s |
| **Naive Bayes** *(MultinomialNB)* | `word_char_tfidf` | `alpha=0.25, fit_prior=True` | `0.8797 ± 0.0075` | **0.8896** | **0.8853** | **0.9854** | 0.239s |
| **K-Nearest Neighbors** | `word_char_tfidf` | `n_neighbors=11, weights="distance", cosine` | `0.8586 ± 0.0065` | 0.8528 | 0.8470 | 0.9738 | 0.232s |
| **Random Forest** | `word_char_tfidf` | `n_estimators=300, max_depth=None, min_leaf=1` | `0.8265 ± 0.0090` | 0.8303 | 0.8287 | 0.9754 | 1.313s |
| **Decision Tree** | `bow` | `criterion="gini", max_depth=None, min_split=2` | `0.7586 ± 0.0188` | 0.7301 | 0.7294 | 0.8351 | 0.210s |

*Note:* `word_char_tfidf` won 5 of 6 models (`bow` won Decision Tree). For KNN, sparse cosine (`0.8586` CV F1) outperformed `SVD-200` (`0.8453`).

![ML CV vs Validation Comparison](../results/plots/ml_cv_vs_val_comparison.png)

---

## 6. Scratch NumPy DNN Architecture & Gradient Verification (Task 5)

Implemented **100% in pure NumPy** (verified via AST scan: **zero** TensorFlow, Keras, PyTorch, JAX, or `MLPClassifier` imports):
- `src/initializers.py` — `random` (`N(0, 0.01)`), `xavier` (Glorot normal), `he` (Kaiming normal), zero biases.
- `src/activations.py` — `sigmoid`, `tanh`, `relu`, `leaky_relu` (+ derivatives), `sigmoid` & numerically stable `softmax` outputs.
- `src/losses.py` — `binary_cross_entropy`, `categorical_cross_entropy` (`eps=1e-12`), combined output gradients averaged over mini-batch size **`B`**.
- `src/regularization.py` — L1, L2 (**scaled strictly by `N_train`, never `B`**, keeping regularization strength invariant across optimizers and batch sizes!), inverted dropout (train-only mask `/(1-p)`), `EarlyStopping` (restores best deep-copied weights).
- `src/optimizers.py` (**Deliverable #7**) — standalone `BatchGD`, `SGD`, `MiniBatchGD`, `MomentumGD` (`v = βv + (1-β)g`), `RMSProp`, and bias-corrected `Adam`.
- `src/dnn.py` — configurable `ScratchDNN` (`hidden_dims` list supporting arbitrary depth without rewriting code), mini-batch shuffling, `predict_proba`/`predict`, history logging, `.npz` checkpointing.

### Finite-Difference Gradient Check (`src/grad_check.py`, `float64`, `tol = 1e-6`)
All **9/9** analytical vs. central-difference checks passed by 2–3 orders of magnitude:
- `sigmoid`, `tanh`, `relu`, `leaky_relu` + `softmax/CCE`: `1.16e-08`, `9.95e-10`, `5.05e-10`, `8.13e-10`
- 3-hidden-layer `tanh`: `1.34e-09`
- Binary `sigmoid + BCE`: `2.30e-09`
- L2 reg (`N_train=50 != B=5`): `7.19e-10`
- L1 reg (`N_train=50 != B=5`): `6.11e-10`
- `L1 + L2 + Inverted Dropout` (fixed mask): `5.47e-10`

---

## 7. Optimization Algorithm Comparison (Task 6)

Controlled experiment (`scripts/compare_optimizers.py`): identical `200→128→64→6` ReLU/He architecture, **identical deep-copied initial weights**, identical splits (`Word+Char SVD-200`), and `60` epochs.

| Optimizer | LR | Batch | Updates | Time | Final Train Loss | Final Val Loss | Best Val Loss (@ep) | Best Val F1 | Stability (Δ std) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Batch GD** | 0.1 | 2,279 | 60 | 1.33s | 1.7240 | 1.7231 | 1.7231 (`@60`) | 0.3591 | **0.0002** |
| **SGD (`B=1`)** | 0.002 | 1 | 136,740 | 22.74s | 0.0906 | 0.4812 | 0.3875 (`@29`) | **0.8655** | 0.0555 |
| **Mini-Batch GD** | 0.05 | 32 | 4,320 | 1.57s | 0.1137 | 0.4489 | 0.3907 (`@34`) | 0.8637 | 0.0574 |
| **Momentum (`β=0.9`)** | 0.05 | 32 | 4,320 | 1.66s | 0.1124 | **0.4466** | **0.3860** (`@29`) | 0.8566 | 0.0478 |
| **RMSProp** | 0.001 | 32 | 4,320 | 1.92s | 0.0000 | 1.5526 | 0.3885 (`@6`) | 0.8641 | 0.0949 |
| **Adam** | 0.001 | 32 | 4,320 | 2.56s | 0.0065 | 0.8943 | 0.4120 (`@6`) | 0.8506 | 0.1075 |

**Key Insight:** Faster training convergence does **not** guarantee better unregularized generalization — **RMSProp** and **Adam** reached peak validation performance by **epoch 6** then memorized training data (`tr_L → 0.0000 / 0.0065`, `va_L → 1.55 / 0.89`), whereas **Momentum** achieved the lowest validation loss (`0.3860`) and smoother dynamics than Mini-Batch GD (`0.0478` vs. `0.0574`). **Batch GD** was ultra-smooth but severely under-converged after only `60` updates; **SGD (`B=1`)** achieved strong F1 (`0.8655`) at **14.5× slower** CPU runtime than Mini-Batch GD.

![Mandatory Optimizer Comparison](../results/plots/06_optimizer_comparison_mandatory.png)
![All 6 Optimizers Comparison](../results/plots/07_optimizer_comparison_all6.png)

---

## 8. Hyperparameter Tuning & Controlled Sweeps (Task 7)

Ran a custom pure-NumPy **24-trial Random Search** spanning all **9 PDF p. 4 hyperparameter dimensions** plus 5 controlled 1-factor sweeps (`scripts/tune_dnn.py`, validation set only):
- **Best Random Search trial (`T08`):** `[32, 32, 32, 32]`, `tanh`, `he`, `momentum (lr=0.1, β=0.8)`, `B=32` → **`0.8712` Val Acc / `0.8626` Val Macro F1** (`best_va_L=0.4054 @ ep 6`).
- **Activation sweep (`Adam lr=0.001`, matched init):** `Sigmoid (Xavier)` achieved lowest val loss (`0.3896`, `0.8576` F1) with the mildest late overfitting vs. `Tanh` (`0.4019`), `ReLU` (`0.4120`), and `Leaky ReLU` (`0.4121`).
- **Learning rate sweep (`Adam`):** `lr=0.1` oscillated (`0.7883` F1); `lr=0.0001` converged smoothly to lowest val loss (`0.3958`).
- **Batch size sweep (`Adam lr=0.001`):** `B=128` ran **2.1× faster** (`1.67s` vs. `3.47s` for `B=16`) at nearly identical Macro F1 (`0.8522` vs. `0.8539`).
- **Weight initialization (`Mini-Batch GD lr=0.05`):** `Random N(0, 0.01)` suffered severe vanishing signal (`0.1238` F1), whereas **`He` (`0.8637`)** and **`Xavier` (`0.8635`)** converged cleanly.
- **Momentum `β` sweep:** `β=0.8` achieved lowest val loss (`0.3846`, `0.8610` F1) vs. `0.9` (`0.3860`) and `0.99` (`0.3918`).

![Activation Comparison](../results/plots/08_activation_comparison.png)
![Learning Rate Comparison](../results/plots/09_learning_rate_comparison.png)
![Batch Size Comparison](../results/plots/10_batch_size_comparison.png)
![Weight Initialization Comparison](../results/plots/11_init_comparison.png)

---

## 9. Regularization & Generalization Analysis (Task 8)

Evaluated on the higher-dimensional **`1,500`-dim Word TF-IDF** space (`scripts/regularize_dnn.py`, `N_train = 2,279` scaling):

| Technique | Epochs (Best) | Train Loss | Val Loss | Gen Gap | Val Macro F1 | Sparsity | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Underfit `[16] lr=1e-4`** | 50 (50) | 0.7206 | 0.8433 | +0.1227 | 0.7561 | 0.7% | 1.35s |
| **None (Unregularized)** | 50 (50) | 0.0033 | 0.9724 | +0.9691 | 0.8207 | 1.3% | 28.86s |
| **L1 (`λ=0.05`)** | 50 (50) | 0.0052 | 0.7979 | +0.7927 | 0.8223 | **65.9%** | 41.67s |
| **L2 (`λ=2.0`)** | 50 (50) | 0.0162 | 0.6047 | +0.5885 | 0.8184 | 6.1% | 31.75s |
| **Inverted Dropout (`p=0.3`)** | 50 (50) | 0.0025 | 0.9589 | +0.9564 | 0.8296 | 1.1% | 28.55s |
| **Early Stopping (`p=8`)** | 11 (3) | 0.1128 | **0.4241** | **+0.3114** | **0.8493** | 1.6% | **6.11s** |
| **Combined (`L2+DO+ES`)** | 13 (5) | 0.0860 | 0.4308 | +0.3448 | 0.8430 | 2.9% | 8.09s |

- **L1 (`λ=0.1` reached `69.1%` sparsity)** acted as implicit feature selection; **L2 (`λ=2.0`)** slashed val loss by **38%**; **Early Stopping** cut val loss by **56%**, raised Macro F1 by **+2.9 pts**, and ran **4.7× faster**.
- Overall best validation DNN saved to `results/models/dnn_best.npz`: **`SVD-200 [32, 32, 32, 32] Tanh + L2(0.5) + Dropout(0.2) + Early Stopping`** (**`0.8576` Val Macro F1**, `0.4088` val loss, **`0.69s`**).

![Overfitting Analysis](../results/plots/12_overfitting_analysis.png)
![Regularization Comparison](../results/plots/13_regularization_comparison.png)

---

## 10. Final Evaluation, Anti-Source-Bias Audit & Error Analysis (Task 9)

### 10.1 Independent Test Set Comparison (`N = 489`, untouched until Phase 9)

| Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | OvR AUC | Train (s) | Inf (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SVM** *(calibrated LinearSVC)* | **0.9100** | **0.9141** | **0.9018** | **0.9063** | **0.9096** | **0.9875** | 0.370 | 32.10 |
| Logistic Regression | 0.8916 | 0.8954 | 0.8850 | 0.8889 | 0.8919 | 0.9863 | 0.735 | 29.35 |
| **DNN – Best configuration** | **0.8834** | **0.8892** | **0.8767** | **0.8815** | **0.8839** | **0.9828** | 0.690 | 0.81 |
| DNN – SGD | 0.8834 | 0.8850 | 0.8768 | 0.8802 | 0.8837 | 0.9828 | 22.738 | 0.64 |
| DNN – Momentum | 0.8814 | 0.8776 | 0.8751 | 0.8761 | 0.8808 | 0.9836 | 1.660 | 0.73 |
| Naive Bayes (`MultinomialNB`) | 0.8773 | 0.8777 | 0.8736 | 0.8748 | 0.8768 | 0.9854 | 0.239 | 30.34 |
| DNN – Mini-Batch GD | 0.8773 | 0.8824 | 0.8667 | 0.8724 | 0.8774 | 0.9832 | 1.567 | 0.62 |
| DNN – Adam | 0.8671 | 0.8728 | 0.8641 | 0.8677 | 0.8673 | 0.9788 | 2.557 | 0.66 |
| DNN – RMSProp | 0.8609 | 0.8625 | 0.8584 | 0.8600 | 0.8609 | 0.9794 | 1.922 | 0.75 |
| K-Nearest Neighbors | 0.8609 | 0.8660 | 0.8549 | 0.8589 | 0.8610 | 0.9798 | 0.232 | 63.64 |
| Random Forest | 0.8221 | 0.8541 | 0.8100 | 0.8219 | 0.8248 | 0.9733 | 1.313 | 93.65 |
| Decision Tree | 0.7689 | 0.7894 | 0.7617 | 0.7706 | 0.7723 | 0.8575 | **0.210** | 5.49 |
| DNN – Batch GD | 0.4151 | 0.3889 | 0.3836 | 0.3541 | 0.3809 | 0.7478 | 1.335 | 0.87 |

*Inference timing note:* ML times include raw-text vectorization + prediction (`29–94 ms` for `489` rows); DNN times measure the pure NumPy forward pass on pre-computed `SVD-200` features (`0.62–0.87 ms`).

![ML vs DNN Performance](../results/plots/14_ml_vs_dnn_performance.png)
![Confusion Matrices](../results/plots/15_confusion_matrices.png)
![Training Time Comparison](../results/plots/16_training_time_comparison.png)
![ROC Curves](../results/plots/17_roc_curves_best_models.png)

### 10.2 Anti-Source-Bias Audit (Per-Source & Per-Content-Type)
| Subset | `n_test` | SVM Accuracy | Best DNN Accuracy |
|---|---:|---:|---:|
| `abp_punjabi` | 294 | 0.9218 | 0.8980 |
| `tv9_punjabi` | 169 | 0.8994 | 0.8876 |
| `punjabi_tribune` | 11 | 0.8182 | 0.5455 |
| `punjabi_jagran` | 7 | 0.8571 | 0.7143 |
| `jagbani` | 6 | 0.8333 | 0.8333 |
| `ptc_news` *(Politics articles)* | 2 | **1.0000** | **1.0000** |
| `article` *(all 6 classes)* | 402 | 0.9129 | 0.8856 |
| `video` *(Politics only)* | 87 | 0.8966 | 0.8736 |

The two largest portals (`abp_punjabi` and `tv9_punjabi`) perform within **~1.0–2.2 points** of each other for both models, showing strong topic generalization rather than publisher-style memorization. On the smaller `punjabi_tribune` subset (`n=11`), sparse `word_char_tfidf` SVM generalized better than compressed `SVD-200` DNN.

### 10.3 Qualitative Error Analysis
Across `489` test headlines: SVM made **`44` errors** (`91.0%` acc), Best DNN made **`57` errors** (`88.3%` acc) — **`31` both wrong**, **`26` SVM-only right**, and **`13` DNN-only right**. Top SVM confusion pairs: `Entertainment → Politics (7)`, `Agriculture → Politics (5)`, `Agriculture → Business (5)`.

| ID | True → Pred (SVM / DNN) | Cleaned Headline (Gurmukhi) & English Gloss | Root Cause |
|---|---|---|---|
| `pn_01224` | Agri → Pol / Pol | ਸੰਤ ਸੀਚੇਵਾਲ ਰਾਜ ਸਭਾ ਚੁੱਕਿਆ ਬਾਗਬਾਨੀ ਮੁੱਦਾ ਬਾਗਾਂ ਮੁਆਵਜ਼ੇ ਚੁੱਕੀ ਮੰਗ *(Seechewal raises orchard compensation in Rajya Sabha)* | True cross-domain overlap (parliament + farming) |
| `pn_01283` | Agri → Bus / Bus | mango price ਦੁਨੀਆ ਮਹਿੰਗਾ ਅੰਬ ਕੀਮਤ ਲੱਖ ਰੁਪਏ ਪ੍ਰਤੀ ਕਿਲੋ ਖਾਸੀਅਤ *(World's most expensive mango price per kg)* | Crop vs. market-price overlap |
| `pn_01689` | Ent → Bus / Bus | ਵਿਵਾਦ giva ਵਾਪਸ ਕ੍ਰਿਤੀ ਸੈਨਨ ਰੱਖੜੀ ਐਡ ਟ੍ਰੋਲਿੰਗ ਕੰਪਨੀ ਸਟੇਟਮੈਂਟ *(Giva pulls Kriti Sanon ad after trolling)* | Celebrity vs. corporate PR overlap |
| `pn_00644` | Sports → Pol / Ent | ਜ਼ਖਮੀ ਫੌਂਸੇਕਾ ਬ੍ਰਿਸਬੇਨ ਇੰਟਰਨੈਸ਼ਨਲ ਹਟਿਆ *(Injured Fonseca withdraws from Brisbane International)* | Rare/OOV foreign tennis names |
| `pn_02152` | Bus → **Agri** / **Bus ✓** | ਯੂਰੀਆ ਉਤਪਾਦਨ ਆਤਮਨਿਰਭਰਤਾ ਭਾਰਤ ਕਦਮ ਨਵੇਂ ਪਲਾਂਟਾਂ ਮਨਜ਼ੂਰੀ *(Approval of new urea manufacturing plants)* | SVM latched onto `ਯੂਰੀਆ`; DNN captured manufacturing |
| `pn_00243` | Pol → **Edu** / **Pol ✓** | ਪੰਜਾਬ ਯੁਨੀਵਰਸਿਟੀ ਹੋਏਗਾ ਕੇਂਦਰ ਸਰਕਾਰ ਕਬਜ਼ਾ *(Will Centre take control of Panjab University?)* | SVM latched onto `ਯੁਨੀਵਰਸਿਟੀ`; DNN captured governance |
| `pn_00626` | Sports → **Sports ✓** / **Bus** | archery ਨਿਸ਼ਠਾ ਦੇਵਾਂਸ਼ ਸੋਨ ਤਗ਼ਮਿਆਂ ਹੈਟ੍ਰਿਕ *(Archery: gold-medal hat-trick)* | SVM char n-grams caught `archery`; SVD DNN confused `ਸੋਨ` (gold medal) with `ਸੋਨਾ` (gold price) |

---

## 11. Limitations, Future Work & Conclusions

### Limitations
1. **`Politics` portal/format skew:** `98.3%` from `abp_punjabi` and `96.5%` video titles (though `ptc_news` articles scored `2/2` and stripping tags removed explicit publisher leaks).
2. **No Gurmukhi lemmatizer/stemmer:** Inflected forms like `ਕਿਸਾਨ` / `ਕਿਸਾਨਾਂ` and `ਸੋਨਾ` / `ਸੋਨੇ` remain separate word tokens (partially mitigated by `char_wb` 3–5 grams).
3. **Matplotlib shaping:** Windows `Nirmala UI` avoids tofu boxes but lacks HarfBuzz reordering for pre-base `ਿ` matras.
4. **CPU budget for DNN input:** Best DNN used `SVD-200` rather than the full `21,936`-dim sparse `Word+Char` matrix that gave SVM its +2.5 pt edge.

### Future Work
- Expand `Politics`, `Entertainment`, and `Education` scraping to additional paginating Punjabi portals (e.g., BBC Punjabi RSS/articles) to balance `article` vs. `video`.
- Add Punjabi morphological stemming / subword tokenization and compare against fine-tuned Indic transformers (`l3cube-pune/punjabi-bert`, MuRIL, IndicBERT) as an upper-bound reference.
- Train the scratch NumPy DNN directly with sparse matrix-vector ops on `Word+Char TF-IDF` features + cosine annealing LR schedule.

### Conclusion
On short, real-world Punjabi news headlines, **character-aware linear models (`Calibrated LinearSVC` on `word_char_tfidf`)** remain extraordinarily strong, fast, and data-efficient (`0.9063` Macro F1). Equally importantly, our **from-scratch pure-NumPy DNN** — verified mathematically via `float64` gradient checking and stabilized with **L2 weight decay, inverted dropout, and early stopping** — reached **`0.8815` Macro F1** (`0.9828` OvR ROC-AUC) in **`0.69s`**, beating four of six classical ML models and demonstrating firsthand why optimizer selection, proper `N_train` regularization scaling, and early stopping govern deep learning generalization.

---

## 12. References
1. UCS551 Assignment Specification: *Lab Assignment-Mini Project-UCS551.pdf*.
2. Scraped public news portals (`robots.txt` respected): ABP Punjabi (`punjabi.abplive.com`), TV9 Punjabi (`tv9punjabi.com`), Punjabi Tribune (`punjabitribuneonline.com`), Punjabi Jagran (`punjabijagran.com`), Jagbani (`jagbani.punjabkesari.in`), PTC News (`ptcnews.tv`).
3. Software: Python `3.9.13`, NumPy `2.0.2`, SciPy `1.13.1`, Pandas `2.3.3`, Scikit-learn `1.6.1`, Matplotlib `3.9.4`, Seaborn `0.13.2`, lxml `6.1.2`.
4. Related Indic NLP background (external benchmark reference only, not used as training data): Mirashi et al. (2024), *L3Cube-IndicNews*, arXiv:2401.02254.
