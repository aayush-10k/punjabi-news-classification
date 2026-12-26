# UCS551 Mini Project — Punjabi News Classification (Short Headlines)

End-to-end data science pipeline comparing **traditional Machine Learning models** against a **Deep Neural Network (DNN) implemented from scratch in pure NumPy** on Punjabi (Gurmukhi) news headlines.

- **Course:** UCS551 — Conversational AI: Accelerated Data Science
- **Assignment Spec:** `Lab Assignment-Mini Project-UCS551.pdf`
- **Master Plan & Live Status Tracker:** [`PROJECT_PLAN.md`](PROJECT_PLAN.md)

## Target Classes
1. Politics
2. Sports
3. Agriculture
4. Entertainment
5. Business
6. Education

## Current Status
**Phase 0 & Phase 1 complete** — **3,260 clean native Gurmukhi headlines** collected across **6 independent `robots.txt`-allowed portals** covering the exact 6 PDF classes (`Politics`: 600, `Sports`: 583, `Agriculture`: 344, `Entertainment`: 533, `Business`: 600, `Education`: 600), with SHA-256 metadata (`data/raw/source_metadata.json`) and a 100-headline manual spot-check (`data/raw/spot_check_100.csv`: 93% strict / 98% broad agreement).

Next: **Phase 2** (EDA, Gurmukhi preprocessing, Matplotlib visualizations, and stratified `train/val/test` splits).

See [`PROJECT_PLAN.md`](PROJECT_PLAN.md) for the full phase-by-phase plan, hard constraints, mandatory visualizations checklist, and deliverables layout.
