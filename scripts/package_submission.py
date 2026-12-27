"""Build a clean single ZIP submission containing all 9 UCS551 PDF deliverables.

Excludes .git, __pycache__, .ipynb_checkpoints, temp files, and previous ZIPs.
Verifies every required deliverable path is present inside the created archive.

Usage:
  python scripts/package_submission.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_NAME = "UCS551_Punjabi_News_Classification_Submission.zip"
OUT_ZIP = PROJECT_ROOT / ZIP_NAME

INCLUDE_FILES = [
    "README.md",
    "requirements.txt",
    "PROJECT_PLAN.md",
    "report/project_report.md",
    "scripts/collect_data.py",
    "scripts/audit_raw_data.py",
    "scripts/check_environment.py",
    "scripts/run_phase2.py",
    "scripts/run_phase3.py",
    "scripts/run_phase4.py",
    "scripts/run_phase6.py",
    "scripts/run_phase7.py",
    "scripts/run_phase8.py",
    "scripts/run_phase9.py",
    "scripts/package_submission.py",
    "notebooks/01_preprocessing_eda_features.ipynb",
    "notebooks/02_ml_models.ipynb",
    "notebooks/03_dnn_scratch_experiments.ipynb",
]

INCLUDE_DIRS = [
    "data/raw",
    "data/processed",
    "src",
    "results/tables",
    "results/metrics",
    "results/models",
    "results/plots",
]

EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".zip"}

REQUIRED_ARCHIVE_CHECKS = [
    "data/raw/punjabi_news_raw.csv",
    "data/raw/source_metadata.json",
    "data/raw/annotation_guide.md",
    "data/raw/spot_check_100.csv",
    "data/processed/punjabi_news_cleaned.csv",
    "data/processed/train.csv",
    "data/processed/val.csv",
    "data/processed/test.csv",
    "scripts/collect_data.py",
    "notebooks/01_preprocessing_eda_features.ipynb",
    "notebooks/02_ml_models.ipynb",
    "notebooks/03_dnn_scratch_experiments.ipynb",
    "src/optimizers.py",
    "src/dnn.py",
    "results/tables/final_comparison_full.csv",
    "results/tables/final_comparison_pdf_format.csv",
    "results/plots/06_optimizer_comparison_mandatory.png",
    "results/plots/08_activation_comparison.png",
    "results/plots/12_overfitting_analysis.png",
    "results/plots/14_ml_vs_dnn_performance.png",
    "report/project_report.md",
]


def main() -> None:
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    files_to_add = []
    for rel in INCLUDE_FILES:
        fp = PROJECT_ROOT / rel
        if fp.is_file():
            files_to_add.append(fp)
        else:
            print(f"[WARN] Missing optional/expected file: {rel}")

    for rel_dir in INCLUDE_DIRS:
        dp = PROJECT_ROOT / rel_dir
        if not dp.is_dir():
            print(f"[WARN] Missing dir: {rel_dir}")
            continue
        for fp in sorted(dp.rglob("*")):
            if not fp.is_file():
                continue
            if any(part in EXCLUDE_PARTS for part in fp.parts):
                continue
            if fp.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            files_to_add.append(fp)

    # Deduplicate preserving order
    unique_files = list(dict.fromkeys(files_to_add))
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in unique_files:
            arcname = fp.relative_to(PROJECT_ROOT).as_posix()
            zf.write(fp, arcname=arcname)

    # Verify archive integrity & required deliverables
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad_member = zf.testzip()
        assert bad_member is None, f"Corrupt ZIP entry: {bad_member}"
        names = set(zf.namelist())
        missing = [req for req in REQUIRED_ARCHIVE_CHECKS if req not in names]
        assert not missing, f"Missing required deliverables in ZIP: {missing}"

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"=== SUBMISSION ZIP READY ===")
    print(f"Path:  {OUT_ZIP}")
    print(f"Files: {len(unique_files)}")
    print(f"Size:  {size_mb:.2f} MB")
    print(f"Audit: CRC OK, all {len(REQUIRED_ARCHIVE_CHECKS)}/{len(REQUIRED_ARCHIVE_CHECKS)} required deliverables verified!")


if __name__ == "__main__":
    main()
