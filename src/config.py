"""Project-wide configuration, paths, constants, and PDF-aligned target classes."""

from pathlib import Path

# Reproducibility
SEED = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
FEATURES_DIR = DATA_DIR / "features"

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORT_DIR = PROJECT_ROOT / "report"

RAW_CSV_PATH = RAW_DATA_DIR / "punjabi_news_raw.csv"
SOURCE_METADATA_PATH = RAW_DATA_DIR / "source_metadata.json"
CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "punjabi_news_cleaned.csv"

# Exact 6 classes from UCS551 assignment PDF (p. 5, Idea #1: Punjabi News Classification)
TARGET_CLASSES = [
    "Politics",
    "Sports",
    "Agriculture",
    "Entertainment",
    "Business",
    "Education",
]

LABEL_TO_ID = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(TARGET_CLASSES)}

# Scraping / collection defaults (polite rate limiting)
TARGET_TOTAL_SAMPLES = 3600  # 600 per class target (PDF recommends 3,000-5,000)
TARGET_PER_CLASS = 600
REQUEST_TIMEOUT_SEC = 15
REQUEST_DELAY_MIN_SEC = 1.0
REQUEST_DELAY_MAX_SEC = 2.0
USER_AGENT = (
    "UCS551-AcademicResearchBot/1.0 "
    "(Educational NLP project; public Punjabi news headlines; no PII)"
)


def ensure_directories() -> None:
    """Create all project directories if they do not exist."""
    for path in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXTERNAL_DATA_DIR,
        FEATURES_DIR,
        SCRIPTS_DIR,
        NOTEBOOKS_DIR,
        TABLES_DIR,
        METRICS_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        REPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
