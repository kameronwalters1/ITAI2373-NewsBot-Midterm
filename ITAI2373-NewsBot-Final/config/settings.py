"""Central, environment-driven configuration for NewsBot."""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RESULTS_DIR = DATA_DIR / "results"
SAMPLE_DATA = RAW_DATA_DIR / "sample_news.csv"
DEFAULT_TOPIC_COUNT = int(os.getenv("NEWSBOT_TOPIC_COUNT", "5"))
MAX_ARTICLE_CHARS = int(os.getenv("NEWSBOT_MAX_ARTICLE_CHARS", "20000"))
