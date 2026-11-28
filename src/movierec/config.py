"""Project-wide paths and experiment constants."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MOVIEREC_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
ML1M_DIR = RAW_DIR / "ml-1m"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

SEED = 42
TEST_FRACTION = 0.2  # share of each user's most recent ratings that is held out
RELEVANT_RATING = 4  # a held-out rating of 4 or 5 stars counts as a movie the user liked
TOP_K = 10  # length of every recommendation list
