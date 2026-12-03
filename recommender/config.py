"""Settings shared by every part."""

from pathlib import Path

# relative to this file, so commands work from any folder
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "ml-latest-small"
RESULTS_DIR = ROOT / "results"

MIN_RATINGS = 10
LIKE_THRESHOLD = 4.0
TEST_FRACTION = 0.2
SEED = 42
TOP_N = 10
