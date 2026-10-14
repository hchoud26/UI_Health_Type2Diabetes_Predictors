from pathlib import Path

# Path to the root repository directory (two levels up from config.py)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# Path to local data directory
DATA_DIR = ROOT_DIR / "data"

# Optional subdirectories for raw vs processed data
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"