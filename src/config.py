# from pathlib import Path

# # Path to the root repository directory (two levels up from config.py)
# ROOT_DIR = Path(__file__).resolve().parent

# # Path to local data directory
# DATA_DIR = ROOT_DIR / "data"

# # Optional subdirectories for raw vs processed data
# RAW_DATA_DIR = DATA_DIR / "raw"
# PROCESSED_DATA_DIR = DATA_DIR / "processed"


from pathlib import Path

# Project root directory (assumes config.py is in the root or adjust parents accordingly)
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed" # or wherever you store processed outputs
RESULTS_DIR = ROOT_DIR / "results"   # use whatever your root variable is called
RESULTS_DIR.mkdir(exist_ok=True)