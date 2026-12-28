"""Project paths resolved from this file, independent of the launch directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "script"
TOOLS_DIR = ROOT / "tools"
DATA_DIR = ROOT / "data"
RAWDATA_DIR = DATA_DIR / "rawdata"
LOPO_DIR = DATA_DIR / "LOPO"  # Fixed four-patient holdout in the current dataset.
SAMPLES_FILE = DATA_DIR / "samples.csv"
TILES_DIR = DATA_DIR / "tiles"
CHECK_DIR = TOOLS_DIR / "check"
