"""Portable paths. Source assets are read from the package, new runs have a separate root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent
SCRIPT_DIR = ROOT / "script"
TOOLS_DIR = PACKAGE / "tools"
CHECK_DIR = TOOLS_DIR / "check"
DATA_DIR = ROOT / "data"
RAWDATA_DIR = DATA_DIR / "Raw_images" / "Development"
LOPO_DIR = DATA_DIR / "Raw_images" / "Holdout"
COHORT_DIR = DATA_DIR / "cohort"
FINAL_SELECTION = COHORT_DIR / "final_selection"
SAMPLES_FILE = FINAL_SELECTION / "samples.csv"
TILES_DIR = DATA_DIR / "tiles"
MODELS = PACKAGE / "02_Trained_Models"
RESULTS = PACKAGE / "03_Results"
SUPPLEMENT = PACKAGE / "04_Supplementary_Materials"
WORK = Path(os.environ.get("IVY_OUTPUT") or PACKAGE / "reproduced").expanduser().resolve()
if WORK == PACKAGE or any(WORK.is_relative_to(p) for p in
        (ROOT, MODELS, RESULTS, SUPPLEMENT, TOOLS_DIR, PACKAGE / "05_Figures")):
    raise ValueError("Choose a separate IVY_OUTPUT directory for new runs.")
