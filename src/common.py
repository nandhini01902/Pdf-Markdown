"""Shared paths and helpers."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PDFS = DATA / "pdfs"
REF = DATA / "reference"
KEYS = DATA / "keyfields"
OUT = ROOT / "outputs"      # outputs/<tool>/<page_id>.md + .json
RESULTS = ROOT / "results"


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(DATA / "manifest.csv", dtype=str)
