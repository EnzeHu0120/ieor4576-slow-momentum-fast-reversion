"""All working paths are relative to the checkout, including the private runtime."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_PANEL = DATA / "raw/wrds_panel.csv"
RUNTIME = DATA / "interim/author_runtime"
SNAPSHOT = RUNTIME / "data/raw/wrds_panel24"
RUNS = RUNTIME / "results/wrds_panel24"
PROCESSED = RUNTIME / "data/processed/wrds_panel24"
FITS = DATA / "interim/seed_fits"
FRESH = DATA / "processed/evidence"
EVIDENCE = ROOT / "report/evidence"
TABLES = ROOT / "results/replication/tables"
FIGURES = ROOT / "results/replication/figures"
EXTENSION = ROOT / "results/extension"


def initialize():
    for folder in (TABLES, FIGURES, EXTENSION / "tables", EXTENSION / "figures"):
        folder.mkdir(parents=True, exist_ok=True)
