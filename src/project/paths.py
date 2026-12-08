from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/replication/tables"
FIGURES = ROOT / "results/replication/figures"

def initialize():
    for folder in (TABLES, FIGURES, ROOT/"results/extension/tables", ROOT/"results/extension/figures"):
        folder.mkdir(parents=True, exist_ok=True)
