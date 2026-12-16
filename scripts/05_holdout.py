"""Rebuild the exploratory 24-market comparison through March 26, 2021."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project.cli import holdout_main

if __name__ == "__main__":
    holdout_main()
