"""Fit and evaluate the replication after step 02."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project.cli import replication_main

if __name__ == "__main__":
    replication_main()
