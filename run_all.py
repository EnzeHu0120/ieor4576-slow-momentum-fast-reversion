"""Recompute the replication and extension exhibits from portfolio-level time series."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from project.final_results import rebuild

if __name__ == "__main__":
    rebuild()
