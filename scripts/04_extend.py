"""Rebuild matched execution and cost comparisons alongside their replication baselines."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project.final_results import rebuild

if __name__ == "__main__":
    rebuild()
