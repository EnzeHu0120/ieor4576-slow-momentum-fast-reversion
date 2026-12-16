"""Build the segmented Phase 1 dataset, causal checks and classical baselines."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project import paths
from project.features import build_base

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=paths.RAW_PANEL)
    build_base(parser.parse_args().input)
