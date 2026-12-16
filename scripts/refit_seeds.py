"""Worker for the two validation-selected models at one paired seed."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project.features import config
from project.seed_study import fit_pair

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=config()["seed_study"]["seeds"])
    fit_pair(parser.parse_args().seed)
