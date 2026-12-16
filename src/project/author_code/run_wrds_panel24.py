"""Command-line entry point and compatibility exports for the panel study."""

import argparse
import sys
from pathlib import Path
from paper67_panel_runtime import digest, require, save_json
from panel_protocol import (
    BASE,
    CPD_PATH,
    FEATURE_PATH,
    LEVEL_PATH,
    LOOKBACKS,
    PROCESSED,
    RESULTS,
    freeze,
    read_table,
)
from panel_features import batches, prepare

from panel_training import train

# These symbols are also used by the Phase 1 GP runner and checkpoint replay.
__all__ = [
    "BASE",
    "CPD_PATH",
    "FEATURE_PATH",
    "LEVEL_PATH",
    "LOOKBACKS",
    "PROCESSED",
    "RESULTS",
    "batches",
    "digest",
    "freeze",
    "read_table",
    "require",
    "save_json",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "prepare",
        help="Build causal segmented features, audit data actions, and run traditional baselines.",
    )
    tr = sub.add_parser(
        "train",
        help="Tune shared original-author LSTMs; optionally include all five CPD lookbacks.",
    )
    tr.add_argument("--model", choices=["lstm", "cpd", "all"], default="lstm")
    tr.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    tr.add_argument(
        "--trials", type=int, default=50, help="Trials for ordinary LSTM and for EACH CPD lookback."
    )
    tr.add_argument("--epochs", type=int, default=300)
    tr.add_argument("--patience", type=int, default=25)
    tr.add_argument("--seed", type=int, default=67)
    tr.add_argument("--output", default="results/wrds_panel24/lstm_seed67")
    tr.add_argument("--validation-only", action="store_true")
    tr.add_argument(
        "--frozen-lstm",
        default="",
        help="Completed matched ordinary LSTM output to include without retraining; only for --model cpd.",
    )
    args = parser.parse_args()
    require(
        Path("mom_trans/data_prep.py").is_file(),
        "Run from the generated runtime using scripts/02_build_dataset.py.",
    )
    sys.path.insert(0, str(Path.cwd()))
    if args.command == "prepare":
        prepare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
