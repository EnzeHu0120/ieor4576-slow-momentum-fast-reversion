"""One command for the public rebuild or the licensed 24-market experiment."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from . import paths
from .data import acquire, add_source_options
from .evaluation import export_intervals, export_seed_evidence
from .features import build_base, build_cpd
from .final_results import rebuild, replication_tables
from .models import check_validation_selection, fit, supplement
from .seed_study import refit_all


def add_training_options(parser):
    parser.add_argument("--device", choices=["cpu", "gpu"], help="Device for the model search.")
    parser.add_argument("--workers", type=int, help="Number of parallel GP workers.")


def replicate(device=None, workers=None):
    """Step 03. Start with the segmented series from step 02."""
    if not (paths.RUNS / "preparation/PREPARATION_COMPLETE.json").is_file():
        raise FileNotFoundError("First run scripts/02_build_dataset.py.")
    if any(find_spec(name) is None for name in ("tensorflow", "gpflow", "tf_keras", "keras_tuner")):
        raise RuntimeError("Install the full extra before fitting models.")
    build_cpd(workers)
    fit("lstm", device)
    fit("cpd", device)
    count = check_validation_selection()
    print(f"Verified {count} validation trial histories.", flush=True)
    supplement(device)
    export_intervals()


def extend(full):
    """Step 04. All primary inputs must come from the same experiment."""
    if full:
        if not (paths.FRESH / "intervals/execution_daily.csv").is_file():
            raise FileNotFoundError("First run scripts/03_replicate.py.")
        refit_all()
        export_seed_evidence()
        rebuild(paths.FRESH)
    else:
        rebuild(paths.EVIDENCE)


def replication_main():
    parser = argparse.ArgumentParser(description="Fit and evaluate the 24-market replication.")
    add_training_options(parser)
    replicate(**vars(parser.parse_args()))
    replication_tables(paths.FRESH)


def extension_main():
    parser = argparse.ArgumentParser(description="Build the extension and its matched baselines.")
    parser.add_argument(
        "--full", action="store_true", help="Refit all pairs using step 03 outputs."
    )
    extend(parser.parse_args().full)


def holdout(full=False, workers=None, archive=None):
    """Keep the archived and freshly trained paths separate."""
    from .holdout import FILE, import_portfolios, report

    if full:
        from .holdout_scoring import run_fresh

        report(paths.FRESH, run_fresh(workers))
    elif archive is not None:
        stats = import_portfolios(archive)
        report(paths.EVIDENCE, stats)
        local = paths.DATA / "processed/portfolio_import"
        local.mkdir(parents=True, exist_ok=True)
        stats.to_csv(local / FILE, index=False)
    else:
        report(paths.EVIDENCE)


def holdout_main():
    parser = argparse.ArgumentParser(
        description="Compare the original, early 2021 and combined samples."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--full", action="store_true", help="Use the step 04 checkpoints and WRDS panel."
    )
    source.add_argument(
        "--archive", type=Path, help="Recompute moments from the original portfolio ZIP."
    )
    parser.add_argument("--workers", type=int, help="Number of CPU workers for the new GP fits.")
    args = parser.parse_args()
    if args.workers is not None and (not args.full or args.workers < 1):
        parser.error("--workers requires --full and a positive integer.")
    holdout(args.full, args.workers, args.archive)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run from WRDS through paired refits.")
    add_source_options(parser)
    add_training_options(parser)
    args = parser.parse_args(argv)
    if not args.full:
        if any(x is not None for k, x in vars(args).items() if k != "full"):
            parser.error("Data and model options require --full.")
        extend(False)
        holdout()
        return
    live = args.schema is not None or args.metadata_table is not None
    if live and args.export is not None:
        parser.error("Choose either a WRDS export or live database options.")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive.")
    if args.export is not None or live or not paths.RAW_PANEL.exists():
        acquire(export=args.export, schema=args.schema, metadata_table=args.metadata_table)
    build_base()
    replicate(args.device, args.workers)
    extend(True)
    holdout(True, args.workers)
