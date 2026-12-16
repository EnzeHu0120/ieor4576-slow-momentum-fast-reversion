"""Convert Phase 1 endpoints and paired refits into portable portfolio evidence."""

import json
import shutil

import numpy as np
import pandas as pd

from . import paths
from .analysis_math import net_on_common_intervals
from .execution import replay
from .features import config


def export_intervals(runs=paths.RUNS, output=paths.FRESH):
    """Use the full prediction calendar for turnover before retaining shared dates."""
    source = runs / "supplement_seed67"
    dates = ["signal_date", "target_date"]
    allp = pd.read_csv(source / "all_available_test_asset_predictions.csv", parse_dates=dates)
    common = pd.read_csv(runs / "cpd_seed67/asset_comparison_2019_2020.csv", parse_dates=dates)
    names = ["long_only", "tsmom_annual", "tsmom_blend", "tsmom_monthly", "macd", "lstm"]
    names += [f"lstm_cpd_{k}" for k in config()["cpd_lookbacks"]] + ["lstm_cpd_validated"]
    execution = replay(allp, common)
    raw, turnover, _, _ = net_on_common_intervals(
        allp, common[["segment", "target_date"]], names, cost_bps=()
    )
    prep = json.loads((runs / "preparation/PREPARATION_COMPLETE.json").read_text())
    if len(raw) != prep["common_test_intervals"] or len(common) != prep["common_test_asset_rows"]:
        raise ValueError("The prediction sample differs from the prepared test sample.")
    coverage = pd.DataFrame(
        [
            ("train", prep["training_min_date"], prep["training_max_date"], prep["train_labels"]),
            (
                "validation",
                prep["validation_min_date"],
                prep["validation_max_date"],
                prep["valid_labels"],
            ),
            ("test", str(raw.index.min().date()), str(raw.index.max().date()), len(common)),
        ],
        columns=["split", "first_target", "last_target", "asset_targets"],
    )
    folder = output / "intervals"
    folder.mkdir(parents=True, exist_ok=True)
    raw.to_csv(folder / "gross_common_interval_returns.csv")
    turnover.to_csv(folder / "one_way_turnover_common_intervals.csv")
    execution.to_csv(folder / "execution_daily.csv", index=False)
    coverage.to_csv(output / "sample_coverage.csv", index=False)
    shutil.copyfile(
        source / "validation_selected_checkpoints.csv",
        output / "validation_selected_checkpoints.csv",
    )


def export_seed_evidence(fits=paths.FITS, output=paths.FRESH):
    """Recreate the 60 paired scores, retaining six daily series for the cost grid."""
    study = config()["seed_study"]
    dates = pd.read_csv(output / "intervals/gross_common_interval_returns.csv").target_date
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Expected ordered, distinct test dates.")
    checkpoints = pd.read_csv(output / "validation_selected_checkpoints.csv").dropna(
        subset=["lookback"]
    )
    selected = int(checkpoints.loc[checkpoints.validation_sharpe.idxmax(), "lookback"])
    reference = {}
    rows = []
    for seed in study["seeds"]:
        scores = {bps: {} for bps in study["cost_bps"]}
        for model, lookback in [("lstm", None), ("lstm_cpd_validated", selected)]:
            folder = fits / str(seed)
            csv = folder / f"{model}_daily.csv"
            daily = pd.read_csv(csv)
            fit = json.loads((folder / f"{model}_fit.json").read_text())
            signature = (fit["parameters"], fit["feature_sha256"], fit["tensorflow"])
            if (
                fit["seed"] != seed
                or fit["model"] != model
                or fit["cpd_lookback"] != lookback
                or fit["test_intervals"] != len(dates)
                or signature != reference.setdefault(model, signature)
                or signature[1:] != reference["lstm"][1:]
            ):
                raise ValueError(f"Inconsistent refit metadata for {seed}, {model}.")
            if (
                not daily.target_date.equals(dates)
                or (daily.turnover < 0).any()
                or not np.isfinite(daily[["gross", "turnover"]]).all().all()
            ):
                raise ValueError(f"Bad daily data for {seed}, {model}.")
            for bps, pair in scores.items():
                returns = daily.gross - daily.turnover * bps / 10000
                volatility = returns.std(ddof=1)
                if not volatility > 0:
                    raise ValueError("Cannot calculate Sharpe for constant returns.")
                pair[model] = np.sqrt(252) * returns.mean() / volatility
            if seed in study["daily_seeds"]:
                dest = output / "seed_refits" / str(seed)
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(csv, dest / csv.name)
        for bps, pair in scores.items():
            rows.append(
                dict(
                    seed=seed,
                    cost_bps=bps,
                    **pair,
                    cpd_minus_lstm=pair["lstm_cpd_validated"] - pair["lstm"],
                )
            )
    pd.DataFrame(rows).to_csv(output / "seed60_sharpe.csv", index=False)
