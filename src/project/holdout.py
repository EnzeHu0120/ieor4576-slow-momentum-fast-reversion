"""Three evaluation windows for the same 60 pairs and one long-only portfolio.

Store additive portfolio statistics, never contract prices or model weights.
The original and added samples are disjoint. Their union must be pooled before
calculating any Sharpe ratio, including the one for the long-only benchmark.
"""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t

from . import paths
from .features import config

MODELS = ("lstm", "lstm_cpd_validated")
ORIGINAL, ADDED, COMBINED = "2019–2020", "2021 to March 26", "Combined"
FILE = "holdout_2021_moments.csv"
TOTALS = ["intervals", "gross_sum", "turnover_sum", "gross_sq", "turnover_sq", "gross_turnover"]


def moments(daily):
    """Sufficient statistics of gross return g and one-way turnover u."""
    if (
        len(daily) < 2
        or not np.isfinite(daily[["gross", "turnover"]]).all().all()
        or daily.turnover.lt(0).any()
    ):
        raise ValueError("Invalid portfolio returns or turnover.")
    g, u = daily.gross.to_numpy(), daily.turnover.to_numpy()
    return dict(zip(TOTALS, [len(g), g.sum(), u.sum(), g @ g, u @ u, g @ u]))


def sharpe(stats, bps):
    """Annualized sample Sharpe of g - c*u, with the cross term in the variance."""
    c = bps / 10_000
    n = stats["intervals"]
    if np.any(n < 2):
        raise ValueError("At least two returns are required.")
    total = stats["gross_sum"] - c * stats["turnover_sum"]
    squares = stats["gross_sq"] - 2 * c * stats["gross_turnover"] + c**2 * stats["turnover_sq"]
    variance = (squares - total**2 / n) / (n - 1)
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError("Undefined net return variance.")
    return np.sqrt(252) * (total / n) / np.sqrt(variance)


def aggregate(load, reference_dates, cfg):
    """Convert a common daily panel to two rows per portfolio. Seed 0 denotes long-only."""
    spec = cfg["holdout"]
    dates = None
    rows = []
    pairs = [(s, m) for s in cfg["seed_study"]["seeds"] for m in MODELS]
    for seed, model in [(0, "long_only"), *pairs]:
        daily = load(seed, model)
        if dates is None:
            dates = daily.index
            original = dates <= pd.Timestamp(cfg["sample"]["test_end"])
            new = dates[~original]
            if (
                not dates.is_unique
                or not dates.is_monotonic_increasing
                or not dates[original].equals(reference_dates)
                or len(new) != spec["archived_intervals"]
                or new[0] != pd.Timestamp(spec["archived_first_target"])
                or new[-1] != pd.Timestamp(spec["through"])
            ):
                raise ValueError("Unexpected original or added test calendar.")
        if not daily.index.equals(dates):
            raise ValueError(f"Calendar mismatch for {model}, seed {seed}.")
        for period, keep in [(ORIGINAL, original), (ADDED, ~original)]:
            rows.append(dict(seed=seed, model=model, period=period, **moments(daily.loc[keep])))
    return pd.DataFrame(rows)


def import_portfolios(archive):
    """Import only known daily portfolio members from the historical ZIP, in memory."""
    with ZipFile(archive) as package:

        def read(seed, model):
            name = "long.csv" if seed == 0 else f"daily/{seed}_{model}.csv"
            with package.open(name) as member:
                return pd.read_csv(member, parse_dates=["target_date"], index_col="target_date")

        return aggregate(read, baseline(paths.EVIDENCE).index, config())


def baseline(evidence):
    """Read the main replication's benchmark on its common calendar."""
    folder = evidence / "intervals"
    sources = {
        "gross": "gross_common_interval_returns.csv",
        "turnover": "one_way_turnover_common_intervals.csv",
    }
    return pd.DataFrame(
        {
            label: pd.read_csv(folder / name, index_col="target_date", parse_dates=True).long_only
            for label, name in sources.items()
        }
    )


def calculate(stats, reference, long_only, cfg):
    """Recompute period Sharpe, paired differences, t intervals and win counts."""
    seeds = cfg["seed_study"]["seeds"]
    costs = cfg["seed_study"]["cost_bps"]
    keys = [(0, "long_only")] + [(s, m) for s in seeds for m in MODELS]
    expected = pd.MultiIndex.from_tuples(
        [(p, s, m) for p in (ORIGINAL, ADDED) for s, m in keys],
        names=["period", "seed", "model"],
    )
    frame = stats.set_index(expected.names, verify_integrity=True)[TOTALS].sort_index()
    if not frame.index.equals(expected.sort_values()) or not np.isfinite(frame).all().all():
        raise ValueError("Expected exactly two periods for each pair and benchmark.")
    if (frame[["turnover_sum", "turnover_sq", "gross_sq"]] < 0).any().any():
        raise ValueError("Invalid portfolio moments.")
    old, new = frame.loc[ORIGINAL], frame.loc[ADDED]
    if (
        not old.intervals.eq(len(long_only)).all()
        or not new.intervals.eq(cfg["holdout"]["archived_intervals"]).all()
    ):
        raise ValueError("Incorrect interval counts in the matched sample.")
    np.testing.assert_allclose(
        old.loc[(0, "long_only")], list(moments(long_only).values()), rtol=1e-11, atol=1e-11
    )
    records, summaries = [], []
    for period, data in [(ORIGINAL, old), (ADDED, new), (COMBINED, old + new)]:
        n = int(data.intervals.iloc[0])
        for cost in costs:
            scores = sharpe(data, cost)
            pairs = scores.unstack("model").loc[seeds, list(MODELS)].copy()
            pairs["long_only"] = scores.loc[0, "long_only"]
            diff = pairs[MODELS[1]] - pairs.lstm
            margin = t.ppf(0.975, len(pairs) - 1) * diff.sem()
            mean = diff.mean()
            summaries.append(
                {
                    "period": period,
                    "intervals": n,
                    "cost_bps": cost,
                    "mean_lstm": pairs.lstm.mean(),
                    "mean_cpd": pairs[MODELS[1]].mean(),
                    "long_only": pairs.long_only.iloc[0],
                    "cpd_minus_lstm": mean,
                    "ci_low": mean - margin,
                    "ci_high": mean + margin,
                    "wins_lstm": (diff > 0).sum(),
                    "wins_long": (pairs[MODELS[1]] > pairs.long_only).sum(),
                }
            )
            records.append(pairs.reset_index().assign(period=period, intervals=n, cost_bps=cost))
    fields = ["seed", "period", "intervals", "cost_bps", *MODELS, "long_only"]
    detail = pd.concat(records)[fields].sort_values("seed", kind="stable", ignore_index=True)
    detail.columns.name = None
    # Catch a swapped seed, different baseline run or changed cost convention.
    order = ["seed", "cost_bps"]
    original = detail[detail.period.eq(ORIGINAL)].set_index(order).sort_index()
    pd.testing.assert_frame_equal(
        original[list(MODELS)],
        reference.set_index(order).sort_index()[list(MODELS)],
        check_exact=False,
        atol=1e-10,
        rtol=1e-10,
    )
    return detail, pd.DataFrame(summaries)


def report(evidence=paths.EVIDENCE, stats=None):
    """Write exactly the same reports for the quick and fresh-data paths."""
    if stats is None:
        stats = pd.read_csv(evidence / FILE, float_precision="round_trip")
    ref = pd.read_csv(evidence / "seed60_sharpe.csv")
    detail, summary = calculate(stats, ref, baseline(evidence), config())
    output = paths.EXTENSION / "tables"
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "holdout_2021_by_seed.csv", index=False)
    summary.to_csv(output / "holdout_2021_summary.csv", index=False)
    print(
        f"HOLDOUT_OK: {summary.intervals.unique().tolist()} intervals, {len(detail)} seed/period/cost rows."
    )
    return detail, summary
