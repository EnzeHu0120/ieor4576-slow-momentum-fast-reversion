"""Rebuild the headline replication and the final cost extension using portfolio evidence."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t

from . import paths
from .analysis_math import metrics, summarize, rescale_ex_post
from .features import config
from .plotting import build as replication_figures

EVIDENCE = paths.ROOT / "report/evidence"
CPD = "lstm_cpd_validated"
MODELS = ["lstm", CPD]
NAMES = {
    "long_only": "Long Only",
    "macd": "MACD",
    "tsmom_annual": "TSMOM w=0",
    "tsmom_blend": "TSMOM w=0.5",
    "tsmom_monthly": "TSMOM w=1",
    "lstm": "LSTM",
    CPD: "LSTM-CPD-Optimised",
    **{f"lstm_cpd_{k}": f"LSTM-CPD-{k}" for k in [10, 21, 63, 126, 252]},
}


def intervals(filename):
    frame = pd.read_csv(
        EVIDENCE / "intervals" / filename, index_col="target_date", parse_dates=True
    )
    if (
        frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
        or not np.isfinite(frame).all().all()
    ):
        raise ValueError(f"Invalid dated evidence in {filename}")
    return frame


def exhibit(gross):
    published = pd.read_csv(paths.ROOT / "configs/published_exhibits.csv")
    published = published.loc[published.exhibit.eq(3)].set_index("strategy")
    observed = (
        summarize(gross)
        .set_index("strategy")
        .rename(
            index=NAMES,
            columns={
                "sharpe_ratio": "sharpe",
                "downside_risk": "downside_deviation",
                "sortino_ratio": "sortino",
                "calmar_ratio": "calmar",
                "perc_pos_return": "positive_fraction",
            },
        )
    )
    if set(observed.index) != set(published.index):
        raise ValueError("Different Exhibit 3 strategy coverage.")
    rows = []
    for metric in published.drop(columns="exhibit"):
        x = pd.DataFrame({"paper": published[metric], "wrds24": observed[metric]})
        rows.append(
            x.assign(metric=metric, wrds_minus_paper=x.wrds24 - x.paper).reset_index()
        )
    return pd.concat(rows, ignore_index=True)


def cost_table(gross, turnover, grid):
    rows = []
    for strategy in gross:
        for cost in grid:
            net = gross[strategy] - cost * 1e-4 * turnover[strategy]
            rows.append(
                {
                    "strategy": strategy,
                    "cost_bps": cost,
                    "mean_daily_one_way_turnover": turnover[strategy].mean(),
                    "annualized_cost_drag": 252
                    * cost
                    * 1e-4
                    * turnover[strategy].mean(),
                    **metrics(net),
                }
            )
    return pd.DataFrame(rows)


def thresholds(gross, turnover, grid):
    def sharpe(strategy, cost):
        r = gross[strategy] - cost * 1e-4 * turnover[strategy]
        return np.sqrt(252) * r.mean() / r.std(ddof=1)

    rows = []
    for reference in ["lstm", "long_only", "zero"]:

        def difference(c):
            return sharpe(CPD, c) - (0 if reference == "zero" else sharpe(reference, c))

        values = [difference(c) for c in grid]
        roots = [a for a, v in zip(grid, values) if v == 0]
        roots.extend(
            brentq(difference, a, b)
            for a, b, u, v in zip(grid, grid[1:], values, values[1:])
            if u * v < 0
        )
        for root in roots or [None]:
            rows.append(
                dict(
                    reference=reference,
                    cost_bps=root,
                    min_tested_bps=min(grid),
                    max_tested_bps=max(grid),
                    interpretation="crossing"
                    if root is not None
                    else "no sign change on tested grid",
                )
            )
    return pd.DataFrame(rows)


def seed_results(gross, turnover, grid, seeds):
    sets = [("phase1_search_67", gross[MODELS], turnover[MODELS])]
    for seed in seeds:
        panels = {
            m: pd.read_csv(
                EVIDENCE / f"seed_refits/{seed}/{m}_daily.csv",
                index_col="target_date",
                parse_dates=True,
            )
            for m in MODELS
        }
        for df in panels.values():
            if (
                not df.index.equals(gross.index)
                or not np.isfinite(df).all().all()
                or (df.turnover < 0).any()
            ):
                raise ValueError("Seed refit does not match the reference intervals.")
        sets.append(
            (
                str(seed),
                pd.DataFrame({m: d.gross for m, d in panels.items()}),
                pd.DataFrame({m: d.turnover for m, d in panels.items()}),
            )
        )
    rows = []
    for label, g, t in sets:
        scores = cost_table(g, t, grid).pivot(
            index="cost_bps", columns="strategy", values="sharpe_ratio"
        )
        rows.append(
            scores.assign(
                fit=label, cpd_minus_lstm=scores[CPD] - scores.lstm
            ).reset_index()
        )
    return pd.concat(rows, ignore_index=True)


def seed_summary(detail):
    seeds = list(range(101, 6061, 101))
    expected = pd.MultiIndex.from_product([seeds, [0, 1]], names=["seed", "cost_bps"])
    actual = detail.set_index(["seed", "cost_bps"]).index.sort_values()
    if not actual.equals(expected) or not np.isfinite(detail.to_numpy()).all():
        raise ValueError("Expected 60 unique paired seeds at both cost levels.")
    np.testing.assert_allclose(detail.cpd_minus_lstm, detail[CPD] - detail.lstm, atol=1e-12)
    rows = []
    batches = {"original_30": seeds[:30], "additional_30": seeds[30:], "all_60": seeds}
    for batch, members in batches.items():
        selected = detail[detail.seed.isin(members)]
        for cost in (0, 1):
            group = selected[selected.cost_bps.eq(cost)]
            if len(group) != len(members) or group.seed.nunique() != len(members):
                raise ValueError("Expected one comparison per seed and cost.")
            diff = group.cpd_minus_lstm
            avg = diff.mean()
            margin = t.ppf(0.975, len(diff) - 1) * diff.sem()
            rows.append(dict(batch=batch, cost_bps=cost, pairs=len(diff),
                             mean_lstm=group.lstm.mean(), mean_cpd=group[CPD].mean(),
                             mean_difference=avg, ci95_low=avg-margin, ci95_high=avg+margin,
                             wins=(diff > 0).sum(), ties=(diff == 0).sum(), losses=(diff < 0).sum()))
    return pd.DataFrame(rows)


def matched_costs(gross, turnover, grid):
    saved = pd.read_csv(
        EVIDENCE / "intervals/execution_daily.csv", parse_dates=["target_date"]
    )
    rows = [
        cost_table(gross, turnover, grid).assign(
            scenario="author target, original timing"
        )
    ]
    for delay, data in saved.groupby("delay_sessions"):
        g = data.pivot(index="target_date", columns="strategy", values="gross")
        t = data.pivot(index="target_date", columns="strategy", values="turnover")
        if (
            not g.index.equals(gross.index)
            or not np.isfinite(g).all().all()
            or not np.isfinite(t).all().all()
            or (t < 0).any().any()
        ):
            raise ValueError("Execution evidence does not cover the matched sample.")
        rows.append(
            cost_table(g, t, grid).assign(scenario=f"raw index, {delay}-session delay")
        )
    return pd.concat(rows, ignore_index=True)


def fifty_folds():
    folder = EVIDENCE / "fifty_futures"
    paper = pd.read_csv(folder / "paper_costs_by_fold.csv").assign(
        scenario="paper-style turnover"
    )
    roll = pd.read_csv(folder / "execution_costs_by_fold.csv")
    frame = pd.concat([paper, roll])
    frame = frame[frame.strategy.isin(["LSTM", "LSTM-CPD-Optimised"])]
    main = frame[frame.fold.isin([1995, 2000, 2005, 2010, 2015])]
    group = main.groupby(["strategy", "scenario", "cost_bps"])
    if not group.fold.nunique().eq(5).all() or not group.size().eq(5).all():
        raise ValueError("Incomplete fifty-futures folds.")
    return group.sharpe.mean().rename("mean_test_fold_sharpe").reset_index()


def rebuild():
    from .cross_study import rebuild as cross_study
    from .extension_plots import cost_figure

    paths.initialize()
    cfg = config()
    grid = cfg["cost_bps"]
    gross = intervals("gross_common_interval_returns.csv")
    turnover = intervals("one_way_turnover_common_intervals.csv")
    if (
        not gross.index.equals(turnover.index)
        or not gross.columns.equals(turnover.columns)
        or (turnover < 0).any().any()
    ):
        raise ValueError("Return and turnover inputs differ.")
    rt = paths.TABLES
    et = paths.ROOT / "results/extension/tables"
    gross_table = summarize(gross)
    gross_table.to_csv(rt / "gross_fixed_lookbacks.csv", index=False)
    scaled, factors = rescale_ex_post(gross)
    summarize(scaled).to_csv(rt / "ex_post_15pct_metrics.csv", index=False)
    factors.rename("constant_ex_post_multiplier").to_csv(
        rt / "ex_post_15pct_multipliers.csv"
    )
    scenarios = matched_costs(gross, turnover, grid)
    base = scenarios[scenarios.scenario.eq("author target, original timing")]
    base.to_csv(rt / "cost_sensitivity_0_to_5bps.csv", index=False)
    replication_figures(gross, scaled, base, paths.FIGURES)
    exhibit(gross).to_csv(rt / "paper_vs_replication_exhibit3.csv", index=False)
    cross_study()
    scenarios.to_csv(et / "matched_execution_costs.csv", index=False)
    thresholds(gross, turnover, grid).to_csv(et / "cost_thresholds.csv", index=False)
    from .uncertainty import diagnostics

    annual, paired = diagnostics(gross, turnover, grid, cfg["bootstrap"])
    annual.to_csv(et / "calendar_year_sensitivity.csv", index=False)
    paired.to_csv(et / "paired_block_intervals.csv", index=False)
    seeds = seed_results(gross, turnover, grid, cfg["seed_study"]["seeds"])
    seeds.to_csv(et / "seed_sensitivity.csv", index=False)
    detail = pd.read_csv(EVIDENCE / "seed60_sharpe.csv")
    seed_summary(detail).to_csv(et / "seed60_summary.csv", index=False)
    fifty_folds().to_csv(et / "fifty_futures_costs.csv", index=False)
    cost_figure(scenarios, paths.ROOT / "results/extension/figures/execution_costs.png")
    print(
        f"FINAL_REBUILD_OK: {len(gross)} intervals, {len(NAMES)} Exhibit 3 strategies, {detail.seed.nunique()} paired seeds scored."
    )
