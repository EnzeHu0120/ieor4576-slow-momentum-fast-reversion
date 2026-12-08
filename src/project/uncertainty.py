"""Paired circular-block intervals, conditional on the fitted Phase 1 positions."""

import numpy as np
import pandas as pd


def diagnostics(gross, turnover, grid, settings):
    pair = ["lstm_cpd_validated", "lstm"]
    n = len(gross)
    seed = settings["seed"]
    draws = settings["draws"]
    periods = []
    intervals = []

    def delta(x, axis):
        s = np.sqrt(252) * x.mean(axis=axis) / x.std(axis=axis, ddof=1)
        return s[..., 0] - s[..., 1]

    for cost in grid:
        daily = gross[pair] - cost * 1e-4 * turnover[pair]
        for year, sample in daily.groupby(daily.index.year):
            periods.append(
                dict(
                    year=year,
                    cost_bps=cost,
                    intervals=len(sample),
                    cpd_minus_lstm=delta(sample.to_numpy(), 0),
                )
            )
        for length in settings["block_sessions"]:
            # Reuse identical resamples across costs to preserve comparisons.
            rng = np.random.default_rng(seed)
            starts = rng.integers(0, n, size=(draws, (n + length - 1) // length))
            idx = ((starts[:, :, None] + np.arange(length)) % n).reshape(draws, -1)[
                :, :n
            ]
            diffs = delta(daily.to_numpy()[idx], 1)
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            intervals.append(
                dict(
                    cost_bps=cost,
                    block_sessions=length,
                    draws=draws,
                    cpd_minus_lstm=delta(daily.to_numpy(), 0),
                    lower_95=lo,
                    upper_95=hi,
                )
            )
    return pd.DataFrame(periods), pd.DataFrame(intervals)
