"""Construct matched execution scenarios from all asset endpoints before date filtering."""

import numpy as np
import pandas as pd



STRATEGIES = ["tsmom_annual", "long_only", "lstm", "lstm_cpd_validated"]


def replay(predictions, common, strategies=STRATEGIES, count=24):
    keys = ["segment", "target_date"]
    frame = predictions.sort_values(keys).copy()
    if frame.duplicated(keys).any() or common.duplicated(keys).any():
        raise ValueError("Duplicate endpoint.")
    if (
        not frame.signal_date.lt(frame.target_date).all()
        or not frame.daily_vol.gt(0).all()
    ):
        raise ValueError("Invalid signal chronology or volatility.")
    previous = frame.groupby("segment").target_date.shift()
    if (previous.notna() & previous.ne(frame.signal_date)).any():
        raise ValueError("A segment has a missing return interval.")
    if (
        not np.isfinite(
            frame[
                ["daily_vol", "raw_next_index_return"]
                + [s + "_position" for s in strategies]
            ]
        )
        .all()
        .all()
    ):
        raise ValueError("Invalid return, volatility or position.")
    obs = common[keys].merge(
        frame[keys + ["signal_date", "code"]], validate="one_to_one", how="left"
    )
    days = obs.groupby("target_date")
    if (
        obs.isna().any().any()
        or not days.code.nunique().eq(count).all()
        or not days.size().eq(count).all()
        or not days.signal_date.nunique().eq(1).all()
    ):
        raise ValueError("Unequal asset coverage or interval boundaries.")
    out = []
    for strategy in strategies:
        target = frame[strategy + "_position"] * 0.15 / (np.sqrt(252) * frame.daily_vol)
        for lag in (0, 1):
            held = target.groupby(frame.segment).shift(lag).fillna(0.0)
            last = held.groupby(frame.segment).shift().fillna(0.0)
            asset = frame[keys].assign(
                gross=held * frame.raw_next_index_return, turnover=(held - last).abs()
            )
            retained = common[keys].merge(asset, validate="one_to_one")
            daily = retained.groupby("target_date")[["gross", "turnover"]].sum() / count
            out.append(
                daily.reset_index().assign(strategy=strategy, delay_sessions=lag)
            )
    return pd.concat(out, ignore_index=True)


