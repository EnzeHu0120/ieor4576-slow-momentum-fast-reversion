"""No-WRDS regression tests for the 2021 extension and the two performance slides."""

import numpy as np
import pandas as pd
import pytest

from project import holdout as h
from project import holdout_scoring as scoring
from project import paths
from project.features import config


def test_pooled_sharpe_uses_daily_moments_including_cost_covariance():
    daily = pd.DataFrame(
        {
            "gross": [0.003, -0.002, 0.001, 0.01, -0.02, -0.004, 0.005],
            "turnover": [1.0, 0.5, 0.1, 3.0, 0.5, 3.0, 0.6],
        }
    )
    pooled = pd.Series(h.moments(daily.iloc[:3])) + pd.Series(h.moments(daily.iloc[3:]))
    for bp in (0, 1, 5):
        net = daily.gross - daily.turnover * bp / 10000
        expected = np.sqrt(252) * net.mean() / net.std(ddof=1)
        assert h.sharpe(pooled, bp) == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="turnover"):
        h.moments(daily.assign(turnover=-1.0))


def test_archived_pairs_and_benchmark():
    stats = pd.read_csv(paths.EVIDENCE / h.FILE, float_precision="round_trip")
    ref = pd.read_csv(paths.EVIDENCE / "seed60_sharpe.csv")
    long = h.baseline(paths.EVIDENCE)
    detail, summary = h.calculate(stats, ref, long, config())
    assert len(detail) == 360
    assert not detail.duplicated(["period", "seed", "cost_bps"]).any()
    assert summary.intervals.tolist() == [474, 474, 55, 55, 529, 529]
    assert summary.wins_lstm.tolist() == [54, 55, 14, 15, 55, 54]
    assert summary.wins_long.tolist() == [37, 28, 49, 47, 44, 32]
    np.testing.assert_array_equal(
        summary[["mean_lstm", "mean_cpd", "long_only"]].round(2),
        [
            [0.25, 1.84, 1.68],
            [-0.02, 1.59, 1.66],
            [1.48, 0.66, -0.53],
            [1.09, 0.26, -0.55],
            [0.36, 1.71, 1.42],
            [0.08, 1.44, 1.40],
        ],
    )
    with pytest.raises(ValueError, match="exactly two periods"):
        h.calculate(stats.iloc[1:], ref, long, config())
    bad = stats.copy()
    bad.loc[bad.period == h.ADDED, "intervals"] = 54
    with pytest.raises(ValueError, match="interval counts"):
        h.calculate(bad, ref, long, config())
    with pytest.raises(AssertionError):
        h.calculate(stats, ref.assign(lstm=ref.lstm + 0.1), long, config())


def test_signal_only_gp_window_and_segment_history():
    dates = pd.date_range("2020-12-26", periods=9)
    level = pd.DataFrame(
        {"segment": "a", "signal_date": dates, "position": range(9), "close": np.arange(10.0, 19.0)}
    )
    data = level.iloc[3:8].rename(columns={"position": "source_position"}).copy()
    data["target_date"] = dates[4:9]
    keys, jobs = scoring.gp_inputs(data, level, pd.Timestamp("2020-12-31"), 2, 10)
    assert len(keys) == 4  # one overlap and three new targets
    revised = level.copy()
    revised.loc[8, "close"] *= 2
    _, changed = scoring.gp_inputs(data, revised, pd.Timestamp("2020-12-31"), 2, 10)
    for old, new in zip(jobs, changed):
        np.testing.assert_array_equal(old[0], new[0])
    data = data.assign(code=1)
    cfg = {"sequence_length": 3, "universe_codes": [1], "sample": {"validation_end": "2020-12-31"}}
    x, rows = scoring.test_sequences(data, ["close"], cfg)
    assert x.shape == (3, 3, 1)
    np.testing.assert_array_equal(x[0, :, 0], [13.0, 14.0, 15.0])
    assert rows.shared.all()


def test_turnover_carries_across_year_and_unmatched_days():
    rows = pd.DataFrame(
        {
            "target_date": pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-05"]),
            "segment": ["a"] * 3,
            "shared": [True, False, True],
            "daily_vol": 0.15 / np.sqrt(252),
            "target_returns": 0.01,
        }
    )
    daily = scoring.portfolio(rows, np.array([1, -1, 1]))
    np.testing.assert_allclose(daily.turnover, [0, 2])


def test_paired_calendar_mismatch_is_rejected():
    cfg = config()
    original = h.baseline(paths.EVIDENCE).index
    extra = pd.date_range("2021-01-05", "2021-03-26", periods=55).normalize()
    daily = pd.DataFrame({"gross": 0.01, "turnover": 0.05}, index=original.append(extra))

    def load(seed, model):
        return daily.iloc[:-1] if seed == 101 else daily

    with pytest.raises(ValueError, match="Calendar mismatch"):
        h.aggregate(load, original, cfg)
