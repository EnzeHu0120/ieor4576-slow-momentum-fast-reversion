"""Construct causal features, batch sequences and align the common sample."""

import json
import warnings
from pathlib import Path
from paper67_panel_runtime import digest, patch_compatibility, require, save_json
from panel_protocol import BASE, FEATURE_PATH, LEVEL_PATH, POLICY, PROCESSED, RAW, RESULTS, freeze


def construct_features(raw, check_prefix=True):
    import numpy as np
    import pandas as pd
    from mom_trans.data_prep import deep_momentum_strategy_features
    from mom_trans.classical_strategies import MACDStrategy

    dates = {int(c): set(g.Date_) for c, g in raw.groupby("CalcSeriesCode")}
    sugar_sessions = dates[8634] & dates[9896]
    parts, levels, actions, checks = [], [], [], []
    for code, group in raw.groupby("CalcSeriesCode", sort=True):
        code = int(code)
        group = group.sort_values("Date_").copy()
        exclude = pd.Series(False, index=group.index)
        if code == 2374:
            exclude = ~group.Date_.isin(sugar_sessions)
        if code in [2374, 8634, 9896]:
            exclude |= group.Date_.eq(pd.Timestamp("2011-01-03"))
        if code == 23163:
            exclude |= group.Date_.eq(pd.Timestamp("2012-04-06"))
        for _, r in group[exclude].iterrows():
            actions.append(
                {
                    "code": code,
                    "date": str(r.Date_.date()),
                    "source_price": float(r.Settlement),
                    "action": "exclude_observation",
                    "reason": (
                        "ICE_documented_2011_special_suspension"
                        if str(r.Date_.date()) == "2011-01-03"
                        else "shared_ICE_softs_session_restriction"
                        if code == 2374
                        else "CME_2012_Good_Friday_settlement_review"
                    ),
                }
            )
        group = group[~exclude].copy()
        gap = group.Date_.diff().dt.days.gt(7)
        boundary = gap.copy()
        if code == 23253:
            boundary |= group.Date_.eq(pd.Timestamp("2017-01-13"))
        for idx in group.index[boundary]:
            actions.append(
                {
                    "code": code,
                    "date": str(group.loc[idx, "Date_"].date()),
                    "source_price": float(group.loc[idx, "Settlement"]),
                    "action": "restart_independent_segment",
                    "reason": "unverified_price_scale_break"
                    if code == 23253 and str(group.loc[idx, "Date_"].date()) == "2017-01-13"
                    else "calendar_gap_above_seven_days",
                }
            )
        group["segment_number"] = boundary.cumsum().astype(int)
        for number, g in group.groupby("segment_number", sort=True):
            segment = "WRDS_%d_SEG%02d" % (code, number)
            p = g.set_index("Date_")[["Settlement"]].rename(columns={"Settlement": "close"})
            require((p.close > 0).all() and np.isfinite(p.close).all(), "Invalid index: " + segment)
            r = p.close.pct_change(fill_method=None)
            require(
                not r.abs().gt(0.30).any(),
                "Unresolved >30% raw index move in "
                + segment
                + "; inspect source before training.",
            )
            level = p.assign(code=code, segment=segment, position=np.arange(len(p)))
            levels.append(level.reset_index().rename(columns={"Date_": "signal_date"}))
            if len(p) < 256:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                f = deep_momentum_strategy_features(p)
            f["target_date"] = p.index.to_series().shift(-1).reindex(f.index)
            f["source_position"] = p.index.get_indexer(f.index)
            f = f[f.source_position.ge(253) & f.target_date.notna()].copy()
            if f.empty:
                continue
            if check_prefix:
                for cutoff in ["2016-12-30", "2018-12-31", "2020-12-31"]:
                    prefix_p = p.loc[:cutoff]
                    if len(prefix_p) < 256:
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)
                        prefix_f = deep_momentum_strategy_features(prefix_p)
                    common = f.index.intersection(prefix_f.index)
                    if len(common):
                        np.testing.assert_allclose(
                            f.loc[common, BASE + ["daily_vol", "srs", "target_returns"]],
                            prefix_f.loc[common, BASE + ["daily_vol", "srs", "target_returns"]],
                            rtol=1e-11,
                            atol=1e-12,
                        )
                        checks.append({"segment": segment, "cutoff": cutoff, "rows": len(common)})
            f["raw_next_index_return"] = r.shift(-1).reindex(f.index)
            f["raw_scaled_target"] = f.raw_next_index_return * 0.15 / (f.daily_vol * np.sqrt(252))
            f["macd_position"] = sum(MACDStrategy.scale_signal(f[n]) for n in BASE[-3:]) / 3
            f["code"], f["segment"] = code, segment
            f["signal_date"] = f.index
            f["split"] = np.where(
                f.target_date.lt("2017-01-01"),
                "train",
                np.where(f.target_date.lt("2019-01-01"), "valid", "test"),
            )
            signal_split = np.where(
                f.signal_date.lt("2017-01-01"),
                "train",
                np.where(f.signal_date.lt("2019-01-01"), "valid", "test"),
            )
            f["label_crosses_split"] = f["split"].to_numpy() != signal_split
            columns = (
                [
                    "code",
                    "segment",
                    "signal_date",
                    "target_date",
                    "source_position",
                    "split",
                    "label_crosses_split",
                ]
                + BASE
                + [
                    "daily_vol",
                    "target_returns",
                    "raw_next_index_return",
                    "raw_scaled_target",
                    "macd_position",
                ]
            )
            parts.append(f[columns].reset_index(drop=True))
    require(parts, "No usable author feature rows.")
    frame = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["code", "signal_date"])
        .reset_index(drop=True)
    )
    require(
        np.isfinite(frame[BASE + ["target_returns", "raw_scaled_target"]]).all().all(),
        "Non-finite features or labels.",
    )
    require((frame.signal_date < frame.target_date).all(), "Noncausal dates.")
    require(not frame.duplicated(["code", "target_date"]).any(), "Duplicate feature keys.")
    return frame, pd.concat(levels, ignore_index=True), pd.DataFrame(actions), checks


def formatter(columns):
    from mom_trans.model_inputs import ModelFeatures, DataTypes, InputTypes

    obj = object.__new__(ModelFeatures)
    obj.total_time_steps = 63
    obj._column_definition = [
        ("segment", DataTypes.CATEGORICAL, InputTypes.ID),
        ("date", DataTypes.DATE, InputTypes.TIME),
        ("target_returns", DataTypes.REAL_VALUED, InputTypes.TARGET),
    ] + [(c, DataTypes.REAL_VALUED, InputTypes.KNOWN_INPUT) for c in columns]
    return obj


def batches(frame, columns, test=False):
    import numpy as np
    import pandas as pd

    obj = formatter(columns)
    f = frame.copy().sort_values(["segment", "target_date"])
    f.index = pd.DatetimeIndex(f.target_date, name="return_date")
    f["date"] = f.index
    require(np.isfinite(f[columns + ["target_returns"]]).all().all(), "Non-finite model data.")
    if not test:
        data = []
        for split in ["train", "valid"]:
            g = f[f.split.eq(split) & ~f.label_crosses_split.astype(bool)]
            require(len(g) > 0, "Empty " + split + " split.")
            data.append(obj._batch_data(g, False))
        return data
    context = []
    for _, g in f.groupby("segment"):
        current = g[g.target_date.ge("2019-01-01") & g.target_date.lt("2021-01-01")]
        if len(current):
            previous = g[g.target_date.lt("2019-01-01")].tail(62)
            context.append(pd.concat([previous, current]))
    buff = pd.concat(context)
    counts = buff.groupby("segment").size()
    buff = buff[buff.segment.isin(counts[counts.ge(63)].index)]
    batch = obj._batch_data(buff, True)
    last = pd.to_datetime(batch["date"][:, -1, 0])
    keep = (last >= pd.Timestamp("2019-01-01")) & (last < pd.Timestamp("2021-01-01"))
    return {k: v[keep] for k, v in batch.items()}


def eligible_test(frame):
    import pandas as pd

    b = batches(frame, BASE, test=True)
    keys = pd.DataFrame(
        {"segment": b["identifier"][:, -1, 0], "target_date": pd.to_datetime(b["date"][:, -1, 0])}
    )
    test = keys.merge(frame, on=["segment", "target_date"], validate="one_to_one")
    counts = test.groupby(["signal_date", "target_date"]).code.nunique()
    common = counts[counts.eq(24)].reset_index()[["signal_date", "target_date"]]
    result = test.merge(common, on=["signal_date", "target_date"], validate="many_to_one")
    require(
        result.code.nunique() == 24 and len(common) >= 400,
        "Fewer than 400 matching intervals or fewer than 24 evaluation series.",
    )
    require(result.groupby("target_date").size().eq(24).all(), "Test panel is not balanced.")
    return result.sort_values(["target_date", "code"]).reset_index(drop=True)


def summarize_daily(daily):
    import pandas as pd
    from mom_trans.classical_strategies import calc_performance_metrics

    rows = []
    for name in daily:
        d = (
            daily[[name]]
            .rename(columns={name: "captured_returns"})
            .assign(identifier="PORTFOLIO_24")
        )
        rows.append({"strategy": name, "common_intervals": len(d), **calc_performance_metrics(d)})
    return pd.DataFrame(rows)


def baseline(frame, output):
    import numpy as np

    x = eligible_test(frame)
    annual = np.sign(x.norm_annual_return)
    monthly = np.sign(x.norm_monthly_return)
    for name, pos in [
        ("long_only", 1),
        ("tsmom_annual", annual),
        ("tsmom_blend", 0.5 * annual + 0.5 * monthly),
        ("tsmom_monthly", monthly),
        ("macd", x.macd_position),
    ]:
        x[name + "_author_gross"] = pos * x.target_returns
        x[name + "_raw_gross"] = pos * x.raw_scaled_target
    cols = [c for c in x if c.endswith("_gross")]
    daily = x.groupby("target_date")[cols].sum() / 24.0
    daily.index.name = "return_date"
    x.to_csv(output / "baseline_asset_intervals.csv", index=False)
    daily.to_csv(output / "baseline_daily_2019_2020.csv")
    summary = summarize_daily(daily)
    summary.to_csv(output / "baseline_metrics_2019_2020.csv", index=False)
    return x, summary


def prepare(args):
    import numpy as np
    import pandas as pd

    repo = Path.cwd()
    require((repo / "mom_trans/data_prep.py").is_file(), "Run from the author's repository root.")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "preparation"
    output.mkdir(parents=True, exist_ok=True)
    patch_compatibility(repo, output)
    universe = json.loads((RAW / "universe24.json").read_text())
    raw = pd.read_csv(RAW / "source_daily.csv", dtype={"CalcSeriesCode": str})
    raw["CalcSeriesCode"] = raw.CalcSeriesCode.astype(int)
    raw["Date_"] = pd.to_datetime(raw.Date_)
    raw = raw[raw.Date_.between("2010-01-01", "2020-12-31")].copy()
    expected = {int(a["code"]) for a in universe["assets"]}
    require(
        set(raw.CalcSeriesCode.unique()) == expected and len(expected) == 24, "Universe mismatch."
    )
    require(not raw.duplicated(["CalcSeriesCode", "Date_"]).any(), "Duplicate raw daily keys.")
    cfg = {
        "policy": POLICY,
        "raw_sha256": digest(RAW / "source_daily.csv"),
        "universe_sha256": digest(RAW / "universe24.json"),
        "author_feature_sha256": digest(repo / "mom_trans/data_prep.py"),
        "author_classical_sha256": digest(repo / "mom_trans/classical_strategies.py"),
        "panel_source_hashes": {
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("panel_*.py"))
        },
        "runner_sha256": digest(Path(__file__).with_name("run_wrds_panel24.py")),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    freeze(output / "preparation_config.json", cfg)
    frame, levels, actions, checks = construct_features(raw)
    require(set(frame.code.unique()) == expected, "An asset has no usable features.")
    frame.to_csv(FEATURE_PATH, index=False)
    levels.to_csv(LEVEL_PATH, index=False)
    actions.to_csv(output / "data_actions.csv", index=False)
    coverage = frame.groupby(["code", "split"]).size().unstack(fill_value=0)
    coverage.to_csv(output / "feature_coverage.csv")
    require((coverage[["train", "test"]] > 0).all().all(), "An asset has no training or test rows.")
    # A post-break segment may enter validation without its own training data;
    # the shared network has no ticker/segment embedding or per-asset weights.
    selected, summary = baseline(frame, output)
    train, valid = batches(frame, BASE)
    audit = {
        "assets": 24,
        "feature_rows": len(frame),
        "history_segments": int(levels.segment.nunique()),
        "actions": len(actions),
        "causal_prefix_checks": checks,
        "train_shape": list(train["inputs"].shape),
        "valid_shape": list(valid["inputs"].shape),
        "train_labels": int(train["active_entries"].sum()),
        "valid_labels": int(valid["active_entries"].sum()),
        "common_test_intervals": int(selected.target_date.nunique()),
        "common_test_asset_rows": len(selected),
        "training_min_date": min(train["date"][train["date"] != ""]),
        "training_max_date": max(train["date"][train["date"] != ""]),
        "validation_min_date": min(valid["date"][valid["date"] != ""]),
        "validation_max_date": max(valid["date"][valid["date"] != ""]),
        "holdout_read_by_feature_builder": False,
        "cpd_fit_performed": False,
        "model_training_performed": False,
    }
    save_json(output / "PREPARATION_COMPLETE.json", audit)
    print("Universe: 24 provisional WRDS series")
    print("Features:", len(frame), "| Independent histories:", audit["history_segments"])
    print("Training/validation sequence shapes:", train["inputs"].shape, valid["inputs"].shape)
    print("Common test intervals:", audit["common_test_intervals"], "| Assets per interval: 24")
    print("Causal prefix checks:", len(checks), "passed")
    print(summary[summary.strategy.str.endswith("author_gross")].to_string(index=False))
    print("PANEL24_PREPARATION_OK", flush=True)
