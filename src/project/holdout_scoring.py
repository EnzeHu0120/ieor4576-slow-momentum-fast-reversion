"""Extend a trained pair without selecting anything on the new targets."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .data import sha
from .features import config
from .holdout_gp import evaluate


def _source():
    author = str(Path(__file__).parent / "author_code")
    if author not in sys.path:
        sys.path.insert(0, author)
    from panel_features import construct_features
    from panel_protocol import BASE

    return construct_features, BASE


def gp_inputs(frame, levels, cutoff, lookback, iterations):
    """Use the last old endpoint of each active segment as an overlap diagnostic."""
    jobs, keys = [], []
    history = {k: g.sort_values("position") for k, g in levels.groupby("segment")}
    for segment, group in frame.groupby("segment"):
        future = group[group.target_date > cutoff]
        if future.empty:
            continue
        overlap = group[group.target_date <= cutoff].tail(1)
        levels_i = history[segment]
        prices = levels_i.close.pct_change(fill_method=None).to_numpy()
        for row in pd.concat([overlap, future]).itertuples():
            pos = row.source_position
            window = prices[pos - lookback : pos + 1]
            if (
                len(window) != lookback + 1
                or not np.isfinite(window).all()
                or levels_i.signal_date.iloc[pos] != row.signal_date
            ):
                raise ValueError("Invalid trailing GP window.")
            keys.append((segment, row.signal_date, row.target_date))
            jobs.append((window.copy(), pos, iterations))
    return pd.DataFrame(keys, columns=["segment", "signal_date", "target_date"]), jobs


def extended_features(work, workers=None):
    """Preserve all pre-2021 inputs and append only causal holdout features."""
    cfg = config()
    spec = cfg["holdout"]
    cutoff = pd.Timestamp(cfg["sample"]["test_end"])
    source = paths.PROCESSED / "features_cpd.csv"
    complete = json.loads((paths.RUNS / "cpd/CPD_COMPLETE.json").read_text())
    if sha(source) != complete["cpd_features_sha256"]:
        raise ValueError("Original CPD file failed its integrity check.")
    selected = paths.RUNS / "cpd_seed67/SELECTED_USING_VALIDATION_ONLY.json"
    lookback = int(json.loads(selected.read_text())["lstm_cpd"]["lookback"])
    if lookback not in cfg["cpd_lookbacks"]:
        raise ValueError("Invalid validation-selected lookback.")
    construct, base = _source()
    raw = pd.read_csv(
        paths.RAW_PANEL, parse_dates=["Date_"], usecols=["CalcSeriesCode", "Date_", "Settlement"]
    )
    raw = raw[raw.Date_.between(cfg["sample"]["start"], spec["through"])]
    if set(raw[raw.Date_ > cutoff].CalcSeriesCode) != set(cfg["universe_codes"]):
        raise ValueError("The WRDS panel must cover all 24 markets in early 2021.")
    frame, levels, *_ = construct(raw, check_prefix=False)
    keys = ["segment", "signal_date", "target_date"]
    cp = [f"cp_score_{lookback}", f"cp_rl_{lookback}"]
    old = pd.read_csv(source, parse_dates=keys[1:])
    # Reject a revised panel even if its market codes and dates are unchanged.
    cols = base + ["daily_vol", "target_returns"]
    prior = frame[frame.target_date <= cutoff].set_index(keys).sort_index()
    reference = old.set_index(keys).sort_index()
    if not prior.index.equals(reference.index):
        raise ValueError("Extending the panel changed the historical sample.")
    np.testing.assert_allclose(prior[cols], reference[cols], atol=1e-11, rtol=1e-9)
    gp, jobs = gp_inputs(frame, levels, cutoff, lookback, spec["gp_maxiter"])
    print(
        f"Estimating {len(jobs)} holdout and overlap GP windows, lookback {lookback}.", flush=True
    )
    gp[cp + ["base_status", "change_status"]] = evaluate(
        jobs, workers if workers is not None else spec["gp_workers"]
    )
    work.mkdir(parents=True, exist_ok=True)
    gp.to_csv(work / "gp_diagnostics.csv", index=False)
    check = gp[gp.target_date <= cutoff].set_index(keys)[cp]
    deviations = check - reference.loc[check.index, cp]
    deviations.to_csv(work / "overlap_deltas.csv")
    print(
        f"{len(check)} overlap checks, max absolute CPD differences: "
        f"{deviations.abs().max().to_dict()}",
        flush=True,
    )
    extra = frame[frame.target_date > cutoff].merge(
        gp[keys + cp], on=keys, how="left", validate="one_to_one"
    )
    if extra.empty or not np.isfinite(extra[cp]).all().all():
        raise ValueError("Missing new GP features.")
    combined = pd.concat([old, extra], ignore_index=True).sort_values(["segment", "target_date"])
    return combined, base + cp, lookback


def test_sequences(frame, columns, cfg):
    """Make rolling sequences within segments and flag identical 24-market intervals."""
    length = cfg["sequence_length"]
    start = pd.Timestamp(cfg["sample"]["validation_end"])
    blocks, endpoints = [], []
    for _, group in frame.groupby("segment"):
        group = group.sort_values("target_date")
        if len(group) < length:
            continue
        values = group[columns].to_numpy(dtype=np.float32)
        # The endpoint contains the signal at t, before the t+1 target is observed.
        rolling = np.lib.stride_tricks.sliding_window_view(values, length, axis=0)
        last = group.iloc[length - 1 :]
        keep = (last.target_date > start).to_numpy()
        if keep.any():
            blocks.append(rolling[keep].swapaxes(1, 2))
            endpoints.append(last[keep])
    inputs = np.concatenate(blocks)
    rows = pd.concat(endpoints, ignore_index=True)
    if (
        not np.isfinite(inputs).all()
        or (rows.signal_date >= rows.target_date).any()
        or rows.duplicated(["code", "target_date"]).any()
        or set(rows.code) != set(cfg["universe_codes"])
    ):
        raise ValueError("Invalid test features or asset endpoints.")
    size = rows.groupby(["signal_date", "target_date"]).code.transform("nunique")
    rows["shared"] = size.eq(len(cfg["universe_codes"]))
    return inputs, rows


def portfolio(rows, positions):
    """Size and difference exposures on all dates, including the 2020/21 boundary."""
    if (rows.daily_vol <= 0).any() or not np.isfinite(positions).all():
        raise ValueError("Invalid exposure inputs.")
    exposure = positions * 0.15 / (rows.daily_vol * np.sqrt(252))
    turnover = exposure.groupby(rows.segment).diff().abs().fillna(0)
    dated = rows.assign(gross=positions * rows.target_returns, turnover=turnover)
    return dated[dated.shared].groupby("target_date")[["gross", "turnover"]].mean()


def score_frozen(frame, columns, lookback, work, cfg):
    """Apply step 04 winners to all targets, checking the original replay for every seed."""
    from .holdout import aggregate, baseline
    from .seed_study import build_network

    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    _source()
    x, rows = test_sequences(frame, columns, cfg)
    original = baseline(paths.FRESH)
    reference = pd.read_csv(
        paths.RUNS / "cpd_seed67/asset_comparison_2019_2020.csv",
        parse_dates=["signal_date", "target_date"],
    )
    keys = ["segment", "signal_date", "target_date"]
    old = rows[rows.shared & (rows.target_date <= pd.Timestamp(cfg["sample"]["test_end"]))]
    if (
        not old.set_index(keys)
        .sort_index()
        .index.equals(reference.set_index(keys).sort_index().index)
    ):
        raise ValueError("Historical common intervals changed in the follow-up.")
    feature_sha = sha(paths.PROCESSED / "features_cpd.csv")
    models = {}
    destination = work / "daily"
    destination.mkdir(parents=True, exist_ok=True)

    def load(seed, name):
        if name == "long_only":
            result = portfolio(rows, np.ones(len(rows)))
            result.to_csv(work / "long.csv")
            return result
        folder = paths.FITS / str(seed)
        fit = json.loads((folder / f"{name}_fit.json").read_text())
        checkpoint = folder / f"{name}_weights.npz"
        plain = name == "lstm"
        if (
            fit["seed"] != seed
            or fit["model"] != name
            or fit["cpd_lookback"] != (None if plain else lookback)
            or fit["feature_sha256"] != feature_sha
            or fit["weights_sha256"] != sha(checkpoint)
        ):
            raise ValueError(f"Mixed or stale weights for {seed}, {name}.")
        signals = x[:, :, :-2] if plain else x
        if name not in models:
            models[name] = build_network(fit["parameters"], signals.shape[-1])
        model = models[name]
        with np.load(checkpoint, allow_pickle=False) as saved:
            model.set_weights([saved[k] for k in saved.files])
        positions = np.concatenate(
            [
                model(chunk, training=False).numpy()[:, -1, 0]
                for chunk in np.array_split(signals, 96)
            ]
        ).astype(float)
        result = portfolio(rows, positions)
        initial = pd.read_csv(
            folder / f"{name}_daily.csv", index_col="target_date", parse_dates=True
        )
        pd.testing.assert_frame_equal(
            result.loc[original.index], initial, check_exact=False, atol=1e-6, rtol=1e-5
        )
        combined = pd.concat(
            [initial, result.loc[result.index > pd.Timestamp(cfg["sample"]["test_end"])]]
        )
        combined.to_csv(destination / f"{seed}_{name}.csv")
        if not plain:
            print(f"Scored both models for seed {seed}.", flush=True)
        return combined

    return aggregate(load, original.index, cfg)


def run_fresh(workers=None):
    """Produce local moments only from the matching WRDS panel and step 04 refits."""
    from .holdout import FILE

    cfg = config()
    for seed in cfg["seed_study"]["seeds"]:
        for name in ("lstm", "lstm_cpd_validated"):
            if not (paths.FITS / str(seed) / f"{name}_weights.npz").is_file():
                raise FileNotFoundError(
                    "First run scripts/04_extend.py --full to save the selected weights."
                )
    work = paths.DATA / "interim/holdout_2021"
    frame, columns, lookback = extended_features(work, workers)
    stats = score_frozen(frame, columns, lookback, work, cfg)
    stats.to_csv(paths.FRESH / FILE, index=False)
    return stats
