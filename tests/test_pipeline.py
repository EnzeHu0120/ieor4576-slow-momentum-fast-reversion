"""Offline checks of sample construction, cost accounting and seed pairing."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from project import cli, paths
from project.analysis_math import metrics, net_on_common_intervals, rescale_ex_post
from project.data import acquire, prepare_snapshot, select_panel, universe
from project.evaluation import export_seed_evidence
from project.features import config
from project.final_results import CPD, MODELS, seed_summary


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sample(self):
        return pd.DataFrame(
            {"CalcSeriesCode": universe().code, "Date_": "2015-06-05", "Settlement": "2.5"}
        )

    def test_import_to_preparation(self):
        raw = self.root / "raw/panel.csv"
        frame = self.sample()
        self.assertEqual(len(frame), 24)
        wider = pd.concat(
            [frame, frame.assign(CalcSeriesCode=99999), frame.assign(Date_="1989-12-31")]
        )
        export = self.root / "test.zip"
        wider.to_csv(export, index=False, compression="zip")
        acquire(raw, export)
        with (
            patch.object(paths, "SNAPSHOT", self.root / "runtime"),
            patch.object(paths, "RUNS", self.root / "runs"),
        ):
            prepare_snapshot(raw)
            self.assertEqual(raw.read_bytes(), (paths.SNAPSHOT / "source_daily.csv").read_bytes())
            assets = json.loads((paths.SNAPSHOT / "universe24.json").read_text())["assets"]
        self.assertEqual([a["code"] for a in assets], config()["universe_codes"])
        self.assertEqual(len(pd.read_csv(raw)), 24)

    def test_reject_incomplete_conflicting_and_nonfinite_panel(self):
        frame = self.sample()
        for chunks in (
            [frame.iloc[:-1]],
            [frame, frame.assign(Settlement=7)],
            [frame.assign(Settlement="inf")],
        ):
            with self.subTest(), self.assertRaises(ValueError):
                select_panel(chunks)

    def test_full_and_quick_use_distinct_sources(self):
        with (
            patch.object(cli, "rebuild") as report,
            patch("project.holdout.report") as followup,
            patch("project.holdout_scoring.run_fresh") as score_new,
            patch.object(cli, "acquire") as acquire_data,
            patch.object(cli, "build_base") as base,
            patch.object(cli, "replicate") as replicate,
            patch.object(cli, "refit_all") as refit,
            patch.object(cli, "export_seed_evidence") as export,
            patch.object(paths, "FRESH", self.root),
        ):
            cli.main([])
            report.assert_called_once_with(paths.EVIDENCE)
            followup.assert_called_once_with(paths.EVIDENCE)
            score_new.assert_not_called()
            acquire_data.assert_not_called()
            refit.assert_not_called()
            (self.root / "intervals").mkdir()
            (self.root / "intervals/execution_daily.csv").touch()
            cli.main(["--full", "--export", "test.csv", "--workers", "2"])
            acquire_data.assert_called_once_with(
                export=Path("test.csv"), schema=None, metadata_table=None
            )
            base.assert_called_once_with()
            replicate.assert_called_once_with(None, 2)
            refit.assert_called_once_with()
            export.assert_called_once_with()
            report.assert_called_with(self.root)
            score_new.assert_called_once_with(2)
            followup.assert_called_with(self.root, score_new.return_value)

    def test_seed_summary_and_pair_integrity(self):
        detail = pd.read_csv(paths.EVIDENCE / "seed60_sharpe.csv")
        summary = seed_summary(detail).query("batch == 'all_60'").set_index("cost_bps")
        self.assertEqual(summary.wins.tolist(), [54, 55])
        self.assertEqual(summary.pairs.tolist(), [60, 60])
        self.assertEqual(summary.mean_difference.round(2).tolist(), [1.59, 1.61])
        self.assertEqual(summary.ci95_low.round(2).tolist(), [1.31, 1.33])
        self.assertEqual(summary.ci95_high.round(2).tolist(), [1.87, 1.89])
        for bad in [detail.iloc[1:], pd.concat([detail, detail.iloc[:1]]), detail.assign(seed=67)]:
            with self.subTest(), self.assertRaises(ValueError):
                seed_summary(bad)

    def test_daily_files_round_trip_and_wrong_calendar(self):
        # Use only the three available pairs to exercise the full-mode exporter offline.
        source = paths.EVIDENCE
        output = self.root / "out"
        (output / "intervals").mkdir(parents=True)
        for f in [
            "intervals/gross_common_interval_returns.csv",
            "validation_selected_checkpoints.csv",
        ]:
            (output / f).write_bytes((source / f).read_bytes())
        settings = config()
        study = settings["seed_study"]
        study["seeds"] = study["daily_seeds"]
        for seed in study["seeds"]:
            folder = self.root / str(seed)
            folder.mkdir()
            for model in MODELS:
                file = f"{model}_daily.csv"
                (folder / file).write_bytes(
                    (source / "seed_refits" / str(seed) / file).read_bytes()
                )
                meta = {
                    "seed": seed,
                    "model": model,
                    "parameters": {},
                    "tensorflow": "test",
                    "feature_sha256": "test",
                    "test_intervals": 474,
                    "cpd_lookback": 252 if model == CPD else None,
                }
                (folder / f"{model}_fit.json").write_text(json.dumps(meta))
        with patch("project.evaluation.config", return_value=settings):
            export_seed_evidence(self.root, output)
            result = pd.read_csv(output / "seed60_sharpe.csv")
            expected = pd.read_csv(source / "seed60_sharpe.csv").iloc[:6]
            pd.testing.assert_frame_equal(result, expected, rtol=1e-12, atol=1e-12)
            bad = self.root / "101/lstm_daily.csv"
            pd.read_csv(bad).iloc[::-1].to_csv(bad, index=False)
            with self.assertRaisesRegex(ValueError, "Bad daily"):
                export_seed_evidence(self.root, output)

    def test_turnover_keeps_reversal_on_omitted_day(self):
        rows = []
        for asset in range(24):
            for day, position in [(1, 1.0), (2, -1.0), (3, 1.0)]:
                rows.append(
                    {
                        "segment": str(asset),
                        "target_date": pd.Timestamp(2020, 1, day),
                        "daily_vol": 0.15 / np.sqrt(252),
                        "target_returns": 0.01,
                        "example_position": position,
                    }
                )
        full = pd.DataFrame(rows)
        common = full[full.target_date.dt.day.isin([1, 3])][["segment", "target_date"]]
        _, turn, net, _ = net_on_common_intervals(full, common, ["example"])
        np.testing.assert_allclose(turn.example, [0, 2])
        np.testing.assert_allclose(net.example_5bps, [0.01, 0.009])

    def test_positive_risk_scaling_preserves_sharpe(self):
        raw = pd.DataFrame({"example": [0.01, -0.02, 0.015, -0.005, 0.008]})
        scaled, _ = rescale_ex_post(raw)
        self.assertAlmostEqual(scaled.example.std(ddof=1) * np.sqrt(252), 0.15)
        self.assertAlmostEqual(
            metrics(raw.example)["sharpe_ratio"], metrics(scaled.example)["sharpe_ratio"]
        )

    def test_presentation_from_empty_results_tree(self):
        replica = self.root / "replication"
        extra = self.root / "extension"
        with patch.multiple(
            paths, TABLES=replica / "tables", FIGURES=replica / "figures", EXTENSION=extra
        ):
            cli.main([])
        checks = pd.read_csv(replica / "tables/validation_selected_checkpoints.csv")
        self.assertEqual(checks.loc[checks.selected_cpd, "lookback"].tolist(), [252])
        self.assertEqual(
            checks.dropna(subset=["lookback"]).validation_sharpe.round(2).tolist(),
            [1.46, 1.50, 1.74, 1.74, 1.80],
        )
        dates = pd.read_csv(replica / "tables/sample_coverage.csv").set_index("split")
        self.assertEqual(dates.loc["train", "first_target"], "2010-12-27")
        self.assertEqual(dates.loc["train", "last_target"], "2016-12-30")
        tables = extra / "tables"
        holdout = pd.read_csv(tables / "holdout_2021_summary.csv")
        self.assertEqual(holdout.query("cost_bps == 1").wins_lstm.tolist(), [55, 15, 54])
        self.assertEqual(len(pd.read_csv(tables / "holdout_2021_by_seed.csv")), 360)
        years = pd.read_csv(tables / "calendar_year_sensitivity.csv").query("cost_bps == 1")
        self.assertEqual(years.cpd_minus_lstm.round(2).tolist(), [0.02, 3.61])
        blocks = pd.read_csv(tables / "paired_block_intervals.csv")
        row = blocks.query("cost_bps == 1 and block_sessions == 21").iloc[0]
        self.assertEqual([round(row.lower_95, 2), round(row.upper_95, 2)], [-0.95, 4.99])
        costs = pd.read_csv(tables / "matched_execution_costs.csv").query("cost_bps == 1")
        for delay, scores in [(0, [-0.61, 1.50, 1.66]), (1, [-0.35, 1.39, 1.56])]:
            scenario = costs[costs.scenario.eq(f"raw index, {delay}-session delay")]
            actual = scenario.set_index("strategy").loc[MODELS + ["long_only"], "sharpe_ratio"]
            self.assertEqual(actual.round(2).tolist(), scores)
        self.assertEqual(len(list(self.root.rglob("*.png"))), 3)
