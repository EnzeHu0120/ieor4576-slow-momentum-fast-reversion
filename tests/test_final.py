import unittest
import pandas as pd
import numpy as np
from project.execution import replay
from project.final_results import exhibit, intervals, thresholds



class FinalChecks(unittest.TestCase):
    def test_delayed_exposure_and_missing_date_turnover(self):
        dates = pd.date_range("2020-01-01", periods=4)
        df = pd.DataFrame(
            dict(
                code=1,
                segment="X",
                target_date=dates[1:],
                signal_date=dates[:-1],
                daily_vol=0.15 / np.sqrt(252),
                demo_position=[1, -1, 1],
                raw_next_index_return=[0.1, 0.2, 0.3],
            )
        )
        kept = df.loc[[0, 2], ["segment", "target_date"]]
        out = replay(df, kept, ["demo"], 1)
        now, lag = (out[out.delay_sessions.eq(i)] for i in (0, 1))
        np.testing.assert_allclose(now.gross, [0.1, 0.3])
        np.testing.assert_allclose(lag.gross, [0, -0.3])
        np.testing.assert_allclose(lag.turnover, [0, 2])
        np.testing.assert_allclose(now.turnover, [1, 2])
        with self.assertRaisesRegex(ValueError, "missing return interval"):
            replay(df.loc[[0, 2]], kept, ["demo"], 1)

    def test_public_inputs_reproduce_original_headlines(self):
        gross = intervals("gross_common_interval_returns.csv")
        turnover = intervals("one_way_turnover_common_intervals.csv")
        table = exhibit(gross).query("metric == 'sharpe'").set_index("strategy")
        self.assertEqual(len(table), 12)
        self.assertAlmostEqual(table.loc["LSTM", "paper"], 1.62)
        self.assertAlmostEqual(table.loc["LSTM-CPD-Optimised", "wrds24"], 1.8802807382)
        threshold = thresholds(gross, turnover, range(6)).set_index("reference")
        self.assertAlmostEqual(threshold.loc["long_only", "cost_bps"], 0.5468237802)
        self.assertTrue(pd.isna(threshold.loc["lstm", "cost_bps"]))

