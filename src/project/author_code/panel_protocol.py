"""Fixed panel policy, paths and runtime checks."""

import json
from pathlib import Path
from paper67_panel_runtime import require, save_json

RAW = Path("data/raw/wrds_panel24")
PROCESSED = Path("data/processed/wrds_panel24")
RESULTS = Path("results/wrds_panel24")
BASE = [
    "norm_daily_return",
    "norm_monthly_return",
    "norm_quarterly_return",
    "norm_biannual_return",
    "norm_annual_return",
    "macd_8_24",
    "macd_16_48",
    "macd_32_96",
]
LOOKBACKS = [10, 21, 63, 126, 252]
FEATURE_PATH = PROCESSED / "features.csv"
LEVEL_PATH = PROCESSED / "segmented_levels.csv"
CPD_PATH = PROCESSED / "features_cpd.csv"
POLICY = {
    "universe": "24 distinct provisional underlying candidates; selected by coverage, not performance",
    "raw_start": "2010-01-01",
    "raw_end": "2020-12-31",
    "training": "2010-2016 subject to per-asset feature warm-up and segment availability",
    "validation": "2017-2018",
    "test": "2019-2020",
    "reserved": "2021-2025 not read by feature construction or model evaluation",
    "price_changes": "No price is corrected, rescaled, interpolated, or forward/backward filled",
    "sugar_session_rule": "Use only dates also observed in both cocoa 8634 and coffee 9896; conservative shared-ICE-softs session restriction",
    "ICE_special_closure": "Exclude 2011-01-03 for sugar, cocoa, and coffee; documented ICE trading suspension",
    "feeder_cattle_exclusion": "Exclude 2012-04-06; source index drop contradicts CME agricultural prior-settlement convention on that date",
    "mexican_peso_break": "Start an independent history segment at 2017-01-13; do not assume or apply a 10x correction",
    "unexplained_gap_rule": "Start a new independent segment after a gap exceeding seven calendar days",
    "unexpected_large_move_rule": "Stop if a remaining adjacent raw index return exceeds 30% in magnitude",
    "sequence_rule": "Author batching, 63 observations, independent segments; no sequence crosses a history break",
    "warmup": "At least 253 index observations before the signal, identical for all five CPD lookbacks and ordinary LSTM",
    "training_purge": "A label whose signal and realized return fall in different calendar splits is excluded from fitting",
    "validation_portfolio": "Sum available contributions divided by fixed N=24 on union validation dates; unready assets are unallocated",
    "test_portfolio": "Fixed N=24; score only common dates with all assets and one identical signal/return interval",
    "test_calendar_limit": "Complete-interval comparison omits unmatched market days; it is not a full daily executable portfolio track record",
    "returns": "Primary author winsorized-index volatility-scaled targets; raw-index diagnostics also saved",
    "risk": "15% annual asset volatility target before dividing by 24; no portfolio rescaling, costs, or exposure cap",
    "paper_limit": "WRDS partial method replication; not Pinnacle 50-asset 1990-2020 numerical replication",
    "calendar_sources": [
        "https://www.ice.com/publicdocs/futures_us/exchange_notices/ExNot2012Holidays.pdf",
        "https://www.ice.com/publicdocs/futures_us/exchange_notices/ExNot2018HolidayCal.pdf",
        "https://www.cmegroup.com/tools-information/lookups/advisories/clearing/Chadv12-140.html",
        "https://www.cftc.gov/sites/default/files/stellent/groups/public/%40rulesandproducts/documents/ifdocs/rul121310iceus006.pdf",
    ],
}


def read_table(path):
    import pandas as pd

    x = pd.read_csv(path)
    for name in ["signal_date", "target_date"]:
        if name in x:
            x[name] = pd.to_datetime(x[name])
    return x


def freeze(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(
            json.loads(path.read_text()) == value,
            "Existing configuration differs: " + str(path) + ". Use a new output directory.",
        )
    else:
        save_json(path, value)
