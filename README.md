# Slow Momentum with Fast Reversion

Enze Hu and Jinrui Hu, IEOR 4576 Group 67.

We replicate Wood, Roberts and Zohren (2022), Exhibit 3, on 24 alternative futures markets. Our extension measures the effects of turnover costs, a one-session execution delay and independent network initializations. The 2019–2020 test uses 474 common portfolio return intervals.

## Run

With Python 3.10–3.12, install dependencies once using `python -m pip install -e .`. Run `python run_all.py` from the repository root. This rebuilds the exhibits from portfolio-level returns and per-seed Sharpe estimates. To check it, run `python -m unittest discover -s tests -v` after installation. The reporting command does not retrain networks.

## Results

| Strategy | Original paper gross Sharpe | WRDS 24-market gross Sharpe |
|---|---:|---:|
| Ordinary LSTM | 1.62 | −0.3484 |
| Selected CPD-LSTM | 2.16 | 1.8803 |

The paper used 50 Pinnacle futures and expanding evaluation windows. Our 24-market experiment used WRDS continuous indices, trained through 2016, selected its parameters in 2017–2018 and tested in 2019–2020. The shorter sample, different markets and model selection contribute uncertainty to the comparison.

### Sensitivity to training seeds

We evaluated 60 paired seeds (101 through 6060 in increments of 101). Each pair trained both models with their original validation-selected settings. The selected CPD lookback was 252 sessions. All fits used the same 474 held-out intervals in 2019–2020. Seed 67 was used in the original search and is excluded from the paired-seed means.

| One-way cost | Mean LSTM Sharpe | Mean CPD-LSTM Sharpe | Mean paired difference | 95% CI for the mean difference | CPD wins |
|---|---:|---:|---:|---|---:|
| 0 bp | 0.252 | 1.840 | +1.589 | [1.309, 1.869] | 54/60 |
| 1 bp | −0.017 | 1.593 | +1.610 | [1.328, 1.892] | 55/60 |

At 1 bp, CPD led in 28 of the original 30 pairs (mean difference +1.568) and 27 of the additional 30 pairs (+1.652). Two-sided paired t intervals describe variation across training seeds conditional on the fixed markets, dates and selected settings. The 60-seed summary is rebuilt from the per-seed Sharpe file. Daily evidence for seeds 101, 202 and 303 also supports a separate cost-grid replay. Performance in 2021–2025 remains untested. The separate 21-interval block bootstrap for the original fit gave a gross Sharpe difference interval of [−0.77, 5.03].

[60-seed summary and batch comparisons](results/extension/tables/seed60_summary.csv) · [Per-seed Sharpe by cost](report/evidence/seed60_sharpe.csv)

At 1 bp the selected CPD model's original net Sharpe was 1.500. Applying yesterday's full exposure to the next raw index return reduced it to 1.388. Long only scored 1.664 and 1.555 in the respective scenarios. Portfolio accounting covers the 474 shared intervals. The 50-futures, individual-contract analysis is reported separately.

## Results map

| Code under src/project | Generated exhibits |
|---|---|
| final_results.exhibit and analysis_math | results/replication/tables/paper_vs_replication_exhibit3.csv and gross and scaled metrics |
| plotting and cross_study | results/replication/figures and five-futures fold comparisons |
| execution.replay and final_results.matched_costs | results/extension/tables/matched_execution_costs.csv |
| final_results.thresholds and extension_plots | results/extension/tables/cost_thresholds.csv and figures/execution_costs.png |
| final_results.seed_results and uncertainty | results/extension/tables/seed_sensitivity.csv, calendar_year_sensitivity.csv and paired_block_intervals.csv |
| final_results.fifty_folds | results/extension/tables/fifty_futures_costs.csv |

The branch contains model-portfolio return series, turnover series and study-level summaries. The dated series allow the reader to recompute the figures on a common evaluation sample.

To request the selected series from LSEG Datastream via a licensed WRDS PostgreSQL account, install the wrds extra and run `python scripts/01_get_data.py`. Use PGUSER and your usual libpq authentication. Use --schema for an ambiguous daily view and --metadata-table schema.table if your subscription exposes static definitions separately. Live WRDS authentication was unavailable during review.
