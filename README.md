# Does CPD improve momentum after costs?

**IEOR E4576 · Group 67** · Enze Hu (eh3203) and Jinrui Hu (jh5260)

We examine whether adding changepoint detection (CPD) to a momentum LSTM improves out-of-sample Sharpe after trading costs. We partially replicate Exhibit 3 of Wood, Roberts and Zohren (2022), *Slow Momentum with Fast Reversion*. The paper averages five-year test windows across 50 Pinnacle futures. We use 24 LSEG Datastream continuous futures series from WRDS and a common 2019–2020 test period.

**Main finding.** At a one-way cost of 1 basis point (bp), the CPD model beat the plain LSTM in 55 of 60 paired refits. Its mean Sharpe was 1.59, below the volatility-scaled long-only benchmark of 1.66.

| Annualized Sharpe | Plain LSTM | LSTM + CPD | CPD minus plain |
|---|---:|---:|---:|
| Paper, Exhibit 3, before costs | 1.62 | 2.16 | +0.54 |
| Original validation-selected fits, before costs | −0.35 | 1.88 | +2.23 |
| Mean of 60 paired refits, before costs | 0.25 | 1.84 | +1.59 |
| Mean of 60 paired refits, 1 bp per side | −0.02 | 1.59 | +1.61 |

The headline comparison uses the **optimised CPD** row of Exhibit 3. The paper reports 1.45 for its separate fixed 252-session specification. In our sample, validation selected 252 sessions, so the two CPD rows coincide at 1.88. Differences in data sources, market coverage and test dates limit the comparison. The unusually weak plain LSTM accounts for much of the larger gap in our original fit.

## Presentation guide

Page numbers refer to the **12-slide version** of *Does CPD improve momentum after costs?*, counting the cover as slide 1. The [earlier 13-slide deck at commit 690b74f](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/blob/690b74f37964a50e26c6c1ee8442d4bfc8478499/report/Group67_Final_Presentation.pptx) uses different page numbers. This branch rebuilds the 2019–2020 results. The early-2021 follow-up on slides 10–11 comes from a separate experiment.

| Slides | What to check | Where to check it |
|---|---|---|
| 1–3 | Research question, outline and 24-market replication | [Universe](configs/universe24.csv) and [study settings](configs/config.yaml) |
| 4 | The LSTM uses a Sharpe-based loss on batch returns. Validation uses daily portfolio Sharpe. The Gaussian process (GP) supplies break severity and normalized time since the estimated break. | [Training loss](src/project/author_code/mom_trans/deep_momentum_network.py), [validation](src/project/seed_study.py) and [CPD](src/project/author_code/mom_trans/changepoint_detection.py) |
| 5 | Training in 2010–2016, validation in 2017–2018 and testing in 2019–2020 | [Sample coverage](report/evidence/sample_coverage.csv). Divide 11,376 asset targets by 24 for 474 common test intervals. |
| 6 | Validation Sharpe for 10, 21, 63, 126 and 252 sessions was 1.46, 1.50, 1.74, 1.74 and 1.80, respectively. The LSTM sequence length stayed at 63. | [Selected checkpoints](report/evidence/validation_selected_checkpoints.csv), column `validation_sharpe` |
| 7 | Paper vs. original replication, before costs | [Exhibit 3 comparison](results/replication/tables/paper_vs_replication_exhibit3.csv). Filter `metric=sharpe` and subtract `LSTM` from `LSTM-CPD-Optimised` in each column. |
| 8–9 | 60 paired training seeds, cost assumptions and Sharpe differences | [Per-seed scores](report/evidence/seed60_sharpe.csv) and both `all_60` rows in the [summary](results/extension/tables/seed60_summary.csv) |
| 10 | Original and extended test periods, including long-only | For 2019–2020 use the same `all_60` rows and [matched costs](results/extension/tables/matched_execution_costs.csv) with `strategy=long_only`, `scenario=author target, original timing` at 0 and 1 bp. See the separate follow-up below for the extended period. |
| 11–12 | Conclusions, next steps and Q&A | Compare the three periods below. After costs, CPD won 15 pairs in the added period and 54 in the combined period. |

### Interpreting the 60 pairs

For each seed, subtract the plain LSTM Sharpe from the CPD model’s Sharpe. A win means a positive difference. We average the 60 individual Sharpe ratios for each model. Long-only has a single return series and needs no training seed.

| 2019–2020 | Mean paired gain | 95% paired t interval | CPD wins vs. plain LSTM |
|---|---:|---:|---:|
| Before costs | +1.59 | [1.31, 1.87] | 54/60 |
| After 1 bp per side | +1.61 | [1.33, 1.89] | 55/60 |

All seeds share the same markets and dates. The intervals describe training variability conditional on that sample and the selected settings. As a separate check on time variation, the [21-interval circular block bootstrap](results/extension/tables/paired_block_intervals.csv) of the **original fits** at 1 bp gave a 95% interval of [−0.95, 4.99] for the Sharpe difference.

### Exploratory follow-up through March 26, 2021

The follow-up kept the original 24 markets, model settings and selected epochs. It added 55 common intervals to the original 474. For the combined period we concatenate returns, calculate each seed’s Sharpe over all 529 intervals, then average across seeds.

| Evaluation period | Intervals | One-way cost | Plain LSTM | LSTM + CPD | Long-only | CPD wins vs. plain LSTM |
|---|---:|---:|---:|---:|---:|---:|
| 2019–2020 | 474 | 0 bp | 0.25 | 1.84 | 1.68 | 54/60 |
| 2019–2020 | 474 | 1 bp | −0.02 | 1.59 | 1.66 | 55/60 |
| Jan 5–Mar 26, 2021 only | 55 | 0 bp | 1.48 | 0.66 | −0.53 | 14/60 |
| Jan 5–Mar 26, 2021 only | 55 | 1 bp | 1.09 | 0.26 | −0.55 | 15/60 |
| Jan 2019–Mar 26, 2021 combined | 529 | 0 bp | 0.36 | 1.71 | 1.42 | 55/60 |
| Jan 2019–Mar 26, 2021 combined | 529 | 1 bp | 0.08 | 1.44 | 1.40 | 54/60 |

**Scope of the evidence.** We checked the last four rows using daily portfolio returns and turnover from a separate experiment. Its `scripts/summary.py` generated `results_by_seed.csv` and `results_summary.csv` outside this branch. Neither mode of `run_all.py` currently rebuilds those rows. The follow-up computed new CPD inputs with a TensorFlow/SciPy implementation of the GP likelihoods. Checks on one overlapping window per market showed small numerical differences from GPflow. The short follow-up does not establish why the ranking changed.

**Next steps.** Compare each market’s positions and return contributions to investigate the early-2021 reversal. Verify replacement series and their roll rules before extending the 24-market comparison through 2025.

## Reproduce the 2019–2020 results

Use Python 3.10–3.12 in a virtual environment. Run from the checkout root on `final-cost-extension`. Python 3.12 was used for the clean installation check.

```bash
python -m pip install -e ".[dev]"
python run_all.py
python -m pytest -q
```

**Quick mode** takes about 5–10 seconds after installation. It rebuilds both sets of tables and figures under `results/`, including when that directory starts empty. The tests take a few seconds. No WRDS login, GPU, model weights or private archive is needed.

The quick run reads `report/evidence/`. It recomputes portfolio statistics from dated returns and turnover, checks the validation winner and recomputes the 60-pair statistics from 120 seed/cost rows. For seeds 101, 202 and 303 it also recomputes scores from six daily portfolios and checks them against those rows. The other 57 pairs have score-level evidence here. To regenerate their daily portfolios, use full mode.

## Re-estimate from WRDS

Install the research dependencies in a clean environment. The CPU is the default. A GPU search requires a TensorFlow-compatible GPU setup and `--device gpu`. The GP fits and paired refits use CPUs.

```bash
python -m pip install -e ".[full,dev]"
python run_all.py --full
```

**Full mode** reuses `data/raw/wrds_panel.csv` if present. Otherwise it requests the data from WRDS and runs steps 02–04. To start with an authorized WRDS download instead, use `python run_all.py --full --export path/to/export.zip`. A CSV is also accepted. Pass `--workers 2` to reduce parallel GP memory use. Run a new data vintage in a separate checkout so it cannot be mixed with an existing cache.

### Data access

- Use a subscription to **LSEG Datastream Futures → Future Series** on WRDS. The PostgreSQL relation is `tr_ds_fut.wrds_fut_series`. Configure `PGUSER` and a libpq password file or other authorized libpq credentials outside the repository. Connection defaults are `wrds-pgdata.wharton.upenn.edu`, port 9737, database `wrds` and SSL. Use `--schema tr_ds_fut` to disambiguate accessible views. An optional `--metadata-table schema.table` adds separate static fields joined by series code.
- The query requests 1990-01-01 through 2025-12-31. For a web export select the [24 codes](configs/universe24.csv), `CalcSeriesCode`, `Date_` and `Settlement`. Preserve available descriptive and roll fields. Use ISO dates and CSV or a ZIP containing one CSV. A broader export is filtered to the same codes. Identical rows are collapsed and conflicting code/date keys stop the run.
- The original study used a WRDS web export. Importing that export through step 01 reproduced the historical 142,621-row panel and its SHA-256 in [config.yaml](configs/config.yaml). Step 02 consumed that CSV. A live database login has not been verified. Vendor revisions or differences in optional fields can change the file hash.
- Keep downloads outside the repository or in ignored `data/`. Steps 01–04 keep market observations, model features, predictions, training records and checkpoints local. The universe file contains codes, short market labels and tentative paper mappings. Continuous price indices do not recover individual-contract rolls or executable quantities.

### Run individual steps

Run the following commands in order for a fresh experiment. Times exclude installation. The estimated ranges depend on CPU, storage, worker count and early stopping.

| Step and command | Work and output | Approximate time |
|---|---|---|
| 01 · `python scripts/01_get_data.py --export path/to/export.zip` | Validate and write `data/raw/wrds_panel.csv`. Omit `--export` to query WRDS. | 14 s for the historical ZIP. Live download time unknown. |
| 02 · `python scripts/02_build_dataset.py` | Read step 01, segment histories, build causal features and classical baselines in `data/interim/author_runtime/`. | 13–30 s locally |
| 03 · `python scripts/03_replicate.py` | Fit or resume 279,195 GP windows, then 50 ordinary LSTM trials and 50 per CPD lookback. Replay six validation winners, export common intervals and execution paths, and write replication exhibits. | Historical GP invocation about 6.4 h with eight workers. Allow a day or more on slower CPUs. Original GPU searches about 7 + 39 min, CPU search can take several hours. Checkpoint replay about 1–3 min. |
| 04 · `python scripts/04_extend.py --full` | Run `scripts/refit_seeds.py` for each of 60 pairs, export scores, and rebuild both result sets. | Roughly 1–3 h on CPU, estimated from a 64 s pair and variable epoch counts. Reporting takes another 5–10 s. |
| Quick alternative · `python scripts/04_extend.py` | Rebuild from archived portfolio evidence, as in `python run_all.py`. | 5–10 s |

The 24-market full run writes fresh evidence under `data/processed/evidence/` and reads it back for reporting. It never replaces `report/evidence/`. Both modes write `results/`. Run quick mode again to restore the archived 2019–2020 tables. The separate supplementary studies below always use their original aggregate inputs.

### How the experiment works

1. The research sample covers 2010–2020. Each history needs 253 prior observations. Returns that cross the training/validation boundary are excluded from estimation. Features are checked against prefixes, and histories restart after material gaps or documented breaks. The first and last usable training targets were 2010-12-27 and 2016-12-30 (31,809 asset targets). Validation ran from 2017-01-03 through 2018-12-31 (11,844). The test retained 474 shared signal-to-target intervals from 2019-01-03 through 2020-12-30 (11,376 asset targets). The main pipeline stops at December 2020 even when the raw export contains later dates.
2. Each LSTM reads 63 time steps. GP changepoint detection estimates change strength and location using 10, 21, 63, 126 or 252 sessions. A failed fit can use only a preceding successful fit in the same segment. Validation Sharpe chose 252 in the reported study. The search uses seed 67 for the candidate order and `67 + 1009 × trial` for training. The original plain LSTM and selected CPD model came from trials 8 and 22, respectively. Only validation results determine checkpoint selection.
3. The paired study freezes the selected hyperparameters and refits both networks for each of `101, 202, …, 6060`, with independent validation stopping. The original search is excluded. `src/project/seed_study.py` writes per-fit daily returns, turnover, history and settings under `data/interim/seed_fits/`. `src/project/evaluation.py` produces `intervals/`, `seed60_sharpe.csv` and the three-pair `seed_refits/` subset. It computes Sharpe as √252 times mean daily return divided by its sample standard deviation.
4. Daily net return equals gross return less `cost_bps × one_way_turnover / 10000`. Turnover uses each asset's previous available exposure, including observations outside the matched calendar. The paper-style convention uses winsorized targets and waives the initial entry cost. The execution check uses raw index returns, starts flat, and compares immediate exposure with a one-session delay. All strategies use the same 24-market evaluation intervals. The 15% annual volatility target applies to each market before equal weighting. Long-only keeps a positive signal and adjusts the size of each exposure as volatility changes.

**Verification scope.** All 300 original trial histories were checked against their validation selections. Re-exporting the saved portfolio inputs reproduced the three interval files, six daily refit files and 60-pair score table byte for byte. The WRDS import, preparation, a 120-window GP check, reduced-budget searches and individual paired training were exercised separately. A new full 279,195-window search and all 120 refits were not repeated for this code review. A fresh CPU refit of seed 101 selected a different CPD epoch. Use quick mode for the archived 2019–2020 results. Hardware, numerical libraries and WRDS vintages can change newly trained models.

## Output files by script

[Step 03](scripts/03_replicate.py) produces the replication results. [Step 04](scripts/04_extend.py) rebuilds those outputs and adds the extension. [run_all.py](run_all.py) calls the same reporting functions. Run quick mode to generate files omitted from version control.

| Script | Output under `results/replication/` | Contents |
|---|---|---|
| 03, 04 | `tables/sample_coverage.csv` | First and last target dates and observations by split (slide 5) |
| 03, 04 | `tables/validation_selected_checkpoints.csv` | Validation scores and selected lookback (slide 6) |
| 03, 04 | `tables/paper_vs_replication_exhibit3.csv` | 12 strategies × 9 metrics alongside [published values](configs/published_exhibits.csv) (slide 7) |
| 03, 04 | `tables/gross_fixed_lookbacks.csv`, `tables/ex_post_15pct_metrics.csv`, `tables/ex_post_15pct_multipliers.csv` | Gross results and ex-post volatility normalization |
| 03, 04 | `tables/cost_sensitivity_0_to_5bps.csv` | Original fits and long-only by cost (slide 10 uses long-only at 0 and 1 bp) |
| 03, 04 | `tables/cross_study_context.csv`, `tables/five_asset_fold_comparison.csv`, `tables/CROSS_STUDY_CHECK.json` | Supplementary study checks in [cross_study.py](src/project/cross_study.py) |
| 03, 04 | `figures/cumulative_comparison.png`, `figures/cost_sensitivity.png` | Portfolio growth and trading cost sensitivity |

| Script | Output under `results/extension/` | Contents |
|---|---|---|
| 04 | `tables/seed60_summary.csv` | Paired means, differences, t intervals and wins for 2019–2020 (slides 9–11) |
| 04 | `tables/seed_sensitivity.csv` | Original fits and three pairs at 0–5 bp |
| 04 | `tables/matched_execution_costs.csv`, `figures/execution_costs.png` | Paper-style benchmark for slide 10 and separate execution-delay checks on raw returns |
| 04 | `tables/cost_thresholds.csv` | Original CPD vs. long-only crossing near 0.55 bp |
| 04 | `tables/calendar_year_sensitivity.csv` | Original fits by calendar year at 1 bp |
| 04 | `tables/paired_block_intervals.csv` | 2,000 paired circular resamples using blocks of 21 or 63 intervals |
| 04 | `tables/fifty_futures_costs.csv` | Five-fold averages from the supplementary 50-futures study |

### Supplementary studies and code provenance

- `report/evidence/fifty_futures/` contains supplementary results from [enze](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/enze), commit `de77fc6`. The source files are `report/tables/replication/transaction_costs_by_fold.csv` and `report/tables/extension/roll_costs_by_fold.csv`.
- `report/evidence/enze_five_assets/` contains supplementary results from [Enze-5-assets-reproduction](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/Enze-5-assets-reproduction), commit `f888746`. The source tables are `report/tables/replication/exhibits_by_fold.csv`, `selected_cpd_windows.csv` in that directory and `report/paper_reference_comparison.csv`. The single-series pilot uses `report/evidence/pilot_panel_observation.json`. Each study has a different universe or contract construction. These estimates are kept outside the 60-pair comparison.
- The 24-market workflow adapts [Group 67 Phase 1](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/group67-phase1-submission), commit `4e9e30c`, at the repository root. [Kieran Wood's implementation](https://github.com/kieranjwood/trading-momentum-transformer/tree/e0352cb0bdbf8045accb1bf1a5705ae0cb9ea624) supplies the model, Sharpe loss, batching, feature and GP routines. The [MIT notice](src/project/author_code/LICENSE) is retained. Compatibility changes include the Adam learning-rate argument, NumPy integer type and pandas calendar handling.
