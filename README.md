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

The [13-slide presentation](report/Group67_Final_Presentation.pptx) counts the cover as slide 1. The tables below distinguish the original replication, the paired refits and the exploratory early-2021 follow-up.

| Slides | What to check | Where to check it |
|---|---|---|
| 1–3 | Research question, outline and 24-market replication | [Universe](configs/universe24.csv) and [study settings](configs/config.yaml) |
| 4 | The LSTM uses a Sharpe-based loss on batch returns. Validation uses daily portfolio Sharpe. The Gaussian process (GP) supplies break severity and normalized time since the estimated break. | [Training loss](src/project/author_code/mom_trans/deep_momentum_network.py), [validation](src/project/seed_study.py) and [CPD](src/project/author_code/mom_trans/changepoint_detection.py) |
| 5 | Training in 2010–2016, validation in 2017–2018 and testing in 2019–2020 | [Sample coverage](report/evidence/sample_coverage.csv). Divide 11,376 asset targets by 24 for 474 common test intervals. |
| 6 | Validation Sharpe for 10, 21, 63, 126 and 252 sessions was 1.46, 1.50, 1.74, 1.74 and 1.80, respectively. The LSTM sequence length stayed at 63. | [Selected checkpoints](report/evidence/validation_selected_checkpoints.csv), column `validation_sharpe` |
| 7 | Paper vs. original replication, before costs | [Exhibit 3 comparison](results/replication/tables/paper_vs_replication_exhibit3.csv). Filter `metric=sharpe` and subtract `LSTM` from `LSTM-CPD-Optimised` in each column. |
| 8–9 | 60 paired training seeds, cost assumptions and Sharpe differences | [Per-seed scores](report/evidence/seed60_sharpe.csv) and both `all_60` rows in the [summary](results/extension/tables/seed60_summary.csv) |
| 10 | Plain LSTM, LSTM + CPD and long-only across the original, added and combined test periods | [Six-row comparison](results/extension/tables/holdout_2021_summary.csv) and [all pairs](results/extension/tables/holdout_2021_by_seed.csv). The long-only column uses the paper-style target and original timing. |
| 11 | S&P 500 E-mini futures during the study period | The daily price chart provides context for one market. The performance tables cover all 24 markets. |
| 12–13 | Conclusions, next steps and Q&A | In the [comparison](results/extension/tables/holdout_2021_summary.csv), filter for 1 bp. CPD beat plain LSTM in 55 original, 15 added and 54 combined pairs out of 60. |

On slide 7, “single training seed” refers to one selected fit per strategy in our original comparison. The winning trials used different training seeds (trials 8 and 22). The paper reports averages across test windows. The paired refits on slides 8–10 and 12 use a shared seed within each pair.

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

**What changed in 2021?** Plain LSTM outperformed the CPD model on average in the 55 added intervals. The combined window still favors CPD and shares 474 observations with the original test. The Treasury yield discussion on slide 10 gives market context. We have not attributed the portfolio changes to any particular market or driver.

**How to check the numbers.** [Step 05](scripts/05_holdout.py) reads the [portfolio aggregates](report/evidence/holdout_2021_moments.csv). Each of the two disjoint periods has 120 trained portfolios and one long-only benchmark (seed 0). Each row records the interval count, sums of gross returns and turnover, their sums of squares and their cross product. These suffice to compute the mean and sample variance of net returns at either cost. Combining periods means adding those statistics before calculating Sharpe. In the output, `wins_lstm` counts CPD wins against plain LSTM and `wins_long` counts CPD wins against long-only.

**Next steps.** Compare each market’s positions and return contributions to investigate the early-2021 reversal. Verify replacement series and their roll rules before extending the 24-market comparison through 2025.

## Reproduce the presentation

Use Python 3.10–3.12 in a virtual environment. Run from the checkout root on `final-cost-extension`. Python 3.12 was used for the clean installation check.

```bash
python -m pip install -e ".[dev]"
python run_all.py
python -m pytest -q
```

**Quick mode** takes about 5–10 seconds after installation. It rebuilds both sets of tables and figures under `results/`, including when that directory starts empty. The tests take a few seconds. No WRDS login, GPU, model weights or private archive is needed.

The quick run reads `report/evidence/`. Step 04 checks the validation winner, recomputes the 2019–2020 statistics from 120 seed/cost rows and checks six daily portfolios for seeds 101, 202 and 303. Step 05 uses the 242 aggregate rows to recover all three periods, checks all 120 original seed/cost rows against step 04 evidence and checks the long-only benchmark against the original daily data. Use `python scripts/05_holdout.py` to rebuild just the three-period comparison.

## Re-estimate from WRDS

Install the research dependencies in a clean environment. The CPU is the default. A GPU search requires a TensorFlow-compatible GPU setup and `--device gpu`. The GP fits and paired refits use CPUs.

```bash
python -m pip install -e ".[full,dev]"
python run_all.py --full
```

**Full mode** reuses `data/raw/wrds_panel.csv` if present. Otherwise step 01 requests data from WRDS. Steps 02–05 then prepare the sample, estimate the models, refit the pairs and evaluate the additional dates. For an authorized local export, run `python run_all.py --full --export path/to/export.zip`. A CSV is also accepted. The panel must cover all 24 markets through March 26, 2021. Pass `--workers 2` to reduce parallel GP memory use. Use a separate checkout for each data vintage to avoid mixing caches.

### Data access

- Use a subscription to **LSEG Datastream Futures → Future Series** on WRDS. The PostgreSQL relation is `tr_ds_fut.wrds_fut_series`. Configure `PGUSER` and a libpq password file or other authorized libpq credentials outside the repository. Connection defaults are `wrds-pgdata.wharton.upenn.edu`, port 9737, database `wrds` and SSL. Use `--schema tr_ds_fut` to disambiguate accessible views. An optional `--metadata-table schema.table` adds separate static fields joined by series code.
- The query requests 1990-01-01 through 2025-12-31. For a web export select the [24 codes](configs/universe24.csv), `CalcSeriesCode`, `Date_` and `Settlement`. Preserve available descriptive and roll fields. Use ISO dates and CSV or a ZIP containing one CSV. A broader export is filtered to the same codes. Identical rows are collapsed and conflicting code/date keys stop the run.
- The original study used a WRDS web export. Importing that export through step 01 reproduced the historical 142,621-row panel and its SHA-256 in [config.yaml](configs/config.yaml). Step 02 consumed that CSV. A live database login has not been verified. Vendor revisions or differences in optional fields can change the file hash.
- Keep downloads outside the repository or in ignored `data/`. Steps 01–05 keep market observations, model features, predictions, training records and checkpoints local. The universe file contains codes, short market labels and tentative paper mappings. Continuous price indices do not recover individual-contract rolls or executable quantities.

### Run individual steps

Run the following commands in order for a fresh experiment. Times exclude installation. The estimated ranges depend on CPU, storage, worker count and early stopping.

| Step and command | Work and output | Approximate time |
|---|---|---|
| 01 · `python scripts/01_get_data.py --export path/to/export.zip` | Validate and write `data/raw/wrds_panel.csv`. Omit `--export` to query WRDS. | 14 s for the historical ZIP. Live download time unknown. |
| 02 · `python scripts/02_build_dataset.py` | Read step 01, segment histories, build causal features and classical baselines in `data/interim/author_runtime/`. | 13–30 s locally |
| 03 · `python scripts/03_replicate.py` | Fit or resume 279,195 GP windows, then 50 ordinary LSTM trials and 50 per CPD lookback. Replay six validation winners, export common intervals and execution paths, and write replication exhibits. | Historical GP invocation about 6.4 h with eight workers. Allow a day or more on slower CPUs. Original GPU searches about 7 + 39 min, CPU search can take several hours. Checkpoint replay about 1–3 min. |
| 04 · `python scripts/04_extend.py --full` | Run `scripts/refit_seeds.py` for 60 pairs, save validation-selected weights locally, export scores and rebuild the original tables. | Roughly 1–3 h on CPU, estimated from a 64 s pair and variable epoch counts. Reporting takes another 5–10 s. |
| 05 · `python scripts/05_holdout.py --full` | Fit the added GP windows, check the overlaps, then apply the frozen step 04 models and long-only strategy through March 26. | About 10 min for 1,430 GP fits on four CPU workers, plus roughly 20–30 min for 60 pairs (inference estimate from two pairs). |
| Quick alternative · `python run_all.py` | Run the reporting paths of steps 04 and 05 using archived evidence. | 5–10 s |

If you have the original follow-up portfolio ZIP, `python scripts/05_holdout.py --archive path/to/portfolio.zip` recreates the aggregates in `data/processed/portfolio_import/` and writes the comparison tables in a few seconds. It reads only `long.csv` and the 120 expected `daily/<seed>_<model>.csv` files. The public rebuild needs no ZIP.

Full mode writes new evidence under `data/processed/evidence/` and keeps `report/evidence/` intact. Both modes write `results/`. Run quick mode again to restore the archived presentation results. The supplementary studies below always use their original aggregate inputs.

### How the experiment works

1. The research sample covers 2010–2020. Each history needs 253 prior observations. Returns that cross the training/validation boundary are excluded from estimation. Features are checked against prefixes, and histories restart after material gaps or documented breaks. The first and last usable training targets were 2010-12-27 and 2016-12-30 (31,809 asset targets). Validation ran from 2017-01-03 through 2018-12-31 (11,844). The test retained 474 shared signal-to-target intervals from 2019-01-03 through 2020-12-30 (11,376 asset targets). The original comparison ends in December 2020. Step 05 alone evaluates later targets.
2. Each LSTM reads 63 time steps. GP changepoint detection estimates change strength and location using 10, 21, 63, 126 or 252 sessions. A failed fit can use only a preceding successful fit in the same segment. Validation Sharpe chose 252 in the reported study. The search uses seed 67 for the candidate order and `67 + 1009 × trial` for training. The original plain LSTM and selected CPD model came from trials 8 and 22, respectively. Only validation results determine checkpoint selection.
3. The paired study freezes the selected hyperparameters and refits both networks for each of `101, 202, …, 6060`, with independent validation stopping. The original search is excluded. `src/project/seed_study.py` writes per-fit daily returns, turnover, history and settings under `data/interim/seed_fits/`. `src/project/evaluation.py` produces `intervals/`, `seed60_sharpe.csv` and the three-pair `seed_refits/` subset. It computes Sharpe as √252 times mean daily return divided by its sample standard deviation.
4. Daily net return equals gross return less `cost_bps × one_way_turnover / 10000`. Turnover uses each asset's previous available exposure, including observations outside the matched calendar. The paper-style convention uses winsorized targets and waives the initial entry cost. The execution check uses raw index returns, starts flat, and compares immediate exposure with a one-session delay. All strategies use the same 24-market evaluation intervals. The 15% annual volatility target applies to each market before equal weighting. Long-only keeps a positive signal and adjusts the size of each exposure as volatility changes.
5. Step 05 extends the feature history through March 26, 2021. It keeps the original features and epochs, computes new CPD signals using the TensorFlow/SciPy GP likelihoods from the follow-up, and records the differences from GPflow on one overlapping window per market. Finite fits at the iteration cap are retained. The GP status codes, overlap differences and daily returns stay in `data/interim/holdout_2021/`. Positions carry across the year boundary. Each replay must match its step 04 portfolio on the original dates before the added dates enter the comparison.

**Verification scope.** We checked the 300 original validation trial histories and reproduced the saved interval files, six daily refit files and 60-pair score table byte for byte. The public follow-up reproduced the original experiment’s 360 seed/period/cost rows and six summary rows to floating-point precision. The WRDS export import, data preparation, a 120-window GP check, reduced-budget searches and individual paired training were exercised separately.

For step 05 we ran 1,406 new GP windows and 24 overlap checks on the historical WRDS export. Seven changepoint fits reached the iteration limit. The largest absolute differences from the historical GPflow inputs were 0.000023 for severity and 0.0244 for normalized location. We checked long-only across all 529 intervals and replayed fresh fits for seeds 101 and 202.

We did not repeat the full 279,195-window search and all 120 refits. A fresh CPU fit for seed 101 selected a different CPD epoch. Hardware, numerical libraries and WRDS vintages can change newly trained models. Use quick mode for the reported results.

## Output files by script

[Step 03](scripts/03_replicate.py) produces the replication results. [Step 04](scripts/04_extend.py) rebuilds those outputs and adds the paired refits and cost analysis. [Step 05](scripts/05_holdout.py) adds the three-period comparison. [run_all.py](run_all.py) calls the same reporting functions. Run quick mode to generate files omitted from version control.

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
| 04 | `tables/seed60_summary.csv` | Paired means, differences, t intervals and wins for 2019–2020 (slides 9–10 and 12) |
| 04 | `tables/seed_sensitivity.csv` | Original fits and three pairs at 0–5 bp |
| 04 | `tables/matched_execution_costs.csv`, `figures/execution_costs.png` | Paper-style benchmark for slide 10 and separate execution-delay checks on raw returns |
| 04 | `tables/cost_thresholds.csv` | Original CPD vs. long-only crossing near 0.55 bp |
| 04 | `tables/calendar_year_sensitivity.csv` | Original fits by calendar year at 1 bp |
| 04 | `tables/paired_block_intervals.csv` | 2,000 paired circular resamples using blocks of 21 or 63 intervals |
| 04 | `tables/fifty_futures_costs.csv` | Five-fold averages from the supplementary 50-futures study |
| 05 | `tables/holdout_2021_by_seed.csv` | 60 seeds × three test periods × two cost settings, with a common long-only benchmark |
| 05 | `tables/holdout_2021_summary.csv` | Mean Sharpe ratios, paired gains, 95% paired t intervals and win counts (slides 10 and 12) |

### Supplementary studies and code provenance

- `report/evidence/fifty_futures/` contains supplementary results from [enze](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/enze), commit `de77fc6`. The source files are `report/tables/replication/transaction_costs_by_fold.csv` and `report/tables/extension/roll_costs_by_fold.csv`.
- `report/evidence/enze_five_assets/` contains supplementary results from [Enze-5-assets-reproduction](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/Enze-5-assets-reproduction), commit `f888746`. The source tables are `report/tables/replication/exhibits_by_fold.csv`, `selected_cpd_windows.csv` in that directory and `report/paper_reference_comparison.csv`. The single-series pilot uses `report/evidence/pilot_panel_observation.json`. Each study has a different universe or contract construction. These estimates are kept outside the 60-pair comparison.
- The 24-market workflow adapts [Group 67 Phase 1](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/group67-phase1-submission), commit `4e9e30c`, at the repository root. [Kieran Wood's implementation](https://github.com/kieranjwood/trading-momentum-transformer/tree/e0352cb0bdbf8045accb1bf1a5705ae0cb9ea624) supplies the model, Sharpe loss, batching, feature and GP routines. The [MIT notice](src/project/author_code/LICENSE) is retained. Compatibility changes include the Adam learning-rate argument, NumPy integer type and pandas calendar handling.
