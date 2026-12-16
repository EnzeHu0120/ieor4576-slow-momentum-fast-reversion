# Slow Momentum with Fast Reversion

**IEOR E4576 · Group 67** · Enze Hu (eh3203) and Jinrui Hu (jh5260)

We replicate Exhibit 3 of Wood, Roberts and Zohren (2022), *Slow Momentum with Fast Reversion*, using daily continuous futures indices for 24 WRDS markets. We test whether changepoint features improve a momentum LSTM after trading costs, across training seeds and with a one-session execution delay. The paper averages five-year windows on 50 Pinnacle futures. Our two-year test is a partial replication on a different sample.

| Annualized Sharpe | Plain LSTM | LSTM + CPD | CPD minus plain |
|---|---:|---:|---:|
| Paper, Exhibit 3, before costs | 1.62 | 2.16 | +0.54 |
| Original 24-market fit, before costs | −0.35 | 1.88 | +2.23 |
| Mean of 60 paired refits, before costs | 0.25 | 1.84 | +1.59 |
| Mean of 60 paired refits, 1 bp per side | −0.02 | 1.59 | +1.61 |

At 1 bp CPD beat the plain LSTM in 55 of 60 pairs. The 95% paired t interval for the mean gain was [1.33, 1.89], conditional on these markets, dates and selected settings. The 60 seeds share one return history. A 21-interval circular block bootstrap of the original fit gave [−0.95, 4.99]. Long only scored 1.66 versus 1.50 for that original CPD fit at 1 bp.

## Reproduce the presentation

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
| Quick alternative · `python scripts/04_extend.py` | Same published-evidence rebuild as `python run_all.py`. | 5–10 s |

The 24-market full run writes fresh evidence under `data/processed/evidence/` and reads it back for reporting. It never replaces `report/evidence/`. Both modes write `results/`. Run quick mode again to restore the presentation tables. The separate supplementary studies below always use their original aggregate inputs.

### How the experiment works

1. The research sample covers 2010–2020. Each history needs 253 prior observations. Returns that cross the training/validation boundary are excluded from estimation. Features are checked against prefixes, and histories restart after material gaps or documented breaks. The first and last usable training targets were 2010-12-27 and 2016-12-30 (31,809 asset targets). Validation ran from 2017-01-03 through 2018-12-31 (11,844). The test retained 474 shared signal-to-target intervals from 2019-01-03 through 2020-12-30 (11,376 asset targets). The 2021–2025 holdout on slide 9 is a proposal.
2. Each LSTM reads 63 time steps. GP changepoint detection estimates change strength and location using 10, 21, 63, 126 or 252 sessions. A failed fit can use only a preceding successful fit in the same segment. Validation Sharpe chose 252 in the reported study. The search uses seed 67 for the candidate order and `67 + 1009 × trial` for training. Test returns do not select checkpoints.
3. The paired study freezes the selected hyperparameters and refits both networks for each of `101, 202, …, 6060`, with independent validation stopping. The original search is excluded. `src/project/seed_study.py` writes per-fit daily returns, turnover, history and settings under `data/interim/seed_fits/`. `src/project/evaluation.py` produces `intervals/`, `seed60_sharpe.csv` and the three-pair `seed_refits/` subset. It computes Sharpe as √252 times mean daily return divided by its sample standard deviation.
4. Daily net return equals gross return less `cost_bps × one_way_turnover / 10000`. Turnover uses each asset's previous available exposure, including observations outside the matched calendar. The paper-style convention uses winsorized targets and waives the initial entry cost. The execution check uses raw index returns, starts flat, and compares immediate exposure with a one-session delay. All strategies use the same 24-market evaluation intervals.

**Verification scope.** All 300 original trial histories were checked against their validation selections. Re-exporting the saved portfolio inputs reproduced the three interval files, six daily refit files and 60-pair score table byte for byte. The WRDS import, preparation, a 120-window GP check, reduced-budget searches and individual paired training were exercised separately. A new full 279,195-window search and all 120 refits were not repeated for this code review. A fresh CPU refit of seed 101 selected a different CPD epoch. Use the archived evidence for the exact deck numbers. Hardware, numerical libraries and WRDS vintages can change newly trained models.

## Script and slide map

Paths below are relative to `results/`. **03** means `scripts/03_replicate.py`. **04** means `scripts/04_extend.py`. The one-command entry point uses the same functions. The [presentation](report/Group67_Final_Presentation.pptx) in this branch places the timeline on slide 3 and the paired design on slide 5.

| Script | Replication output under `replication/tables/` unless specified | Source or slide |
|---|---|---|
| 03, 04 | `sample_coverage.csv` | Prepared target dates, universe and split settings, slides 1 and 3 |
| 03, 04 | `validation_selected_checkpoints.csv` | Validation Sharpe by lookback, slides 3 and 11 |
| 03, 04 | `paper_vs_replication_exhibit3.csv` | 12 strategies × 9 metrics alongside `configs/published_exhibits.csv`, slides 2 and 4. Subtract plain LSTM from optimized CPD within each column. |
| 03, 04 | `gross_fixed_lookbacks.csv`, `ex_post_15pct_metrics.csv`, `ex_post_15pct_multipliers.csv` | Gross returns and ex-post volatility normalization |
| 03, 04 | `cost_sensitivity_0_to_5bps.csv` | Original model and long-only costs, slides 7 and 10 |
| 03, 04 | `cross_study_context.csv`, `five_asset_fold_comparison.csv`, `CROSS_STUDY_CHECK.json` | Supplementary study checks in `cross_study.py` |
| 03, 04 | `replication/figures/cumulative_comparison.png`, `replication/figures/cost_sensitivity.png` | `plotting.py` and `analysis_math.py` |

| Script | Extension output under `extension/tables/` unless specified | Source or slide |
|---|---|---|
| 04 | `seed60_summary.csv` | `all_60` rows for means, paired differences, t intervals and wins, slides 5, 6, 10 and 12 |
| 04 | `seed_sensitivity.csv` | Original search and three pairs at 0–5 bp |
| 04 | `cost_thresholds.csv` | Original CPD vs long-only crossing near 0.55 bp, slide 7 |
| 04 | `calendar_year_sensitivity.csv` | 2019 and 2020 at 1 bp, slide 8 |
| 04 | `paired_block_intervals.csv` | 2,000 paired circular resamples at 21 and 63 intervals, slide 12 |
| 04 | `matched_execution_costs.csv`, `extension/figures/execution_costs.png` | Raw-index rows at 1 bp by delay, slide 13 |
| 04 | `fifty_futures_costs.csv` | Separate five-fold averages from the 50-futures study |

### Supplementary studies and code provenance

- `report/evidence/fifty_futures/` contains supplementary results from [enze](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/enze), commit `de77fc6`. The source files are `report/tables/replication/transaction_costs_by_fold.csv` and `report/tables/extension/roll_costs_by_fold.csv`.
- `report/evidence/enze_five_assets/` contains supplementary results from [Enze-5-assets-reproduction](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/Enze-5-assets-reproduction), commit `f888746`. The source tables are `report/tables/replication/exhibits_by_fold.csv`, `selected_cpd_windows.csv` in that directory and `report/paper_reference_comparison.csv`. The single-series pilot uses `report/evidence/pilot_panel_observation.json`. Each study has a different universe or contract construction. These estimates are kept outside the 60-pair comparison.
- The 24-market workflow adapts [Group 67 Phase 1](https://github.com/EnzeHu0120/ieor4576-slow-momentum-fast-reversion/tree/group67-phase1-submission), commit `4e9e30c`, at the repository root. [Kieran Wood's implementation](https://github.com/kieranjwood/trading-momentum-transformer/tree/e0352cb0bdbf8045accb1bf1a5705ae0cb9ea624) supplies the model, Sharpe loss, batching, feature and GP routines. The [MIT notice](src/project/author_code/LICENSE) is retained. Compatibility changes include the Adam learning-rate argument, NumPy integer type and pandas calendar handling.
