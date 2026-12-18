# Experiment Log

Append-only record of every experiment: what was changed, the result, what went wrong, and what was decided.
Newest entry at the bottom. Entries are never edited after the fact, except to fill in a result marked *pending*.
Open ideas live in [NEXT_STEPS.md](NEXT_STEPS.md).

**Conventions**
- *OOS* = out-of-sample, 2006-01-06 to 2020-11-20 (777 weeks). *IC* = mean weekly cross-sectional Spearman rank IC against the next-week FF5 residual return.
- Sharpe values are for the `max_sharpe` objective unless stated otherwise.
- Settings are never chosen on OOS results; a change is adopted only if it can be justified before seeing them (bug fix, burn-in or validation evidence).

---

## E01 — Faithful baseline (2026-11-04)
- **Setting:** original 21 features, original target, original ML ensemble (ElasticNet + RF + XGB); only bugs fixed; top-100 universe.
- **Result:** OOS IC 0.003 (t_NW 0.41); Sharpe 0.53 (market 0.54).
- **Problem:** the original target `alpha.shift(-1)` is not forward-looking (rank corr 0.96 with the current alpha, 0.008 with next week's residual return), so the baseline effectively predicts the present.
- **Decision:** new target = next-week FF5 residual return; `ML_baseline` is kept unchanged as the reference.

## E02 — Run 1: full pipeline, rolling 260-week window (2026-11-04)
- **Setting:**
  - 60 features (21 baseline + 39 selected from the 285-factor pool on 2001–05 burn-in);
  - 260-week window = 207 train + 1 embargo + 52 validation; no refit; retrain every 4 weeks;
  - DL: 3 seeds, warm start from the previous retrain, WPCC loss.
- **Result (OOS IC):**

  | Model | IC | Train IC | Val IC | Sharpe |
  |---|---|---|---|---|
  | ML | 0.028 | – | 0.023 | 0.50 |
  | DL_full (warm) | 0.018 | 0.64 | 0.025 | 0.50 |
  | DL_cold | 0.026 | 0.12 | 0.039 | 0.49 |
  | DL_no_relation | 0.013 | 0.57 | 0.023 | 0.48 |
  | DL_no_prior | 0.018 | 0.65 | 0.024 | 0.47 |
  | DL_no_gru | 0.011 | 0.65 | 0.022 | 0.45 |
  | DL_mse | 0.008 | 0.69 | 0.018 | 0.55 |
  | DL_base21 | 0.008 | 0.58 | 0.015 | 0.50 |
  | Ensemble (ML + DL rank average) | 0.028 | – | – | 0.53 |

  - No Sharpe difference vs the baseline is significant (all JK p > 0.35).
- **Problems:**
  1. Warm start overfits: train IC 0.64 vs 0.12 for cold start, and lower OOS IC.
  2. Only 207 training weeks per retrain, and the 52 most recent weeks never enter the training set.
- **Decision:** cold start becomes the main DL model (warm start becomes the ablation `DL_warm`); lengthen the training window and refit on the full window.

## E03 — Training speed engineering (2026-11-04/05)
- **Tried:**
  1. Seed-batched ensemble: 5 seeds stacked in one network, one cuDNN GRU call per seed. Mathematically identical to separate training (verified by self-test). **3.3× faster**, peak VRAM 705 MB.
  2. Several DL processes sharing the GPU: **no gain.** Windows time-slices the GPU, and 4 processes overflowed VRAM (12× slower). Settled on 2 workers.
  3. XGBoost on GPU: adopted.
  4. Random forest with per-tree subsample `max_samples=25000`: fit time 219 s → a few seconds. Adopted.
  5. Lazy, bounded submission of ML tasks, to cap RAM: adopted.
- **Rejected:** retraining every 8 weeks instead of 4 (user decision).

## E04 — Feature-selection rule: drop candidates redundant with the baseline (2026-11-05)
- **Change:** added a step before the greedy pass. Any candidate with |ρ| ≥ 0.7 against one of the 21 baseline features is dropped. ρ = time average of the weekly cross-sectional Spearman correlation inside the universe, 2001–05.
- **Result:**
  - 305 candidates → 60 features (21 + 39);
  - dropped: 66 redundant with the baseline, 13 redundant with an added feature, 166 cut by the cap of 60;
  - 224 candidates pass both the |ICIR| ≥ 0.05 floor and the sign-stability filter;
  - without the cap, the filters alone keep 127.
- **Also done:** all code and notebooks English-only; broker names removed from the feature-source text.

## E05 — Run 2: rolling 520-week window + refit, 60 features (2026-11-05)
- **Setting:**
  - rolling 520-week window (grows from 260 weeks at the first retrain until 2011);
  - early stopping on the last 52 weeks, then each seed is refit on the full window for its best epoch count;
  - DL: 5 seeds, cold start; ML uses the identical protocol.
- **Runtime:** 54 min for everything (DL_full 47 min on the GPU; ML in parallel on the CPU).
- **Result:**

  | Model | IC | t_NW | Train IC | Val IC | Q5−Q1 (ann.) | Sharpe |
  |---|---|---|---|---|---|---|
  | ML | 0.0352 | 6.60 | – | 0.033 | 17.3% | 0.54 |
  | DL_full | 0.0357 | 6.51 | 0.129 | 0.048 | 20.9% | 0.52 |
  | Ensemble | **0.0386** | 6.87 | – | – | 21.1% | 0.52 |

  - DL − ML IC = +0.0005, paired NW t = +0.15, so the two are tied.
  - Correlation between the weekly ML and DL ICs: 0.76.
  - IC by sub-period, DL / ML: 2006–10 0.055 / 0.049; 2011–15 0.019 / 0.033; 2016–20 0.034 / 0.023.
  - All Sharpe ratios are ≈ 0.5, roughly the market's (0.54); no difference is significant (JK p > 0.8).
- **Diagnostics:**
  1. **Fast overfitting.** Train IC 0.13 → val 0.048 → OOS 0.036. Early stopping fired in 99% of retrains, at a median best epoch of 4 out of 30.
  2. **Validation IC carries no information.** Correlation of the retrain's val IC with the next 4 weeks' OOS IC: DL +0.04, ML −0.02. Best epoch vs next-4-week OOS IC: +0.02.
  3. **Relation priors are inactive.** The learned biases are all ≈ 0.001, and attention mass on same-sector stocks is 16.9%, against 16.7% under uniform attention. Cause: the biases start at 0, train at the global lr of 4e-4, and training stops after ~60 steps, so they can move at most ~0.02.
  4. The signal doesn't reach the portfolio: a ~20% annual quintile spread gives a Sharpe close to the market's, and `target_risk` fell back to min-variance in 460 problems.
- **Decisions:**
  - Nested per-retrain hyperparameter search is **dropped**, because finding 2 shows it would select on noise.
  - Fix the relation-bias learning (E07).

## E06 — Run 2 sensitivity: no feature cap, 127 features (2026-11-05)
- **Setting:** same as E05, but `MAX_FEATURES=none` (127 = 21 + 106).
- **Runtime:** 101 min.
- **Result:**

  | Model | IC | t_NW | Train IC | Val IC | Sharpe |
  |---|---|---|---|---|---|
  | ML | **0.0392** | 7.48 | – | 0.035 | 0.52 |
  | DL_full | 0.0352 | 6.28 | 0.146 | 0.048 | 0.56 |
  | Ensemble | **0.0408** | 7.28 | – | – | 0.54 |

  - DL − ML IC = −0.0040, paired NW t = −1.04 (not significant).
  - Relation biases are again ≈ 0.
- **Reading:** the extra 67 features help ML but not DL, which overfits slightly faster (train IC 0.146).
- **Decision:** keep 60 features (fixed before any results) as the main version; report 127 as a sensitivity check.

## E07 — Relation biases: separate learning rate (2026-11-05)
- **Change:** the relation biases (4 relations × 4 heads per seed) get their own AdamW group: lr 1e-2 (25× the global lr), no weight decay. Config field `TrainConfig.rel_bias_lr`; `None` restores the old behaviour.
- **Justification:** an optimisation defect identified in E05 (the parameters could not move), not OOS performance.
- **Burn-in check** (first retrain, training data 2001–05 only, 5 seeds):

  | | max \|b\| sector / industry / geo / ρ | Val IC | Train IC | Best epoch |
  |---|---|---|---|---|
  | Old (lr 4e-4) | 0.021 / 0.014 / 0.027 / 0.016 | 0.0519 | 0.214 | 8.2 |
  | New (lr 1e-2) | 0.579 / 0.334 / 0.647 / 0.446 | 0.0515 | 0.215 | 8.2 |

  - The biases now move. Their seed/head means stay small (sector −0.06, geo −0.09, ρ +0.05), so different heads learn different signs.
- **Full run** (60 features, DL_full only, ML reused from E05; 54 min; results in `cache/results_w520_relb`):

  | | E05 (old) | E07 (fix) |
  |---|---|---|
  | OOS IC (t_NW) | 0.0357 (6.51) | 0.0358 (6.57) |
  | Train / val IC | 0.129 / 0.048 | 0.129 / 0.048 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.055 / 0.019 / 0.034 | 0.054 / 0.019 / 0.034 |
  | Sharpe (max_sharpe) | 0.52 | 0.52 |
  | Final-retrain max \|b\| sector / industry / geo / ρ | ≈ 0.003 | 0.30 / 0.15 / 0.38 / 0.25 |
  | Same-sector attention mass (uniform = 16.7%) | 16.9% | 17.6% |

- **Reading:**
  - The optimisation defect is fixed: the biases can now move.
  - They still settle near 0, with **no consistent sign across seeds or heads**. For example, the sector bias is +0.29 in one seed/head and −0.22 in another.
  - So the data gives no stable reward for the soft sector, industry, geo or ρ priors. Results are unchanged.
  - This is a genuine negative result for soft relation priors in this setting, not a training failure.
- **Decision:**
  - Keep the fix (`rel_bias_lr=1e-2`); it is correct and harmless.
  - The relation-prior hypothesis is next tested with a hard graph (`DL_gat`). Fixing the market gate (E08) comes first.
- **Note:** the joblib `KeyError` printed at the end of the run is a known loky resource-tracker cleanup message at kernel shutdown, not a notebook error. No cell failed.

## E08 — Diagnostic: the market gate is also inactive (2026-11-05)
- **Check:** the final E05 retrain of `DL_full` (no new training).
  - Gate weights W (60×5): max |W| 0.013, mean |W| 0.003.
  - Over the last 300 weeks the gate 2σ(Wm + b) stays between 0.966 and 1.038 (std 0.005).
- **Cause:** the same as the relation biases in E05. The gate starts as the identity (W = 0), trains at the global lr of 4e-4, and early stopping ends training after ~60 steps.
- **Consequence:** the 5 market-state variables have effectively not been used. Any statement about "regime conditioning" in the write-up is currently unsupported.
- **Not yet fixed:** E07 changes only the relation biases. See NEXT_STEPS.

## E09 — Market gate: separate learning rate (2026-11-06)
- **Change:** the gate parameters join the relation biases in their own AdamW group: lr 1e-2, no weight decay. Config field `TrainConfig.gate_lr`; `None` restores the old behaviour. No new state variables.
- **Justification:** the optimisation defect found in E08, not OOS performance.
- **Burn-in check** (first retrain, training data 2001–05 only, 5 seeds):

  | | Gate range over the training weeks | Mean time-std of the gate | Val IC | Train IC | Best epoch |
  |---|---|---|---|---|---|
  | Old (lr 4e-4) | 0.92 – 1.08 | 0.007 | 0.0515 | 0.215 | 8.2 |
  | New (lr 1e-2) | 0.14 – 1.77 | 0.113 | 0.0506 | 0.200 | 6.6 |

  - The gate now responds to market state.
- **Full run** (60 features, DL_full only, ML reused from E05; 58 min; results in `cache/results_w520_gate`):

  | | E07 (relation-bias fix only) | E09 (+ gate fix) |
  |---|---|---|
  | OOS IC (t_NW) | 0.0358 (6.57) | 0.0361 (6.51) |
  | Train / val IC | 0.129 / 0.048 | 0.138 / 0.050 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.054 / 0.019 / 0.034 | 0.053 / 0.022 / 0.034 |
  | DL − ML IC (paired NW t) | +0.0007 (0.20) | +0.0009 (0.27) |
  | Sharpe (max_sharpe) | 0.52 | 0.53 |
  | Final-retrain gate range (last 300 weeks) | ≈ 1.00 | 0.41 – 1.60 |

- **Reading:**
  - The gate is now active out of sample; its weights are spread evenly over the 5 market variables.
  - The only visible effect is a slightly higher **train** IC (0.129 → 0.138) with an unchanged OOS IC. The extra flexibility is absorbed by in-sample fitting.
  - So the current 5-variable market state, applied as an input gate, carries no OOS signal.
- **Decision:**
  - Keep the fix (`gate_lr=1e-2`); it is a correctness fix.
  - Deprioritise the market-state upgrade (NEXT_STEPS #4 was conditional on E09 showing signal).
  - Next on the queue: `DL_gat`.

## E11 — `DL_gat`: graph attention on a hard graph (2026-11-06)
- **Change:** in the relation layer, stock i may attend only to its neighbours. The neighbours are:
  - itself;
  - same-GICS-sector stocks;
  - the 5 stocks with the highest past-52-week residual-return correlation with it (point-in-time).
- **Relation biases** (learned inside the neighbourhood): sector, industry and ρ only.
  - The *same state* relation is dropped (user decision 2026-11-06), so the bias set is 3 relations instead of 4.
  - A first launch with all 4 relations was stopped after a few minutes, before any results.
- Everything else is unchanged from E09: gate and bias learning-rate fixes, same training protocol.
- Config: `ModelConfig.graph='sector_rho'`, `graph_k=5`, `relations=('sector','industry','rho')`.
- **Graph size on real data:** 16.7 neighbours per stock on average, including itself (min 6, max 31), out of ~100. Sector alone gives 13.8.
- **Justification:** assignment Option A (GAT on sector + correlation edges). Soft biases on a dense graph learned nothing (E07), and the literature finds sparse graphs work better (ALSP-TF, GAPNet).
- **Checks:** the self-test (seed ensemble == single model with the graph mask) passes on the GPU.
- **Full run** (50 min; `cache/results_w520_gat`; DL_full copied from E09):

  | | ML | DL_full (dense, soft biases) | DL_gat (hard graph) |
  |---|---|---|---|
  | OOS IC (t_NW) | 0.0352 (6.60) | 0.0361 (6.51) | 0.0363 (6.64) |
  | Train / val IC | – / 0.033 | 0.138 / 0.050 | 0.144 / 0.049 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.049 / 0.033 / 0.023 | 0.053 / 0.022 / 0.034 | 0.051 / 0.025 / 0.033 |
  | Sharpe (max_sharpe) | 0.54 | 0.53 | 0.53 |

  - Paired weekly IC differences (NW t): DL_gat − DL_full +0.0002 (0.14); DL_gat − ML +0.0011 (0.30).
  - Correlation of weekly IC: DL_gat vs DL_full **0.96**; vs ML 0.73.
  - Learned biases (final retrain), mean over seeds and heads: sector +0.007, industry −0.024, ρ −0.004. Per-seed signs differ, so again no consistent sign.
- **Reading:**
  - Restricting attention to ~17 neighbours (sector ∪ top-5 ρ) leaves the predictions almost unchanged (0.96 IC correlation with the dense model).
  - The relation layer as currently built (one attention + biases, dense or hard) is not where the signal comes from.
  - Whether it contributes *anything* under the current protocol is untested: the run-1 `DL_no_relation` ablation used the old protocol. This is the next decisive test.
- **Decision:** keep `graph` and `relations` as options; the main model stays `DL_full` for now. The next steps are re-prioritised in NEXT_STEPS (baselines first, then a stopping rule).

## E10 — Literature review: market state and stock relations (2026-11-06)
- Read 18 papers (8 market-state, 10 stock-relations).
- Wrote one executed note notebook per paper next to the PDFs: model equations, components, data needs, evidence, critique, minimal PyTorch code, and relevance to this project.
- Candidate components derived for our data are listed in NEXT_STEPS (M1–M6, R1–R6, G1–G2).
- **Main lessons:**
  1. Separate channels per relation with gated fusion beat a single mixed structure (ACT, MDGNN, HERALD).
  2. Static priors alone rarely beat a good temporal encoder (HIST, STHAN-SR, FactorGCL).
  3. Keep the market state low-dimensional; feeding raw macro inputs hurts (Chen–Pelger–Zhu).
  4. US large-cap ICs are small everywhere (PRISM-VQ, HERALD).

## E12 — Phase A: does the relation layer or the market gate matter at all? (2026-11-06)
- **Runs** (current protocol: 520-week window, 4-week retrain, refit, 5 seeds, relation-bias and gate lr 1e-2; `cache/results_w520_phaseA`; ML and DL_full copied from E09):
  - `DL_no_relation`: attention + FFN block removed (20k parameters instead of 54k).
  - `DL_no_gate`: market gate removed (new `ModelConfig.use_gate` flag; features enter the MLP unscaled). Self-test passes with the flag.
- **Results** (777 OOS weeks, 76 min for both):

  | | ML | DL_full | DL_no_relation | DL_no_gate |
  |---|---|---|---|---|
  | OOS IC | 0.0352 | 0.0361 | **0.0396** | 0.0323 |
  | Train / val IC | – / 0.033 | 0.138 / 0.050 | 0.123 / 0.051 | 0.122 / 0.045 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.049 / 0.033 / 0.023 | 0.053 / 0.022 / 0.034 | 0.053 / 0.026 / 0.039 | 0.048 / 0.018 / 0.030 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.54 | 0.53 / 0.72 | 0.54 / 0.67 | 0.52 / 0.62 |

  - Paired weekly IC differences (NW t; sub-period means 06–10 / 11–15 / 16–20):
    - DL_no_relation − DL_full: **+0.0036 (t 1.56)**; +0.0004 / +0.0046 / +0.0057, same sign in all 3.
    - DL_no_gate − DL_full: **−0.0038 (t −1.44)**; −0.0049 / −0.0032 / −0.0032, same sign in all 3.
    - DL_no_relation − ML: +0.0044 (t 1.20); DL_full − ML: +0.0009 (t 0.27).
  - Rank-average ensembles: ML + DL_no_relation 0.0414 vs ML + DL_full 0.0391 (paired t 1.75).
  - Weekly IC correlation between the three DL variants: 0.89–0.90.
  - Portfolio Sharpe stays ≈ market for every variant (signal-to-portfolio gap unchanged).
- **Reading:**
  - Neither difference passes the pre-set rule (t > 2), but both are consistent across all three sub-periods.
  - The relation layer does not help and probably hurts slightly: removing it lowers train IC (0.138 → 0.123) and raises OOS IC, i.e. it adds fitting capacity that does not generalise.
  - The market gate (360 parameters) is weak evidence of a *positive* contribution, the first for any market-state component.
  - Seed noise between two runs of the same config has not been measured; a ~0.003 IC difference may be close to it.
- **Decision:**
  - New reference model: `DL_no_relation` (gate kept). Phase B relation candidates must beat it; Phase C market-state candidates are built on it.
  - The relation layer stays as an option but leaves the main model unless a Phase B variant beats `DL_no_relation`.

## E13 — A3: seed-noise check for `DL_no_relation` (2026-11-06)
- **Run:** `DL_no_relation_s2` = `DL_no_relation` with seeds 5–9 instead of 0–4; nothing else changed (45 min; `cache/results_w520_seed`). The notebook builder now lives in `notebook_src/`.
- **Results:**

  | | DL_full (seeds 0–4) | DL_no_relation (0–4) | DL_no_relation_s2 (5–9) | 10-seed average of the two |
  |---|---|---|---|---|
  | OOS IC | 0.0361 | 0.0396 | 0.0385 | **0.0410** |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.022 / 0.034 | 0.053 / 0.026 / 0.039 | 0.052 / 0.027 / 0.036 | – |
  | Train / val IC | 0.138 / 0.050 | 0.123 / 0.051 | 0.123 / 0.049 | – |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.53 / 0.72 | 0.54 / 0.67 | 0.55 / 0.72 | – |

  - **Seed noise:** s2 − DL_no_relation = −0.0011 (t −0.40); weekly IC correlation between the two seed groups 0.88, the same as between *different* DL configs (0.88–0.90).
  - s2 − DL_full: +0.0025 (t 1.00); sub-periods −0.0006 / +0.0054 / +0.0027.
  - 10-seed average − DL_full (5 seeds): +0.0050 (t 2.44); vs ML +0.0059 (t 1.70). This mixes two effects (no relation layer, and twice as many seeds), so it is not a clean test of the relation layer.
- **Reading:**
  - The seed gap (0.0011) is about one third of the Phase A gaps (0.0036 / −0.0038), so those gaps are not pure seed noise. Both seed groups without the relation layer beat DL_full (+0.0036, +0.0025).
  - Weekly predictions vary as much across seeds as across configs, so averaging more seeds is itself a regulariser: 10 seeds give 0.041 vs 0.039 for 5.
- **Decision:**
  - Keep `DL_no_relation` as the reference.
  - Seed count: moving to 10 seeds is justified a priori (variance reduction, no new hyperparameter), but it was observed on OOS data. Proposed for the final frozen model only, applied equally to every DL variant in the final ablation; candidate comparisons stay at 5 seeds vs 5 seeds.

## E14 — C1: market-state FiLM on the final hidden state (2026-11-06, overnight autonomous queue)
- **User instruction (2026-11-06 night):** run NEXT_STEPS in order without asking; log every run; keep a component only if it beats the best model so far; drop ideas that keep failing. Adoption uses the pre-set rule (paired NW t > 2 and the same sign in ≥ 2 of 3 sub-periods); gaps < ~0.002 are seed noise (E13).
- **Change:** on `DL_no_relation` (gate kept), add h ⊙ (1+γ(m)) + β(m) before the head. FiLM is zero-initialised (identity) and trained with the gate lr. The self-test now also randomises the gate and FiLM weights so the check is not trivial.
  - `DL_film`: FiLM reads the base 5 market variables.
  - `DL_film_ff`: FiLM reads the base 5 plus the 4- and 12-week SMB, HML, RMW, CMA returns (13 inputs; the market factor is already in the base 5). The gate still reads the base 5 only (`d_gate`).
- **Results** (`cache/results_w520_film`, ~80 min for both; reference `DL_no_relation` 0.0396):

  | | DL_no_relation | DL_film | DL_film_ff |
  |---|---|---|---|
  | OOS IC | 0.0396 | 0.0369 | 0.0357 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.026 / 0.039 | 0.047 / 0.030 / 0.033 | 0.046 / 0.029 / 0.032 |
  | Train / val IC | 0.123 / 0.051 | 0.130 / 0.048 | 0.151 / 0.050 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.67 | 0.51 / 0.72 | 0.49 / 0.63 |

  - vs `DL_no_relation`: DL_film −0.0027 (t −0.97; sub −/+/−); DL_film_ff −0.0040 (t −1.08; sub −/+/−).
- **Reading:** readout modulation adds fitting capacity (train IC up, most with the factor returns) and loses OOS IC. Both gain only in 2011–15. The market state does not usefully change "which directions pay" at this sample size.
- **Decision:** rejected. FiLM and the factor-return state stay as options (`film`, `market_ff`) but are not used. Next: B1 (`DL_rch`) and B3 (`DL_rch_slow`) together.

## E15 — B1 + B3: one message channel per relation, and slow-only propagation (2026-11-07, overnight queue)
- **Change** (both on `DL_no_relation` + relation layer, gate kept): a new relation layer, `relation_mode='channels'`, replaces attention + biases.
  - agg_c = row-normalised neighbour mean over three channels: same sector, same industry, top-5 ρ. Self is excluded; only valid stocks can be neighbours.
  - z = LN(h + Σ_c σ(u_c·[h, agg_c]) ⊙ W_c agg_c), i.e. a per-stock gate per relation (ACT / MDGNN / HERALD style).
  - `DL_rch` (B1): the layer acts on the fused hidden state, as the old attention did.
  - `DL_rch_slow` (B3): the layer acts on the feature-MLP embedding only; the GRU (short-horizon) output bypasses it.
  - The self-test covers both modes, padding invariance, and ensemble == single models.
  - `walkforward` now saves every seed's final weights (`*_last_models_all_seeds.pt`) for any configuration.
- **Results** (`cache/results_w520_rel`, ~75 min for both; reference `DL_no_relation` 0.0396):

  | | DL_no_relation | DL_rch (B1) | DL_rch_slow (B3) |
  |---|---|---|---|
  | OOS IC | 0.0396 | 0.0360 | 0.0336 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.026 / 0.039 | 0.048 / 0.025 / 0.035 | 0.048 / 0.024 / 0.029 |
  | Train / val IC | 0.123 / 0.051 | 0.149 / 0.049 | 0.134 / 0.048 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.67 | 0.52 / 0.66 | 0.52 / 0.67 |

  - vs `DL_no_relation`: DL_rch −0.0036 (t −1.37), negative in all 3 sub-periods; DL_rch_slow −0.0060 (**t −2.15**), negative in all 3.
  - Learned gates (final retrain, last 52 weeks, mean over valid stocks): sector / industry / ρ = 0.51 / 0.50 / 0.48 (B1) and 0.49 / 0.51 / 0.50 (B3). Every seed is in 0.45–0.56, i.e. still at the σ(0) = 0.5 initialisation, with no preference among relations.
- **Reading:**
  - Separate channels do not rescue the relation idea. Like attention (E07, E11), the layer raises train IC (0.149) and lowers OOS IC.
  - Moving it to the slow embedding is worse still, and significantly worse than having no layer.
  - Neighbour averages of our features carry no extra next-week residual information beyond each stock's own features; the gates confirm the model finds no relation worth weighting.
- **Decision:** rejected. Remaining relation candidate: B2 (bottleneck, no priors). If it also fails, the relation layer is removed from the main model (Phase D).

## E16 — B2 + C2: low-rank market bottleneck, and filtered regime probability (2026-11-07, overnight queue)
- **Changes** (on `DL_no_relation`):
  - `DL_bneck` (B2): relation layer = 6 learned prototypes.
    - Formulas: a_i = softmax_m(h_i·p_m/√H); u_m = attention-weighted mean of h; b_i = Σ_m a_im u_m; z = LN(h + σ(v·[h,b]) ⊙ W b).
    - No prior relations (StockMixer / FactorGCL style).
  - `DL_regime` (C2): a 6th market variable, the forward-filtered probability of the high-variance state of a 2-state Markov-switching model (switching mean and variance) on the weekly market return. It is fed to the gate.
    - Parameters are fitted once on the burn-in (1998 to 2005-12), then forward-filtered only, so there is no look-ahead (`walkforward.regime_probs`).
    - Sanity check: yearly mean P(high-vol) is 0.92 in 2000–01, 0.05 in 2005–06, 0.90 in 2008–09, 0.02 in 2017 and 0.76 in 2020.
- **Results** (`cache/results_w520_bc`; reference `DL_no_relation` 0.0396):

  | | DL_no_relation | DL_bneck (B2) | DL_regime (C2) |
  |---|---|---|---|
  | OOS IC | 0.0396 | 0.0343 | 0.0394 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.026 / 0.039 | 0.047 / 0.025 / 0.031 | 0.053 / 0.029 / 0.036 |
  | Train / val IC | 0.123 / 0.051 | 0.127 / 0.047 | 0.125 / 0.051 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.67 | 0.50 / 0.69 | 0.55 / 0.71 |

  - vs `DL_no_relation`: DL_bneck −0.0053 (**t −2.10**), negative in all 3 sub-periods; DL_regime −0.0002 (t −0.07; sub −/+/−).
- **Reading:**
  - B2: even an identity-free, rank-6 exchange between stocks hurts OOS IC significantly.
  - C2: the regime probability is harmless but adds nothing; the gate already sees market vol and dispersion.
- **Decision:**
  - Both rejected.
  - **The relation family is closed.** Every relation layer tried hurts or does nothing, and the ones with a significant effect are significantly negative: dense attention + biases (E07, E12), hard graph (E11), channels (E15), slow-only (E15), bottleneck (E16). The relation layer is removed from the main model; all runs stay in the report as negative results.
  - Market state: only the sigmoid input gate has (weak) support (E12). FiLM (E14) and regime (E16) are rejected; C3 runs next.

## E17 — C3 softmax gate, and dropout 0.3 (2026-11-07, overnight queue)
- **Changes** (on `DL_no_relation`):
  - `DL_gate_sm` (C3): the gate becomes α = K·softmax(Wm), so features compete (MASTER). Zero init = identity; gate lr 1e-2.
  - `DL_drop3` (first Phase D regularisation run): dropout 0.1 → 0.3 everywhere.
- **Results** (`cache/results_w520_c3`; reference 0.0396):

  | | DL_no_relation | DL_gate_sm (C3) | DL_drop3 |
  |---|---|---|---|
  | OOS IC | 0.0396 | 0.0395 | 0.0397 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.026 / 0.039 | 0.055 / 0.028 / 0.035 | 0.054 / 0.027 / 0.038 |
  | Train / val IC | 0.123 / 0.051 | 0.121 / 0.051 | 0.110 / 0.051 |
  | Best epoch (mean) | 4.8 | 4.3 | 6.0 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.67 | 0.53 / 0.67 | 0.52 / 0.66 |

  - vs reference: DL_gate_sm −0.0001 (t −0.11); DL_drop3 +0.0001 (t +0.09).
  - Weekly IC correlation with the reference is 0.97–0.98. The same seeds and identity-initialised changes give nearly the same trajectories, so these paired tests are tighter than across-architecture tests.
- **Reading:**
  - The gate form does not matter.
  - Dropout 0.3 lowers train IC (0.123 → 0.110) and lengthens training (6 epochs) but leaves OOS IC unchanged. The train–val gap is not where the OOS loss comes from; early stopping plus the refit already control it.
- **Decision:**
  - Both rejected: no gain, and the simpler setting is kept.
  - **Phase C closed:** the sigmoid input gate on the 5 market variables is the only market-state component kept (weak support, E12).
  - Next: G1 multi-horizon auxiliary loss (`DL_aux4`) and weight decay 1e-3 (`DL_wd3`).

## E18 — G1 multi-horizon auxiliary loss, and weight decay 1e-3 (2026-11-07, overnight queue)
- **Changes** (on `DL_no_relation`):
  - `DL_aux4` (G1): loss = WPCC(score, 1-week residual) + 0.5 · WPCC(score, 4-week forward residual).
    - The aux label at week w spans weeks w+1..w+4. It is used only if w ≤ (last label week of the training set) − 3, so there is no leakage past the retrain date.
    - Same score, no extra head. New `TrainConfig.aux_weight / aux_h`; `y_aux` is built in `build_model_arrays(target_aux=...)`.
  - `DL_wd3`: AdamW weight decay 1e-4 → 1e-3.
- **Results** (`cache/results_w520_reg`; reference 0.0396):

  | | DL_no_relation | DL_aux4 (G1) | DL_wd3 |
  |---|---|---|---|
  | OOS IC | 0.0396 | 0.0374 | 0.0397 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.026 / 0.039 | 0.052 / 0.024 / 0.036 | 0.054 / 0.026 / 0.039 |
  | Train / val IC | 0.123 / 0.051 | 0.119 / 0.050 | 0.123 / 0.051 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.67 | 0.51 / 0.64 | 0.53 / 0.67 |

  - vs reference: DL_aux4 −0.0022 (t −1.30), negative in all 3 sub-periods. DL_wd3 +0.0001 (weekly IC correlation 1.00: with ~60 optimiser steps per retrain, decay 1e-3 barely changes the weights).
- **Reading:** pulling the score toward the 4-week horizon dilutes the 1-week signal (short-term reversal is a large part of it) rather than regularising it. Weight decay is inert in this training regime.
- **Decision:** both rejected. Next: M5 time-decay weighting (`DL_decay`, half-life 260 weeks) and lr 2e-4 (`DL_lr2`).

## E19 — M5 time-decay weighting, and learning rate 2e-4 (2026-11-07, overnight queue)
- **Changes** (on `DL_no_relation`):
  - `DL_decay` (M5): per-date loss weights 0.5^(age / 260 weeks), where age is measured from the last label week of the training set. The half-life is fixed a priori (DDG-DA's simple baseline). New `TrainConfig.decay_halflife`.
  - `DL_lr2`: lr 4e-4 → 2e-4.
- **Results** (`cache/results_w520_m5`; reference 0.0396):

  | | DL_no_relation | DL_decay (M5) | DL_lr2 |
  |---|---|---|---|
  | OOS IC | 0.0396 | 0.0360 | 0.0371 |
  | IC 2006–10 / 2011–15 / 2016–20 | 0.053 / 0.026 / 0.039 | 0.053 / 0.020 / 0.035 | 0.053 / 0.020 / 0.038 |
  | Train / val IC | 0.123 / 0.051 | 0.117 / 0.050 | 0.112 / 0.049 |
  | Sharpe (max_sharpe, full / 2018-11+) | 0.54 / 0.67 | 0.51 / 0.70 | 0.53 / 0.70 |

  - vs reference: DL_decay −0.0036 (**t −2.44**); DL_lr2 −0.0025 (**t −2.08**). Both are negative in all 3 sub-periods, mostly in 2011–15.
- **Reading:**
  - Down-weighting old weeks throws away useful cross-sections. The 520-week window is better used evenly, consistent with E05, where the longer window helped.
  - A lower lr under-fits within the early-stopping budget.
- **Decision:** both rejected. **The search is finished:** no candidate beat `DL_no_relation` (C1, B1, B2, B3, C2, C3, dropout, weight decay, G1, M5, lr).
  - The frozen model is `DL_no_relation`: sigmoid market gate + feature MLP + GRU + CSNorm + WPCC.
  - Launched the final grid (`FINAL_GRID=1`, `cache/results_w520_final`, notebook `_trial_final.ipynb`). Every DL config uses seeds 0–9:
    - `DL_full` = the frozen model;
    - `DL_relation` = frozen + attention relation layer (the old DL_full);
    - `DL_no_gate`, `DL_no_gru`, `DL_mse`, `DL_base21`.
    - ML and ML_baseline are reused (identical setup).

## E20 — Portfolio-translation analysis: why IC ≈ 0.04 gives Sharpe ≈ market (2026-11-07, overnight)
- **Data:** existing results in `cache/results_w520_m5`; no training. Scripts: `notebook_src/portfolio_translation.py`, plus an ad-hoc top-quintile turnover check.
- **Signal side** (equal-weighted quintiles inside the universe, next-week FF5 residual return, 777 weeks):

  | | Q5−Q1 ann. (t, Sharpe) | Q5 − universe mean ann. (t, Sharpe) |
  |---|---|---|
  | ML | 17.3% (5.6, 1.45) | 9.9% (5.1, 1.33) |
  | DL (frozen) | 19.9% (5.6, 1.44) | 9.1% (4.1, 1.05) |

- **Cost of harvesting it long-only** (top quintile, equal weight, rebalanced weekly):
  - One-way turnover is ~60% per week.
  - At 10 bps per side, the 9–10%/yr gross residual alpha falls to 3.0% (DL) / 3.6% (ML) per year, net Sharpe 0.34 / 0.48.
- **Portfolio side** (FF5 regression of the weekly net excess returns, HAC t):

  | | alpha ann. (t) | β_mkt | R² |
  |---|---|---|---|
  | ML, max_sharpe | 1.4% (0.69) | 1.11 | 0.90 |
  | DL, max_sharpe | 1.8% (0.85) | 1.16 | 0.90 |
  | ML / DL, target_return | 0.5% / 0.6% (< 0.7) | 1.04 / 1.05 | 0.95 / 0.96 |
  | ML / DL, target_risk | −2.0% / −2.2% (−1.8) | 1.00 / 1.01 | 0.94 / 0.93 |

- **Reading:**
  - The models' signal is real and large in residual terms: Q5−Q1 Sharpe ≈ 1.4 for both.
  - It is fast: 60% weekly turnover, largely short-horizon reversal, so costs take about two thirds of the long-only alpha.
  - The optimised portfolios (μ = RF + β·λ̂ + IC·σ·score, Ledoit-Wolf Σ, long-only, 5% cap, sector cap) are ~90–96% explained by FF5, with β ≈ 1.1. They keep turnover at ~22%/week by staying close to a market-like book, which dilutes the alpha to 0.5–2%/yr (t < 1).
  - So the Sharpe ≈ market outcome is a portfolio-construction and cost result, not a failure of the alpha models. DL vs ML differences are invisible at the portfolio level for the same reason.
- **Decision:**
  - Report this as the explanation of the IC-to-Sharpe gap.
  - Turnover-aware construction (for example an EMA of scores across weeks or a rebalancing buffer, with the span fixed a priori) is listed in NEXT_STEPS as an option for the user. It changes the backtest design, so it was not run autonomously.

## E21 — Final grid: frozen model + ablations, 10 seeds each (2026-11-07, overnight)
- **Setup:** `FINAL_GRID=1`, `cache/results_w520_final`, seeds 0–9 for every DL config; ML reused. Reference = `DL_full` (the frozen model, no relation layer). Decision rule unchanged (NW t > 2, same sign in ≥ 2 of 3 sub-periods).
- **Results** (OOS weekly rank IC, 777 weeks):

  | Model | IC | 06–10 | 11–15 | 16–20 | Δ vs DL_full (t) | Δ vs ML (t) | max_sharpe SR |
  |---|---|---|---|---|---|---|---|
  | **DL_full** | **0.0414** | 0.0540 | 0.0298 | 0.0404 | – | +0.0063 (1.78) | 0.56 |
  | DL_relation (+ attention relation layer) | 0.0381 | 0.0530 | 0.0232 | 0.0381 | −0.0033 (−1.91), 3/3 negative | +0.0029 (0.89) | 0.52 |
  | DL_no_gate | 0.0357 | 0.0484 | 0.0226 | 0.0362 | **−0.0057 (−2.94)**, 3/3 negative | +0.0006 (0.16) | 0.53 |
  | DL_no_gru | 0.0392 | 0.0514 | 0.0285 | 0.0375 | −0.0023 (−1.16), 3/3 negative | +0.0040 (1.22) | 0.53 |
  | DL_mse | 0.0420 | 0.0543 | 0.0329 | 0.0387 | +0.0006 (0.67), mixed | +0.0068 (1.98) | 0.53 |
  | DL_base21 | 0.0308 | 0.0456 | 0.0185 | 0.0281 | **−0.0107 (−3.08)**, 3/3 negative | −0.0044 (−1.01) | 0.53 |
  | Ensemble (rank-avg ML + DL_full) | 0.0408 | | | | −0.0006 (−0.33) | **+0.0057 (2.76)** | |
  | ML | 0.0352 | 0.0492 | 0.0331 | 0.0229 | −0.0063 (−1.78) | – | 0.54 |

  Train / val IC: DL_full 0.126 / 0.052; DL_relation 0.144 / 0.052 (more in-sample fit, same validation, worse OOS).
- **Reading:**
  - The 10-seed frozen model reaches IC 0.0414, the best of all runs. DL beats ML by +0.0063 with the same sign in 2 of 3 sub-periods (DL loses in 2011–15), t = 1.78: economically clear, just under the t > 2 bar.
  - The ML + DL ensemble beats ML significantly (t 2.76) but adds nothing over DL alone.
  - Significant components: the market gate (−0.0057, t −2.94) and the expanded feature set (−0.0107, t −3.08). GRU helps consistently (3/3 sub-periods) but not significantly.
  - The relation layer hurts (−0.0033, t −1.91, 3/3 negative). This confirms its removal in E12 on a fresh 10-seed sample.
  - WPCC vs MSE: no difference (+0.0006, t 0.67). Both are cross-sectionally normalised (CSNorm at the head), so the loss choice matters little.
  - Portfolio Sharpe is ≈ 0.52–0.56 for everything (E20 explains why).
- **Decision:** the final grid is done. The frozen model is the deliverable model. Stop autonomous training; the remaining steps (notebook regeneration, report narrative, turnover-aware construction, cleanup) need the user.

## E22 — Sensitivity: frozen model with 127 features (no cap), 10 seeds (2026-11-07)
- **Setup:** `FINAL_GRID=1`, `MAX_FEATURES=none` (127 = 21 + 106), `DL_CONFIGS=DL_full`, `cache/results_w520_f127`, notebook `_trial_f127.ipynb`. ML retrained on the same 127 features.
- **Results** (OOS weekly rank IC, 777 weeks):

  | Model | IC | 06–10 | 11–15 | 16–20 | max_sharpe SR (full / 2018-11+) |
  |---|---|---|---|---|---|
  | DL, 127 features | 0.0401 | 0.0565 | 0.0237 | 0.0399 | 0.60 / 0.74 |
  | ML, 127 features | 0.0392 | 0.0487 | 0.0278 | 0.0411 | 0.53 / 0.72 |
  | Ensemble, 127 | 0.0413 | | | | |
  | DL, 60 features (E21) | 0.0414 | 0.0540 | 0.0298 | 0.0404 | 0.56 / 0.71 |
  | ML, 60 features (E21) | 0.0352 | 0.0492 | 0.0331 | 0.0229 | 0.54 / 0.54 |

  - Paired NW t: DL127 − DL60 −0.0014 (−0.49); ML127 − ML60 +0.0041 (1.32); DL127 − ML127 +0.0008 (0.23, 1 of 3 sub-periods positive); DL60 − ML127 +0.0022 (0.62); Ens127 − DL127 +0.0013 (0.65); Ens127 − ML127 +0.0021 (0.99).
  - Train / val IC: DL127 0.162 / 0.052 vs DL60 0.126 / 0.052. Best epoch ≈ 4.6 in both.
- **Reading:**
  - The extra 67 features do not help DL (−0.0014, not significant). DL fits more in-sample (train IC 0.162) with the same validation IC, which is more overfitting, as in E06.
  - They help ML (+0.0041, not significant), mostly in 2016–20. With 127 features ML ties DL.
  - So the DL − ML gap depends on the feature set: under 60 features it is +0.0063 (t 1.78); under 127 it is ≈ 0. Neither is significant. The robust statements are "DL ≥ ML" and "the ensemble ≥ either".
- **Decision:** the main version stays at 60 features (fixed before any results). Report this as a sensitivity check, stating plainly that the DL advantage is not robust to the feature-set size.

## E23 — Soft feature selection: L1 on the market-gate output, 127 features (2026-11-07)
- **Motivation (E22):** with 127 features DL over-fits (train IC 0.162, same val IC) while ML gains, consistent with "the MLP cannot select features, trees / ElasticNet can". A first-layer group lasso is inert here: each retrain makes only ~70 Adam steps at lr 4e-4, so first-layer columns (norm ≈ 0.41) can move ≤ ~0.03. The gate already scales each feature, starts at 1 and trains at lr 1e-2, so the penalty goes on its output.
- **Change:** `TrainConfig.gate_l1`: loss += λ · mean over dates and features of the gate value 2σ(Wm+b), per seed. Config `DL_gatel1` = frozen model + `gate_l1=0.1`, 127 features, 10 seeds.
- **λ calibration** (first retrain only, training data 2001–05, 10 seeds; rule fixed beforehand: mean gate ≈ 0.75, i.e. the penalty is clearly active without closing everything):

  | λ | 0 | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
  |---|---|---|---|---|---|---|
  | mean gate | 0.99 | 0.96 | 0.91 | **0.76** | 0.53 | 0.38 |
  | features 1–60 / 61–127 | 0.99 / 0.99 | 0.97 / 0.96 | 0.92 / 0.91 | 0.77 / 0.74 | 0.55 / 0.52 | 0.38 / 0.37 |

  - λ = 0.1 chosen. Selectivity is weak: the gate shrinks almost uniformly (range 0.62–1.08; 20% of features < 0.7). The burn-in val IC was not used (E05: uninformative).
- **Run:** `_trial_gatel1.ipynb`, `cache/results_w520_f127` (ML and DL_full reused from E22). **Stopped by the user before it finished; no result.** The `gate_l1` option (default 0) and the `DL_gatel1` config remain in the code.

## E24 — Window sensitivity: expanding window from the data start (2026-11-07)
- **Motivation:** E19 (time decay significantly worse, mostly 2011–15) suggests old cross-sections are useful; the 520-week window starts dropping data in 2011, the weakest DL sub-period.
- **Setup:** `LOOKBACK=none` (new env switch in `build_nb.py`), `FINAL_GRID=1`, `DL_CONFIGS=DL_full`, 60 features, 10 seeds; ML retrained under the same window. Identical to E21 up to 2010; from 2011 the window keeps growing (to ≈ 1,000 weeks by 2020). `cache/results_expand_final`, `_trial_expand.ipynb`.
- **Status of the result:** proposed after seeing the 520-week results, so it is a sensitivity check; the main version stays at 520 weeks unless the user accepts it as a protocol change.
- **Results** (OOS weekly rank IC, 777 weeks):

  | Model | IC | 06–10 | 11–15 | 16–20 | max_sharpe SR (full / 2018-11+) |
  |---|---|---|---|---|---|
  | DL, expanding | 0.0400 | 0.0540 | 0.0267 | 0.0393 | 0.55 / 0.67 |
  | ML, expanding | 0.0366 | 0.0490 | 0.0259 | 0.0348 | 0.51 / 0.50 |
  | Ensemble, expanding | 0.0406 | | | | |
  | DL, 520 weeks (E21) | 0.0414 | 0.0540 | 0.0298 | 0.0404 | 0.56 / 0.71 |
  | ML, 520 weeks (E21) | 0.0352 | 0.0492 | 0.0331 | 0.0229 | 0.54 / 0.54 |

  - Paired NW t: DL expanding − 520 −0.0014 (−0.80); ML expanding − 520 +0.0014 (0.48); DL − ML (expanding) +0.0034 (1.15, **3 of 3 sub-periods positive**); ensemble − ML (expanding) +0.0040 (**2.21**).
  - DL train / val IC 0.133 / 0.052; best epoch 5.2. Weekly IC correlation DL vs ML 0.84 (0.77 under 520).
- **Reading:**
  - 2006–10 is identical by construction (DL 0.0540 both), a sanity check.
  - The hypothesis is rejected: 2011–15 does **not** improve with more old data (DL 0.0298 → 0.0267, ML 0.0331 → 0.0259). Its weakness is the period, not the dropped data. E19's result means "weight the 520 weeks evenly", not "use more years".
  - The expanding window helps ML only in 2016–20 (0.023 → 0.035), which narrows the DL − ML gap, but DL now wins in all 3 sub-periods.
- **Decision:** keep the 520-week window (no gain for DL; t −0.80). Report as a window sensitivity check: DL ≥ ML and ensemble > ML hold under both windows.

## Housekeeping (2026-11-07)
- Trial notebooks moved to `experiments/notebooks/`; trial result folders moved to `cache/experiments/` (index: `experiments/README.md`). Paths in the entries above refer to the old locations; `cache/results_w520_final` and `cache/results` stay in place.

## E25 — DL covariance denoising (assignment part 2, option A), frozen DL_full alpha (2026-11-07)
- **Motivation:** Σ = Ledoit-Wolf on 52 weekly returns of ~100 stocks (q = N/T ≈ 1.9, singular sample covariance).
- **Pitfall found while designing it:** after the `frequency=1` unit fix, the baseline L2 penalty γ = 0.1 is larger than the weekly portfolio variance (equal weights: γ‖w‖² ≈ 1e-3 vs wᵀΣw ≈ 7e-4). It pulls every portfolio towards equal weights and mutes Σ. γ is now a config field (`l2_gamma`, default 0.1 = unchanged); the comparison is run at γ = 0.1, 0.1/52 (the same strength in annual units) and 0 (minimum variance only).
- **Setup (`cov_denoise.py`, notebook Part 9):**
  - Correlation from the trailing 252 daily total returns (q ≈ 0.4), daily vols, Σ_week = 5·DCD.
  - Rotation-invariant estimators: LW_weekly (baseline), LW_daily, NLS_daily (Ledoit-Wolf 2020 analytical nonlinear shrinkage), Det (Transformer over eigenvalue tokens, MSE), Diffusion (conditional DDPM over the same correction, same denoiser network; mean of 32 samples × 3 seeds).
  - The networks learn r_k = log d*_k − log d^NLS_k, where d* = u_k' C_future u_k is the oracle (next 63 trading days); r = 0 reproduces NLS.
  - Training data: every week from 2001, 8 random subsets of 80–100 stocks with complete windows. Retrained yearly at the first OOS week, using only samples whose target window had ended.
  - Step budgets fixed on a burn-in check (train ≤ 2004-06, test 2005, oracle log-eigenvalue MSE): sample eigenvalues 0.513, NLS 0.0505, Det 1,500 steps 0.0485 (3,000: 0.0492), Diffusion 3,000 steps 0.0459 (6,000: 0.0450, 1.5× the time). Chosen: Det 1,500, Diffusion 3,000.
- **Evaluation:** minimum-variance portfolios (5% / sector caps): realised vol, bias ratio, HAC t on the squared-return difference; DL_full portfolios with only Σ swapped (3 objectives × 2 γ).
- **Run:** `_trial_cov.ipynb`, `cache/experiments/results_cov` (a copy of results_w520_final; no alpha retraining). Result pending.
- **First run crashed** (machine problem mid-run; nothing cached). Likely cause: the next-year diagnostic sampled ~13k sequences (≈ 416 spectra × 32 samples) in one batch, ≈ 2 GB of attention per layer on an 8 GB laptop GPU that also drives the display. Fixes: sampling in chunks of ≤ 2,048 sequences (measured peak: training 215 MB, sampling 956 MB); `torch.cuda.set_per_process_memory_fraction(0.6)` so an overflow raises instead of stalling the driver; a checkpoint after every yearly retrain (`cov_denoise_partial.pkl`) so a crash loses at most one year. Relaunched.
- **Run v1 completed (peak VRAM 1,038 MB), but the Diffusion sampler blew up.** In 150 of 777 weeks (2008: 52, 2009: 52, 2020: 37) the corrections reached ±47–76 log units, so the next-year oracle MSE for the 2009 retrain was 113 and the bias ratio 20–5,000. Cause: the plain ε-form DDPM step divides by √α_T ≈ 0.03 at the first step, which amplifies errors on spectra outside the training range (max log λ in 2009: 4.01 vs 3.69 in training). Det was stable (|r| ≤ 1.04).
  - v1 min-variance at γ = 0 (realised vol, annualised): LW_weekly 14.77%, LW_daily 14.38%, NLS_daily 14.33%, Det 14.25% (t vs NLS −1.53), Diffusion 17.49%. Archived as `*_v1_unclipped.csv`.
  - **Fix (numerical only, no design change):** x̂₀-clipped ancestral sampling (Ho et al. 2020 "clip_denoised"; clip = training range of the target, ≈ 8 std). Check on the 2009 retrain: max |r| 0.95, no blow-up. The clipped Diffusion is still worse than NLS on 2009 (oracle MSE 0.68 vs 0.20; Det 0.080). Its mean correction has the wrong sign in most rank bins, so under regime shift the conditional diffusion extrapolates worse than the deterministic regressor. No further change to the Diffusion design, because the evidence is OOS (2009). Rerunning E25 (v2).
- **Run v2 result (clipped sampler; peak VRAM 1,039 MB; no blow-ups):**
  - Next-year oracle log-eigenvalue MSE, mean over 15 yearly retrains: NLS 0.139, Det 0.123 (beats NLS in 9/15 years), Diffusion 0.140 (beats NLS in 11/15 years; 0.107 vs NLS 0.136 excluding 2009, where it is 0.60). Diffusion wins in calm years and loses badly after regime shifts.
  - Min-variance realised vol at γ = 0 (annualised): LW_weekly 14.77%, LW_daily 14.38%, NLS 14.33%, Det 14.25% (t vs NLS −1.53), Diffusion 14.32% (t −0.19). Every daily-data estimator beats LW_weekly (t −2.0 to −2.6); none of the learned denoisers beats NLS significantly. Bias ratios 1.22–1.28 vs 1.65 for LW_weekly.
  - DL_full portfolios: swapping Σ changes Sharpe by ≤ 0.02 at γ = 0.1. At γ = 0.1/52, max_sharpe is 0.56 with LW_weekly vs 0.47–0.49 with the daily-data estimators; target_return is 0.57–0.59 with the daily-data estimators vs 0.56.
- **Decision:** the gain comes from daily data (q 1.9 → 0.4), not from the learned denoiser. The MSE-trained Det/Diffusion tie with NLS on the portfolio criterion, as Bongiorno et al. (2025) report for MSE-type cleaners under long-only constraints. Next: P1 in NEXT_STEPS (same network, realised-GMV-variance loss). Notebook archived in `experiments/notebooks/_trial_cov.ipynb`.
## E26 — L2 penalty in weekly units (γ = 0.1/52), optimiser only (2026-11-07)
- **Question:** after the `frequency=1` unit fix, γ = 0.1 is larger than the weekly portfolio variance and shrinks every portfolio towards uniform weights. Does a unit-consistent γ = 0.1/52 change the conclusions?
- **Setting:** the E21 cached alpha predictions (no retraining); only the optimiser is re-run with `L2_GAMMA=0.0019231`. Run: `experiments/notebooks/_trial_g52.ipynb`, `cache/experiments/results_g52`. New build switches: `L2_GAMMA`, `SKIP_COV`.
- **Result (full period 2006–2020, net of costs):**

| Objective | Model | Sharpe γ=0.1 → 0.1/52 | Vol | Weekly turnover |
|---|---|---|---|---|
| max_sharpe | ML_baseline | 0.528 → 0.542 | 19.8% → 18.0% | 0.22 → 0.25 |
| max_sharpe | ML | 0.539 → 0.558 | 22.6% → 20.5% | 0.46 → 0.72 |
| max_sharpe | DL_full | 0.558 → 0.560 | 23.8% → 21.7% | 0.60 → 0.87 |
| target_return | DL_full | 0.555 → 0.556 | 20.1% → 16.7% | 0.13 → 0.25 |
| target_risk | DL_full | 0.441 → 0.350 | 19.1% → 19.1% | 0.45 → 0.82 |

  - Sharpe differences vs ML_baseline remain insignificant (DL_full: ΔSharpe +0.017, JK p 0.91, NW t of the return gap 0.79).
- **Reading:** a smaller γ lowers volatility by ~2 pp (Σ now matters), but turnover rises by 40–80% and Sharpe is unchanged. The portfolio layer still does not separate the alpha models. The bottleneck is the score → weight translation (turnover, long-only, caps), not γ.
- **Decision:** none yet. γ = 0.1/52 is the unit-consistent choice. Adopting it as the main setting is the user's call; it should go together with turnover control (see NEXT_STEPS, portfolio-aware training).

## E27 — Cost-aware portfolio construction (P2), optimiser only (2026-11-07)
- **Setting:** cvxpy re-implementation of the three objectives (same constraints and L2 term) plus κ‖w − w_prev‖₁ in return units, κ = one-way cost 10 bp (not tuned). Net-of-cost Sharpe (max_sharpe), net return (target_risk), net return ≥ target (target_return). Weeks solved sequentially; chains in parallel (`portfolio_tc.py`, build switch `COST_AWARE=1`, Part 8b). Run: `experiments/notebooks/_trial_p1p2.ipynb`, `cache/experiments/results_cov/cost_aware*.csv`.
- **Validation:** κ = 0, γ = 0.1 reproduces the PyPortfolioOpt backtest exactly (DL_full 0.558, ML 0.539, ML_baseline 0.528); synthetic check max |Δw| < 1e-4.
- **Result (net of 10 bp, 2006–2020; Sharpe κ=0 → κ=10bp, weekly turnover):**

| Objective, γ | ML_baseline | ML | DL_full | Ensemble |
|---|---|---|---|---|
| max_sharpe, 0.1 | 0.528 → 0.529 | 0.539 → 0.564 (0.46 → 0.21) | 0.558 → 0.584 (0.60 → 0.31) | 0.519 → 0.536 |
| max_sharpe, 0.1/52 | 0.542 → 0.542 | 0.558 → 0.618 (0.72 → 0.26) | 0.560 → 0.589 (0.87 → 0.39) | 0.535 → 0.571 |
| target_return, 0.1 | 0.513 → 0.513 | 0.557 → 0.564 | 0.555 → 0.572 | 0.558 → 0.564 |
| target_return, 0.1/52 | 0.527 → 0.527 | 0.600 → 0.555 | 0.556 → **0.622** (0.25 → 0.18) | 0.562 → 0.569 |
| target_risk, 0.1 | 0.593 → 0.594 | 0.455 → 0.480 | 0.441 → 0.471 | 0.453 → 0.477 |

  - Pricing turnover halves it (DL max_sharpe 0.60 → 0.31) and raises the net Sharpe of the learned signals in 17 of 18 signal × objective × γ cells (exception: ML target_return γ=0.1/52, 0.600 → 0.555). NW t of κ=10bp vs κ=0 for the same signal: 1.0–3.1 (DL target_return γ=0.1/52: 3.12).
  - vs ML_baseline (κ = 10bp): DL_full target_return t 2.18 (γ=0.1) and 2.31 (γ=0.1/52), the first portfolio-level DL > baseline differences above 2. max_sharpe 1.0–1.1. target_risk is negative for all learned signals (−0.8 to −1.5): the volatility cap binds and the learned μ tilts into high-beta names. ML_baseline (z-score μ, order 1) is unaffected by κ by construction.
  - Caveat: 12 objective × γ cells; the t > 2 cells are not corrected for multiple testing.
- **Decision:** adopt the cost-aware optimiser (κ = cost) for the final portfolio comparison: it is the economically correct objective given the backtest's cost model, needs no tuning, and stops the optimiser from paying 1.5–4.5% a year to chase week-to-week score noise.

## E28 — Decision-focused covariance denoiser (P1), frozen DL_full alpha (2026-11-07)
- **Setting:** `E2E_GMV` = the Det network (Transformer over eigenvalue tokens, output layer at zero → starts at NLS), trained on the realised variance of the closed-form long-short GMV portfolio over the next 21 days relative to equal weight (Bongiorno et al. 2025), instead of the oracle-eigenvalue MSE. Same samples, yearly retrains, no look-ahead. Steps fixed on the burn-in (train ≤ 2004-06, test 2005; GMV variance ratio NLS 0.577, oracle 0.558, E2E 200 steps 0.567, 500 0.571, 1500 0.609) → 200. Batched GMV checked against numpy (|Δw| 1e-7). Run with Det/Diffusion predictions from cache.
- **Result:**
  - Its own objective, out of sample (next-year samples, unconstrained GMV variance / EW variance): NLS 0.545, E2E_GMV **0.477** (−12%; better in 14 of 15 years, e.g. 2020 0.586 vs 0.876).
  - Long-only 5%-capped minimum variance, γ = 0: 14.32% vs NLS 14.33% (t −0.23), Det 14.25%. Bias ratio 1.54 vs 1.22 (worse calibration: the loss is invariant to the overall risk level). At γ = 0.1 and 0.1/52 it is worse than NLS (t +4.8, +3.3).
  - DL_full portfolios: Sharpe changes ≤ 0.02 (target_return γ=0.1/52 0.598, the highest of the six Σ, but within noise).
- **Reading:** decision-focused training works for the decision it is trained on (unconstrained GMV) but the gain does not survive the long-only 5% cap and sector caps, which already regularise the solution (Jagannathan & Ma 2003). Bongiorno et al. report a long-only gain with a larger universe, 5-year windows, a learned lag kernel and a volatility branch; we kept only the eigenvalue part. The calibration loss (bias ratio) is the price of a scale-free loss.
- **Decision:** keep NLS_daily / LW_daily as the practical Σ upgrade (significant vs LW_weekly); report Det, Diffusion and E2E_GMV as the DL denoisers, none significantly better than NLS on the long-only test. No further denoiser variants.

## E29 — Decision-focused alpha loss DL_port (P3) (2026-11-07)
- **Setting:** frozen DL_full architecture, 10 seeds; loss = 0.5·WPCC + 0.5·portfolio loss. Portfolio layer: exact Euclidean projection of score/10 onto {Σw = 1, 0 ≤ w ≤ 5%} (the solution of a long-only capped MVO with identity residual risk; ~28 names, ~13 at the cap for N(0,1) scores). Portfolio loss = −(w'y − ȳ)/sd(y) per date. Weight 0.5 and temperature 10 fixed a priori (Lee et al. 2025); early stopping unchanged (validation rank IC). Projection Jacobian checked with gradcheck. Run: `experiments/notebooks/_trial_port.ipynb`, `cache/experiments/results_port`.
- **Result:**
  - OOS rank IC 0.0385 vs DL_full 0.0414: Δ −0.0029, NW t −1.84, negative in 3/3 sub-periods (−0.0004 / −0.0059 / −0.0025). Train IC 0.110 vs 0.126, best epoch 5.1 vs 4.0.
  - Portfolios (cost-aware, κ = 10 bp): not better. max_sharpe γ=0.1/52 net Sharpe 0.512 vs 0.589 (NW t vs DL_full −2.21), target_return 0.562 vs 0.622 (t −2.25); turnover unchanged (0.38 vs 0.39).
- **Reading:** the portfolio term rewards only the ordering at the top of the book, which WPCC already up-weights; with weekly IC ≈ 0.04 its gradient is mostly noise, so it dilutes the WPCC signal. Consistent with Butler & Kwon (2023): with tight long-only caps the integrated objective adds little, and in our case it costs signal.
- **Decision:** not adopted; kept in the final grid as the decision-focused ablation.

## E30 — Transformer over the factor history, replacing the feature MLP (DL_tfeat) (2026-11-08)
- **Setting (user request, fixed a priori):** the feature MLP is replaced by one pre-norm Transformer layer (4 heads, d 64, FFN 128, learnable positions) over the last 8 weekly snapshots of the 60 gated factors (MASTER-style intra-stock temporal attention); last token → fusion with the GRU branch; everything else as DL_full; 10 seeds. Factor history stored as `xh` [W, A, T, K] (a stock's snapshot is 0 in weeks it was outside the universe). Ensemble == single-model check extended to this encoder; memory: chunked gradient checkpointing (identical gradients, verified). Run: `experiments/notebooks/_trial_tfeat.ipynb`, `cache/experiments/results_tfeat` (this run already uses the new main notebook build: cost-aware optimiser, γ = 0.1/52).
- **Result:** OOS IC 0.0370 vs DL_full 0.0414: Δ −0.0044, NW t −2.20, negative in 3/3 sub-periods (−0.0033 / −0.0047 / −0.0053). Train IC 0.144 vs 0.126 (fits more, generalises worse); 50k vs 20k parameters; 305 min (GPU shared). Main-setting max_sharpe net Sharpe 0.545 vs 0.589.
- **Reading:** the factors are already rolling summaries, so 8 consecutive snapshots are highly redundant; the attention layer mainly adds capacity, which over-fits with ~470 weekly cross-sections per window. Same pattern as every capacity increase in the search.
- **Decision:** rejected (significantly worse). Kept in the final grid as an ablation.
- **Side result (first run of the new main build):** paired IC DL_full − ML +0.0063 (t 1.76); Ensemble − ML +0.0069 (t 3.55, 3/3 positive); main-setting max_sharpe net Sharpe ML 0.618, DL_full 0.589, Ensemble 0.571, ML_baseline 0.542 (JK p ≥ 0.6 for every pair).

## E31–E32 — Transformer over the factor history in parallel to the MLP; one joint Transformer over factors + raw series (2026-11-08)
- **Settings (user request, fixed a priori; 10 seeds; same rule):**
  - E31 `DL_tfeat_mlp`: the E30 Transformer (8 weekly factor snapshots) **in parallel** to the feature MLP on the current snapshot; both feed the fusion layer with the GRU. 62k parameters.
  - E32 `DL_tjoint`: one Transformer over 26 weekly tokens [60 gated factors, 3 raw series], replacing both the MLP and the GRU. 46k parameters; chunked gradient checkpointing (peak 2.6 GB), 345 min.
  - Run: `experiments/notebooks/_trial_tfeat2.ipynb`, `cache/experiments/results_tfeat2`.
- **Result (paired weekly rank IC vs DL_full 0.0414):**

| Variant | OOS IC | Δ | NW t | 2006–10 / 2011–15 / 2016–20 | Train IC | Main-setting max_sharpe |
|---|---|---|---|---|---|---|
| E30 DL_tfeat (replace MLP) | 0.0370 | −0.0044 | −2.20 | − / − / − | 0.144 | 0.545 |
| E31 DL_tfeat_mlp (parallel) | 0.0383 | −0.0032 | −1.56 | − / − / − | 0.142 | 0.583 |
| E32 DL_tjoint (one encoder) | 0.0383 | −0.0031 | −1.44 | − / − / − | 0.132 | 0.536 |

- **Reading:** all three temporal-attention variants fit the training windows better and generalise worse, negative in every sub-period. The factor history adds no information the current snapshot does not already carry (the factors are rolling statistics), and a single encoder over everything does not beat the MLP + GRU split. As a family of three tests, none passes even without a multiplicity correction.
- **Decision:** architecture frozen as DL_full. All three variants stay in the final grid as ablations.

## Final run of the main notebook (2026-11-08)
- `systematic_equity_strategy.ipynb` regenerated (final grid by default, search configs excluded) and executed on `cache/results` without errors. Main setting: cost-aware optimiser (κ = 10 bp), γ = 0.1/52. The κ = 0 cvxpy check reproduces PyPortfolioOpt (max |Δw| ≤ 3e-5). Optimiser fallbacks to minimum variance: 1,887 of 32,634 problems (5.8%).
- **Headline (net, 2006–2020):**
  - max_sharpe Sharpe: ML 0.618, DL_full 0.589, Ensemble 0.571, ML_baseline 0.542, market 0.538, equal weight 0.555. JK p ≥ 0.61 vs the baseline.
  - target_return: DL_full 0.622 vs baseline 0.527 (NW t 2.31).
  - Signal: DL − ML +0.0063 (t 1.76); Ensemble − ML +0.0069 (t 3.55, 3/3); DL − baseline +0.0386 (t 4.0).
- `docs/REPORT.md` filled from these outputs.

## E33–E34 — Richer market state for the gate; factor momentum (2026-11-08)
- **Settings (user request; fixed a priori; 10 seeds; same rule).** Both append to the 5 base market variables; the gate reads all of them; all expanding z-scored; weekly data up to week t only.
  - E33 `DL_mstate` (+6): 52-week drawdown and 50-week trend of the equal-weighted universe index, market vol ratio 4w/13w, breadth (share of universe stocks with a positive 12-week return), momentum gap (Q5 − Q1 of 12-1 momentum, Huang 2022), abnormal dollar volume (4w vs 52w log level, universe mean).
  - E34 `DL_fmom` (+5): trailing 12-week mean IC of 5 factor groups (momentum; short-term reversal / price position; risk; price-volume patterns; style betas), features oriented by their burn-in IC sign. The value at week t uses ICs of weeks t−12..t−1, whose labels are realised by t.
  - Run: `experiments/notebooks/_trial_mstate.ipynb`, `cache/experiments/results_mstate`.
- **Result (paired weekly rank IC vs DL_full 0.0414):**
  - DL_mstate 0.0407: Δ −0.0007, NW t −0.40, sub-periods + / + / −. Main-setting net Sharpe: max_sharpe 0.609 (DL_full 0.589), target_return 0.632 (0.622).
  - DL_fmom 0.0390: Δ −0.0024, t −1.24, negative in 3/3.
  - Train IC 0.139 / 0.137 vs 0.126; ~360 extra gate parameters.
- **Reading:** a richer market description changes nothing measurable: the five base variables already carry the trend, volatility, dispersion and correlation information, and one observation per week gives the gate ~470 points per window. Factor momentum, the most direct factor-timing input, is slightly worse: trailing group ICs at weekly frequency are noisy (IC std ≈ 0.15 per week) and the gate over-reacts to them. Consistent with E14 (FiLM + factor returns) and E16 (regime probability).
- **Decision:** neither adopted; the base 5-variable market state stays. Both remain in the final grid as ablations.
- **Re-run (2026-11-08, after E33–E34):** main notebook executed again on the complete final grid (13 DL configurations + ML + baseline), with Holm-adjusted p-values in the optimiser tests. No errors; headline numbers unchanged. Holm p for the best portfolio test (target_return, DL vs baseline) = 0.37.

## E35 — Where does the IC edge go? Weight diagnostics and score smoothing (2026-11-08)
- **Question (user):** DL has the higher IC but a lower net max-Sharpe than ML (0.589 vs 0.618). Why?
- **Diagnostics** (Part 8 of the main notebook, `cache/results/weight_diagnostics.csv`, `score_deciles.csv`; max_sharpe, main setting):
  - Gross Sharpe DL 0.680 = ML 0.680. FF5 alpha DL +4.8%/yr (t 2.0) vs ML +4.3% (t 1.9). Almost the same factor exposures. The net gap is cost: 2.0% vs 1.3%/yr (turnover 0.39 vs 0.26).
  - Score deciles (annualised next-week residual): D1 DL −13.4% vs ML −8.0%; D10 +13.9% vs +11.5%; D8/D9 DL +6.4/+7.2 vs ML +1.6/+9.0. About 2/3 of DL's extra D10−D1 spread is on the short side. The book holds ~41 names (eff. N 29), so weight spreads into D7–D9.
  - Grinold scale: forecast IC used 0.052 (DL) vs 0.033 (ML). Alpha-term spread 24 vs 19 bp/wk (β′λ term 15). DL: 40% of weight at the cap vs 34%, top-quintile weight 46% vs 36%.
  - Top-quintile retention week to week (inside the universe): DL 42%, ML 40%, so rank persistence is not the driver. DL trades more because its larger alpha spread justifies more trading in the cost-aware book. (A first scratch estimate of 61% for ML was computed outside the universe; corrected.)
- **Score smoothing** (4-week EMA of the z-scored signal, fixed a priori; `_ema4` signals; same Grinold IC):
  - DL: turnover 0.39 → 0.18, cost 2.0% → 0.9%, retention 42% → 70%; but IC 0.041 → 0.035, gross Sharpe 0.68 → 0.61, net 0.589 → 0.570.
  - ML: net 0.618 → 0.611.
  - Ensemble: net 0.571 → 0.595.
- **Reading:** part of DL's edge is short-lived information, and most of its extra ranking power identifies losers. A weekly long-only capped book can harvest neither cheaply. Smoothing on top of the cost-aware objective over-shoots.
- **Decision:** no change to the main setting; reported as an open problem (REPORT §8.3). The `_ema4` signals stay in the notebook as a sensitivity. *(Superseded in E36: on the user's decision the EMA signals were removed from the notebook; this entry is their record.)*

## E36 — Realised-IC Grinold scale and a long-short book (2026-11-08)
- **Question (user):** drop the EMA; try long-short optimisation; what if μ used the z-score or a different IC scale?
- **z-score μ:** already measured as `DL_full_zmu`: net max-Sharpe 0.52, turnover 1.11/wk (μ of order 1 makes risk and cost negligible). The Grinold scale stays.
- **`_ictrail`** (fixed a priori): Grinold IC = trailing 52-week realised OOS IC, lagged 1 week, clipped to [0.005, 0.10]; same scores. Motivation: DL validation IC is selection-biased (0.052 vs OOS 0.041; ML 0.033 vs 0.035).
  - Net Sharpe, max-Sharpe / target-risk / target-return: ML 0.618/0.435/0.555 → 0.626/0.413/0.621; DL 0.589/0.375/0.622 → 0.595/0.394/0.568.
  - DL max-Sharpe: turnover 0.39 → 0.33, cost 2.0% → 1.7%/yr. JK p vs baseline: ML_ictrail 0.57, DL_ictrail 0.72.
  - Reading: mixed-sign changes of up to ±0.07, i.e. noise. The gap does not close, so the main setting is unchanged.
- **Long-short** (`portfolio_tc.solve_week(objective='long_short')`, design fixed before results). A first draft (dollar-neutral, gross ≤ 2) built only ~0.28 gross because costs dominate a single-period problem, so the design was changed before any results to fully invested 100/100 legs. Other settings:
  - ≤ 5% per name per leg; |β_mkt| ≤ 0.05; sector net ±10%; vol ≤ 15%; κ = 10 bp; γ = 0.1/52;
  - μ = alpha term only; failures hold cash.

  Results:
  - Net Sharpe: baseline −0.24, ML −0.12, ML_ictrail 0.05, DL 0.21, DL_ictrail 0.14, Ensemble 0.25.
  - Turnover 0.59–1.05/wk; cost 3.1–5.5%/yr.
  - Approximate gross Sharpe (net excess + cost over vol): baseline −0.05, ML 0.24, DL 0.70, Ensemble 0.72.
  - FF5 alpha: DL +2.2% (t 0.7), ML −1.8% (t −0.6).
  - NW t of the gap vs ML: DL 1.31, Ensemble 1.95.
  - Output: `cache/results/long_short.csv`, figure `long_short`.
- **Reading:** the long-short book reveals DL's ranking edge before costs (≈ 3× ML's gross Sharpe, in line with its stronger short side, E35), but weekly two-legged trading costs more than the gross alpha. The single-period linear cost term is not enough. No κ tuning or no-trade band on OOS results.
- **Decision:** main setting unchanged; long-short and `_ictrail` kept in Part 8 as sensitivities; REPORT §0 and §8.3 updated. EMA removed from the notebook.

## E37 — Confidence-adjusted Grinold IC from ML–DL disagreement (2026-11-09)
- **Idea (user):** where two models disagree on a stock, its forecast is less reliable, so it should get a smaller μ.
- **Signal-level check** (scratch, cached scores, 777 OOS weeks). Weekly disagreement d_i = |pct_DL − pct_ML| (rank corr ML vs DL 0.67), split into terciles. IC within the low / mid / high tercile:
  - ML 0.052 / 0.040 / 0.009 (low − high NW t 4.3);
  - DL 0.053 / 0.042 / 0.022 (t 3.1);
  - Ensemble 0.052 / 0.042 / 0.022 (t 3.2).

  Averaging the two scores does not exhaust the information in the disagreement.
- **`Ensemble_conf`** (fixed a priori, optimiser only, no training):
  - Same Ensemble scores. IC_i = Ensemble validation IC × relative reliability of the stock's disagreement tercile.
  - Relative reliability = trailing 52-week realised tercile IC (lagged one week, floored at 0.005) / mean over the three terciles, so the average IC level is unchanged. Mean values used: 1.27 / 1.06 / 0.67.
- **Results (net Sharpe, Ensemble → Ensemble_conf):**
  - max-Sharpe 0.571 → 0.554, target-risk 0.459 → 0.421, target-return 0.569 → 0.621.
  - max-Sharpe gross 0.650 → 0.655. Turnover 0.33 → 0.42, cost 1.7% → 2.2%/yr. JK p vs baseline 0.94.
  - Long-short: net 0.25 → 0.37, gross ≈ 0.72 → 0.90, turnover 1.00 → 1.15. NW t vs ML 1.95 → 2.39.
- **Reading:** the reliability information is real and shows up where the whole ranking is traded (long-short gross +0.18). In the long-only books it is offset by extra trading: a stock's tercile, and hence its IC, jumps from week to week, which moves μ and the optimiser trades on it (+27% turnover). Long-only effects are mixed in sign, i.e. noise.
- **Decision:** not adopted as main. Kept in Part 8 as a sensitivity. A smoother (continuous) confidence weight would be the natural variant, but it was not run: it would be a second design choice made after seeing these OOS results.
- **Follow-up (user decision, same day): continuous version `Ensemble_cconf`.** Note: this design was chosen after seeing the E37 OOS results.
  - Design: rel(q) = 1 + s·(q − 0.5), where q is the disagreement percentile and s = (rel_high − rel_low)/(2/3) from the same trailing tercile reliabilities; floor 0.1.
  - Net Sharpe, Ensemble → cconf: max-Sharpe 0.571 → 0.579, target-risk 0.459 → 0.456, target-return 0.569 → 0.591.
  - max-Sharpe: gross 0.650 → 0.672, FF5 alpha 3.6% → 4.2% (t 1.81); turnover 0.33 → 0.40 (tercile version 0.42).
  - Long-short: 0.25 → 0.19 (tercile version 0.37).
  - Reading: removing the jumps cuts only a little of the extra turnover, so most of it comes from the week-to-week change in disagreement itself. Long-only and long-short changes are small and inconsistent across the two versions, i.e. noise. The signal-level reliability effect does not translate robustly into the portfolio.
  - Decision: neither version adopted; both kept in Part 8 as sensitivities.

## E38 — IC decay and a multi-period (MPC) cost model (2026-11-09)
- **IC decay** (score at t vs residual return of week t+h; Part 8, `ic_decay.csv`):
  - ML 0.035 / 0.015 / 0.012 / 0.012 / 0.010 / 0.010;
  - DL 0.041 / 0.015 / 0.013 / 0.014 / 0.007 / 0.005.

  Both drop to ~1/3 after one week, then stay flat through h = 4 (still significant, t ≈ 2.5). DL − ML is +0.006 at h = 1 (t 1.78) and ≈ 0 at every h ≥ 2: DL's entire edge is one-week information. Score autocorrelation at lag 1: DL 0.38, ML 0.32, baseline 0.97.
- **MPC design** (fixed before results; `portfolio_tc.solve_week_mpo`, Boyd et al. 2017):
  - H = 4; execute w₁. Forecasts μ_h = μ − (1 − ρ_h)α.
  - ρ_h from the expanding realised OOS IC ratio, lagged h, clipped to [0, 1], 0 before 52 weeks. Mean ρ₂..₄ used: ML 0.39/0.26/0.37, DL 0.43/0.43/0.44.
  - κ and the constraints apply at every step. max-Sharpe uses mean-variance with the risk aversion implied by the single-period solution.
  - Synthetic check: H = 1 reproduces the single-period problem (exactly for target-risk/target-return, 1e-2 for max-Sharpe).
- **Results, single → MPC** (main setting; net Sharpe, gross Sharpe, turnover):

  | | max-Sharpe | target-risk | target-return |
  |---|---|---|---|
  | ML | net 0.618 → 0.646; gross 0.68 → 0.73; turnover 0.26 → 0.31 | 0.435 → 0.461 | 0.555 → 0.586 |
  | DL | net 0.588 → 0.584; gross 0.68 → 0.71; turnover 0.39 → 0.49 | 0.375 → 0.395 | 0.622 → 0.620 |
  | Ensemble | net 0.571 → 0.574 | 0.459 → 0.494 | 0.569 → 0.570 |

  - NW t of MPC − single is between −1.1 and +1.2 everywhere; DL vs ML under MPC: t −0.8 / −1.1 / +0.8.
  - Fallbacks to the single-period solution: target-risk 92 per signal, target-return 36–80, max-Sharpe 0.
- **Reading:** contrary to my prior, MPC trades *more*, not less (+20–30% turnover). The persistent component (ρ ≈ 0.4 for 3 more weeks) makes each trade worth about 2× one week of alpha, so the single-period model was too cautious. Gross Sharpe rises in 9 of 9 cells, but the extra trading costs most of it; net changes are small and insignificant. DL vs ML is unchanged, as the decay profile predicts: DL's extra IC is exactly the one-week part that a cost-aware planner discounts.
- **Decision:** single-period stays the main setting (no significant net gain, adds complexity). MPC and the IC-decay analysis kept in Part 8; REPORT §8.3 updated.
## E39–E42 — Four ideas from the course lectures (designs fixed 2026-12-06, before any run)
Source: lecture review (Transformers for structured data / stat-arb / financial TS, theoretical foundations, GANs). Selection criteria: feasible on this data and compute, and a direct test of a mechanism the project has not tried yet. Not pursued: TabPFN/FinPFN, SDF-GAN, cGAN scenarios, time-series foundation models for returns, random-feature ridge.
Decision rule unchanged for the alpha ideas: paired NW t > 2 on the weekly rank IC vs `DL_full`, same sign in ≥ 2 of 3 sub-periods; also compared with `ML` and on the main-setting portfolios. All on the frozen `DL_full` protocol (520-week window, 4-week retrain, early stopping + refit, 10 seeds), trained into `cache/results`.
- **E39 `DL_mh` — multi-horizon heads.**
  - Same model; the head outputs 4 CSNormed scores for the residual returns of weeks t+1..t+4. Loss = ½·WPCC₁ + ⅙·(WPCC₂ + WPCC₃ + WPCC₄). Head-h labels are used only when known before the retrain (purged like G1). Early stopping on head 1; score = head 1.
  - Differs from G1/E18 (rejected): there one score was pulled toward the 4-week cumulative label; here the horizons get separate outputs, so the 1-week score is not forced to be persistent.
  - Second use: `DL_mh_heads` in the MPC of Part 8. α_h = ρ_h·IC_val·σ·z_h with z_h the head-h score and ρ_h = IC_h/IC_1 of the heads (expanding, lagged h); with z_h = z_1 this is exactly the E38 decay model. New `alpha` DataFrame option in `solve_week_mpo` (checked: α_h = ρ_h·α reproduces the decay form, max |Δw| 2e-15 / 8e-12).
- **E40 `DL_path` — daily residual path branch** (Guijarro-Ordonez, Pelger & Zanotti).
  - Input: the last 30 daily FF5 residuals (lagged 252-day betas, `cache/panel/resid.npy`) up to the week end, cumulated and divided by the week's median daily residual sd in the universe × √30, clipped ±6.
  - Branch: 2 kernel-2 convolutions (8 filters, GELU) → learned positions → 1 pre-norm attention layer (d = 8, 4 heads) → last token, an 8-d embedding concatenated into the fusion layer (~1.2k extra parameters).
- **E41 `DL_fvae` — FactorVAE** (Duan et al. 2022) on the same trunk (gate + MLP + GRU + fusion).
  - K = 8 factors, M = 32 encoder portfolios. Encoder (training only): softmax portfolio weights over the stocks applied to the realised y_z → posterior N(μ_q, σ_q). Predictor: one attention query per factor over the stocks → prior N(μ_p, σ_p). Decoder: α_i ~ N(μ_α, σ_α), β_i ∈ R^K.
  - Loss per date: mean_i NLL(y_z,i | μ_α + β′μ_q, σ_α² + Σβ²σ_q²) + KL(post‖prior)/n. This is the closed-form marginal instead of a sampled z. Score = prior mean μ_α + β′μ_p. Early stopping on the validation rank IC, as for every model.
- **E42 `IPCA` covariance** (Kelly, Pruitt & Su 2019; the linear case of Gu, Kelly & Xiu's conditional autoencoder), Part 9, CPU.
  - r_{d,i} = z_{w(d),i}′Γf_d + e, with z = 12 style characteristics (FF5 betas, downside beta, 12-1 and 4-week momentum, total and idiosyncratic volatility, dollar volume, turnover) ranked to [−0.5, 0.5] plus sector dummies, taken at the last week end before each day.
  - K = 5; ALS on the same 252 daily returns as LW/NLS; Σ = 5(BΣ_fB′ + diag s²), B = Z_now Γ.
  - Evaluated with the existing Part 9 tests: minimum-variance books (γ = main and 0) vs LW_weekly/LW_daily/NLS/Det/Diffusion/E2E_GMV, and the DL_full books with only Σ swapped.
  - Synthetic self-test: relative Frobenius error 0.065 vs sample 0.140; GMV true variance 3.00e-6 vs sample 5.26e-6 (oracle 2.95e-6).

### E39–E42 results (2026-12-07; main notebook re-executed, no errors)
Alpha ideas, weekly rank IC OOS 2006–2020, paired vs `DL_full` (0.0414):

| Run | IC | Δ IC (NW t) | same-sign sub-periods | NW t vs ML | Net Sharpe (max-Sharpe, main) | Decision |
|---|---|---|---|---|---|---|
| E39 `DL_mh` | 0.0410 | −0.0005 (−0.40) | 3/3 negative | 1.62 | 0.520 | rejected |
| E40 `DL_path` | 0.0409 | −0.0005 (−0.26) | 1/3 | 1.59 | 0.559 | rejected |
| E41 `DL_fvae` | 0.0368 | −0.0046 (−1.67) | 2/3 negative | 0.49 | 0.533 | rejected |

- E39 heads: mean IC of head h with the residual of week t+h: +0.0410 / +0.0157 / +0.0001 / +0.0015. Against head 1 at the same horizon: h2 +0.0024 (t 0.68), h3 −0.0132 (t −2.70), h4 −0.0125 (t −2.73). The dedicated far heads are *worse* than the 1-week score at its own decay: they over-fit labels with even less signal.
- E39 MPC (`DL_mh_heads`, max-Sharpe, main): net 0.520 (single) → 0.579 (t 0.75), turnover 0.38 → 0.33, cost 2.5% → 1.7%/yr. With the decay form (`DL_mh` MPC) 0.537. The heads lower turnover, but the book stays below `DL_full` single (0.588) and ML (0.618); target-risk 0.391, target-return 0.575, all within noise. Not adopted.
- E40: the 30-day residual path adds nothing to the weekly factors (which already include short-horizon reversal and residual momentum).
- E41: the FactorVAE likelihood objective on 100 stocks underperforms the rank-correlation loss; consistent with the IC-loss ablations (MSE ≈ WPCC, but a noisier generative objective costs IC).
- Holm family of the portfolio tests (objective × γ × {ML, DL, Ensemble}) is unchanged by the new ablation signals.

E42 IPCA covariance, Part 9:

| Minimum variance | Realised vol | Bias ratio | t vs LW weekly | t vs NLS | Turnover |
|---|---|---|---|---|---|
| γ = 0: NLS daily | 14.33% | 1.22 | −2.25 | – | 0.092 |
| γ = 0: IPCA | **14.11%** | **1.19** | −2.65 | −0.99 | 0.217 |
| γ main: NLS daily | 14.42% | 1.19 | −3.15 | – | 0.071 |
| γ main: IPCA | **14.26%** | **1.15** | −3.03 | −0.92 | 0.171 |

- IPCA has the lowest realised vol and the best-calibrated forecast of all estimators, but the gain over NLS is not significant (t ≈ −1) and it trades 2.4× as much (characteristic-driven loadings move every week).
- DL_full books with only Σ swapped (net Sharpe max-Sharpe / target-risk / target-return): IPCA 0.581 / 0.450 / 0.626 vs NLS 0.534 / 0.461 / 0.604 vs LW weekly 0.589 / 0.375 / 0.622.
- Decision: NLS daily stays the recommended estimator; IPCA is reported as the best point estimate, first non-rotation-invariant estimator (it changes the eigenvectors), not significant.

## E43 (2026-12-07): code cleanup, no new experiment
**What.** Removed the code of rejected models; kept the final model plus the comparison configs that carry the argument. No model, hyperparameter or result changed.
- **Alpha kept:** `ML_baseline`, `ML`, `DL_full`; ablations `DL_no_gate`, `DL_no_gru`, `DL_mse`, `DL_base21`; rejected alternatives that represent a whole family: `DL_relation` (relation modelling, E07–E15), `DL_tfeat` (sequence over factor history, E30), `DL_port` (decision-focused loss, E29), `DL_mh` (multi-horizon targets, E18/E39); `Ensemble`; `DL_full_zmu` (no Grinold conversion).
- **Alpha removed:** `DL_tfeat_mlp`, `DL_tjoint`, `DL_mstate`, `DL_fmom`, `DL_path`, `DL_fvae`, the whole search grid (FiLM, GAT, relation channels, bottleneck, regime, softmax gate, dropout 0.3, aux-4w, wd 1e-3, time decay, lr 2e-4, warm start, gate-L1), score EMA (`ictrail`) and the confidence ensembles. Their results stay in this log and in REPORT.
- **Covariance kept:** LW weekly, LW daily, NLS daily, Det, Diffusion, E2E_GMV, IPCA. **Optimiser kept:** main setting + γ/κ sensitivity, weight diagnostics, long-short book, IC decay, MPC (incl. `DL_mh_heads`).
- **Code:** 13 modules → 5 (`factors.py`, `models.py`, `risk.py`, `portfolio.py`, `evaluation.py`) + `notebook_src/build_nb.py`; `cross_sectional_model.py` and `loss_functions.ipynb` moved to `reference/`. Env switches reduced to `SMOKE_TEST`, `DL_CONFIGS`, `N_DL_WORKERS`.
- **Equivalence checks:** recomputed factor families reproduce `factor_pool.npz` exactly; model init and predictions bit-identical to the old code for all 8 kept DL configs; `build_model_arrays` identical; `models` and `risk` self-tests pass.
- **Deleted outputs:** `experiments/`, `cache/experiments`, `cache/results_w520_final`, per-config caches of removed models, single-seed `*_last_model.pt`, relation/attention/epoch figures. Cache 4.9 GB → 1.1 GB.