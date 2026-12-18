# Deep-Learning-Enhanced Systematic Equity Strategy — Final Report

*Baruch MFE, Deep Learning final project. This report explains the complete pipeline from the raw data to the backtest, the results of the deep model against the machine-learning benchmark, the ablations and the other designs we tried. Every number is reproduced by `systematic_equity_strategy.ipynb`. Every run behind a decision is logged in `docs/EXPERIMENT_LOG.md`.*

---

## 0. Summary

| | Result |
|---|---|
| **Signal** | The deep model's out-of-sample rank IC (2006–2020, 777 weeks) is 0.041 (Newey-West *t* 7.2). The tuned ML ensemble reaches 0.035 (*t* 6.6) and the original baseline 0.003 (*t* 0.4). DL − ML = +0.006 (*t* 1.8, positive in 2 of 3 sub-periods): better, but short of our significance bar. A DL + ML rank ensemble beats ML significantly (+0.007, *t* 3.5, positive in all sub-periods). |
| **What made the difference** | Not network capacity. Three things did: the target (a genuine forward residual return), the 60-factor input set, and conditioning on the market state. |
| **Portfolio** | The main setting has costs inside the optimiser. Net Sharpe of the max-Sharpe book: DL 0.59, ML 0.62, Ensemble 0.57, baseline 0.54, market 0.54. Target-return book: DL 0.62 vs baseline 0.53 (*t* 2.3), but this does not survive a Holm correction over the 18 portfolio tests (adjusted p 0.37). |
| **Open problem** | DL's extra IC lasts one week and sits mostly on the short side. A weekly, long-only, 5%-capped book cannot use it: DL's gross Sharpe equals ML's, and its higher turnover costs 0.7%/yr more. |
| **Covariance** | Daily data plus shrinkage cuts minimum-variance risk significantly against the weekly baseline (14.3% vs 14.8%). Three deep denoisers and a conditional factor model (IPCA) do not beat nonlinear shrinkage significantly. |
| **Main lesson** | With weekly IC ≈ 0.04 and a few hundred independent cross-sections per training window, every component that added capacity hurt or did nothing. What helped was fixing the problem definition (target, units, costs) and measuring every change with paired tests. |

---

## 1. Data and setting

### 1.1 Raw data (`data/`, details in `docs/DATA_README.md`)

| File | Content | Coverage |
|---|---|---|
| `sp500_prices_with_metadata.parquet` | Daily open / high / low / close (split-adjusted), unadjusted close, volume, dividends, sector and industry | 504 tickers, 1997-12 to 2020-11, 2.5 M rows |
| `sp500_metadata.csv` | Static attributes: sector (11), industry (114), headquarters location, exchange | one row per ticker |
| `FamaFrench_5_Factors_daily_returns.csv` | Mkt-RF, SMB, HML, RMW, CMA, RF (percent per day) | 1963-07 to 2022-06 |

Data handling:
- **Returns.** `adj_close` is adjusted for splits only, so total returns add back the dividend: r_t = (P_t + D_t) / P_{t−1} − 1. This matches the total-return Fama-French factors.
- **Weekly frequency.** Rebalancing is at the Friday close (W-FRI), which gives about 1,090 weeks. Weekly returns are compounded daily returns.
- **Split handling.** Factors that depend on price levels are computed "as traded": the code detects splits and leaves no artificial jumps.
- **Present-day snapshots are not used.** Market-cap and revenue buckets, and the exchange flag, are snapshots that would leak the present into the past.

### 1.2 Universe

The assignment asks for the 100 largest or most liquid stocks, but the data contain no point-in-time market cap. Each Friday, the universe is therefore the **top 100 by trailing 52-week mean dollar volume** (adj_close × volume). A stock needs at least 52 weeks of history to be eligible. GOOG is dropped as a duplicate share class of GOOGL.

### 1.3 Target

- **The baseline's target was not a forecast.** The original notebook predicts the intercept of a rolling 52-week FF5 regression. That intercept is already known at *t*: its rank correlation with the same week's estimated alpha is 0.962, and with the next week's residual return only 0.008.
- **Our target.** The **next-week FF5 residual return**, y_{i,t+1} = r_{i,t+1} − RF_{t+1} − β̂_{i,t}′ f_{t+1}. The betas β̂_{i,t} come from a 52-week regression that uses data up to *t* only.

### 1.4 Periods and the decision rule

| Period | Use |
|---|---|
| 1998–2000 | warm-up of long rolling windows only |
| **2001–2005 (burn-in)** | feature selection and every fixed setting; first training data |
| **2006-01 to 2020-11 (out of sample, 777 weeks)** | all reported results; the 2018-11 to 2020-11 window of the original baseline is also reported |

**Decision rule used throughout.** A component counts as better only if two conditions hold:
- the paired Newey-West *t* on the weekly rank-IC difference is > 2;
- the sign holds in at least 2 of 3 sub-periods (2006–10, 2011–15, 2016–20).

Settings are fixed on the burn-in or a priori, never on out-of-sample results.

---

## 2. Pipeline overview

```
 daily OHLCV + FF5 ─► weekly panel ─► universe (PIT top-100) ─► target: next-week FF5 residual return
       │
       ├─► 284 candidate factors ─► burn-in selection ─► 60 features (rank-gauss) ──┐
       ├─► raw weekly sequences (26 weeks × 3 series) ──────────────────────────────┼─► alpha model ─► score
       └─► market state (5 variables) ──────────────────────────────────────────────┘   (ML or DL)
 score ─► μ = r_f + β′λ̂ + IC·σ_resid·z                              (Grinold conversion, §5)
 returns ─► Σ (Ledoit-Wolf; daily NLS / deep denoisers / IPCA in Part 9)              (§6)
 (μ, Σ, w_prev) ─► cost-aware optimiser: long-only, 5% / name, 25% / sector, L2, κ‖Δw‖₁   (§7)
 weights ─► weekly backtest net of 10 bps costs ─► IC, Sharpe and significance tests   (§8–9)
```

| Notebook part | Step | Code |
|---|---|---|
| 1 | Data loading, total returns, universe | notebook |
| 2 | FF5 betas and the residual target | notebook |
| 3 | 21 baseline features + 284-factor pool, burn-in selection | `factors.py` |
| 4 | ML and DL alpha models, walk-forward training, ablations | `models.py` |
| 5 | Risk model (Ledoit-Wolf) | notebook |
| 6 | Grinold μ, cost-aware optimiser | notebook, `portfolio.py` |
| 7 | Weekly backtest | notebook, `portfolio.py` |
| 8 | Performance, significance tests, where the IC edge goes | `evaluation.py` |
| 9 | Covariance estimation: shrinkage, deep denoisers, IPCA | `risk.py` |

---

## 3. Features

### 3.1 Candidate pool

The 21 baseline features are kept unchanged: momentum, reversal, volatility, RSI, Bollinger position, MACD, distance to moving averages, and FF5 betas. On top of them, **284 candidate factors** were collected from quantitative research reports and the academic literature. Every factor that can be computed from daily OHLCV, dividends, the Fama-French factors and the static sector / industry / location fields was included. Factors that need market cap, fundamentals or intraday data were excluded.

| Category | Candidates | What it contains |
|---|---|---|
| Alpha101 | 100 | Kakushadze's (2016) formulaic alphas (all except #56, which needs market cap) |
| Technical indicators | 50 | RSI, KDJ, CCI, MACD, BIAS, ATR, TRIX, DMI, RVI, moving-average ratios |
| Volume / liquidity | 33 | Amihud illiquidity, turnover proxies, OBV, volume-price correlations |
| Volatility / tail / beta | 30 | total and idiosyncratic volatility, semi-variances, semi-betas, downside / expected-shortfall beta |
| Candlestick / intraday | 26 | bar shape (shadows, body), open-to-high, close-to-low, overnight vs intraday returns |
| Momentum / reversal | 18 | 12-1 and 6-1 momentum, residual momentum, volume-weighted momentum |
| Relations / networks | 14 | sector and industry momentum, industry / geographic co-movement, correlation-network centrality and spill-over |
| Extremes / price position, formulaic price-volume | 13 | 52-week-high distance, MAX effect, ulcer index, short formulaic price-volume signals |

### 3.2 Selection: done once on the burn-in, then fixed

1. Keep the 21 baseline features.
2. Drop candidates whose |ρ| with a baseline feature is above 0.7. Many technical indicators are re-parameterised momentum or volatility.
3. Rank the rest by |ICIR| (weekly Spearman IC with the next-week residual return, 2001–05). Accept a candidate only if all three conditions hold:
   - its IC sign agrees in both halves of the burn-in;
   - |ICIR| clears the threshold;
   - its |ρ| with every feature selected so far is below 0.7.
4. Stop at **60 features** (21 + 39).

The selected 39 are: 25 Alpha101 formulas, 4 candlestick, 3 technical, 3 volatility / tail, 2 extremes / formulaic, 1 residual momentum and 1 liquidity factor. The full list is in Appendix A.

**Normalisation.** Each week, every feature is replaced by its cross-sectional rank inside the universe, mapped to a standard-normal quantile ("rank-gauss"). Missing values are set to 0, the cross-sectional median.

**Evidence.** On the same DL model, the 21 baseline features alone give IC 0.031 against 0.041 with the 60 (ΔIC −0.011, *t* −3.1, the largest ablation effect). Lifting the cap to 127 features helps ML (+0.004, *t* 1.3) but not DL (−0.001): the DL edge is not robust to the size of the feature set.

---

## 4. Alpha models

### 4.1 The three model families compared

| Model | Features | Target | Window / retraining | Role |
|---|---|---|---|---|
| `ML_baseline` | 21 baseline | the original FF5 intercept | 104 weeks, retrained weekly (original setup) | faithful original baseline |
| `ML` | the 60 selected | next-week residual return | same protocol as DL (§4.3) | **fair ML benchmark** |
| `DL_full` | the 60 selected + raw sequences + market state | next-week residual return | §4.3 | **final model** |
| `Ensemble` | — | — | — | average of the DL and ML cross-sectional ranks |

**ML** is the baseline's ensemble, with unchanged hyperparameters, averaging the predictions of three models:
- ElasticNetCV (l1 ratio grid, 5-fold CV);
- RandomForest (100 trees, depth 10, leaf ≥ 20; each tree on a 25,000-row bootstrap sample to keep the 10-year windows affordable);
- XGBoost (100 trees, depth 6, lr 0.1, subsample 0.8, on GPU).

### 4.2 Deep model (`DL_full`, ~20k parameters)

```
x_i (60 rank-gauss factors) ──► market gate x ⊙ 2σ(W m_t) ──► MLP 60→64→64 ─┐
s_i (26 weeks × [residual return, return, Δlog dollar volume], ranked) ──► GRU(32) ─┴► fuse ► CSNorm ► head ► CSNorm ► score_i
m_t = [market return 4w, 12w; market volatility 12w; cross-sectional dispersion; mean pairwise correlation]
loss: WPCC (rank-weighted Pearson correlation per date, averaged over dates)
```

- **Market gate** (after MASTER, Li et al. 2024). Factor premia change with the regime, so the market state rescales each factor.
  - The gate starts at the identity (W = 0) and has its own learning rate of 1e-2. At the global rate it would not move in the ~70 optimiser steps of a retrain.
  - The market variables are expanding z-scores that use past data only.
- **Temporal encoder.** The GRU reads raw weekly series, as in Alpha360 / HIST. The engineered factors are already rolling summaries, so a GRU over them would mostly repeat information.
- **CSNorm** (cross-sectional normalisation) uses each date's own mean and standard deviation, in training and in inference alike. It replaces the reference model's BatchNorm, which switches to pooled running statistics at inference. LayerNorm is unsuitable at the input because it mixes different factors of the same stock.
- **WPCC loss.**
  - Weights are w_r = 0.5^{r/(n−1)} by descending predicted rank, so the top of the ranking counts most. This fits a long-only book.
  - Weighted means are used in both the covariance and the variances, so the loss is a proper correlation.
  - The loss is scale-free, so the score carries no return units. Hence the Grinold conversion (§5).
  - All loss variants considered are archived in `reference/loss_functions.ipynb`.
- **Capacity.** The reference model's 256-wide residual MLP was reduced to a 64-wide two-layer MLP. The data offer a few hundred independent weekly cross-sections of noisy residual returns, not more.

### 4.3 Training protocol (identical for ML and DL)

| Item | Choice | Reason |
|---|---|---|
| Window | rolling 520 weeks: training weeks, a 1-week embargo, then 52 validation weeks | Validation strictly follows training; the embargo covers the 1-week label. The data start in 2001, so the window grows until 2011, then rolls. |
| Retraining | every 4 weeks, cold start | Warm starts over-fitted (consecutive windows overlap by 98%: train IC 0.64 vs validation 0.025). |
| Two-stage fit | early stopping on validation rank IC (patience 5, ≤ 30 epochs), then a refit on the full window for each seed's best epoch count | The most recent year also enters the scoring model. |
| Optimiser | AdamW, lr 4e-4, weight decay 1e-4, dropout 0.1, gradient clip 1.0, 32 dates per batch | |
| Seeds | 10, trained in one batched pass (parameters stacked on a leading axis) and averaged | Seed-to-seed noise of the OOS IC ≈ 0.001; batching is about 3× faster than sequential training. |
| Look-ahead checks | assertions that every training label precedes the decision week | |

Train / validation / OOS IC: 0.13 / 0.05 / 0.041 for DL, and – / 0.033 / 0.035 for ML.

---

## 5. From score to expected return (Grinold)

The optimiser needs μ in weekly return units, but the models output ranks or z-scores. The baseline passed z-scores (of order 1) directly as weekly returns. The alpha term then dwarfed risk (weekly σ ≈ 0.03) and cost (0.001):
- the target-return constraint was always slack;
- max-Sharpe followed the ranking alone.

We use the Grinold-Kahn rule for every learned signal:

μ_{i,t} = r_f + β̂_{i,t}′ λ̂_t + IC_t · σ_{resid,i,t} · z_{i,t}

Each term is defined as follows:
- λ̂_t: the trailing 5-year mean FF5 premia;
- IC_t: the model's latest validation IC, clipped to [0.005, 0.10];
- σ_resid: the residual volatility;
- z: the cross-sectional z-score of the model score.

`ML_baseline` keeps the original z-score μ so that it stays faithful. Passing DL z-scores straight to the optimiser (`DL_full_zmu`) gives net Sharpe 0.52 with weekly turnover 1.11, against 0.59 and 0.39 with the conversion.

---

## 6. Covariance model

- **In the backtest (Parts 5–8).** Σ is the Ledoit-Wolf shrinkage estimate on 52 weekly returns, as in the baseline. We fixed one bug: the original code passed returns into a function that expects prices.
- **Covariance study (Part 9).** The question is whether deep learning can denoise the covariance matrix. With ~100 stocks and 52 weeks, q = N/T ≈ 1.9: the sample covariance is singular and the shrinkage carries the whole estimate. With 252 daily returns, q ≈ 0.4. The study uses daily correlations with daily volatilities, scaled to a week: Σ_week = 5·D C D.

| Estimator | What it does |
|---|---|
| LW weekly | baseline: linear shrinkage, 52 weekly returns |
| LW daily | linear shrinkage, 252 daily returns |
| NLS daily | Ledoit-Wolf (2020) nonlinear shrinkage of the eigenvalues |
| Det | Transformer over eigenvalue tokens; learns a correction to NLS by MSE against the oracle eigenvalues |
| Diffusion | conditional DDPM over the same correction (the assignment's option A) |
| E2E_GMV | the same network trained on the realised variance of the GMV portfolio it implies (decision-focused, Bongiorno et al. 2025) |
| IPCA | conditional factor model: loadings are linear in 12 characteristics plus sectors (Kelly, Pruitt & Su 2019) |

- The DL denoisers are retrained every year on augmented random stock subsets, with no look-ahead. Like LW and NLS, they keep the sample eigenvectors and change only the eigenvalues (rotation-invariant).
- IPCA is the only estimator that also changes the eigenvectors.
- **Criterion:** realised volatility of the long-only, capped minimum-variance portfolio.

---

## 7. Portfolio optimisation

Three objectives, as in the baseline, all long-only:

| Objective | Problem |
|---|---|
| max-Sharpe (headline, pre-specified) | maximise (w′μ − κ‖w − w_prev‖₁ − r_f) / √(w′Σw) |
| target-risk | maximise w′μ − κ‖w − w_prev‖₁ subject to volatility ≤ 15% / yr |
| target-return | minimise w′Σw subject to net expected return ≥ 10% / yr |

Constraints and terms shared by all three:
- **Weights.** Fully invested; ≤ 5% per stock; ≤ 25% per sector; L2 penalty γ‖w‖².
- **Three changes from the baseline:**
  1. **Costs in the objective.** κ‖w − w_prev‖₁ with κ = 10 bps, the backtest's own cost, not tuned. With κ = 0 the cvxpy problems reproduce the original PyPortfolioOpt solutions (checked in the notebook).
  2. **L2 penalty in weekly units.** After the risk-model fix, Σ is weekly. The original γ = 0.1 then exceeded the weekly portfolio variance and pulled every book towards equal weight. The main setting is γ = 0.1/52.
  3. **Grinold μ** (§5).
- **Failures.** An infeasible or failed problem falls back to minimum variance and is counted. This happens in 5.8% of the problems in the main run.
- **Diagnostic books (Part 8).** These are not the main strategy:
  - a β-neutral 100/100 long-short book;
  - a 4-week model-predictive optimiser (MPC) that uses each signal's IC decay.

---

## 8. Backtest setup

| Item | Setting |
|---|---|
| Rebalancing | weekly, at the Friday close; weights chosen with information up to *t* are held over week *t*+1 |
| Returns | total returns of the held stocks over the next week |
| Costs | 10 bps × turnover, turnover = Σ\|w_t − w_{t−1}\| over the **union** of old and new holdings. The original code ignored names that were sold completely; we fixed this. |
| Out-of-sample period | 2006-01-06 to 2020-11 (777 weeks); sub-window 2018-11 to 2020-11 |
| Benchmarks | market (Mkt-RF + RF), equal-weight universe, `ML_baseline` |
| Signals × objectives | 4 signals × 3 objectives in the main grid, solved as parallel sequential chains |
| Metrics | rank IC, ICIR, Q5 − Q1 residual return; Sharpe, CAGR, volatility, max drawdown, turnover, cost drag |
| Tests | paired NW *t* on weekly IC differences; Jobson–Korkie–Memmel Sharpe test; NW *t* on weekly return gaps; stationary block-bootstrap Sharpe CIs; Holm correction over the 18 portfolio tests (3 objectives × 2 γ × 3 signals) |

---

## 9. Results

### 9.1 Signal: DL vs ML

| Model | OOS rank IC | NW *t* | ICIR (ann.) | Q5 − Q1 residual return (ann.) |
|---|---|---|---|---|
| ML_baseline | 0.003 | 0.4 | 0.10 | −3.8% |
| ML | 0.035 | 6.6 | 1.81 | 17.3% |
| **DL_full** | **0.041** | **7.2** | **2.03** | **20.5%** |
| Ensemble (DL + ML ranks) | 0.042 | 7.4 | 2.06 | 21.0% |

Paired differences:

| Comparison | Δ IC | NW *t* | Sub-periods (2006–10 / 2011–15 / 2016–20) |
|---|---|---|---|
| DL − ML | +0.006 | 1.76 | +0.005 / −0.003 / +0.018 |
| Ensemble − ML | +0.007 | 3.55 | +0.006 / +0.001 / +0.014 |
| DL − ML_baseline | +0.039 | 4.0 | |

DL's IC is positive in all three sub-periods (0.054 / 0.030 / 0.040). It beats ML by a margin that is at the edge of detectability. The ensemble's gain over ML is significant and consistent.

### 9.2 Portfolio

Main setting: cost-aware optimiser, γ = 0.1/52, κ = 10 bps; 2006-01 to 2020-11, net of costs.

| Net Sharpe (weekly turnover) | max-Sharpe | target-return | target-risk (15% vol) |
|---|---|---|---|
| ML_baseline | 0.54 (0.25) | 0.53 (0.12) | **0.57** (0.23) |
| ML | **0.62** (0.26) | 0.56 (0.16) | 0.44 (0.24) |
| DL_full | 0.59 (0.39) | **0.62** (0.18) | 0.38 (0.36) |
| Ensemble | 0.57 (0.33) | 0.57 (0.18) | 0.46 (0.31) |
| Market / equal-weight universe | 0.54 / 0.56 | | |

- **max-Sharpe vs ML_baseline.** No difference is significant:
  - Jobson–Korkie–Memmel p = 0.61 (ML) and 0.76 (DL);
  - NW *t* of the weekly return gap 1.1 (ML) and 1.0 (DL);
  - bootstrap Sharpe confidence intervals about ±0.5 wide.
- **target-return.** DL beats the baseline at *t* 2.3 (2.2 at γ = 0.1). Holm-adjusted p = 0.37 and 0.50: suggestive, not significant.
- **target-risk.** Every learned signal is worse than the baseline (*t* −1.1 to −1.5). The volatility cap binds, and the Grinold μ, through β′λ̂, tilts the book into high-beta names.
- **Sub-window 2018-11 to 2020-11 (max-Sharpe).** DL 0.76, ML 0.82, baseline 0.63, market 0.76. Two years only.

### 9.3 Optimiser settings (same scores; every column is charged 10 bps)

| max-Sharpe net Sharpe | γ = 0.1, κ = 0 (original) | γ = 0.1/52, κ = 0 | γ = 0.1/52, κ = 10 bps (main) |
|---|---|---|---|
| ML_baseline | 0.53 | 0.54 | 0.54 |
| ML | 0.54 | 0.56 | 0.62 |
| DL_full | 0.56 | 0.56 | 0.59 |
| DL weekly turnover | 0.60 | 0.87 | 0.39 |

With the original optimiser, every model sat at 0.53–0.56 although the IC ranking was clear. Weekly turnover of 60–90% at 10 bps ate about two-thirds of the long-only alpha. Pricing costs in the objective halves DL's turnover and raises the net Sharpe of the learned signals in 17 of 18 settings.

### 9.4 Covariance

Minimum-variance portfolio (long-only, capped, γ = 0), 2006–2020:

| Σ | Realised vol | Bias ratio | *t* vs LW weekly | *t* vs NLS | Weekly turnover |
|---|---|---|---|---|---|
| LW weekly (baseline) | 14.77% | 1.65 | – | +2.2 | 0.14 |
| LW daily | 14.38% | 1.25 | −2.0 | +0.9 | 0.10 |
| NLS daily | 14.33% | 1.22 | −2.2 | – | 0.09 |
| Det | 14.25% | 1.28 | −2.6 | −1.5 | 0.09 |
| Diffusion | 14.32% | 1.25 | −2.3 | −0.2 | 0.09 |
| E2E_GMV | 14.32% | 1.54 | −2.3 | −0.2 | 0.09 |
| IPCA | **14.11%** | **1.19** | −2.6 | −1.0 | 0.22 |

The *t*-statistics are on the weekly squared-return difference.

- **The gain comes from the data, not the model.** Daily data beat weekly data significantly.
- **No estimator beats NLS significantly.**
  - The diffusion model is the best estimator in calm years (oracle MSE 0.107 vs NLS 0.136) and the worst after regime shifts (2009: 0.60).
  - E2E_GMV cuts the *unconstrained* GMV variance by 12%, its own objective, but the gain disappears under the long-only and cap constraints.
  - IPCA is the best point estimate: it is the only estimator that changes the eigenvectors. It is not significant, and it trades 2.4× as much.
- **Recommendation:** daily NLS. The weekly LW of the original pipeline is kept in the main backtest, so the alpha comparison stays like-for-like. Swapping Σ for the DL_full books changes the net Sharpe within noise (max-Sharpe: IPCA 0.58, NLS 0.53, LW weekly 0.59).

---

## 10. Ablations: which parts of DL_full matter

10 seeds each; paired test on weekly rank IC against `DL_full`.

| Variant | OOS IC | Δ IC | NW *t* | Reading |
|---|---|---|---|---|
| **DL_full** | **0.0414** | – | – | |
| without the market gate (`DL_no_gate`) | 0.0357 | −0.0057 | −3.0 | the gate matters |
| without the GRU (`DL_no_gru`) | 0.0392 | −0.0023 | −1.2 | small, not significant |
| MSE instead of WPCC (`DL_mse`) | 0.0420 | +0.0006 | +0.7 | the choice of loss is neutral |
| 21 baseline features only (`DL_base21`) | 0.0308 | −0.0107 | −3.1 | features matter most |

---

## 11. Other attempts

About 40 logged runs (`docs/EXPERIMENT_LOG.md`, E01–E42) explored alternatives. The four configurations below stay in the notebook, each representing a family of attempts. The code of the others was removed after they failed; their results remain in the log.

### 11.1 Alternatives kept in the notebook

| Variant | OOS IC | Δ IC | NW *t* | What it tests |
|---|---|---|---|---|
| `DL_relation`: + cross-stock relational attention | 0.0381 | −0.0033 | −1.9 | Do stock relations help? |
| `DL_tfeat`: Transformer over the last 8 weekly factor snapshots, replacing the MLP | 0.0370 | −0.0044 | −2.2 | Does attention over the factor history help? |
| `DL_port`: 0.5·WPCC + 0.5·return of a differentiable long-only portfolio layer | 0.0385 | −0.0029 | −1.8 | Does decision-focused training help? |
| `DL_mh`: separate heads for weeks t+1..t+4 | 0.0410 | −0.0005 | −0.4 | Does a longer-horizon target help? |

- **Relations.** `DL_relation` uses attention with learnable biases for same sector / industry / state and the 52-week residual correlation. Six designs were tried: free attention with relation biases, a hard-graph GAT, one channel per relation, slow-only propagation, a low-rank market bottleneck, and the final ablation. None beat the model without relations, and two were significantly worse (*t* −2.1). The same relations remain available as hand-crafted features (sector momentum, industry / geographic co-movement).
- **Factor history.** All three Transformer variants (replace the MLP; run in parallel to it; one joint Transformer over 26 weeks of factors and raw series) were negative in every sub-period. They also fit the training windows *better*: train IC 0.13–0.14 vs 0.126. The factors are rolling statistics, so their recent history repeats the current snapshot, and ~470 cross-sections per window cannot support 2–3× the parameters.
- **Decision-focused loss.** `DL_port` was negative in every sub-period, with net Sharpe 0.51 and unchanged turnover. At IC ≈ 0.04 the portfolio-loss gradient is mostly noise, and WPCC already weights the top of the book. Fixing the optimiser (§9.3) beat training through it.
- **Longer horizon.** In `DL_mh`, head 1 is unchanged, but the dedicated far heads are *worse* than reusing the 1-week score: IC 0.000 / 0.002 against 0.013 / 0.014 at h = 3 / 4 (*t* −2.7). In the MPC the heads lower turnover and reach net max-Sharpe 0.58, still below `DL_full` (0.59).

### 11.2 Attempts whose code was removed

| Family | Attempts | Best Δ IC (*t*) | Decision |
|---|---|---|---|
| Market state | FiLM readout (with and without factor returns), filtered regime probability, softmax gate, 6 extra market variables (`DL_mstate`), factor momentum (`DL_fmom`) | −0.0001 (−0.1) | sigmoid gate on 5 variables kept |
| Regularisation | dropout 0.3, weight decay 1e-3, 4-week auxiliary loss, time-decay sample weights, lr 2e-4, gate-L1 | +0.0001 (+1.2) | defaults kept; two variants significantly worse |
| Training protocol | warm start, expanding window, 8-week retraining | expanding −0.001 (−0.8) | rolling 520 weeks, 4-week cold-start retraining |
| Other architectures from the course | CNN + attention over the 30-day residual path (`DL_path`), FactorVAE objective (`DL_fvae`) | −0.0005 (−0.3) | rejected |
| Portfolio translation | 4-week score EMA, realised-IC Grinold scale, confidence-adjusted IC from ML–DL disagreement | net Sharpe within ±0.07 | not adopted (§12) |

---

## 12. Where DL's IC edge goes

DL ranks stocks better than ML (IC 0.041 vs 0.035), yet its net max-Sharpe is lower (0.59 vs 0.62). Following the edge from score to net return:

| max-Sharpe, main setting | Gross Sharpe | Net Sharpe | Cost / yr | Turnover / wk | FF5 alpha / yr (*t*) |
|---|---|---|---|---|---|
| ML | 0.68 | 0.62 | 1.3% | 0.26 | +4.3% (1.9) |
| DL_full | 0.68 | 0.59 | 2.0% | 0.39 | +4.8% (2.0) |

1. **Before costs the two books are identical.** Factor exposures are almost the same too (β_mkt 1.05 / 1.08). The whole net gap is the extra 0.7%/yr of trading cost.
2. **The extra ranking power is mostly on the short side.** Next-week residual return of the lowest decile: ML −8.0%, DL −13.4%. About two-thirds of DL's larger D10 − D1 spread (27% vs 19%) comes from D1, which a long-only book cannot use.
3. **The Grinold scale makes DL bet harder.** DL's validation IC is 0.052, against 0.033 for ML. It is selected on the same 52 weeks it is measured on, so it is biased upwards for the more flexible model. A larger alpha spread means more weight at the 5% cap, and the optimiser finds it worth trading more for gains that do not fully materialise.
4. **The edge lasts one week.** IC of the score at *t* with the residual return of week *t*+*h*:

   | h | 1 | 2 | 3 | 4 |
   |---|---|---|---|---|
   | ML | 0.035 | 0.015 | 0.012 | 0.012 |
   | DL | 0.041 | 0.015 | 0.013 | 0.014 |

   A 4-week MPC raises gross Sharpe everywhere but trades 20–30% more. Net changes are insignificant (ML 0.62 → 0.65, DL 0.59 → 0.58).
5. **A long-short book shows the edge before costs.** The design was fixed before results: 100/100 legs, β-neutral, sector-neutral within ±10%, 15% vol cap. Gross Sharpe is DL ≈ 0.70 vs ML 0.24. Net it is 0.21 vs −0.12: a two-legged book trades about one unit per week, so 10 bps costs 4–5.5% a year.

**Reading.** DL's advantage is real but small. It lies in identifying losers and in fast-decaying information, which does not fit a weekly, long-only, 5%-capped mandate. Within this mandate the problem remains open. Using it would need a different mandate: lower costs, shorting, or a slower rebalance with a different target.

---

## 13. Over-fitting, look-ahead and multiple testing

- **Look-ahead controls:**
  - point-in-time universe;
  - betas known at *t*;
  - split detection with as-traded computation for level-dependent factors;
  - no present-day snapshot fields;
  - assertions that every training label precedes the decision week.
- **No out-of-sample tuning.** Feature selection uses the burn-in. γ, κ, the WPCC weighting, the portfolio-loss weight and the denoiser step budgets were fixed a priori.
- **Multiple testing.**
  - About 40 experiments were compared against one reference with paired tests, and only components that passed the rule were kept.
  - The final grid was re-run with 10 fresh seeds.
  - Portfolio tests are Holm-corrected; none remains significant.
- **Over-fitting diagnostic.** Train / validation / OOS IC is 0.13 / 0.05 / 0.041 for DL. The gap is visible, but OOS stays close to validation.

## 14. Limitations

- One market, 15 years, about 100 stocks: the DL − ML difference is at the edge of detectability (*t* 1.8).
- Only price, volume and FF5 data: no fundamentals, analyst or intraday data.
- Flat 10 bps costs, with no market impact; borrow fees are ignored in the long-short diagnostic.
- The ticker list is a present-day S&P 500 list (survivorship bias), with static sector, industry and location fields.
- The DL edge is not robust to the size of the feature set: with 127 features, DL ≈ ML.

---

## 15. Code structure and how to reproduce

```
Final/
├── systematic_equity_strategy.ipynb        main deliverable: the complete pipeline, executed (Parts 1–9)
├── systematic_equity_strategy copy.ipynb   the original baseline notebook (source of the unchanged cells)
├── factors.py      daily panel, factor operators, the 284-factor pool, feature selection
├── models.py       ML / DL alpha models, WPCC loss, seed-batched trainer, walk-forward
├── portfolio.py    cost-aware single-period and multi-period optimisers (cvxpy)
├── risk.py         shrinkage, deep covariance denoisers, IPCA
├── evaluation.py   statistics, significance tests, chart style
├── notebook_src/   build_nb.py (generates the main notebook) + its markdown sections
├── data/           raw inputs
├── cache/          cached panel, model scores and backtest results
├── figures/        exported charts
├── reference/      the team's reference model and loss-function gallery (read-only)
└── docs/           this report, experiment log, data dictionary, references
```

**There is no `main.py`.** The notebook is the entry point. The assignment's deliverable is the extended baseline notebook, so the pipeline is run from the notebook. The modules are libraries that the notebook imports, and none of them runs anything on its own.

**Why the notebook is generated by `notebook_src/build_nb.py`:**
- **Faithful to the baseline.** The script reads the original baseline notebook and copies its cells, either verbatim or with explicit, visible string replacements. Every modified cell is marked **[modified]** and every new cell **[new]**, so a reader can see exactly what changed in the baseline.
- **Plain-text source.** A notebook is a JSON file with embedded outputs, which is hard to edit and to compare between versions. The script is ordinary Python: edits are reviewable, and a change is made once and propagates to every cell that uses it.
- **Reproducibility.** The notebook can always be regenerated from scratch with `python notebook_src/build_nb.py`, so there is no hidden state from manual edits.

**Reproduce.**
1. `python notebook_src/build_nb.py` regenerates the notebook. This step is only needed after editing the source.
2. Execute `systematic_equity_strategy.ipynb` from the project root.
   - With the cache present, the notebook reuses the trained models and takes about 20 minutes.
   - From scratch, it retrains every model: several hours on one 8 GB GPU.
   - `SMOKE_TEST=1` runs a fast end-to-end check.
   - `DL_CONFIGS=...` limits which DL configurations are trained.

---

## Appendix A. The 60 features

ICIR = mean / standard deviation of the weekly rank IC with the next-week residual return, on the 2001–05 burn-in. The sign gives the direction: positive means a higher value predicts a higher residual return.

**A.1 Baseline features (21, kept unchanged; computed on weekly prices)**

| Group | Features | Definition | Burn-in ICIR |
|---|---|---|---|
| Momentum | `mom_4w`, `mom_12w`, `mom_26w`, `mom_52w` | 4 / 12 / 26 / 52-week price return | −0.17 / −0.16 / −0.14 / −0.07 |
| Reversal | `rev_1w`, `rev_2w` | minus the 1 / 2-week return | +0.28 / +0.28 |
| Volatility | `vol_4w`, `vol_12w`, `vol_26w`, `vol_change` | std of weekly returns; 4w / 12w volatility ratio | +0.17 / +0.20 / +0.22 / −0.02 |
| Return-volume | `ret_vol_corr` | 12-week correlation of return and volume | +0.01 |
| Technical | `rsi_14`, `bb_position`, `macd_signal`, `dist_ma_10`, `dist_ma_50` | RSI(14); position in the Bollinger band; (MACD − signal) / price; price / moving average − 1 | −0.16 / −0.19 / −0.08 / −0.21 / −0.16 |
| Factor betas | `beta_mkt`, `beta_smb`, `beta_hml`, `beta_rmw`, `beta_cma` | rolling FF5 loadings | −0.15 / −0.10 / −0.14 / −0.19 / −0.05 |

In the burn-in, the baseline set mostly encodes **short-term reversal** (recent losers rebound next week) and a **low-risk / volatility** dimension.

**A.2 Selected pool factors (39)**

| Category | Factor | Definition | Burn-in ICIR |
|---|---|---|---|
| Momentum / reversal | `resid_mom_12_1` | cumulative daily FF5 residual over t−252..t−21, divided by its std (residual momentum, Blitz et al. 2011) | +0.21 |
| Volatility / tail / beta | `resid_up_vol_1m` | upside semi-std of daily FF5 residuals, 21 days | +0.25 |
| | `resid_dn_vol_1m` | downside semi-std of daily FF5 residuals, 21 days | +0.22 |
| | `sbeta_mp_60` | minus the mixed semi-beta Cov(r⁻, m⁺) / Var(m), 60 days (Bollerslev et al. 2022) | −0.21 |
| Liquidity | `illiq_20` | Amihud illiquidity: mean of \|r\| / dollar volume, 20 days | +0.22 |
| Candlestick / intraday | `vc_1m` | mean log(VWAP / close), 21 days: close relative to the day's average price | +0.27 |
| | `will_lo_mean` | 20-day mean of the Williams lower shadow (C − L) / MA5 | −0.29 |
| | `kup_5d` | upper shadow of the 5-day bar, (H − max(O, C)) / O | +0.27 |
| | `coin_co` | overnight-return reversal: correlation-weighted distance of the close-to-open return from the cross-sectional mean | +0.24 |
| Technical | `ddi_13` | directional deviation index DIZ − DIF, 13 days | −0.30 |
| | `mdi_14` | minus directional indicator −DI(14) | +0.20 |
| | `rvi_10` | relative volatility index RVI(10) | −0.32 |
| Extremes / formulaic | `ulcer_20` | ulcer index: RMS percentage drawdown from the 20-day high | +0.28 |
| | `gp_alpha6` | 5-day sum of (H + L) / C: close relative to the day's range | +0.37 |
| Alpha101: close vs VWAP / bar shape | `alpha005`, `alpha042`, `alpha054`, `alpha038`, `alpha018`, `alpha037`, `alpha032` | where the close sits relative to VWAP, open and the high-low range; short-term over-extension | +0.40, +0.42, +0.48, +0.40, +0.29, +0.26, +0.31 |
| Alpha101: conditional short-term reversal | `alpha001`, `alpha010`, `alpha019`, `alpha024`, `alpha031`, `alpha034`, `alpha051`, `alpha017`, `alpha039` | reversal of 1–10-day price changes, conditioned on trend, volatility or the 250-day return | −0.31, +0.22, +0.23, +0.20, +0.21, +0.29, +0.23, +0.28, +0.24 |
| Alpha101: price-volume interaction | `alpha011`, `alpha025`, `alpha028`, `alpha030`, `alpha035`, `alpha060`, `alpha071`, `alpha079`, `alpha086` | volume-confirmed moves: price changes or VWAP gaps scaled by relative volume, price-volume correlations, close location × volume | +0.23, +0.33, +0.29, +0.33, +0.32, +0.33, +0.24, +0.21, +0.21 |

In summary, the selection adds four kinds of information to the baseline:
- **richer short-horizon reversal signals**: intraday bar shape, close vs VWAP, volume-confirmed reversal;
- **idiosyncratic risk**: residual semi-volatilities, semi-beta, drawdown;
- **liquidity**;
- **residual momentum**.

Of the other 245 candidates, most were redundant with the baseline's momentum, reversal and volatility features (|ρ| > 0.7), or ranked below the 60-feature cap.

## Appendix B. Experiment index

| Group | Runs | Outcome |
|---|---|---|
| Setup and protocol | E01–E05: target, universe, rolling 520-week window, refit | adopted |
| Features | E06 (no cap), E22 (127 features), E23 (gate L1, stopped) | 60 kept |
| Cross-stock relations | E07, E11, E12, E15, E16 | layer removed; `DL_relation` kept as ablation |
| Market state | E08–E09 (gate lr), E14 (FiLM), E16 (regime probability), E17 (softmax gate) | sigmoid gate kept |
| Regularisation and training | E10, E13 (seed noise), E17–E19, E24 (expanding window) | defaults kept |
| Final grid | E21 (10 seeds, all ablations) | frozen model |
| Temporal attention over factors | E30–E32 | rejected; `DL_tfeat` kept |
| Richer market state | E33, E34 | base 5 variables kept |
| Portfolio | E20 (translation), E26 (γ units), E27 (cost-aware), E29 (decision-focused loss) | cost-aware, γ = 0.1/52 |
| Where the IC edge goes | E35–E39 (weight diagnostics, score EMA, realised-IC scale, long-short, confidence IC, IC decay, MPC, multi-horizon heads) | open problem, §12 |
| Ideas from the course lectures | E40 (`DL_path`), E41 (`DL_fvae`) | rejected |
| Covariance | E25 (Det, Diffusion), E28 (E2E_GMV), E42 (IPCA) | NLS daily recommended; others reported |
| Code cleanup | E43 | rejected models' code removed, modules consolidated |
