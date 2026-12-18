## Analysis Report

The full design report with every number and its derivation is `docs/REPORT.md`; every experiment, including those whose code was removed after they failed, is logged in `docs/EXPERIMENT_LOG.md`.

### 1. Summary
| | Result |
|---|---|
| **Signal** | Out-of-sample rank IC (2006–2020, 777 weeks): `DL_full` 0.041 (NW *t* 7.2), `ML` 0.035 (*t* 6.6), `ML_baseline` 0.003 (*t* 0.4). DL − ML = +0.006 (*t* 1.8, positive in 2 of 3 sub-periods): better, but below the *t* > 2 bar. The DL + ML rank `Ensemble` beats ML significantly (+0.007, *t* 3.5, positive in every sub-period). |
| **What made the difference** | The target (a genuine forward residual return instead of a trailing alpha that is already known), the 60 selected factors and conditioning on the market state; not network capacity. |
| **Portfolio** | Main setting (cost-aware optimiser, γ = 0.1/52, κ = 10 bps), net Sharpe of max-Sharpe: ML 0.62, DL 0.59, Ensemble 0.57, baseline 0.54, market 0.54. Target-return: DL 0.62 vs baseline 0.53 (*t* 2.3; Holm-adjusted p 0.37). No portfolio difference survives the multiple-testing correction. |
| **Open problem** | DL's extra IC lasts one week and sits mostly on the short side, so a weekly long-only 5%-capped book cannot use it: gross Sharpe equals ML's, and DL's higher turnover costs 0.7%/yr more. |
| **Covariance** | Daily data + nonlinear shrinkage cuts minimum-variance risk significantly vs the weekly baseline. Three deep denoisers and a conditional factor model (IPCA) do not beat NLS significantly. |

### 2. Final design
- **Universe / target.** Point-in-time top-100 by 52-week dollar volume; target = next-week FF5 residual return with betas known at *t*.
- **Features.** 21 baseline + 39 factors selected once on the 2001–05 burn-in from a 284-factor pool (|ICIR|, sign stability, |ρ| < 0.7); rank-gauss inside the universe.
- **Model (`DL_full`, ~20k parameters).** Market gate x ⊙ 2σ(W m) on 5 market-state variables → MLP 60→64→64, in parallel a GRU over 26 weeks of three ranked raw series → fuse → CSNorm → head → CSNorm. Loss: rank-weighted Pearson correlation (WPCC).
- **μ (Grinold).** μ = r_f + β′λ̂ + IC·σ_resid·z, with IC = the model's latest validation IC.
- **Optimiser.** Long-only, ≤ 5% per name, ≤ 25% per sector, L2 γ = 0.1/52 (weekly units), linear cost κ = 10 bps inside the objective; Σ = Ledoit-Wolf on 52 weekly returns.

### 3. Training methodology
| Item | Choice | Reason |
|---|---|---|
| Window | rolling 520 weeks: train, 1-week embargo, last 52 weeks validation | Validation strictly after training; the embargo covers the 1-week label. |
| Retraining | every 4 weeks, cold start | Warm starts over-fitted (consecutive windows overlap by 98%). |
| Two-stage fit | early stopping on validation rank IC (patience 5, ≤ 30 epochs), then a refit on the full window for each seed's best epoch count | The most recent year also enters the scoring model. |
| Optimiser | AdamW lr 4e-4, weight decay 1e-4, dropout 0.1, gradient clip 1.0, 32 dates per batch; gate lr 1e-2 | The zero-initialised gate would not move at the global lr in ~70 steps. |
| Seeds | 10, trained in one batched pass and averaged | Seed noise of the OOS IC ≈ 0.001. |
| Fair comparison | ML gets the same features, target, window, split and refit | |

Train / validation / OOS IC: 0.13 / 0.05 / 0.041 for DL, – / 0.033 / 0.035 for ML.

### 4. Ablations and alternatives (Δ rank IC vs `DL_full`, paired NW *t*)
| Config | Δ IC | *t* | Reading |
|---|---|---|---|
| without market gate | −0.006 | −3.0 | the gate matters |
| without GRU | −0.002 | −1.2 | small |
| MSE instead of WPCC | +0.001 | +0.7 | loss choice is neutral |
| 21 baseline features only | −0.011 | −3.1 | features matter most |
| + cross-stock relation attention (`DL_relation`) | −0.003 | −1.9 | rejected; five other relation designs also failed |
| Transformer over the factor history (`DL_tfeat`) | −0.004 | −2.2 | rejected; fits the training windows better |
| decision-focused portfolio loss (`DL_port`) | −0.003 | −1.8 | rejected; the portfolio gradient is mostly noise at IC ≈ 0.04 |
| multi-horizon heads (`DL_mh`) | −0.0005 | −0.4 | rejected; the far heads are worse than reusing the 1-week score |

Grinold conversion: passing DL z-scores straight to the optimiser (`DL_full_zmu`) gives net Sharpe 0.52 with weekly turnover 1.11, against 0.59 and 0.39.

**Reading.** With weekly IC ≈ 0.04 and a few hundred independent cross-sections per window, capacity is not the bottleneck: every component that added capacity hurt or did nothing. What helped was fixing the problem definition (target, units, costs).

### 5. Where the IC edge goes
- **Short side and decay.** About two-thirds of DL's larger D10 − D1 spread comes from the lowest decile. Its extra IC exists only at the one-week horizon (h ≥ 2: DL ≈ ML ≈ 0.013).
- **Long-short book** (β-neutral, 100/100, same costs): DL's gross Sharpe ≈ 0.70 against 0.24 for ML, but weekly trading costs absorb it (net 0.21 vs −0.12).
- **Multi-period optimiser** (MPC, 4-week plan with each signal's IC decay): raises gross Sharpe everywhere but trades more; net changes are not significant. With `DL_mh`'s own horizon forecasts the book trades less (0.33 vs 0.38) and reaches net 0.58, still below `DL_full` and ML.

### 6. Covariance (minimum-variance book, γ = 0, OOS 2006–2020)
Realised volatility: weekly LW 14.8%, daily LW 14.4%, daily NLS 14.3%, Det 14.3%, Diffusion 14.3%, E2E_GMV 14.3%, IPCA 14.1%. Daily data beat weekly data significantly (*t* ≈ −2.2); no estimator beats NLS significantly (IPCA *t* −1.0, with 2.4× the turnover). The DL denoisers keep the sample eigenvectors; IPCA, which changes them, is the best point estimate.

### 7. Over-fitting, look-ahead and multiple testing
- **Look-ahead controls:** point-in-time universe; betas known at *t*; split-level leakage detection with as-traded computation for level-dependent factors; snapshot metadata excluded; assertions that every training label precedes the decision week.
- **No OOS tuning:** feature selection on the burn-in; γ, κ, the WPCC weighting, the portfolio-loss weight and the denoiser step budgets fixed a priori.
- **Multiple testing:** about 40 experiments were compared against one reference with paired tests; only the components that passed were kept, and the final grid was re-run with fresh seeds. Portfolio tests are Holm-corrected over 18 tests (3 objectives × 2 γ × 3 signals).

### 8. Limitations
- One market, 15 years, about 100 stocks: the DL − ML difference is at the edge of detectability.
- Only price, volume and FF5 data; flat 10 bps costs without market impact; present-day constituents (survivorship); static sector, industry and location fields.
- The DL edge is not robust to the size of the feature set (with 127 features DL ≈ ML).
