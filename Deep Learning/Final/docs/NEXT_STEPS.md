# Next Steps

Candidate improvements **under the current model setting**. This file is rewritten whenever the setting
changes; the history of what was tried lives in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
Paper notes (one notebook per paper) are in `C:\Users\wh341\Desktop\Quant\Literature\{Market_State,Stock_Relations,Portfolio_Optimization}\* - Note.ipynb`.

_Last refreshed: 2026-12-07, after the code cleanup (E43). The research is finished; the sections below the status are the history of the search and the literature candidates._

**Final grid (E21, 10 seeds, OOS rank IC):**
- DL_full 0.0414; DL_mse 0.0420 (≈, t 0.67); DL_no_gru 0.0392 (t −1.16); DL_relation 0.0381 (t −1.91); DL_no_gate 0.0357 (t −2.94); DL_base21 0.0308 (t −3.08).
- ML 0.0352. DL − ML = +0.0063 (t 1.78, 2 of 3 sub-periods positive).
- Ensemble 0.0408, which beats ML (t 2.76).

**Sensitivity (E22, 127 features, 10 seeds):** DL 0.0401 (vs 60 features: t −0.49); ML 0.0392 (t +1.32); DL − ML ≈ 0 (t 0.23). Main version stays at 60; report that the DL edge is not robust to the feature-set size.

**Sensitivity (E24, expanding window, 60 features, 10 seeds):** DL 0.0400 (vs 520 weeks: t −0.80); ML 0.0366 (t 0.48); DL − ML +0.0034 (t 1.15, 3/3 sub-periods positive); ensemble − ML t 2.21. Keep 520 weeks. (E23 gate-L1 run was stopped by the user; no result.)

## Current setting (frozen)
- **Universe and target:** point-in-time top-100; target = next-week FF5 residual return.
- **Features:** 60 = 21 baseline + 39 selected on the 2001–05 burn-in; rank-gauss inputs.
- **Protocol:** rolling 520-week window, retrain every 4 weeks; early stopping on the last 52 weeks, then a refit on the full window. Cold start.
- **Frozen DL model** (`DL_full` in the final grid; it was `DL_no_relation` during the search):
  - sigmoid market gate on 5 market variables, lr 1e-2;
  - feature MLP 60→64→64, plus GRU over 26 weeks × 3 series;
  - fuse → CSNorm → head → CSNorm;
  - WPCC loss; ~20k parameters; **10 seeds**; no relation layer.
- **ML:** ElasticNetCV + RF + XGB, same protocol.
- **Search result (5 seeds each, OOS rank IC):**
  - frozen model 0.0396 (seeds 5–9: 0.0385; 10-seed average 0.041);
  - ML 0.035;
  - old DL with the relation layer 0.036.
  - Of 15 candidates, none beat the frozen model (see the table below). Portfolio Sharpe ≈ market for every model.

## Search summary (E12–E19; reference = frozen model, 0.0396)

| Family | Candidate | Δ IC | NW t | Verdict |
|---|---|---|---|---|
| Relation | attention + biases (old DL_full) | −0.0036 | −1.56 | removed |
| Relation | hard graph GAT (E11, vs old DL_full) | +0.0002 vs old | 0.14 | rejected |
| Relation | B1 one channel per relation | −0.0036 | −1.37 | rejected |
| Relation | B3 slow-only propagation | −0.0060 | −2.15 | rejected (significantly worse) |
| Relation | B2 low-rank bottleneck | −0.0053 | −2.10 | rejected (significantly worse) |
| Market | no gate (A2) | −0.0073 vs frozen* | – | gate kept |
| Market | C1 FiLM readout | −0.0027 | −0.97 | rejected |
| Market | C1 FiLM + factor returns | −0.0040 | −1.08 | rejected |
| Market | C2 regime probability | −0.0002 | −0.07 | rejected (no gain) |
| Market | C3 softmax gate | −0.0001 | −0.11 | rejected (no gain) |
| Regularisation | dropout 0.3 | +0.0001 | 0.09 | rejected (no gain) |
| Regularisation | weight decay 1e-3 | +0.0001 | 1.17 | inert |
| Regularisation | G1 4-week auxiliary loss | −0.0022 | −1.30 | rejected |
| Regularisation | M5 time-decay weights | −0.0036 | −2.44 | rejected (significantly worse) |
| Regularisation | lr 2e-4 | −0.0025 | −2.08 | rejected (significantly worse) |

\* `DL_no_gate` was measured with the relation layer on (vs old DL_full: −0.0038, t −1.44). The final grid measures it cleanly on the frozen model.

## Status (2026-12-07): project finished; code cleaned
- All planned steps are done: final grid (E21), portfolio translation (E20), cost-aware optimiser (E27), the last alpha experiments (E29–E34), long-short / confidence / IC decay / MPC (E35–E38), the four lecture ideas (E39–E42).
- **Code cleanup (E43):** the code of rejected models was removed; only the final model and the comparison configs that carry the argument remain (alpha ablations and alternatives, Σ estimators, optimiser sensitivity, long-short and MPC). Code now lives in five root modules (`factors.py`, `models.py`, `risk.py`, `portfolio.py`, `evaluation.py`) plus `notebook_src/build_nb.py`. Trial notebooks and the archived result folders were deleted; `cache/results` holds only what the main notebook reads.
- **Still open:** DL's edge is short-lived and short-side. Within a weekly long-only mandate no remaining idea is scheduled; possible only with a different mandate (lower costs, or a slower rebalance with a different model target).
- Main optimiser: cost-aware (κ = 10 bp) with γ = 0.1/52; γ = 0.1 and κ = 0 are sensitivity rows. Main Σ in the backtest: weekly Ledoit-Wolf; daily NLS / IPCA are reported in the covariance part.

## Portfolio-aware training (from the Portfolio_Optimization notes, 2026-11-07)
**Why.** E21/E26: rank-IC differences between models (DL − ML t 1.78) do not reach the portfolio (all Sharpe 0.53–0.56, differences p > 0.9 at either γ). The score → weight step dominates: long-only, 5% cap, ~0.6–0.9 weekly turnover, costs ≈ 2/3 of the long-only alpha (E20).

All candidates below keep the frozen alpha and its cached predictions or embeddings unless stated. All hyperparameters are fixed a priori. Each is evaluated on the existing backtest; the min-variance realised vol is the criterion for Σ-side work.

| # | Candidate | Source | What to build | Cost | Expected |
|---|---|---|---|---|---|
| P1 | **Decision-focused covariance denoiser** | Bongiorno et al. 2025 | E25 Det network unchanged; loss = $n\,w^\top\Sigma_{out}w$, with $w$ the closed-form GMV from the cleaned Σ and $\Sigma_{out}$ = realised covariance of the next 21 days; long-only QP at test time | ≈ E25 Det (~25 min GPU), no solver in the loop | Long-only, all MSE-type cleaners tie (paper: 14.2%, ours: 14.3%); the paper's E2E reached 13.5%. Highest prior. |
| P2 | **Cost-aware optimiser** | Linghu et al. 2025; Simon et al. 2026 | Add $\kappa\|w-w^+_{prev}\|_1$ to the cvxpy objective; κ = one-way cost (10 bp), not tuned | CPU only, optimiser re-run | Lower turnover and costs; isolates how much of the alpha survives when trading is priced. No learning. |
| P3 | **Decision-focused fine-tuning of the alpha head** | Lee et al. 2025; Butler & Kwon 2023 | Freeze the DL body; train the head on $\alpha\cdot$regret + $(1-\alpha)\cdot$WPCC with α = 0.5. Regret comes from a differentiable long-only capped MVO layer: unrolled projected gradient / ADMM, 100 assets, sector cap as a training-time penalty | GPU, ~1–2× a DL retrain | Uncertain: weekly IC ≈ 0.04 makes the regret gradient noisy; watch concentration (Lee: DFL piles into the minimum number of names). |
| P4 | Policy head (DPPP) | Simon et al. 2026; Zhang et al. 2021 | $w=1/N+g(h)/N$ on frozen DL embeddings, CRRA/MV utility minus a cost penalty, clip-and-renormalise long-only | GPU, small | An alternative to P3 without a solver; equal weight (Sharpe 0.555) is the natural benchmark. |
| P5 | Error-aware risk | Costa & Iyengar 2023 | Add the covariance of validation-block prediction errors to Σ | CPU | Small; low priority. |

Not planned: risk budgeting (Uysal; budgets matter little under caps), full multi-period MPC (Linghu; needs multi-horizon targets), distributionally robust layer (Costa; too much machinery for the signal strength).

**Suggested order:** P2 (free, and it fixes the evaluation of everything else), then P1 (completes Part 2 with a decision-focused DL denoiser), then P3 or P4 (one of them) if time allows.

## Not yet tried (low priority)
- G2 temporal contrastive loss (FactorGCL): expensive; regularisation has not been the bottleneck (E17–E19).
- Deduplicating the 21 baseline features: expected effect on DL is small (E06).
- Covariance denoising (diffusion / VAE): the assignment's second option; deferred by the user.
## Candidate components from the literature (designed for our data)

Our data: weekly decisions, top-100 point-in-time universe (membership changes), daily OHLCV, FF5 + RF, sector / industry / state.
Constraints:
- ~470 weekly training dates per window, so **one market-state observation per week**;
- fast overfitting (E05);
- validation IC is uninformative, so components must be chosen on priors or the burn-in, not tuned per retrain.

### Market state (M)
| ID | Component | Source | What to build | Cost / risk |
|---|---|---|---|---|
| M1 | **Softmax-temperature gate**: α = K·softmax(Wm/β) | MASTER | Replace the sigmoid gate. Features compete, and the gate moves from step 0 with no identity initialisation. Fix β on the burn-in | Cheap. MASTER's own gain is small on its easier dataset (CSI300) |
| M2 | **Richer but compact market vector** | MASTER, PRISM-VQ, Chen–Pelger–Zhu | Multi-window (4/13/26 w) mean and std of the market return; aggregate universe dollar-volume change; **recent FF5 factor returns (4/12 w)**; sector-return dispersion; keep the current dispersion and average correlation. Keep ≤ ~12 inputs. Chen–Pelger–Zhu: raw high-dimensional macro inputs *destroy* performance | Cheap |
| M3 | **Readout modulation** instead of (or as well as) the input gate: FiLM on the final hidden state, h′ ⊙ (1+γ(m)) + β(m) | RSAP-DFM (regime shifts factor premia and loadings), PRISM-VQ | Market state changes *which directions pay*, not only which inputs matter | Cheap; a few hundred parameters |
| M4 | **Filtered regime probability** from a 2–3-state Markov-switching model on weekly market return / vol / dispersion, fitted inside each window and **forward-filtered only** | DS3M (classical special case) | A 1–2-dimensional, interpretable state; or a router for 2–3 regime heads (date-level TRA) | Low cost. Look-ahead risk if smoothed probabilities are used by mistake |
| M5 | **Time-decay sample weighting** (exponential half-life) for both ML and DL | DDG-DA (and its RR / GF-Exp baselines). DoubleAdapt's replication found DDG-DA ≤ plain rolling retraining | One knob, chosen on the burn-in. Full DDG-DA meta-learning is not worth it | Cheap |
| M6 | Learned market state from the cross-section of stock embeddings (mean / std over stocks of h → small MLP) | RSAP-DFM | Concatenate to m_t | Cheap; overlaps with the attention layer |

### Stock relations (R)
| ID | Component | Source | What to build | Cost / risk |
|---|---|---|---|---|
| R1 | **Hard-graph GAT** (`DL_gat`) | Assignment Option A; ALSP-TF; GAPNet; ACT | Neighbours = same sector ∪ top-k by 52-week residual correlation; or a dynamic k-NN on embeddings | Cheap (a mask) |
| R2 | **One channel per relation type + gated fusion + skip**: z = h + Σ_r g_r·Agg_r(h), with Agg_r a group-mean / GCN / hypergraph conv over sector, industry, state and ρ-kNN; g_r a global sigmoid scalar plus a per-stock gate; optional ACT backcast purification (subtract what each relation explains) | ACT, MDGNN, HERALD, STHAN-SR | Replaces the single attention with additive biases. Learned g_r answer "which relation matters" (a report figure) | Medium build; same parameter count |
| R3 | **Generated soft hyperedges / market bottleneck** (M = 4–8 prototypes, identity-free) | FactorGCL, StockMixer, PRISM-VQ | Stock → latent "market modes" → stock. A low-rank alternative to full 100×100 attention | Cheap |
| R4 | HIST-style cascade: predefined concepts with *dynamic correction* → hidden concepts → individual, with backcast | HIST | The most interpretable decomposition (sector-shared / hidden-shared / idiosyncratic). Ablation: a static concept graph alone < plain GRU | Medium |
| R5 | **Propagate only slow information** across stocks; keep fast / shock signals stock-local | ACT | The relation layer takes the feature-MLP embedding; the GRU's short-horizon output bypasses it and joins at the head | Cheap re-wiring |
| R6 | Correlation-cluster hyperedges (k-means on 52-week residual returns at each retrain, k ≈ 8–12) | HERALD, STHAN-SR | An extra relation channel for R2 | Cheap |

Our current block already has a residual inside the attention (h + Attn(h)), so USTGCN's skip-connection point is partly covered.

### Regularisation (aimed at E05 fast overfitting)
| ID | Component | Source | Note |
|---|---|---|---|
| G1 | **Multi-horizon auxiliary targets** (1, 4, 13-week residual returns) | FactorGCL, PRISM-VQ | Labels must end before the retrain date (purge the last 13 weeks for the auxiliary heads) |
| G2 | Temporal residual contrastive loss (the same stock's residual embedding over adjacent windows = positive pair) | FactorGCL | Adds γ; ~+5% IC in their ablation |
| G3 | Dropout / lr (queue #5) | — | Deferred by user |

### Evidence to cite in the report
- **Relation modules often do not beat a good temporal encoder:**
  - FactorGCL's table: GAT, HIST and HyperGCN all fall below a plain GRU.
  - HIST: a static concept graph alone falls below a GRU.
  - STHAN-SR: fixed hypergraph convolution falls below an LSTM.
  - HERALD (US, walk-forward): each relation source changes IC by only 0.001–0.002.
- **US large caps are hard:** PRISM-VQ's S&P 500 daily RankIC is 0.004–0.014 across all models; HERALD's S&P 500 IC is 0.012. Our weekly 0.035 is in a reasonable range.
- **Methodology:** GAPNet reports top-k Sharpe from 0.2 to 2.2 with IC ≈ 0, so rank relation variants by IC with significance tests, not by top-k Sharpe.

## Other ideas, not yet scheduled
- Deduplicate within the 21 baseline features (pairs > 0.8: mom vs dist_ma / RSI; vol_12w / vol_26w). Expected effect on DL is small (E06).
- Covariance denoising (diffusion / VAE): the assignment's second option; deferred by the user.

## Rejected (see the log for the reasons)
- Nested per-retrain hyperparameter search: validation IC has no predictive power (E05).
- Several DL processes sharing the GPU (E03); retraining every 8 weeks (E03); warm start (E02).
- Selecting 60 vs 127 features by OOS result (E06).
- Initialising the relation biases with a fixed prior: E07 showed no consistent learned sign.
- Full DDG-DA / DoubleAdapt meta-learning: costly, and DoubleAdapt's replication shows DDG-DA ≤ rolling retraining.
- LLM-news or text-mined relation graphs (HERALD, MDGNN): no such data.
