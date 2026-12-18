"""Builds systematic_equity_strategy.ipynb from the original baseline notebook + modifications.

usage: python notebook_src/build_nb.py   (then execute the notebook from the project root)
"""
import os
import sys
import nbformat as nbf

SRC = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(SRC)
orig = nbf.read(os.path.join(root, 'systematic_equity_strategy copy.ipynb'), 4)
O = lambda i: ''.join(orig.cells[i].source)          # original cell source
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

# =============================================================================== header
md(r'''
# Deep-Learning-Enhanced Systematic Equity Strategy

This notebook extends the baseline pipeline (`systematic_equity_strategy copy.ipynb`) with a deep-learning alpha model, a much larger literature-based factor pool, a cost-aware optimiser and deep-learning covariance denoising. The original structure (Parts 1–8) is kept and Part 9 is added. Modified cells say **[modified]** and new cells say **[new]**. The design and the experiments behind it are summarised in `docs/REPORT.md`; every run is logged in `docs/EXPERIMENT_LOG.md`.

1. **Data loading & preprocessing**: S&P 500 prices and Fama-French 5 factors. **[modified]** Weekly returns are now total returns (dividends included), and the universe is a point-in-time top-100.
2. **Alpha estimation**: rolling FF5 regression. **[modified]** The regression is vectorised, and the target is a genuine forward residual return.
3. **Feature engineering**: the 21 baseline features plus a pool of **284 price-volume, risk and relation factors**, selected without look-ahead.
4. **Alpha prediction**: the baseline ML ensemble (ElasticNetCV, RandomForest, XGBoost) **vs. a deep model**: market-gated MLP + GRU over raw weekly sequences, cross-sectional normalisation, WPCC loss, 10-seed ensemble. Ablations of each component, plus the most informative alternatives that did *not* help (cross-stock attention, a Transformer over the factor history, a decision-focused loss, multi-horizon heads).
5. **Risk model**: Ledoit-Wolf shrinkage. **[modified]** Bug fix: returns were passed in as if they were prices.
6. **Portfolio optimisation**: Max Sharpe / Target Risk / Target Return. **[modified]** Model scores are converted to expected returns with the Grinold rule, the L2 penalty is put in weekly units, and **transaction costs enter the objective** (κ = 10 bps).
7. **Backtesting**: weekly rebalancing with transaction costs. **[modified]** Cost bug fixed; optimisation runs as parallel signal × objective chains.
8. **Performance analysis**: required metrics, IC analysis, significance tests, ablations, where the IC edge goes (long-short book, IC decay, multi-period optimiser), optimiser-setting sensitivity.
9. **[new] Covariance estimation**: daily-data shrinkage (LW, NLS) vs three deep denoisers of the eigenvalue spectrum (MSE regressor, conditional diffusion model, decision-focused GMV-variance model) and a conditional factor model (IPCA).

**Companion files**

| File | Content |
|---|---|
| `factors.py` | Daily panel, factor operators and registry, point-in-time split handling, the 284-factor pool (incl. Alpha101), rank-gauss normalisation and the greedy de-correlated feature selection |
| `models.py` | Deep alpha model and its comparison switches, masked WPCC loss, seed-batched trainer; walk-forward schedule with ML (CPU) and DL (GPU) training in parallel |
| `portfolio.py` | Cost-aware single-period and multi-period (MPC) optimisers in cvxpy, sequential weekly chains |
| `risk.py` | Nonlinear shrinkage, eigenvalue denoisers (MSE regressor / diffusion model / GMV-variance model), IPCA |
| `evaluation.py` | IC statistics, significance tests, unified chart style |
| `data/` | Raw inputs: S&P 500 daily prices (parquet), company metadata, Fama-French 5 daily factors |
| `docs/` | Design report, experiment log, data dictionary, bibliography |
| `reference/` | The team's reference cross-sectional model and loss-function gallery (read-only) |

**Configuration**: data 2000-01-01 to 2020-11-24, weekly Friday rebalancing, point-in-time top-100 universe. Out-of-sample backtest runs from 2006-01 to 2020-11, and the 2018-11 to 2020-11 window of the baseline is also reported. 2001–2005 is the burn-in period used for feature selection and the first training window.
''')

# =============================================================================== Part 1
md('## Part 1: Setup & Data Loading')
code(r'''
# Install required packages if needed
# !pip install torch --index-url https://download.pytorch.org/whl/cu128     # RTX 50xx (sm_120) needs CUDA 12.8 wheels
# !pip install xgboost scikit-learn pandas numpy matplotlib seaborn scipy cvxpy pyportfolioopt
# !pip install joblib threadpoolctl bottleneck tqdm
''')
code(O(3).replace("DATA_DIR = Path('.')", r'''DATA_DIR = Path('data')                   # [modified] raw data files live in data/

# ---- [new] deep learning + project modules -------------------------------------------
import os, time
import torch
import factors as FL                      # factor pool and feature selection
import models as MD                       # deep alpha model, trainer, walk-forward
import portfolio as TC                    # cost-aware optimisers
import risk as RK                         # covariance estimators (Part 9)
import evaluation as EV                   # statistics and charts
from IPython.display import display

EV.setup_style()                          # unified chart style (overrides the seaborn style above)
pd.set_option('display.width', 160)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"PyTorch {torch.__version__} | device: {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB)" if DEVICE == 'cuda' else ''))'''))

md(r'''
**[modified] Configuration.** New fields cover the universe, the walk-forward schedule, feature selection and parallelism. Set the environment variable `SMOKE_TEST=1` for a fast end-to-end check: a short backtest, a few epochs and one seed. Smoke-test results are cached separately.
''')
code(r'''
# Configuration
@dataclass
class StrategyConfig:
    # Date range
    start_date: str = '2000-01-01'
    end_date: str = '2020-11-24'

    # Universe [new]: point-in-time top-N by trailing dollar volume
    universe_size: int = 100
    dv_lookback_weeks: int = 52

    # Training
    training_lookback_weeks: int = 520   # rolling 10-year window for ML/DL (train 467 + embargo 1 + validation 52);
                                         # data start in 2001, so the window grows until 2011, then rolls
    refit: bool = True                   # after early stopping, refit on the full window for the best epoch count
    baseline_lookback_weeks: int = 104   # original baseline window (kept for the faithful baseline)
    min_training_samples: int = 80       # Minimum weeks to start training
    val_weeks: int = 52
    retrain_every: int = 4               # weeks between re-trainings (baseline: every week, as originally)

    # Backtest / feature-selection windows [new]
    burnin_start: str = '2001-01-01'
    burnin_end: str = '2005-12-31'
    backtest_start: str = '2006-01-06'
    subwindow_start: str = '2018-11-01'  # the original baseline's backtest window

    # Alpha estimation
    ff_regression_window: int = 52  # 1 year for FF regression

    # Portfolio constraints
    max_weight: float = 0.05  # 5% max per stock (2% would force >= 50 names in a 100-stock universe)
    sector_cap: float = 0.25  # 25% max per sector
    min_stocks: int = 30  # Minimum stocks in portfolio

    # Transaction costs
    cost_bps: float = 10.0  # 10 bps per unit turnover

    # Optimization targets
    target_risk_annual: float = 0.15  # 15% annual vol for target risk
    target_return_annual: float = 0.10  # 10% annual return for target return
    risk_aversion: float = 5.0  # For mean-variance
    l2_gamma: float = 0.1 / 52  # [modified: was a hard-coded 0.1] L2 penalty on weights. Σ is in weekly units since the
                                # risk-model fix, so the original 0.1 (larger than the weekly portfolio variance) becomes 0.1/52
    cost_aware: bool = True     # [new] optimiser charges kappa * ||w - w_prev||_1 with kappa = cost_bps (Part 6)

    # Feature selection [new]
    max_features: Optional[int] = 60   # None = no cap (only the correlation filters decide)
    max_corr: float = 0.7
    min_icir: float = 0.05

    # Compute [new]
    n_jobs: int = 16          # factor computation / portfolio optimisation processes
    n_ml_workers: int = 5     # ML retrains in parallel (2 threads each)
    n_dl_workers: int = 2     # DL configurations sharing the GPU (seed batching already keeps it busy)

SMOKE_TEST = os.environ.get('SMOKE_TEST', '0') == '1'
DL_ONLY = [c for c in os.environ.get('DL_CONFIGS', '').split(',') if c]   # optional subset of DL configs to train
CONFIG = StrategyConfig()
if os.environ.get('N_DL_WORKERS'):                 # GPU processes for DL configurations (1 = sequential)
    CONFIG.n_dl_workers = int(os.environ['N_DL_WORKERS'])
if SMOKE_TEST:
    CONFIG.backtest_start, CONFIG.retrain_every = '2018-11-02', 8
CACHE = Path('cache')
RESULTS = CACHE / ('results_smoke' if SMOKE_TEST else 'results')
RESULTS.mkdir(parents=True, exist_ok=True)

print(f"Configuration loaded{' (SMOKE TEST)' if SMOKE_TEST else ''}:")
print(f"  Date range: {CONFIG.start_date} to {CONFIG.end_date}")
print(f"  Universe: point-in-time top {CONFIG.universe_size} by {CONFIG.dv_lookback_weeks}-week dollar volume")
print(f"  Out-of-sample backtest from {CONFIG.backtest_start}; retrain every {CONFIG.retrain_every} weeks")
print(f"  Max position: {CONFIG.max_weight:.1%} | Sector cap: {CONFIG.sector_cap:.0%}")
''')
code(O(5))
code(O(6))
code(O(7))

md(r'''
**[modified] Price panel.** Two changes:
- **No 80%-coverage filter.** It removed every stock listed after 2004, and it used the whole sample to make that decision, so it looked ahead. Eligibility is now decided week by week (see the universe cell below). `GOOG` is dropped because it duplicates `GOOGL`.
- **Total returns.** `adj_close` is adjusted for splits but **not for dividends** (checked in `docs/DATA_README.md`), whereas the Fama-French factors are total returns. Weekly returns are therefore built from a total-return index $r_t=(P_t+D_t)/P_{t-1}-1$. Without this, every FF5 alpha would be biased down by roughly the dividend yield.
''')
code(r'''
# Create daily price panel
print("Creating price panel...")
price_panel = prices_df.pivot_table(index='date', columns='ticker', values='adj_close')
price_panel = price_panel.drop(columns=['GOOG'], errors='ignore')

# Forward fill missing prices (max 5 days)
price_panel = price_panel.ffill(limit=5)

# [new] dividends, volume, total-return index and dollar volume (adj_close x split-adjusted volume)
div_panel = prices_df.pivot_table(index='date', columns='ticker', values='dividends').reindex_like(price_panel).fillna(0.0)
vol_panel = prices_df.pivot_table(index='date', columns='ticker', values='volume').reindex_like(price_panel)
daily_total_ret = (price_panel + div_panel) / price_panel.shift(1) - 1
tri_panel = (1 + daily_total_ret.fillna(0)).cumprod().where(price_panel.notna())
dollar_volume = price_panel * vol_panel

print(f"Price panel shape: {price_panel.shape}  (no full-sample coverage filter; eligibility is point-in-time)")
print(f"Share of stock-days with a dividend: {(div_panel > 0).values.mean():.2%}")
''')
code(r'''
# Resample to weekly frequency (Friday close)
print("Resampling to weekly frequency (Friday close)...")

weekly_prices = price_panel.resample('W-FRI').last()
weekly_prices = weekly_prices.dropna(how='all')

# Compute weekly returns  [modified: total returns from the total-return index]
weekly_tri = tri_panel.resample('W-FRI').last().reindex(weekly_prices.index)
weekly_returns = weekly_tri.pct_change(fill_method=None).dropna(how='all')

# Also resample FF factors to weekly
ff_df = ff_df.set_index('date')

# For factors, compound daily returns to get weekly
def compound_returns(x):
    return (1 + x).prod() - 1

ff_weekly = ff_df.resample('W-FRI').apply(compound_returns)

print(f"Weekly prices shape: {weekly_prices.shape}")
print(f"Weekly returns shape: {weekly_returns.shape}")
print(f"Weekly FF factors shape: {ff_weekly.shape}")
print(f"\nDate range: {weekly_returns.index.min().date()} to {weekly_returns.index.max().date()}")
''')
code(O(10))

md(r'''
### [new] Point-in-time top-100 universe

The assignment asks for the 100 largest or most liquid names. The data has no market-cap figures, only a static size bucket that would leak the present into the past, so size is proxied by **trailing 52-week mean dollar volume** (`adj_close × volume`; both are split-adjusted, so the split factors cancel). Each Friday a stock is eligible if it has a price that week and at least 52 weeks of history. The 100 highest-ranked eligible stocks form that week's universe.

Every statistic, model fit and portfolio below uses only that week's universe. Because the list is re-ranked weekly, stocks listed later (V, MA, FB) enter when they qualify rather than being known in advance.
''')
code(r'''
dv_weekly = dollar_volume.resample('W-FRI').mean().reindex(weekly_returns.index)
dv_trailing = dv_weekly.rolling(CONFIG.dv_lookback_weeks, min_periods=CONFIG.dv_lookback_weeks).mean()
history_ok = weekly_prices.reindex(weekly_returns.index).notna().cumsum() >= 52
eligible = history_ok & weekly_prices.reindex(weekly_returns.index).notna() & dv_trailing.notna()
dv_rank = dv_trailing.where(eligible).rank(axis=1, ascending=False, method='first')
universe = (dv_rank <= CONFIG.universe_size).fillna(False)

stocks = weekly_returns.columns.tolist()
sector_series = metadata_df.set_index('ticker')['sector'].reindex(stocks).fillna('Unknown')
size = universe.sum(1)
turnover_names = (universe.astype(int).diff().abs().sum(1) / 2).iloc[53:]
print(f"Universe size: median {size[size > 0].median():.0f}, first full week {size[size == CONFIG.universe_size].index[0].date()}")
print(f"Weekly membership changes: mean {turnover_names.mean():.2f} names/week; "
      f"{universe.any().sum()} distinct stocks ever in the universe")

comp = pd.DataFrame({s: universe.loc[:, sector_series.index[sector_series == s]].sum(1) for s in sector_series.unique()})
comp = comp.loc[size > 0]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
order = comp.iloc[-260:].mean().sort_values(ascending=False).index
cols = EV.colors_for(list(order[:7]))
bottom = np.zeros(len(comp))
for k, s in enumerate(order):
    c = cols.get(s, EV.NEUTRAL)
    lab = s if s in cols else ('Other sectors' if k == len(cols) else None)
    a1.fill_between(comp.index, bottom, bottom + comp[s].values, color=c, lw=0, label=lab)
    bottom += comp[s].values
a1.set_title('Universe composition by sector (stocks)')
a1.legend(loc='lower left', ncol=2, fontsize=8.5)
a1.set_ylim(0, 105)
share = comp.div(comp.sum(1), axis=0)
last = share.iloc[-1].sort_values()
a2.barh(last.index, last.values, color=EV.SERIES[0], height=0.6)
a2.xaxis.set_major_formatter(EV.PercentFormatter(1.0, decimals=0))
a2.grid(axis='y', visible=False)
a2.set_title(f'Sector weights of the universe, {comp.index[-1].date()}')
EV.save(fig, 'universe'); plt.show()
''')

# =============================================================================== Part 2
md(r'''
## Part 2: Alpha Estimation (Fama-French 5-Factor Regression)
''')
code(O(12))
md(r'''
**[modified] Vectorised rolling regression.** The convention is identical to the original loop: the estimate at week $i$ uses weeks $i-52,\dots,i-1$, which excludes week $i$, and requires at least 26 observations. Stocks with a complete window are solved in one batched least-squares call, and the remaining stocks are solved column by column. An assertion below checks the result against the original `estimate_ff5_alpha` on a random sample.
''')
code(r'''
# Compute rolling FF5 alphas and betas for all stocks  [modified: vectorised, same convention]
print("Computing rolling FF5 alphas and betas...")
t0 = time.time()
ff_window = CONFIG.ff_regression_window
dates = weekly_returns.index.tolist()
FF_COLS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']

Y_all = weekly_returns.sub(ff_weekly['RF'], axis=0).values
X_all = ff_weekly.loc[weekly_returns.index, FF_COLS].values
T_, N_ = Y_all.shape
coefs = np.full((T_, 6, N_), np.nan)
for i in range(ff_window, T_):
    X = np.column_stack([np.ones(ff_window), X_all[i - ff_window:i]])
    Y = Y_all[i - ff_window:i]
    ok = np.isfinite(Y)
    full = ok.all(0)
    if full.any():
        coefs[i][:, full] = np.linalg.lstsq(X, Y[:, full], rcond=None)[0]
    for j in np.flatnonzero(~full & (ok.sum(0) >= ff_window // 2)):
        m = ok[:, j]
        coefs[i][:, j] = np.linalg.lstsq(X[m], Y[m, j], rcond=None)[0]

mk = lambda k: pd.DataFrame(coefs[:, k, :], index=dates, columns=stocks)
alpha_estimates = mk(0)
beta_mkt, beta_smb, beta_hml, beta_rmw, beta_cma = (mk(k) for k in range(1, 6))

# equivalence check with the original per-stock function
rng = np.random.default_rng(0)
for _ in range(40):
    i = rng.integers(ff_window, T_); s = stocks[rng.integers(N_)]
    a_ref, b_ref = estimate_ff5_alpha(weekly_returns.iloc[i - ff_window:i][s], ff_weekly.loc[dates[i - ff_window:i]], ff_window)
    a_new = alpha_estimates.iloc[i][s]
    assert (np.isnan(a_ref) and np.isnan(a_new)) or abs(a_ref - a_new) < 1e-10, (dates[i], s, a_ref, a_new)
print(f"Done in {time.time() - t0:.1f}s (vectorised; matches estimate_ff5_alpha on 40 random checks)")
print(f"Alpha estimates shape: {alpha_estimates.shape}")
''')
code(O(14))

md(r'''
### [new] The baseline target does not predict anything: a forward residual target

The baseline target is `alpha_estimates.shift(-1)`. The estimate at week $t+1$ is fitted on weeks $t-51,\dots,t$, so this "target" is the trailing 52-week alpha that is **already known at decision time $t$**. It shares 51 of its 52 observations with the current estimate. The model is therefore trained to reproduce a backward-looking statistic, and the strategy silently assumes that alpha persists. The cell below measures this inside the universe.

The new target is the **next-week FF5 residual return**:

$$y_t = (r_{t+1}-r^f_{t+1}) - \hat\beta_{t+1}^\top f_{t+1},\qquad \hat\beta_{t+1}\ \text{estimated on weeks } t-51,\dots,t,$$

so every input to $\hat\beta$ is known at $t$ and only the realised return lies in the future. The same construction one week earlier gives the *realised* residual $e_t$, known at $t$, which feeds the DL sequences and the correlation graph. $\sigma_{e}$, the 52-week residual volatility, is used later in the Grinold conversion.
''')
code(r'''
F5 = ff_weekly.loc[weekly_returns.index, FF_COLS].values
excess = weekly_returns.sub(ff_weekly['RF'], axis=0)
resid_realized = pd.DataFrame(excess.values - np.einsum('tk,tkn->tn', F5, coefs[:, 1:, :]),
                              index=dates, columns=stocks)            # e_t, known at t
target_resid = resid_realized.shift(-1)                               # y_t = e_{t+1}
resid_vol = resid_realized.rolling(52, min_periods=26).std()          # sigma_e known at t

orig_target = alpha_estimates.shift(-1)
mom52 = weekly_prices.reindex(weekly_returns.index).pct_change(52, fill_method=None)
chk = {'corr(orig target_t, alpha_t)  [both known at t]': EV.weekly_ic(orig_target, alpha_estimates, universe),
       'corr(orig target_t, mom_52w_t)': EV.weekly_ic(orig_target, mom52, universe),
       'corr(orig target_t, next-week residual y_t)': EV.weekly_ic(orig_target, target_resid, universe)}
display(pd.DataFrame({k: [v.mean(), (v > 0).mean()] for k, v in chk.items()},
                     index=['mean weekly rank corr', 'share of weeks > 0']).T.style.format('{:.3f}'))
''')

# =============================================================================== Part 3
md(r'''
## Part 3: Technical Features Engineering
''')
code(O(16))
code(O(17))
code(O(18))
code(O(19))

md(r'''
### [new] Factor pool

The 21 baseline features are kept unchanged. On top of them, **284 candidate factors** were extracted from quantitative research reports and the academic literature (including the 101 formulaic alphas of Kakushadze, 2016): every factor that can be computed from daily OHLCV, dividends, the Fama-French factors and the sector / industry / location fields. The table below counts them by category; the code is in `factors.py`. Turnover is proxied by relative volume $V/\overline{V}_{252}$ and VWAP by the typical price $(H+L+C)/3$.

**Point-in-time handling of splits**: `adj_close` is adjusted with *future* split factors. A past price level therefore reveals whether a stock later split, which usually follows a large price run-up. That is look-ahead. Each factor family is tested automatically: its inputs are rescaled by a random per-stock constant and its outputs are compared.
- **Scale-free families** (ratios, returns, correlations) give unchanged outputs and are computed on split-adjusted data.
- **Level-dependent families** (98 outputs, mostly Alpha101) are computed on **as-traded prices and share volumes**. Values whose look-back window contains a split are masked.
''')
code(r'''
t0 = time.time()
FL.prepare_panel(DATA_DIR, CACHE)                       # daily wide arrays (cached)
pool = FL.compute_factor_pool(CACHE, n_jobs=CONFIG.n_jobs)   # ~2 min on 12-16 processes, then cached
print(f"Factor pool: {len(pool.names)} factors from {pool.meta.family.nunique()} families "
      f"in {time.time() - t0:.0f}s (cached at {CACHE / 'factor_pool.npz'})")
summary = (pool.meta.groupby('category')
           .agg(factors=('name', 'size'), families=('family', 'nunique'), level_dependent=('scale_dependent', 'sum'))
           .sort_values('factors', ascending=False))
summary.loc['Total'] = summary.sum()
display(summary)
display(pool.meta.sample(6, random_state=1)[['name', 'category', 'formula', 'scale_dependent']])
''')

md(r'''
### [new] Feature selection: one de-correlated set chosen on the burn-in period only

**Normalisation.** Each week, every factor is replaced by its cross-sectional rank inside the universe, mapped to a standard-normal quantile (*rank-gauss*); missing values are set to 0, the cross-sectional median. The ~300 candidates come in incompatible units and many are heavy-tailed (dollar volume, ILLIQ, volume ratios). Ranking removes units and outliers in the same spirit as Gu, Kelly & Xiu (2020), who map ranks to [-1, 1]. Tree models are invariant to this monotone transform, while linear models and networks train more stably on it. The inputs are cross-sectionally relative, which is exactly what a cross-sectional ranking target needs. Mean imputation of this kind performs well empirically (Chen & McCoy, 2024).

**Selection rule**, run once on 2001-01 to 2005-12, *before the first out-of-sample date*. Correlations $\rho$ are time averages of the weekly cross-sectional Spearman correlations inside the universe.
1. **The 21 baseline features are always kept.**
2. **Baseline-redundancy filter.** Any candidate with $|\rho| \ge 0.7$ against *any* of the 21 baseline features is dropped outright: it re-measures something the baseline already has (for example a 5-day return next to the baseline 1-week reversal).
3. **Greedy |ICIR| selection** among the remaining candidates, in descending |ICIR|, where IC is the weekly Spearman correlation with the next-week residual return. A candidate is accepted only if all three hold:
   - its mean IC has the same sign in 2001–03 and 2004–05 (a stability filter against the multiple-testing problem of screening ~300 factors);
   - |ICIR| ≥ 0.05;
   - its |ρ| with every feature selected so far is below 0.7.
4. Selection stops at 60 features.

**Why one fixed selection instead of re-selecting before every retrain?** The burn-in period precedes every out-of-sample date, so the rule uses no future information. It also gives the network a fixed input dimension. Re-selecting every 4 weeks on noisy one-week ICs would make the feature set jump around. Such churn is a source of variance, not information.
''')
code(r'''
# candidate cube: 21 baseline features (raw values) + factor pool, aligned to the weekly grid
base_names = list(tech_features.keys())
wk = weekly_returns.index
pool_cube = np.stack([pool.frame(n).reindex(index=wk, columns=stocks).values for n in pool.names])
base_cube = np.stack([tech_features[n].reindex(index=wk, columns=stocks).values for n in base_names])
cand_names = base_names + pool.names
cand_cube = np.concatenate([base_cube, pool_cube]).astype(np.float32)
cat_of = {**{n: 'Baseline 21' for n in base_names}, **dict(zip(pool.meta.name, pool.meta.category))}
formula_of = {**{n: 'baseline feature' for n in base_names}, **dict(zip(pool.meta.name, pool.meta.formula))}
print(f"Candidates: {len(cand_names)} (21 baseline + {len(cand_names) - len(base_names)} pool factors), cube {cand_cube.shape}")

burn = (wk >= CONFIG.burnin_start) & (wk <= CONFIG.burnin_end)
t0 = time.time()
selection = FL.greedy_select(cand_cube[:, burn], cand_names, target_resid.values[burn], universe.values[burn],
                             wk[burn], forced=base_names, max_corr=CONFIG.max_corr,
                             min_icir=CONFIG.min_icir, max_features=CONFIG.max_features)
sel_names = selection.selected
st = selection.stats.assign(category=lambda d: d.index.map(cat_of), formula=lambda d: d.index.map(formula_of))
print(f"Selection on {burn.sum()} burn-in weeks took {time.time() - t0:.0f}s: "
      f"{len(sel_names)} features = 21 baseline + {len(selection.added)} added; "
      f"{selection.params['n_redundant_baseline']} candidates dropped as redundant with the baseline")

# decision of every candidate, grouped
outcome = st.decision.str.replace(r'^redundant with baseline.*', 'redundant with baseline (|rho| >= 0.7)', regex=True) \
                     .str.replace(r'^\|rho\|=.*', 'redundant with an added feature (|rho| >= 0.7)', regex=True)
by_cat = pd.crosstab(st.category, outcome)
by_cat.insert(0, 'candidates', by_cat.sum(1))
by_cat = by_cat.sort_values('candidates', ascending=False)
by_cat.loc['Total'] = by_cat.sum()
display(by_cat)
# sensitivity: how many features survive at other correlation thresholds, with and without the 60 cap
sens = {}
for thr in [0.5, 0.6, 0.7, 0.8, 0.9]:
    for cap in [60, None]:
        s_ = FL.select_from_stats(selection.stats, selection.corr, base_names, thr, CONFIG.min_icir, cap)
        sens[(thr, f'cap {cap}' if cap else 'no cap')] = {'selected': len(s_.selected), 'added': len(s_.added),
                                                          'redundant with baseline': s_.params['n_redundant_baseline']}
print(f"Selection sensitivity (this run: |rho| < {CONFIG.max_corr}, "
      f"{'no cap' if CONFIG.max_features is None else f'cap {CONFIG.max_features}'}):")
display(pd.DataFrame(sens).T.rename_axis(['|rho| threshold', 'cap']))
display(st.loc[selection.added, ['category', 'ic_mean', 'icir', 't_stat', 'ic_h1', 'ic_h2', 'max_abs_rho_selected', 'formula']]
        .sort_values('icir', key=np.abs, ascending=False).style.format(
            {'ic_mean': '{:+.4f}', 'icir': '{:+.3f}', 't_stat': '{:+.2f}', 'ic_h1': '{:+.4f}', 'ic_h2': '{:+.4f}',
             'max_abs_rho_selected': '{:.2f}'}))
''')
code(r'''
cats = ['Baseline 21', 'Momentum / reversal', 'Volatility / tail / beta', 'Volume / liquidity', 'Candlestick / intraday',
        'Technical indicators', 'Alpha101', 'Relations / networks']
cat_colors = EV.colors_for(cats)
OTHER = 'Other (extremes, formulaic)'
cat_colors[OTHER] = EV.NEUTRAL                     # the two smallest groups share one grey legend entry
st['category'] = st['category'].replace({'Extremes / price position': OTHER, 'Formulaic price-volume': OTHER})
fig = EV.ic_scatter_hist(st, 'Burn-in IC statistics of all candidates (2001–2005)'); EV.save(fig, 'feature_ic_stats'); plt.show()
fig = EV.icir_bars(st.loc[sel_names], cat_colors, 'Selected features ranked by |ICIR| (burn-in)'); EV.save(fig, 'feature_icir_selected'); plt.show()
''')
code(r'''
full_order = FL.cluster_order(selection.corr)
fig = EV.corr_heatmap(selection.corr.loc[full_order, full_order],
                      f'All {len(cand_names)} candidates: mean cross-sectional ρ (clustered)', figsize=(11, 9.5), labels=False)
EV.save(fig, 'corr_all'); plt.show()
sel_order = FL.cluster_order(selection.corr.loc[sel_names, sel_names])
fig = EV.corr_heatmap(selection.corr.loc[sel_order, sel_order], f'Selected {len(sel_names)} features: mean cross-sectional ρ')
EV.save(fig, 'corr_selected'); plt.show()
off = selection.corr.loc[sel_names, sel_names].values[np.triu_indices(len(sel_names), 1)]
print(f"Selected set: median |rho| {np.median(np.abs(off)):.2f}, max |rho| {np.abs(off).max():.2f} "
      f"(the max can exceed {CONFIG.max_corr} only among the 21 forced baseline features)")
alpha_sel = [n for n in selection.added if cat_of[n] == 'Alpha101']
print(f"Alpha101: {sum(cat_of[n] == 'Alpha101' for n in cand_names)} candidates -> {len(alpha_sel)} selected {alpha_sel}")
''')
md(open(os.path.join(SRC, 'report_feature.md'), encoding='utf-8').read())

# =============================================================================== Part 4
md(r'''
## Part 4: ML Alpha Prediction

**[modified]** The original data-preparation helpers (`prepare_ml_data`, `prepare_prediction_data`) are replaced by the shared walk-forward in `models.py`, which builds the training and prediction rows of every model, ML and DL, from the same weekly arrays and schedule. The original `MLAlphaPredictor` (ElasticNetCV + RandomForest + XGBoost) is kept with its original hyperparameters for `ML_baseline` and `ML`; only the RandomForest bootstrap size and the XGBoost device are set at run time (see Part 4b, Training).
''')
code(O(22))

md(r'''
## Part 4b [new]: Deep-learning alpha model

### Is the reference cross-sectional model reasonable? A review from first principles
`reference/cross_sectional_model.py` is a per-stock residual MLP (width 256, 3 blocks) with a feature gate and a BatchNorm computed over the stocks of each date. Reviewed from the way it works:

1. **It is not one of the required DL families.** Stocks interact only through BatchNorm statistics, so it is neither a GNN, a Transformer nor a temporal model. It is the right *tabular baseline* inside a deep model, not the deep model itself.
2. **Per-date BatchNorm behaves differently in training and inference.**
   - In training, the per-date statistics standardise hidden units across stocks, which suits a cross-sectional target.
   - In evaluation, BN switches to running averages pooled over dates, so the network sees differently scaled hidden units at inference.
   - The per-date Python loop is also slow.
   - **Fix:** a masked *cross-sectional* normalisation (CSNorm) that uses the same per-date statistics in training and inference and is vectorised.
3. **LayerNorm is not a valid alternative at the input.** It normalises across *different factors of the same stock*, which mixes units and erases information such as "this stock is extreme on every factor". It is fine on homogeneous hidden units.
4. **Capacity.** With 256×3 residual blocks and only a few hundred independent weekly cross-sections of noisy residual returns, the model is heavily over-parameterised. Width is reduced to 64 and the residual blocks to a two-layer MLP; the final model has about 20k parameters.
5. **The gate.** It is conditioned only on the stock's own features, so it is just another multiplicative interaction. What matters economically is that factor premia change with the *market regime*, which MASTER (Li et al., AAAI'24) exploits. **Fix:** the gate is driven by the market state.
6. **WPCC fits a long-only book.** Its weights depend on prediction ranks, so the top of the book counts most. Because it is invariant to the scale of the predictions, the score carries **no return units**. Feeding it, or any z-score, directly to a mean-variance optimiser is a units error that Part 6 corrects.

### Architecture (frozen)
For each date $t$ and each universe stock $i$ (padded to $A=100$):

```
x_i (60 rank-gauss factors) ──► market gate x ⊙ 2σ(W m_t) ──► MLP 60→64→64 ─┐
s_i (26 weeks × [residual ret, ret, Δlog $vol], ranked) ──► GRU (hidden 32) ──┴► fuse ► CSNorm ► head ► CSNorm ► score_i
m_t = [market return 4w / 12w, market vol 12w, cross-sectional dispersion, mean pairwise correlation]
```
About 20k parameters, 10 seeds averaged.

- **Market gate (MASTER, Li et al. 2024).** Factor premia change with the regime, so the market state $m_t$ rescales each factor. The gate starts as the identity ($W=0$) and has its own learning rate (1e-2), because at the global rate it would not move in ~70 optimiser steps. Removing it costs ΔIC −0.006 ($t=-2.9$), the largest single effect in the ablation.
- **Temporal encoder.** The GRU reads *raw* weekly sequences, as in Alpha360/HIST. The engineered factors are already rolling summaries, so feeding them through a GRU would mostly repeat information. Its contribution is small (ΔIC −0.002, $t=-1.2$). Temporal attention over the **factor history** (`DL_tfeat`, below; two further variants in the experiment log) fits the training windows better and scores lower out of sample (ΔIC −0.004, $t=-2.2$, negative in every sub-period). The factors are already rolling statistics, so their recent history adds little, and ~470 weekly cross-sections per window do not support the extra capacity.
- **No relation layer.** A relational attention layer with learnable finance priors (same sector / industry / state, 52-week residual correlation) was the original design: with all biases 0 it is a cross-sectional Transformer, with large biases a graph-attention network. Across six variants (free attention, hard-graph GAT, one channel per relation, slow-only propagation, low-rank bottleneck) none beat the model without it, and two were significantly worse. `DL_relation` adds it back as an ablation. The same relations remain available to every model as hand-crafted features (INDUCORR, GEOGCORR, sector momentum).
- **Loss.** A single **WPCC**, per date and then averaged over dates:
  - head weights $w_r = 0.5^{r/(n-1)}$ by descending predicted rank;
  - the weighted Pearson correlation $\rho_w=\frac{\sum w(p-\bar p_w)(y-\bar y_w)}{\sqrt{\sum w(p-\bar p_w)^2\sum w(y-\bar y_w)^2}}$, with weighted means in both covariance and variances, so it is a proper correlation in [-1, 1];
  - loss $=-\overline{\rho_w}$.
  - The original docx formula centred the variances on the unweighted mean. All variants are archived in `reference/loss_functions.ipynb`.

### Training
- **Window.** Each retrain uses a rolling **520-week (10-year)** window: training weeks, a 1-week embargo and the last 52 weeks for validation. The data start in 2001, so the window grows from 260 weeks at the first retrain (2006-01) until it reaches 520 weeks in 2011, then rolls. Ten years keeps the model adaptive to regime change while giving it 2–4× more cross-sections than a 5-year window.
- **Two-stage fit at every retrain.**
  1. Train on the training weeks with early stopping on the validation rank IC (patience 5, at most 30 epochs). This gives the validation IC and the best epoch count of each seed.
  2. **Refit** from the same initial weights on the full window (training + embargo + validation weeks), for each seed's best epoch count. The most recent year of data therefore also enters the model that scores the next four weeks.
- **Cold start.** Every retrain starts from fresh weights. Continuing from the previous retrain's weights (warm start) over-fitted badly in the first run: consecutive windows overlap by more than 98%, so the network kept re-fitting the same cross-sections (train IC 0.64 vs. validation IC 0.025). (Search-phase result; not part of the final grid.)
- **Optimisation.** AdamW (lr 4e-4, weight decay 1e-4), dropout 0.1, gradient-norm clipping at 1.0, 32 dates per batch.
- **Ensembling.** Retraining happens every 4 weeks, and the scores of **10 seeds** are averaged (seed-to-seed noise in the OOS IC is ≈0.001). The seeds are trained *in one batched pass*: their parameters are stacked on a leading axis, each seed keeps its own data order, optimiser state, gradient clipping and early stopping, and `_self_test` checks that each copy reproduces a separately built model exactly. This makes the ensemble about 3× cheaper than training the seeds one after another.
- **Batch size.** Memory is not the constraint (≈0.7 GB of VRAM per configuration). The real constraint is the number of independent cross-sections per window, a few hundred, so 32 dates per batch already gives 8–15 updates per epoch.
- **Uses of the validation score.**
  - early stopping and the epoch count of the refit;
  - the forecast IC in the Grinold conversion;
  - the over-fitting diagnostic that compares train, validation and out-of-sample IC.
- **ML gets the same protocol**: the same window and split, a fit on the training weeks for the validation IC, then a refit on the full window. To keep the 10-year windows affordable, XGBoost runs on the GPU and each RandomForest tree is grown on a 25,000-row bootstrap sample.
''')
code(r'''
# ---- model tensors: universe slots, features (rank-gauss in universe), sequences, relations, market state
t0 = time.time()
K = len(sel_names)
sel_idx = [cand_names.index(n) for n in sel_names]
U = universe.values
X_std = FL.rank_gauss(cand_cube[sel_idx], U[None, :, :])                 # [K, W, N]
X_std = np.transpose(X_std, (1, 2, 0))                                    # [W, N, K]
X_std[~U] = 0.0
seq_panels = {'resid': resid_realized.values, 'ret': weekly_returns.values,
              'dlogdv': np.log(dv_weekly.where(dv_weekly > 0)).diff().values}
meta_idx = metadata_df.set_index('ticker').reindex(stocks)
mkt_weekly = (ff_weekly['Mkt-RF'] + ff_weekly['RF']).reindex(wk).values
arrays = MD.build_model_arrays(X_std, seq_panels, target_resid.values, U, resid_realized.values, mkt_weekly,
                               meta_idx['sector'].fillna('Unknown').values, meta_idx['industry'].fillna('Unknown').values,
                               meta_idx['location'].fillna('Unknown').str.split(';').str[0].values,
                               feat_hist=8,                       # last 8 weekly factor snapshots (DL_tfeat)
                               # labels of the multi-horizon heads (DL_mh): residual of week t+1+h, h = 0..3
                               target_mh=np.stack([target_resid.shift(-h).values for h in range(4)], -1))
ARRAYS = RESULTS / 'model_arrays.npz'
np.savez(ARRAYS, **arrays)
print(f"Model tensors built in {time.time() - t0:.0f}s -> {ARRAYS} ({ARRAYS.stat().st_size / 2**20:.0f} MB)")
display(pd.DataFrame({k: [str(v.shape), str(v.dtype)] for k, v in arrays.items()}, index=['shape', 'dtype']))

# ---- sanity checks: WPCC matches the reference implementation; padding never leaks; schedule has no look-ahead
from reference.cross_sectional_model import WPCCLoss, CrossSectionalModel
p_, y_ = torch.randn(8, 100, dtype=torch.float64), torch.randn(8, 100, dtype=torch.float64)
m_ = torch.rand(8, 100) > 0.2
assert abs(MD.wpcc_loss(p_, y_, m_).item() - WPCCLoss(mode='weighted')(p_, y_, m_).item()) < 1e-6
MD._self_test(DEVICE)
sched = MD.Schedule(weeks=wk, oos_start=CONFIG.backtest_start, retrain_every=CONFIG.retrain_every,
                    lookback=CONFIG.training_lookback_weeks, val_weeks=CONFIG.val_weeks, refit=CONFIG.refit)
for t in sched.retrain_pos:
    tr, va = sched.split(t)
    assert tr.max() < va.min() - 1 and va.max() == t - 1          # embargo + labels strictly before t
    assert sched.full(t).max() == t - 1                            # the refit also stops at t-1
print(f"Schedule: {len(sched.oos_pos)} out-of-sample weeks ({wk[sched.oos_pos[0]].date()} -> {wk[sched.oos_pos[-1]].date()}), "
      f"{len(sched.retrain_pos)} retrains; every training label week < decision week ✓")
net = MD.AlphaNet(MD.ModelConfig(n_features=K))
print(f"Frozen DL model: {net.n_params():,} parameters "
      f"(vs ~{sum(p.numel() for p in CrossSectionalModel(K).parameters()):,} for the reference model)")
''')

md(r'''
### [new] Experiment matrix
Only the comparisons that answer a question are trained. The ablations remove exactly one component from the frozen model; the alternatives are the most informative of the ~40 logged experiments that did **not** improve on it (one representative per idea; the rest are documented in `docs/EXPERIMENT_LOG.md`).

| Config | What it is | Question it answers |
|---|---|---|
| `ML_baseline` | The original pipeline on the top-100 universe: 21 z-scored features, the **original target**, 104-week window, weekly refit | Reference |
| `ML` | The same ML ensemble on the **selected features and the residual target**, same window, split and refit as DL | Fair ML comparison; value of the new features and target |
| `DL_full` | Frozen model (gate + MLP + GRU, WPCC), 10 seeds | Main model |
| **Ablations** | | |
| `DL_no_gate` | Without the market gate | Value of market-state conditioning |
| `DL_no_gru` | Without the sequence encoder | Value of the temporal encoder |
| `DL_mse` | MSE on the z-scored target instead of WPCC | Value of the ranking loss |
| `DL_base21` | Main model on the 21 baseline features only | Value of the expanded factor pool for DL |
| **Alternatives that did not help** | | |
| `DL_relation` | + relational attention across the stocks of a date, with learnable biases for same sector / industry / state and the 52-week residual correlation (the original design; five other relation variants in the log) | Does cross-stock message passing help? |
| `DL_tfeat` | Feature MLP replaced by a Transformer layer over the last 8 weekly snapshots of the 60 factors (MASTER-style temporal attention) | Does the recent history of the factors add information? |
| `DL_port` | Loss = 0.5·WPCC + 0.5·active return of a differentiable long-only capped portfolio layer (Lee et al. 2025) | Does training through the portfolio decision help (decision-focused learning)? |
| `DL_mh` | Four heads for the residual returns of weeks t+1…t+4, loss weights ½, ⅙, ⅙, ⅙ (head 1 is the score) | Does a longer-horizon target make the edge persistent, and do direct longer-horizon forecasts help the multi-period optimiser? |
| **No training** | | |
| `Ensemble` | Rank-average of `ML` and `DL_full` | Is DL complementary to ML? |
| `DL_full_zmu` | `DL_full` scores passed to the optimiser as raw z-scores | Effect of the Grinold conversion |

All DL rows use the same 10 seeds and protocol; the decision rule for a component is a paired Newey-West *t* > 2 on the weekly rank IC with the same sign in at least 2 of 3 sub-periods.

**Execution.** The ML configurations run as one task per retrain on 5 CPU processes with 2 threads each, submitted a few at a time to bound memory. At the same time, the DL configurations train on the GPU, two processes at a time. With the 10 seeds batched, a single process already keeps the GPU busy, so more concurrent processes would not add throughput on Windows (they are time-sliced, not run in parallel). Every finished configuration is cached and skipped on re-runs.
''')
code(r'''
# ---- ML jobs ------------------------------------------------------------------------------------
base_cube_z = np.stack([tech_features_zscore[n].reindex(index=wk, columns=stocks).values for n in base_names], -1)
sched_base = MD.Schedule(weeks=wk, oos_start=CONFIG.backtest_start, retrain_every=1 if not SMOKE_TEST else 4,
                         lookback=CONFIG.baseline_lookback_weeks)
y_z_panel = FL.cs_zscore(target_resid.values, U)
ml_jobs = {
    'ML_baseline': dict(factory=MLAlphaPredictor, feat=base_cube_z, target=target_alpha_zscore.reindex(index=wk, columns=stocks).values,
                        universe=U, use_val=False, sched=sched_base),
    'ML': dict(factory=MLAlphaPredictor, feat=X_std, target=y_z_panel, universe=U, use_val=True, sched=sched,
               ml_kw=dict(xgb_device=DEVICE if DEVICE == 'cuda' else None,     # same model, GPU histogram trees
                          rf_max_samples=25_000)),                              # bootstrap size per RF tree
}
# ---- DL jobs ------------------------------------------------------------------------------------
train_kw = dict() if not SMOKE_TEST else dict(max_epochs=3, patience=2, seeds=(0,))
dl_jobs = [dict(name='DL_full', model={}, train=train_kw),
           # ablations: one component removed
           dict(name='DL_no_gate', model={'use_gate': False}, train=train_kw),
           dict(name='DL_no_gru', model={'use_gru': False}, train=train_kw),
           dict(name='DL_mse', model={}, train={**train_kw, 'loss': 'mse'}),
           dict(name='DL_base21', model={}, train=train_kw, features=[sel_names.index(n) for n in base_names]),
           # alternatives that did not help (designs fixed a priori, docs/EXPERIMENT_LOG.md)
           dict(name='DL_relation', model={'use_relation': True}, train=train_kw),
           dict(name='DL_tfeat', model={'feat_seq': 8}, train=train_kw),
           # decision-focused loss: 0.5 * WPCC + 0.5 * active return of a differentiable long-only 5%-capped portfolio
           dict(name='DL_port', model={}, train={**train_kw, 'port_weight': 0.5}),
           # multi-horizon heads for weeks t+1..t+4, loss weights 1/2, 1/6, 1/6, 1/6; score = head 1
           dict(name='DL_mh', model={'n_out': 4}, train={**train_kw, 'mh_weights': (0.5, 1 / 6, 1 / 6, 1 / 6)})]
if SMOKE_TEST:
    dl_jobs = dl_jobs[:2]
if DL_ONLY:
    dl_jobs = [c for c in dl_jobs if c['name'] in DL_ONLY]

elapsed = MD.run_models(ml_jobs, dl_jobs, str(ARRAYS), sched, str(RESULTS), N=len(stocks),
                        n_ml_workers=CONFIG.n_ml_workers, ml_threads=2, n_dl_workers=CONFIG.n_dl_workers)
print(f"All models finished in {elapsed / 60:.1f} min (cached in {RESULTS})")
''')
code(r'''
MODEL_NAMES = list(ml_jobs) + [c['name'] for c in dl_jobs]
res = MD.load_results(RESULTS, MODEL_NAMES, stocks)
# restrict scores to the universe; the faithful baseline also drops stocks with any missing feature (as originally)
any_nan_base = ~np.isfinite(base_cube_z).all(-1)
for n, r in res.items():
    sc = r['scores'].where(universe)
    if n == 'ML_baseline':
        sc = sc.mask(pd.DataFrame(any_nan_base, index=wk, columns=stocks))
    r['scores'] = sc
oos_weeks = wk[sched.oos_pos]
ics = {n: EV.weekly_ic(r['scores'], target_resid, universe, oos_weeks) for n, r in res.items()}
# out-of-sample IC per retrain block (the 4 weeks scored by each retrain)
for n, r in res.items():
    lg = r['log']
    blk = pd.Series(np.searchsorted(lg['retrain_week'].values, wk.get_indexer(ics[n].index), side='right') - 1, index=ics[n].index)
    lg['oos_ic'] = ics[n].groupby(blk.values).mean().reindex(range(len(lg))).values

rows = {}
for n, r in res.items():
    lg = r['log']
    rows[n] = {'retrains': len(lg), 'train IC': lg.get('train_ic', pd.Series(dtype=float)).mean(),
               'val IC': lg['val_ic'].mean(), 'OOS IC': ics[n].mean(),
               'best epoch (median)': lg['best_epoch'].median() if 'best_epoch' in lg else np.nan,
               'early-stop share': lg['early_stopped'].mean() if 'early_stopped' in lg else np.nan,
               'minutes': lg['seconds'].sum() / 60 if 'seconds' in lg else np.nan,
               'peak VRAM (MB)': lg['peak_vram_mb'].max() if 'peak_vram_mb' in lg else np.nan,
               'params': lg['n_params'].iloc[0] if 'n_params' in lg else np.nan}
train_summary = pd.DataFrame(rows).T
display(train_summary.style.format({'train IC': '{:+.4f}', 'val IC': '{:+.4f}', 'OOS IC': '{:+.4f}',
                                    'best epoch (median)': '{:.1f}', 'early-stop share': '{:.0%}', 'minutes': '{:.1f}',
                                    'peak VRAM (MB)': '{:.0f}', 'params': '{:,.0f}', 'retrains': '{:.0f}'}, na_rep='–'))
''')
code(r'''
# fixed colour per model (never re-assigned): 8 categorical slots, the other variants in grey
model_colors = EV.colors_for(['ML_baseline', 'ML', 'DL_full', 'Ensemble', 'DL_relation', 'DL_no_gate', 'DL_no_gru', 'DL_mse'])
model_colors.update({n: EV.NEUTRAL for n in ['DL_base21', 'DL_full_zmu', 'DL_port', 'DL_tfeat', 'DL_mh']})
fig = EV.retrain_diagnostics({n: res[n]['log'] for n in ['ML', 'DL_full'] if n in res}, model_colors)
EV.save(fig, 'retrain_ic'); plt.show()
gap = train_summary[['train IC', 'val IC', 'OOS IC']].rename(columns={'train IC': 'train_ic', 'val IC': 'val_ic', 'OOS IC': 'oos_ic'})
fig = EV.overfit_gap(gap.loc[[n for n in gap.index if n != 'ML_baseline']], model_colors); EV.save(fig, 'overfit_gap'); plt.show()
''')

# =============================================================================== Part 5
md('## Part 5: Risk Model')
md(r'''
**[modified] Two bug fixes in the risk model.**
1. `risk_models.CovarianceShrinkage(clean)` treats its input as **prices** by default and differences it again. Applied to returns, this produced inf/NaN and the "falling back to manual shrinkage" warning on *every* week of the original run. The fix is `returns_data=True`.
2. PyPortfolioOpt also **annualises with `frequency=252` by default**. On weekly returns that multiplies Σ by 252, while μ and the 15%/√52 volatility target are weekly. The first bug had hidden this one. With it, Target Risk is infeasible every week and every risk-return trade-off is distorted. The fix is `frequency=1`, which keeps every input in weekly units.
''')
code(O(24).replace("risk_models.CovarianceShrinkage(clean).ledoit_wolf()", "risk_models.CovarianceShrinkage(clean, returns_data=True, frequency=1).ledoit_wolf()")
         .replace("risk_models.CovarianceShrinkage(clean).oracle_approximating()", "risk_models.CovarianceShrinkage(clean, returns_data=True, frequency=1).oracle_approximating()")
         .replace("risk_models.exp_cov(clean, span=60)", "risk_models.exp_cov(clean, returns_data=True, span=60, frequency=1)")
         .replace("risk_models.sample_cov(clean)", "risk_models.sample_cov(clean, returns_data=True, frequency=1)"))

# =============================================================================== Part 6
md('## Part 6: Portfolio Optimization')
md(r'''
**Objectives** (all three share the same constraints):
- **Max Sharpe**: $\max_w (w^\top\mu-r_f)/\sqrt{w^\top\Sigma w}$.
- **Target Risk**: $\max_w w^\top\mu$ subject to $\sqrt{52}\,\sigma_p\le 15\%$.
- **Target Return**: $\min_w w^\top\Sigma w$ subject to $52\,w^\top\mu\ge 10\%$.

**Constraints**: $\sum w=1$, $0\le w_i\le 5\%$ (long-only, fully invested), each sector ≤ 25%, and an L2 penalty $\gamma\lVert w\rVert^2$. If fewer than 30 stocks have a signal, the strategy holds cash that week.

**[modified] L2 penalty in weekly units: $\gamma=0.1/52$.** After the risk-model fix (Part 5) Σ is in weekly units, and the original $\gamma=0.1$ became larger than the portfolio variance itself (equal weights: $\gamma\lVert w\rVert^2\approx10^{-3}$ vs $w^\top\Sigma w\approx7\times10^{-4}$), pulling every portfolio towards equal weights. $0.1/52$ is the same strength in annual units. $\gamma=0.1$ is kept as a sensitivity row (Part 8, optimiser settings).

**[new] Transaction costs inside the objective.** The backtest charges 10 bps per unit of turnover, but the original objectives ignore it; the learned signals then turn over 50–90% of the book every week chasing score noise. Each objective therefore carries a linear cost term $\kappa\lVert w-w_{t-1}\rVert_1$ in return units, with $\kappa$ = the one-way cost (10 bps, not tuned):
- Max Sharpe maximises the **net-of-cost** Sharpe ratio, $(w^\top\mu-\kappa\lVert w-w_{t-1}\rVert_1-r_f)/\sqrt{w^\top\Sigma w}$ (same variable transformation as PyPortfolioOpt);
- Target Risk maximises the net expected return under the volatility cap;
- Target Return requires the net expected return to reach the target.

The problems are solved with cvxpy (`portfolio.py`). Because $w_{t-1}$ enters the problem, weeks are solved in sequence and the signal × objective chains run in parallel. With $\kappa=0$ the problems are identical to the original PyPortfolioOpt ones (checked below), so the original class is kept for that check and for the minimum-variance portfolios of Part 9.

**[modified] Units of μ (Grinold–Kahn).** The baseline passes a cross-sectional z-score, of order 1, to the optimiser as if it were a *weekly expected return*, while weekly variances are about 5e-4. Two consequences follow:
- the target-return constraint (10%/52 ≈ 0.0019) is almost always slack, so Target Return collapses to minimum variance;
- Max Sharpe is driven entirely by the score.

Scores are therefore converted to expected weekly returns:
$$\mu_i = r_f + \hat\beta_i^\top\hat\lambda + \mathrm{IC}\cdot\sigma_{e,i}\cdot z_i .$$
- $\hat\beta_i$ are the FF5 betas known at $t$, and $\hat\lambda$ is the trailing 260-week mean factor return.
- $\sigma_{e,i}$ is the 52-week residual volatility, and $z_i$ is the cross-sectionally standardised model score.
- $\mathrm{IC}$ is the model's validation IC from its latest retrain, clipped to [0.005, 0.10].

The same rule applies to every model. `ML_baseline` keeps the original z-score μ so that it stays faithful, and `DL_full_zmu` measures the effect of the conversion.

**[modified] Infeasible or failed problems** fall back to minimum variance and are counted, instead of the week being skipped silently.
''')
code(O(26).replace('''    def __init__(self, config: StrategyConfig, sector_map: Dict[str, str]):
        self.config = config
        self.sector_map = sector_map''', '''    def __init__(self, config: StrategyConfig, sector_map: Dict[str, str]):
        self.config = config
        self.sector_map = sector_map
        self.failures = []          # [new] (objective, message) instead of printing every failure''')
         .replace('print(f"Max Sharpe optimization failed: {e}")', 'self.failures.append(("max_sharpe", str(e)[:80]))')
         .replace('print(f"Target Risk optimization failed: {e}")', 'self.failures.append(("target_risk", str(e)[:80]))')
         .replace('print(f"Target Return optimization failed: {e}")', 'self.failures.append(("target_return", str(e)[:80]))')
         .replace('print(f"Min Variance optimization failed: {e}")', 'self.failures.append(("min_variance", str(e)[:80]))')
         .replace('print(f"Mean-Variance optimization failed: {e}")', 'self.failures.append(("mean_variance", str(e)[:80]))')
         .replace('print(f"Risk Parity optimization failed: {e}")', 'self.failures.append(("risk_parity", str(e)[:80]))')
         .replace('ef.add_objective(L2_reg, gamma=0.1)', 'ef.add_objective(L2_reg, gamma=self.config.l2_gamma)'))
code(r'''
# [new] score -> expected weekly return (Grinold-Kahn), identical rule for every model
lam_hat = ff_weekly.loc[wk, FF_COLS].rolling(260, min_periods=104).mean()          # trailing factor premia (known at t)
beta_next = np.transpose(np.roll(coefs[:, 1:, :], -1, axis=0), (0, 2, 1))          # beta used for week t+1, estimated on <= t
beta_next[-1] = np.nan
rf_w = ff_weekly['RF'].reindex(wk)

def latest_val_ic(log: pd.DataFrame) -> pd.Series:
    s = pd.Series(log['val_ic'].values, index=wk[log['retrain_week'].values])
    return s.reindex(wk).ffill().clip(0.005, 0.10)

def scores_to_mu(scores: pd.DataFrame, ic: Optional[pd.Series], t: pd.Timestamp) -> pd.Series:
    i = wk.get_loc(t)
    s = scores.loc[t].dropna()
    if len(s) < CONFIG.min_stocks:
        return pd.Series(dtype=float)
    z = (s - s.mean()) / s.std()
    if ic is None:                                   # original behaviour: z-score used directly as mu
        return z
    b = pd.DataFrame(beta_next[i], index=stocks, columns=FF_COLS).loc[z.index]
    sys_part = b.values @ lam_hat.iloc[i].values
    mu = rf_w.iloc[i] + sys_part + ic.loc[t] * resid_vol.iloc[i].reindex(z.index).values * z.values
    return pd.Series(mu, index=z.index).dropna()
''')

# =============================================================================== Part 7
md('## Part 7: Backtesting Engine')
md(r'''
**[modified] Transaction-cost bug fix.** The original `compute_transaction_cost` re-indexed the previous weights onto the *new* holdings only, so names that were sold completely incurred no cost. Turnover is now measured on the union of old and new holdings.
''')
code(O(28).replace('''        combined = prev_weights.reindex(new_weights.index, fill_value=0)
        turnover = (new_weights - combined).abs().sum()''', '''        idx = new_weights.index.union(prev_weights.index)          # [modified] include names sold out
        turnover = (new_weights.reindex(idx, fill_value=0) - prev_weights.reindex(idx, fill_value=0)).abs().sum()'''))
md(r'''
**[modified] `run_backtest`.** The original loop trained a model *and* solved three optimisations week by week. Now the scores are fixed in advance and the cost-aware problems of Part 6 are solved as chains: one chain per signal × objective (× optimiser setting), weeks in sequence inside a chain because $w_{t-1}$ enters the problem, chains in parallel. The covariance is Ledoit-Wolf on the trailing 52 weeks of total returns of the universe stocks. Turnover and costs are accumulated exactly as before.

**Main setting:** $\gamma=0.1/52$, $\kappa$ = 10 bps. For the four main signals the run also covers $\gamma\in\{0.1, 0.1/52\}\times\kappa\in\{0, 10\text{ bps}\}$ (sensitivity table in Part 8).
''')
code(r'''
OBJECTIVES = ['max_sharpe', 'target_risk', 'target_return']
MAIN_SET = (CONFIG.l2_gamma, CONFIG.cost_bps / 1e4 if CONFIG.cost_aware else 0.0)
SENS_SETS = [(0.1, 0.0), (0.1, CONFIG.cost_bps / 1e4), (CONFIG.l2_gamma, 0.0)]     # sensitivity, main signals only

def run_backtest(signals: Dict[str, pd.DataFrame], ics: Dict[str, Optional[pd.Series]], weeks, config, sector_map,
                 extra: Optional[Dict[str, list]] = None):
    """Returns ({(signal, objective, gamma, kappa): weekly df}, {same key: min-variance fallbacks})."""
    covs, rfs, mus = {}, {}, {n: {} for n in signals}
    for dt in weeks:
        members = universe.columns[universe.loc[dt]]
        covs[dt] = build_covariance_matrix(weekly_returns.loc[:dt, members].iloc[-52:].dropna(axis=1, thresh=40).fillna(0.0))
        rfs[dt] = float(ff_weekly.loc[dt, 'RF'])
        for n, sig in signals.items():
            mus[n][dt] = scores_to_mu(sig, ics[n], dt)
    common = dict(weeks=list(weeks), covs=covs, rfs=rfs, sector_map=sector_map, max_weight=config.max_weight,
                  sector_cap=config.sector_cap, target_vol=config.target_risk_annual / np.sqrt(52),
                  target_ret=config.target_return_annual / 52, min_stocks=config.min_stocks)
    specs = [dict(key=(n, s, g, k), mus=mus[n], objective=s, gamma=g, kappa=k, **common)
             for n in signals for (g, k) in [MAIN_SET] + list((extra or {}).get(n, [])) for s in OBJECTIVES]
    W, fallbacks = TC.run_chains(specs, n_jobs=config.n_jobs, with_fallbacks=True)
    global bt_weights                                   # weekly weights of every chain (weight diagnostics in Part 8)
    bt_weights = W
    nwr = weekly_returns.shift(-1)
    out = {}
    for key, ws in W.items():
        prev, rows = pd.Series(dtype=float), []
        for dt in weeks:
            w = ws[dt]
            if w.empty:
                rows.append({'date': dt, 'return': 0.0, 'turnover': 0.0, 'cost': 0.0})
                continue
            cost = compute_transaction_cost(prev, w, config.cost_bps)
            rows.append({'date': dt, 'return': compute_portfolio_return(w, nwr.loc[dt], cost),
                         'turnover': cost * 1e4 / config.cost_bps, 'cost': cost})
            prev = w
        df = pd.DataFrame(rows).set_index('date')
        df['equity'] = (1 + df['return']).cumprod()
        out[key] = df
    return out, fallbacks

# consistency check on one week: with kappa = 0 the cvxpy problems reproduce the original PyPortfolioOpt solutions
_dt = oos_weeks[len(oos_weeks) // 2]
_mem = universe.columns[universe.loc[_dt]]
_cov = build_covariance_matrix(weekly_returns.loc[:_dt, _mem].iloc[-52:].dropna(axis=1, thresh=40).fillna(0.0))
_ic = latest_val_ic(res['DL_full']['log']) if 'DL_full' in res else None
_mu = scores_to_mu(res['DL_full']['scores'].where(universe), _ic, _dt)
_mu = _mu.loc[_mu.index.intersection(_cov.index)]
_opt = PortfolioOptimizer(CONFIG, sector_map)
_rf = float(ff_weekly.loc[_dt, 'RF'])
_ref = {'max_sharpe': _opt.optimize_max_sharpe(_mu, _cov, _rf), 'target_risk': _opt.optimize_target_risk(_mu, _cov),
        'target_return': _opt.optimize_target_return(_mu, _cov)}
for s, w_ref in _ref.items():
    w_new, _ = TC.solve_week(_mu, _cov, pd.Series(dtype=float), s, _rf, CONFIG.l2_gamma, 0.0, sector_map, CONFIG.max_weight,
                             CONFIG.sector_cap, CONFIG.target_risk_annual / np.sqrt(52), CONFIG.target_return_annual / 52)
    _d = (w_new.reindex(_mu.index).fillna(0) - w_ref.reindex(_mu.index).fillna(0)).abs().max()
    print(f"  {s:13s} max |w_cvxpy − w_PyPortfolioOpt| = {_d:.1e}  (week {_dt.date()}, kappa = 0)")
''')
code(r'''
# signals: every trained model + rank-average ensemble; mu via Grinold except the faithful baseline / zmu ablation
signals = {n: res[n]['scores'] for n in res}
signal_ic = {n: (None if n == 'ML_baseline' else latest_val_ic(res[n]['log'])) for n in res}
if 'ML' in res and 'DL_full' in res:
    rk = lambda d: d.rank(axis=1, pct=True)
    signals['Ensemble'] = (rk(res['ML']['scores']) + rk(res['DL_full']['scores'])) / 2
    signal_ic['Ensemble'] = (latest_val_ic(res['ML']['log']) + latest_val_ic(res['DL_full']['log'])) / 2
    signals['DL_full_zmu'], signal_ic['DL_full_zmu'] = res['DL_full']['scores'], None
    ics['Ensemble'] = EV.weekly_ic(signals['Ensemble'], target_resid, universe, oos_weeks)
MAIN_SIGNALS = [n for n in ['ML_baseline', 'ML', 'DL_full', 'Ensemble'] if n in signals]

print("=" * 60)
print(f"RUNNING BACKTEST ({oos_weeks[0].date()} to {oos_weeks[-1].date()}, {len(oos_weeks)} weeks, {len(signals)} signals x 3 objectives)")
print(f"Main setting: gamma = {MAIN_SET[0]:.4g}, kappa = {MAIN_SET[1] * 1e4:.0f} bps")
print("=" * 60)
t0 = time.time()
bt_all, opt_fallbacks = run_backtest(signals, signal_ic, oos_weeks, CONFIG, sector_map, extra={n: SENS_SETS for n in MAIN_SIGNALS})
backtest_results = {(n, s): df for (n, s, g, k), df in bt_all.items() if (g, k) == MAIN_SET}
n_fb = sum(v for (n, s, g, k), v in opt_fallbacks.items() if (g, k) == MAIN_SET)
print(f"\nBacktest complete in {time.time() - t0:.0f}s ({len(bt_all)} chains). Optimiser fallbacks to min-variance "
      f"(main setting): {n_fb} of {len(oos_weeks) * len(signals) * 3} problems")
''')
# =============================================================================== Part 8
md('## Part 8: Performance Analysis & Strategy Recommendation')
code(O(32))
code(r'''
# Benchmarks: market (FF Mkt-RF + RF) and the equal-weighted universe
mkt_returns = (ff_weekly['Mkt-RF'] + ff_weekly['RF']).shift(-1).loc[oos_weeks]
ew_returns = weekly_returns.shift(-1).where(universe).loc[oos_weeks].mean(1)
bench = {}
for n, r in {'Market (Benchmark)': mkt_returns, 'Equal-weight universe': ew_returns}.items():
    bench[n] = pd.DataFrame({'return': r, 'equity': (1 + r).cumprod(), 'turnover': 0.0, 'cost': 0.0})
avg_rf_annual = ff_weekly['RF'].loc[oos_weeks].mean() * 52
print(f"Average annual risk-free rate (out of sample): {avg_rf_annual:.2%}")
''')
code(r'''
def perf_table(results, weeks, objective):
    def window(df):                                   # equity re-based inside the evaluation window
        d = df.loc[weeks].copy()
        d['equity'] = (1 + d['return']).cumprod()
        return d
    rows = {}
    for (n, s), df in results.items():
        if s == objective:
            rows[n] = compute_performance_metrics(window(df), rf_annual=avg_rf_annual)
    for n, df in bench.items():
        rows[n] = compute_performance_metrics(window(df), rf_annual=avg_rf_annual)
    return pd.DataFrame(rows).T

FMT = {'CAGR': '{:.2%}', 'Volatility': '{:.2%}', 'Sharpe': '{:.2f}', 'Sortino': '{:.2f}', 'Max Drawdown': '{:.2%}',
       'Calmar': '{:.2f}', 'Win Rate': '{:.1%}', 'Avg Turnover': '{:.2f}', 'Avg Cost (bps)': '{:.1f}'}
sub_weeks = oos_weeks[oos_weeks >= CONFIG.subwindow_start]
performance = {}
for obj in ['max_sharpe', 'target_risk', 'target_return']:
    for label, wks in [('full', oos_weeks), ('2018-11+', sub_weeks)]:
        performance[(obj, label)] = perf_table(backtest_results, wks, obj)
for obj in ['max_sharpe', 'target_risk', 'target_return']:
    print(f"\n{'=' * 70}\nPERFORMANCE — {obj}   (full out-of-sample period {oos_weeks[0].date()} – {oos_weeks[-1].date()})\n{'=' * 70}")
    display(performance[(obj, 'full')].style.format(FMT).highlight_max(subset=['Sharpe', 'Calmar'], color='#cde2fb'))
print(f"\n{'=' * 70}\nSUB-WINDOW 2018-11 – 2020-11 (the baseline's original backtest window), max_sharpe\n{'=' * 70}")
display(performance[('max_sharpe', '2018-11+')].style.format(FMT))
''')
code(r'''
HEAD = 'max_sharpe'
main = ['ML_baseline', 'ML', 'DL_full', 'Ensemble']
rets = {n: backtest_results[(n, HEAD)]['return'] for n in main if (n, HEAD) in backtest_results}
mkt = mkt_returns.rename('Market (Benchmark)')
fig = EV.equity_and_drawdown(rets, model_colors, f'{HEAD} portfolios', benchmark=mkt); EV.save(fig, 'equity_drawdown'); plt.show()
fig = EV.rolling_sharpe(rets, model_colors); EV.save(fig, 'rolling_sharpe'); plt.show()
''')
md(r'''
### [new] Signal quality: out-of-sample rank IC and quintile spreads
Portfolio results mix the signal with the optimiser and its constraints. The rank IC measures the signal alone: the weekly Spearman correlation between scores and the next-week residual return inside the universe. The *t*-statistics use Newey-West standard errors.
''')
code(r'''
ic_tab = EV.ic_table(ics)
display(ic_tab.style.format({'mean_IC': '{:+.4f}', 'IC_std': '{:.4f}', 'ICIR': '{:+.3f}', 'ICIR_annual': '{:+.2f}',
                             't_NW': '{:+.2f}', 'hit_rate': '{:.1%}', 'weeks': '{:.0f}'}))
fig = EV.cumulative_ic({n: ics[n] for n in main if n in ics}, model_colors); EV.save(fig, 'cumulative_ic'); plt.show()
periods = {'2006–2010': ('2006', '2010'), '2011–2015': ('2011', '2015'), '2016–2020': ('2016', '2020')}
ic_period = pd.DataFrame({p: {n: s.loc[a:b].mean() for n, s in ics.items()} for p, (a, b) in periods.items()})
ic_period_t = pd.DataFrame({p: {n: EV.newey_west_t(s.loc[a:b]) for n, s in ics.items()} for p, (a, b) in periods.items()})
print('Mean rank IC by sub-period (Newey-West t in the second table):')
display(ic_period.style.format('{:+.4f}'))
display(ic_period_t.style.format('{:+.2f}'))
qret = pd.DataFrame({n: EV.quantile_spread(signals[n], target_resid, universe, 5, oos_weeks)
                     for n in main if n in signals}).T
display(qret.style.format('{:+.2%}'))
fig = EV.quantile_bars(qret.drop(columns='Q5−Q1').loc[[n for n in main if n in qret.index]], model_colors)
EV.save(fig, 'quintiles'); plt.show()
ic_period.to_csv(RESULTS / 'ic_by_period.csv'); qret.to_csv(RESULTS / 'quintiles.csv')

# main signal-level test: paired difference of weekly rank IC (Newey-West), with the sign in each sub-period
pairs = [('DL_full', 'ML'), ('Ensemble', 'ML'), ('DL_full', 'ML_baseline'), ('ML', 'ML_baseline')]
ic_pairs = {}
for a_, b_ in pairs:
    if a_ in ics and b_ in ics:
        d = (ics[a_] - ics[b_]).dropna()
        ic_pairs[f'{a_} − {b_}'] = {'Δ IC': d.mean(), 'NW t': EV.newey_west_t(d),
                                    **{p: d.loc[a:b].mean() for p, (a, b) in periods.items()}}
ic_pairs = pd.DataFrame(ic_pairs).T
print('Paired rank-IC differences (decision rule: NW t > 2 and the same sign in >= 2 of 3 sub-periods):')
display(ic_pairs.style.format({'Δ IC': '{:+.4f}', 'NW t': '{:+.2f}', **{p: '{:+.4f}' for p in periods}}))
ic_pairs.to_csv(RESULTS / 'ic_pairs.csv')
''')
md(r'''
### [new] Statistical significance of differences
The tests compare weekly excess returns against `ML_baseline`. They report:
- the annualised Sharpe with a circular block-bootstrap 95% CI (8-week blocks, 2,000 resamples);
- the Sharpe difference and its bootstrap CI;
- the Jobson–Korkie test with the Memmel correction;
- the Newey-West *t*-statistic of the weekly return gap.
''')
code(r'''
all_rets = {n: backtest_results[(n, HEAD)]['return'] for n in signals if (n, HEAD) in backtest_results}
sig = EV.significance_table(all_rets, base='ML_baseline', rf=ff_weekly['RF'].shift(-1))
display(sig.style.format({'sharpe': '{:.2f}', 'lo': '{:.2f}', 'hi': '{:.2f}', 'd_sharpe': '{:+.2f}', 'd_lo': '{:+.2f}',
                          'd_hi': '{:+.2f}', 'jk_p': '{:.3f}', 'gap_ann': '{:+.2%}', 'gap_t_NW': '{:+.2f}'}, na_rep='–'))
fig = EV.sharpe_bars(sig.sort_values('sharpe', ascending=False), {n: EV.SERIES[0] for n in sig.index})
EV.save(fig, 'sharpe_ci'); plt.show()
''')
md(r'''
### [new] Ablations and alternatives: which components matter?
`DL_no_gate` … `DL_base21` remove one component from `DL_full`: a negative Δ means the removed component was helping. `DL_relation` … `DL_mh` are the alternatives that did not help (a component counts as better only with NW *t* > 2 and the same sign in at least 2 of 3 sub-periods). Δ is measured relative to `DL_full`.
''')
code(r'''
abl_rows = {}
for n in ['DL_full', 'DL_no_gate', 'DL_no_gru', 'DL_mse', 'DL_base21', 'DL_relation', 'DL_tfeat', 'DL_port', 'DL_mh',
          'DL_full_zmu', 'ML', 'Ensemble']:
    if n not in signals:
        continue
    p = performance[(HEAD, 'full')].loc[n]
    abl_rows[n] = {'OOS IC': ics[n].mean() if n in ics else ics['DL_full'].mean(),
                   'ICIR (ann.)': ic_tab.loc[n, 'ICIR_annual'] if n in ic_tab.index else ic_tab.loc['DL_full', 'ICIR_annual'],
                   'Sharpe': p['Sharpe'], 'CAGR': p['CAGR'], 'Max DD': p['Max Drawdown'], 'Turnover': p['Avg Turnover']}
abl = pd.DataFrame(abl_rows).T
abl['Δ IC vs DL_full'] = abl['OOS IC'] - abl.loc['DL_full', 'OOS IC']
abl['NW t (Δ IC)'] = [EV.newey_west_t((ics[n] - ics['DL_full']).dropna()) if n in ics and n != 'DL_full' else np.nan
                      for n in abl.index]
abl['sub-periods same sign'] = [sum(np.sign((ics[n] - ics['DL_full']).loc[a:b].mean()) == np.sign(abl.loc[n, 'Δ IC vs DL_full'])
                                    for a, b in periods.values()) if n in ics and n != 'DL_full' else np.nan for n in abl.index]
abl['Δ Sharpe vs DL_full'] = abl['Sharpe'] - abl.loc['DL_full', 'Sharpe']
abl['NW t (IC vs ML)'] = [EV.newey_west_t((ics[n] - ics['ML']).dropna()) if n in ics and n != 'ML' else np.nan for n in abl.index]
display(abl.style.format({'OOS IC': '{:+.4f}', 'ICIR (ann.)': '{:+.2f}', 'Sharpe': '{:.2f}', 'CAGR': '{:.2%}', 'Max DD': '{:.1%}',
                          'Turnover': '{:.2f}', 'Δ IC vs DL_full': '{:+.4f}', 'NW t (Δ IC)': '{:+.2f}',
                          'sub-periods same sign': '{:.0f}/3', 'Δ Sharpe vs DL_full': '{:+.2f}', 'NW t (IC vs ML)': '{:+.2f}'}, na_rep='–'))
''')
md(r'''
### [new] Where does the IC edge go? Weights, costs and score deciles
`DL_full` has the higher rank IC, yet its net max-Sharpe is below `ML`'s. The diagnostics below follow the edge from the score to the net return (max-Sharpe, main setting):
1. **Return decomposition.** Gross vs net Sharpe, cost drag, and an FF5 regression of the gross excess return.
2. **Holdings.** Number of names, effective N = 1/Σw², the share of weight at the 5% cap, beta, and how much weight sits in the signal's top quintile.
3. **Persistence.** How many of this week's top-quintile names are still top-quintile next week; persistence drives turnover.
4. **Score deciles.** Next-week residual return by decile. A long-only book can use only the top of the ranking, while the IC also rewards the bottom.
5. **Grinold scale.** The cross-sectional spread of the alpha term IC·σ·z vs the systematic term β′λ̂. A higher forecast IC makes the optimiser bet harder.

''')
code(r'''
import statsmodels.api as sm

def nw_t(x):
    """Newey-West (HAC, 4 lags) t-statistic of the mean of a weekly series; used for all paired tests below."""
    x = pd.Series(x).dropna()
    return sm.OLS(x.values, np.ones(len(x))).fit(cov_type='HAC', cov_kwds={'maxlags': 4}).tvalues[0]

DIAG = [n for n in ['ML_baseline', 'ML', 'DL_full', 'Ensemble'] if n in signals]
rfn = ff_weekly['RF'].shift(-1).loc[oos_weeks]
ffn = ff_weekly[FF_COLS].shift(-1).loc[oos_weeks]
diag = {}
for n in DIAG:
    bt = backtest_results[(n, HEAD)]
    gross = bt['return'] + bt['cost']
    ex = (gross - rfn).dropna()
    fit = sm.OLS(ex.values, sm.add_constant(ffn.loc[ex.index]).values).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    ws = bt_weights[(n, HEAD, *MAIN_SET)]
    hs = []
    for dt in oos_weeks[::2]:
        w = ws[dt]
        if w.empty:
            continue
        i = wk.get_loc(dt)
        pct = signals[n].loc[dt].where(universe.loc[dt]).dropna().rank(pct=True)
        b = pd.DataFrame(beta_next[i], index=stocks, columns=FF_COLS).loc[w.index]
        hs.append([len(w), 1 / (w ** 2).sum(), w[w >= CONFIG.max_weight - 1e-4].sum(), float(w @ b['Mkt-RF']),
                   float(w[pct.reindex(w.index).fillna(0) >= 0.8].sum())])
    hs = np.nanmean(np.array(hs), 0)
    R = signals[n].loc[oos_weeks].where(universe.loc[oos_weeks]).rank(axis=1, pct=True)
    top = R >= 0.8
    keep = (top & top.shift(1)).sum(1) / top.shift(1).sum(1).replace(0, np.nan)
    diag[n] = {'gross Sharpe': (gross - rfn).mean() / (gross - rfn).std() * np.sqrt(52),
               'net Sharpe': (bt['return'] - rfn).mean() / (bt['return'] - rfn).std() * np.sqrt(52),
               'cost %/yr': bt['cost'].mean() * 52, 'turnover/wk': bt['turnover'].mean(),
               'FF5 alpha %/yr': fit.params[0] * 52, 'alpha t': fit.tvalues[0], 'β mkt': fit.params[1],
               'names': hs[0], 'eff. N': hs[1], 'weight at cap': hs[2], 'top-quintile weight': hs[4],
               'top-quintile retention': keep.mean(), 'OOS IC': ics[n].mean() if n in ics else np.nan}
weight_diag = pd.DataFrame(diag).T
display(weight_diag.style.format({'gross Sharpe': '{:.2f}', 'net Sharpe': '{:.2f}', 'cost %/yr': '{:.2%}', 'turnover/wk': '{:.2f}',
                                  'FF5 alpha %/yr': '{:+.2%}', 'alpha t': '{:+.2f}', 'β mkt': '{:.2f}', 'names': '{:.0f}',
                                  'eff. N': '{:.1f}', 'weight at cap': '{:.0%}', 'top-quintile weight': '{:.0%}',
                                  'top-quintile retention': '{:.0%}', 'OOS IC': '{:+.4f}'}))
''')
code(r'''
# next-week residual return by score decile (annualised) and the size of the two parts of mu
dec_rows, g = {}, {}
for n in ['ML', 'DL_full', 'Ensemble']:
    r = []
    for dt in oos_weeks:
        sc = signals[n].loc[dt].where(universe.loc[dt]).dropna()
        y = target_resid.loc[dt].reindex(sc.index)
        ok = y.notna()
        if ok.sum() >= 30:
            r.append(y[ok].groupby(pd.qcut(sc[ok].rank(method='first'), 10, labels=False)).mean())
    dec_rows[n] = pd.concat(r, axis=1).mean(1) * 52
    a_sd, s_sd = [], []
    for dt in oos_weeks[::4]:
        i = wk.get_loc(dt)
        sc = signals[n].loc[dt].where(universe.loc[dt]).dropna()
        z = (sc - sc.mean()) / sc.std()
        b = pd.DataFrame(beta_next[i], index=stocks, columns=FF_COLS).loc[z.index]
        s_sd.append(pd.Series(b.values @ lam_hat.iloc[i].values).std())
        a_sd.append((signal_ic[n].loc[dt] * resid_vol.iloc[i].reindex(z.index) * z).std())
    g[n] = {'forecast IC used': signal_ic[n].loc[oos_weeks].mean(), 'sd alpha term (bp/wk)': np.mean(a_sd) * 1e4,
            'sd β′λ term (bp/wk)': np.nanmean(s_sd) * 1e4}
deciles = pd.DataFrame(dec_rows).T
deciles.columns = [f'D{i + 1}' for i in range(10)]
deciles['D10−D1'] = deciles['D10'] - deciles['D1']
print('Next-week FF5 residual return by score decile (annualised; D10 = highest score)')
display(deciles.style.format('{:+.1%}'))
print('Size of the two parts of mu (cross-sectional standard deviation, average over weeks)')
display(pd.DataFrame(g).T.style.format({'forecast IC used': '{:.3f}', 'sd alpha term (bp/wk)': '{:.1f}', 'sd β′λ term (bp/wk)': '{:.1f}'}))
weight_diag.to_csv(RESULTS / 'weight_diagnostics.csv'); deciles.to_csv(RESULTS / 'score_deciles.csv')
''')
md(r'''
### [new] Long-short implementation
Most of DL's extra ranking power is on the short side, which the long-only mandate cannot use. Same scores and the same Grinold alpha (stock-specific part IC·σ·z only; the systematic part β′λ̂ is neutralised). The design is fixed before looking at results:
- 100% long and 100% short legs, at most 5% per name per leg;
- market-beta neutral (|β′w| ≤ 0.05), sector net exposure within ±10%;
- volatility cap 15% a year (a safety valve);
- maximise the net alpha with the same cost term κ = 10 bps and L2 penalty.

Returns are r_f + w′r − costs. Borrow fees are ignored, which flatters the short leg.
''')
code(r'''
def scores_to_alpha(scores, ic, t):
    s = scores.loc[t].dropna()
    if len(s) < CONFIG.min_stocks:
        return pd.Series(dtype=float)
    z = (s - s.mean()) / s.std()
    if ic is None:
        return z
    return (ic.loc[t] * resid_vol.iloc[wk.get_loc(t)].reindex(z.index) * z).dropna()

LS_SIGNALS = [n for n in ['ML_baseline', 'ML', 'DL_full', 'Ensemble'] if n in signals]
t0 = time.time()
ls_covs, ls_betas, ls_rf = {}, {}, {}
for dt in oos_weeks:
    members = universe.columns[universe.loc[dt]]
    ls_covs[dt] = build_covariance_matrix(weekly_returns.loc[:dt, members].iloc[-52:].dropna(axis=1, thresh=40).fillna(0.0))
    ls_betas[dt] = pd.Series(beta_next[wk.get_loc(dt)][:, 0], index=stocks)
    ls_rf[dt] = float(ff_weekly.loc[dt, 'RF'])
specs = [dict(key=n, weeks=list(oos_weeks), mus={dt: scores_to_alpha(signals[n].where(universe), signal_ic[n], dt) for dt in oos_weeks},
              covs=ls_covs, rfs=ls_rf, objective='long_short', gamma=CONFIG.l2_gamma, kappa=CONFIG.cost_bps / 1e4,
              sector_map=sector_map, max_weight=CONFIG.max_weight, sector_cap=CONFIG.sector_cap,
              target_vol=0.15 / np.sqrt(52), target_ret=0.0, min_stocks=CONFIG.min_stocks, betas=ls_betas) for n in LS_SIGNALS]
ls_w = TC.run_chains(specs, n_jobs=CONFIG.n_jobs)
nwr = weekly_returns.shift(-1)
ls_bt = {}
for n, ws in ls_w.items():
    prev, rows = pd.Series(dtype=float), []
    for dt in oos_weeks:
        w = ws[dt]
        rf_ = float(ff_weekly['RF'].shift(-1).loc[dt])
        if w.empty:
            rows.append({'date': dt, 'return': rf_, 'turnover': 0.0, 'cost': 0.0})
            prev = pd.Series(dtype=float)
            continue
        cost = compute_transaction_cost(prev, w, CONFIG.cost_bps)
        rows.append({'date': dt, 'return': rf_ + float((w * nwr.loc[dt].reindex(w.index).fillna(0.0)).sum()) - cost,
                     'turnover': cost * 1e4 / CONFIG.cost_bps, 'cost': cost})
        prev = w
    d = pd.DataFrame(rows).set_index('date'); d['equity'] = (1 + d['return']).cumprod()
    ls_bt[n] = d
rfn = ff_weekly['RF'].shift(-1).loc[oos_weeks]
ffn = ff_weekly[FF_COLS].shift(-1).loc[oos_weeks]
ls_rows = {}
for n, d in ls_bt.items():
    ex = (d['return'] - rfn).dropna()
    fit = sm.OLS(ex.values, sm.add_constant(ffn.loc[ex.index]).values).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    m_ = compute_performance_metrics(d, rf_annual=avg_rf_annual)
    ls_rows[n] = {'Sharpe': m_['Sharpe'], 'Volatility': m_['Volatility'], 'CAGR': m_['CAGR'], 'Max Drawdown': m_['Max Drawdown'],
                  'turnover/wk': d['turnover'].mean(), 'cost %/yr': d['cost'].mean() * 52,
                  'FF5 alpha %/yr': fit.params[0] * 52, 'alpha t': fit.tvalues[0], 'β mkt': fit.params[1], 'R²': fit.rsquared,
                  'NW t vs ML': nw_t(d['return'] - ls_bt['ML']['return']) if n != 'ML' else np.nan,
                  'NW t vs ML_baseline': nw_t(d['return'] - ls_bt['ML_baseline']['return']) if n != 'ML_baseline' else np.nan}
long_short = pd.DataFrame(ls_rows).T
print(f"Long-short books ({len(ls_bt)} signals, {time.time() - t0:.0f}s), net of 10 bps costs, OOS 2006-2020")
display(long_short.style.format({'Sharpe': '{:.2f}', 'Volatility': '{:.1%}', 'CAGR': '{:.2%}', 'Max Drawdown': '{:.1%}',
                                 'turnover/wk': '{:.2f}', 'cost %/yr': '{:.2%}', 'FF5 alpha %/yr': '{:+.2%}', 'alpha t': '{:+.2f}',
                                 'β mkt': '{:+.2f}', 'R²': '{:.2f}', 'NW t vs ML': '{:+.2f}', 'NW t vs ML_baseline': '{:+.2f}'}, na_rep='–'))
fig = EV.equity_and_drawdown({n: ls_bt[n]['return'] for n in ['ML_baseline', 'ML', 'DL_full', 'Ensemble'] if n in ls_bt},
                             model_colors, 'Long-short books (net)', benchmark=None)
EV.save(fig, 'long_short'); plt.show()
long_short.to_csv(RESULTS / 'long_short.csv')
''')
md(r'''
### [new] IC decay and a multi-period cost model
The single-period optimiser weighs a cost paid now against one week of alpha. How long the alpha lasts matters:
- a persistent signal is worth more trading than one week of alpha suggests;
- a fast-decaying one is worth less, because the position will be traded again next week.

**IC decay.** The IC of the score formed at week t with the residual return of week t+h shows how fast each signal's information decays.

**Multi-period model** (Boyd et al. 2017, model-predictive control), fixed a priori:
- Each week the optimiser plans H = 4 weeks of weights, w₁…w₄, and executes only w₁.
- Forecasts: μ_h = μ − (1 − ρ_h)·α, where α = IC·σ·z is the stock-specific part. The systematic part β′λ̂ persists.
- Decay: ρ_h = IC_h / IC_1, per signal, from the expanding history of realised OOS ICs. IC_h of week t is used only from week t+h on; ρ_h is clipped to [0, 1] and set to 0 until 52 weeks exist.
- Costs and constraints: κ‖w_h − w_{h−1}‖₁ and the single-period constraints at every step.
- Objectives:
  - target-risk and target-return: summed over the four steps;
  - max-Sharpe: a mean-variance problem with the risk aversion implied by the week's single-period max-Sharpe solution, so there is no new parameter.
- With H = 1 the problems reduce to the single-period ones.
''')
code(r'''
# IC decay by horizon
DEC_SIG = [n for n in ['ML_baseline', 'ML', 'DL_full', 'Ensemble'] if n in signals]
HMAX = 6
ic_h = {(n, h): EV.weekly_ic(signals[n], target_resid.shift(-(h - 1)), universe, oos_weeks).reindex(oos_weeks)
        for n in DEC_SIG for h in range(1, HMAX + 1)}
decay = pd.DataFrame({h: {n: ic_h[(n, h)].mean() for n in DEC_SIG} for h in range(1, HMAX + 1)})
decay_t = pd.DataFrame({h: {n: nw_t(ic_h[(n, h)]) for n in DEC_SIG} for h in range(1, HMAX + 1)})
print('Mean weekly rank IC of the score formed at t with the residual return of week t+h (NW t below)')
display(decay.style.format('{:+.4f}')); display(decay_t.style.format('{:+.2f}'))
print('DL_full − ML by horizon: ' + ', '.join(f"h{h} {(ic_h[('DL_full', h)] - ic_h[('ML', h)]).mean():+.4f} "
      f"(t {nw_t(ic_h[('DL_full', h)] - ic_h[('ML', h)]):+.2f})" for h in range(1, HMAX + 1)))
fig, ax = plt.subplots(figsize=(8, 4.5))
for n in DEC_SIG:
    ax.plot(range(1, HMAX + 1), decay.loc[n].values, marker='o', color=model_colors.get(n), label=n)
ax.axhline(0, color='0.6', lw=0.8)
ax.set(title='Signal IC by forecast horizon', xlabel='horizon h (weeks ahead)', ylabel='mean rank IC'); ax.legend(frameon=False)
EV.save(fig, 'ic_decay'); plt.show()
decay.to_csv(RESULTS / 'ic_decay.csv')
''')
code(r'''
# multi-period (MPC) books vs the single-period main setting
MPO_SIG, H_MPO = [n for n in ['ML', 'DL_full', 'Ensemble', 'DL_mh'] if n in signals], 4
t0 = time.time()
rhos, alphas_mpo, mus_mpo = {}, {}, {}
for n in MPO_SIG:
    if (n, 1) not in ic_h:
        for h in range(1, H_MPO + 1):
            ic_h[(n, h)] = EV.weekly_ic(signals[n], target_resid.shift(-(h - 1)), universe, oos_weeks).reindex(oos_weeks)
    base = ic_h[(n, 1)].shift(1).expanding(52).mean()
    R = np.column_stack([np.ones(len(oos_weeks))] + [(ic_h[(n, h)].shift(h).expanding(52).mean() / base).clip(0, 1).fillna(0.0).values
                                                     for h in range(2, H_MPO + 1)])
    rhos[n] = {dt: R[i] for i, dt in enumerate(oos_weeks)}
    alphas_mpo[n] = {dt: scores_to_alpha(signals[n], signal_ic[n], dt) for dt in oos_weeks}
    mus_mpo[n] = {dt: scores_to_mu(signals[n], signal_ic[n], dt) for dt in oos_weeks}
print('Mean decay ratios used (rho_2..rho_4): ' + '; '.join(f"{n} " + ', '.join(f'{v:.2f}' for v in np.mean(list(rhos[n].values()), 0)[1:])
                                                          for n in MPO_SIG))
# E39: DL_mh_heads uses the multi-horizon heads directly. alpha_h = rho_h * IC_val * sigma * z_h, with z_h the score of
# the head for week t+h and rho_h = IC_h / IC_1 of the heads (realised, expanding, IC_h of week t used from t+h on);
# with z_h = z_1 this is exactly the decay model above. Fixed a priori.
if 'DL_mh' in signals and (RESULTS / 'DL_mh_head1.parquet').exists():
    heads = {1: signals['DL_mh']}
    for h in range(2, H_MPO + 1):
        hd = pd.read_parquet(RESULTS / f'DL_mh_head{h - 1}.parquet')
        hd.columns = stocks
        heads[h] = hd.where(universe)
    ich = {h: EV.weekly_ic(heads[h], target_resid.shift(-(h - 1)), universe, oos_weeks).reindex(oos_weeks) for h in heads}
    base = ich[1].shift(1).expanding(52).mean()
    rho_d = pd.DataFrame({h: 1.0 if h == 1 else (ich[h].shift(h).expanding(52).mean() / base).clip(0, 1).fillna(0.0)
                          for h in heads}, index=oos_weeks)
    print('DL_mh heads: mean IC with the residual of week t+h: ' + ', '.join(f'h{h} {ich[h].mean():+.4f}' for h in heads)
          + ' | head-h IC minus head-1 IC at the same horizon: '
          + ', '.join(f"h{h} {(ich[h] - ic_h[('DL_mh', h)]).mean():+.4f} (t {nw_t(ich[h] - ic_h[('DL_mh', h)]):+.2f})" for h in range(2, H_MPO + 1)))
    n = 'DL_mh_heads'
    MPO_SIG.append(n)
    mus_mpo[n], rhos[n] = mus_mpo['DL_mh'], {dt: np.ones(H_MPO) for dt in oos_weeks}
    alphas_mpo[n] = {dt: pd.DataFrame({h - 1: rho_d.loc[dt, h] * scores_to_alpha(heads[h], signal_ic['DL_mh'], dt)
                                       for h in heads}) for dt in oos_weeks}
specs = [dict(key=(n, s), weeks=list(oos_weeks), mus=mus_mpo[n], alphas=alphas_mpo[n], rhos=rhos[n], covs=ls_covs, rfs=ls_rf,
              objective=s, gamma=MAIN_SET[0], kappa=MAIN_SET[1], sector_map=sector_map, max_weight=CONFIG.max_weight,
              sector_cap=CONFIG.sector_cap, target_vol=CONFIG.target_risk_annual / np.sqrt(52),
              target_ret=CONFIG.target_return_annual / 52, min_stocks=CONFIG.min_stocks) for n in MPO_SIG for s in OBJECTIVES]
mpo_w, mpo_fb = TC.run_chains_mpo(specs, n_jobs=CONFIG.n_jobs)
mpo_bt = {}
for key, ws in mpo_w.items():
    prev, rows = pd.Series(dtype=float), []
    for dt in oos_weeks:
        w = ws[dt]
        if w.empty:
            rows.append({'date': dt, 'return': 0.0, 'turnover': 0.0, 'cost': 0.0}); continue
        cost = compute_transaction_cost(prev, w, CONFIG.cost_bps)
        rows.append({'date': dt, 'return': compute_portfolio_return(w, nwr.loc[dt], cost), 'turnover': cost * 1e4 / CONFIG.cost_bps, 'cost': cost})
        prev = w
    mpo_bt[key] = pd.DataFrame(rows).set_index('date')
shp = lambda r: (r - rfn).mean() / (r - rfn).std() * np.sqrt(52)
mrows = {}
for (n, s), d in mpo_bt.items():
    sp = backtest_results[(n.replace('_heads', ''), s)]                    # DL_mh_heads: the single-period DL_mh book
    mrows[(s, n)] = {'single net Sharpe': shp(sp['return']), 'MPC net Sharpe': shp(d['return']),
                     'single gross': shp(sp['return'] + sp['cost']), 'MPC gross': shp(d['return'] + d['cost']),
                     'single turnover': sp['turnover'].mean(), 'MPC turnover': d['turnover'].mean(),
                     'MPC cost %/yr': d['cost'].mean() * 52, 'NW t (MPC − single)': nw_t(d['return'] - sp['return']),
                     'NW t vs ML (MPC)': nw_t(d['return'] - mpo_bt[('ML', s)]['return']) if n != 'ML' else np.nan,
                     'fallbacks': mpo_fb[(n, s)]}
mpo_tab = pd.DataFrame(mrows).T
print(f"Multi-period (H = {H_MPO}) vs single-period books, main setting, OOS 2006-2020 ({time.time() - t0:.0f}s)")
display(mpo_tab.style.format({c: '{:.2f}' for c in mpo_tab.columns if c != 'fallbacks' and 'cost' not in c}
                             | {'MPC cost %/yr': '{:.2%}', 'fallbacks': '{:.0f}'}, na_rep='–'))
mpo_tab.to_csv(RESULTS / 'multi_period.csv')
''')
# =============================================================================== Part 8b: optimiser settings
md(r'''
### [new] Optimiser settings: what the cost term and the L2 units change
Same scores, same constraints; only the optimiser setting differs. $\kappa=0$ is the original objective (PyPortfolioOpt-equivalent), $\gamma=0.1$ the original L2 strength. All returns are net of 10 bps costs. The second table tests (Newey-West, weekly net returns) each learned signal against `ML_baseline` and the main setting against the cost-free objective for the same signal. With 3 objectives × 2 γ the table contains several tests, so single *t*-values near 2 should be read with that in mind.
''')
code(r'''
g_lab = lambda g: 'γ=0.1' if g == 0.1 else 'γ=0.1/52'
k_lab = lambda k: 'κ=0' if k == 0 else f'κ={k * 1e4:.0f}bp'
rows = {}
for (n, s, g, k), df in bt_all.items():
    if n in MAIN_SIGNALS:
        mtr = compute_performance_metrics(df, rf_annual=avg_rf_annual)
        rows[(s, g_lab(g), k_lab(k), n)] = {'Sharpe': mtr['Sharpe'], 'Volatility': mtr['Volatility'], 'CAGR': mtr['CAGR'],
                                            'Avg Turnover': df['turnover'].mean(), 'Cost (bps/yr)': df['cost'].mean() * 52 * 1e4}
opt_settings = pd.DataFrame(rows).T.sort_index()
display(opt_settings['Sharpe'].unstack(-1)[MAIN_SIGNALS].style.format('{:.3f}').set_caption('Net Sharpe'))
display(opt_settings['Avg Turnover'].unstack(-1)[MAIN_SIGNALS].style.format('{:.2f}').set_caption('Average weekly turnover'))
tests = {}
for s in OBJECTIVES:
    for g in [0.1, CONFIG.l2_gamma]:
        k = CONFIG.cost_bps / 1e4
        for n in [x for x in MAIN_SIGNALS if x != 'ML_baseline']:
            tests[(s, g_lab(g), n)] = {
                'vs ML_baseline (κ=10bp)': nw_t(bt_all[(n, s, g, k)]['return'] - bt_all[('ML_baseline', s, g, k)]['return']),
                'κ=10bp vs κ=0': nw_t(bt_all[(n, s, g, k)]['return'] - bt_all[(n, s, g, 0.0)]['return'])}
opt_tests = pd.DataFrame(tests).T
# Holm step-down correction over the whole family of "vs ML_baseline" tests (two-sided normal p-values)
from scipy.stats import norm
p_raw = 2 * norm.sf(opt_tests['vs ML_baseline (κ=10bp)'].abs())
order = np.argsort(p_raw)
p_holm = np.empty_like(p_raw)
p_holm[order] = np.minimum(1.0, np.maximum.accumulate((len(p_raw) - np.arange(len(p_raw))) * p_raw[order]))
opt_tests['Holm p (vs ML_baseline)'] = p_holm
display(opt_tests.style.format({'vs ML_baseline (κ=10bp)': '{:+.2f}', 'κ=10bp vs κ=0': '{:+.2f}', 'Holm p (vs ML_baseline)': '{:.3f}'})
        .set_caption('Newey-West t of weekly net-return differences; Holm-adjusted p over the family'))
opt_settings.to_csv(RESULTS / 'optimiser_settings.csv'); opt_tests.to_csv(RESULTS / 'optimiser_tests.csv')
''')
code(r'''
# Strategy Recommendation  [modified: composite ranking over every signal x objective]
print("=" * 60)
print("STRATEGY RECOMMENDATION")
print("=" * 60)
strategy_metrics = pd.concat({obj: performance[(obj, 'full')].drop(index=list(bench)) for obj in
                              ['max_sharpe', 'target_risk', 'target_return']})
strategy_metrics.index = [f'{a} | {b}' for a, b in strategy_metrics.index]
ranking_df = strategy_metrics[['Sharpe', 'Sortino', 'Calmar', 'Max Drawdown']].copy()
ranking_df['Max Drawdown'] = -ranking_df['Max Drawdown']
ranks = ranking_df.rank(ascending=False)
ranks['Composite Rank'] = ranks.mean(axis=1)
best_overall = ranks['Composite Rank'].idxmin()
display(ranks.sort_values('Composite Rank').head(10))
rec = strategy_metrics.loc[best_overall]
print(f"\nRECOMMENDED: {best_overall.upper()}")
print(f"  CAGR {rec['CAGR']:.2%} | Vol {rec['Volatility']:.2%} | Sharpe {rec['Sharpe']:.2f} | Sortino {rec['Sortino']:.2f} | "
      f"MaxDD {rec['Max Drawdown']:.2%} | Calmar {rec['Calmar']:.2f} | Win {rec['Win Rate']:.1%}")
''')
code(r'''
# Save results
print("\nSaving results...")
pd.concat({f'{o}|{w}': df for (o, w), df in performance.items()}).to_csv(RESULTS / 'strategy_performance_metrics.csv')
pd.DataFrame({f'{n}|{s}': df['equity'] for (n, s), df in backtest_results.items()}).to_csv(RESULTS / 'strategy_equity_curves.csv')
ic_tab.to_csv(RESULTS / 'signal_ic.csv'); sig.to_csv(RESULTS / 'significance.csv'); abl.to_csv(RESULTS / 'ablation.csv')
st.to_csv(RESULTS / 'feature_selection_stats.csv'); train_summary.to_csv(RESULTS / 'training_summary.csv')
print(f"Saved metrics, equity curves, IC, significance, ablation, feature statistics to {RESULTS}/ and figures to figures/")
''')

# =============================================================================== Part 9
md('## Part 9 [new]: Covariance estimation: deep denoisers and a conditional factor model')
md(r'''
The alpha model is frozen (`DL_full`); this part changes only Σ.

**Data.** The baseline estimates Σ from 52 weekly returns of ~100 stocks. With $q=N/T\approx1.9$ the sample covariance is singular (at least 48 zero eigenvalues), and Ledoit-Wolf shrinkage carries the whole estimate. The correlation matrix is therefore estimated from the trailing **252 daily** total returns ($q\approx0.4$). It is combined with daily volatilities and scaled to weekly units, $\Sigma_{week}=5\,DCD$. This assumes daily returns are close to serially uncorrelated, which the out-of-sample bias ratio checks.

**Estimators (all rotation-invariant: they keep the sample eigenvectors $U$ and replace the eigenvalues).** Given $U$, the best eigenvalues under Frobenius and minimum-variance loss are the oracle $d^*_k=u_k^\top C_{future}u_k$, where $C_{future}$ is the realised correlation over the next 63 trading days.

| Model | Eigenvalues |
|---|---|
| `LW_weekly` | baseline: Ledoit-Wolf on 52 weekly returns |
| `LW_daily` | Ledoit-Wolf on 252 daily returns: isolates the gain from the data frequency |
| `NLS_daily` | analytical nonlinear shrinkage (Ledoit & Wolf 2020): the strongest non-DL estimator of the oracle |
| `Det` | Transformer over eigenvalue tokens, trained by MSE to predict the correction $r_k=\log d^*_k-\log d^{NLS}_k$ |
| `E2E_GMV` | **decision-focused**: the same network as `Det`, trained on the realised variance of the closed-form GMV portfolio over the next 21 days (relative to equal weight), not on the oracle (Bongiorno et al. 2025); output layer initialised at zero, i.e. training starts at NLS |
| `Diffusion` | **conditional DDPM** over the same correction, with the same Transformer as the denoiser; x̂₀-clipped ancestral sampling (clip range = training range of the target); point estimate = mean of 32 samples × 3 seeds |

- **Tokens.** Each token is $[\log\lambda_k,\ \log d^{NLS}_k,\ k/N,\ q]$, plus the noisy $r_k$ and a diffusion-time embedding. A padding mask handles a varying $N$.
- **Starting point.** $r=0$ reproduces NLS, so the networks only have to learn a correction on top of random-matrix theory.
- **Training data.** Every week from 2001, random subsets of 80–100 stocks with complete windows (8 draws per week) form the augmented samples.
- **No look-ahead.** The model is retrained at the first OOS week of each year, using only samples whose 63-day target window had ended by then.
- **Fixed settings.** AdamW for 1,500 steps (Det), 3,000 steps (Diffusion) or 200 steps (E2E_GMV); 100 diffusion steps with a cosine schedule. The step budgets were set once on a burn-in check (train ≤ 2004-06, test 2005, oracle MSE: NLS 0.0505, Det 0.0485, Diffusion 0.0459; GMV variance relative to equal weight: NLS 0.577, E2E_GMV 0.567 at 200 steps, 0.571 at 500, 0.609 at 1,500). No other tuning.

**Evaluation.**
1. **Minimum-variance portfolios** (same 5% / sector caps) are the standard test of a covariance estimator, independent of any alpha. The metrics are realised volatility, the bias ratio std($r_t/\hat\sigma_t$) (1 = calibrated) and a HAC *t*-test on the difference of squared returns.
2. **The `DL_full` portfolios of Part 7** (main optimiser setting), with only Σ swapped.

Minimum variance is shown at the main L2 setting ($\gamma=0.1/52$) and without L2 ($\gamma=0$), where Σ alone decides the weights.
''')
code(r'''
COV_PATH = RESULTS / 'cov_denoise.pkl'
LEARNED = {'Det': 'det', 'Diffusion': 'diffusion', 'E2E_GMV': 'gmv'}
# step budgets fixed on the burn-in check (train <= 2004-06, test 2005): Det 1500, Diffusion 3000, E2E_GMV 200
STEPS = {'det': 1500, 'diffusion': 3000, 'gmv': 200}
COV_MODELS = ['LW_weekly', 'LW_daily', 'NLS_daily'] + list(LEARNED) + ['IPCA']
dl_scores = res['DL_full']['scores']

COV_PART = RESULTS / 'cov_denoise_partial.pkl'      # checkpoint after every yearly retrain (resume after a crash)
if DEVICE == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.6)   # hard cap (~4.9 GB of 8 GB): an overflow raises instead of stalling the driver
t0 = time.time()
if COV_PATH.exists():
    cov_store = pd.read_pickle(COV_PATH)
    print(f"Loaded cached denoiser predictions from {COV_PATH}: {', '.join(cov_store['preds'])}")
else:
    inputs = {}                                     # universe stocks with a DL score and enough weekly / daily history
    for dt in oos_weeks:
        members = universe.columns[universe.loc[dt]]
        ok_w = weekly_returns.loc[:dt, members].iloc[-52:].dropna(axis=1, thresh=40).columns
        cols = [c for c in ok_w if np.isfinite(dl_scores.loc[dt, c])]
        inputs[dt] = RK.week_input(daily_total_ret, dt, cols)
    cov_store = dict(inputs=inputs, preds={}, log=pd.DataFrame())
missing = [m for m in LEARNED if m not in cov_store['preds']]
if missing:                                         # train only the models without cached predictions
    inputs = cov_store['inputs']
    need_eig = any(LEARNED[m] == 'gmv' for m in missing)
    samples = RK.build_samples(daily_total_ret, wk[wk >= CONFIG.burnin_start], window=252, horizon=63, draws=8,
                               keep_eig=need_eig, loss_days=21)
    print(f"{len(samples)} training spectra built in {time.time() - t0:.0f}s; training {', '.join(missing)}")
    starts = pd.Series(oos_weeks, index=oos_weeks).groupby(oos_weeks.year).first().tolist()
    preds, logs = {m: {} for m in missing}, []
    if COV_PART.exists():
        part = pd.read_pickle(COV_PART)
        if sorted(part['preds']) == sorted(missing):
            preds, logs = part['preds'], part['logs']
            print(f"Resuming after {len(logs)} completed retrains")
    for i, t_re in enumerate(starts):
        if i < len(logs):
            continue
        if DEVICE == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        t_end = starts[i + 1] if i + 1 < len(starts) else oos_weeks[-1] + pd.Timedelta(days=1)
        train = [s for s in samples if s.target_end <= t_re]
        X, Y, M = RK.stack(train)
        block = [d for d in oos_weeks if t_re <= d < t_end and inputs[d] is not None]
        Xb, _, Mb = RK.stack([RK.SpecSample(RK.spectrum_feats(inputs[d].lam, inputs[d].d_nls, 252),
                                            np.zeros(len(inputs[d].lam), np.float32), d) for d in block])
        # diagnostic only (not used for any choice): losses on the samples whose target ends in the next year
        nxt = [s for s in samples if t_re < s.target_end <= t_end]
        Xn, Yn, Mn = RK.stack(nxt) if nxt else (None, None, None)
        row = {'retrain': t_re.date(), 'train spectra': len(train)}
        if nxt:
            row['oracle MSE NLS (next year)'] = float((Yn ** 2)[Mn].mean())
        if nxt and need_eig:
            En = [torch.tensor(a, device=DEVICE) for a in RK.stack_eig(nxt)]
            Xn_t, Mn_t = torch.tensor(Xn, device=DEVICE), torch.tensor(Mn, device=DEVICE)
            gmv_ratio = lambda r: float(RK.gmv_variance_ratio(RK.gmv_weights_t(torch.tensor(r, device=DEVICE), Xn_t, Mn_t,
                                                                               En[0], En[1]), En[2], Mn_t).mean())
            row['GMV var ratio NLS (next year)'] = gmv_ratio(np.zeros_like(Yn))
        eig = RK.stack_eig(train) if need_eig else None
        for name in missing:
            kind = LEARNED[name]
            den = RK.SpecDenoiser(RK.DenoiserConfig(kind=kind, steps=STEPS[kind]), DEVICE).fit(X, Y, M, eig=eig)
            r, sd = den.predict(Xb, Mb)
            for j, d in enumerate(block):
                n = len(inputs[d].lam)
                preds[name][d] = (r[j, :n], sd[j, :n])
            if nxt:
                rn, _ = den.predict(Xn, Mn)
                row[f'oracle MSE {name} (next year)'] = float(((rn - Yn) ** 2)[Mn].mean())
                if need_eig:
                    row[f'GMV var ratio {name} (next year)'] = gmv_ratio(rn)
            del den
        if DEVICE == 'cuda':
            row['peak VRAM (MB)'] = torch.cuda.max_memory_allocated() / 2 ** 20
            torch.cuda.empty_cache()
        logs.append(row)
        pd.to_pickle({'preds': preds, 'logs': logs}, COV_PART)
        print(f"  {t_re.date()}: {len(train)} spectra, {len(block)} weeks scored, "
              f"peak VRAM {row.get('peak VRAM (MB)', 0):.0f} MB ({time.time() - t0:.0f}s)")
    new_log = pd.DataFrame(logs).set_index('retrain')
    old_log = cov_store['log']
    cov_store['log'] = new_log if old_log.empty else old_log.join(new_log.drop(columns=[c for c in new_log if c in old_log]))
    cov_store['preds'].update(preds)
    pd.to_pickle(cov_store, COV_PATH)
    print(f"Denoisers trained in {(time.time() - t0) / 60:.1f} min")
display(cov_store['log'].style.format('{:.4f}', subset=[c for c in cov_store['log'].columns if 'MSE' in c or 'ratio' in c])
        .format('{:.0f}', subset=[c for c in cov_store['log'].columns if 'VRAM' in c]))
''')
md(r'''
**A conditional factor model (IPCA, E42).** The denoisers above keep the sample eigenvectors. A structurally different estimator replaces them with factor loadings driven by characteristics: $r_{d,i}=z_{i}^\top\Gamma f_d+e_{d,i}$, i.e. $\beta_i=\Gamma^\top z_i$. This is instrumented PCA (Kelly, Pruitt & Su, 2019), the linear special case of the conditional autoencoder of Gu, Kelly & Xiu (2021). It is estimated each week on the same 252 daily returns, with the characteristics of the last week end before each day, by alternating least squares; $\Sigma=5\,(B\Sigma_fB^\top+\mathrm{diag}(s^2))$ with $B=Z_{now}\Gamma$. Settings fixed before any run: $K=5$, 12 style characteristics (FF5 betas, downside beta, 12-1 and 4-week momentum, total and idiosyncratic volatility, dollar volume, turnover) ranked to $[-0.5,0.5]$ plus sector dummies (`risk.py`).
''')
code(r'''
IPCA_PATH = RESULTS / 'cov_ipca.pkl'
if IPCA_PATH.exists():
    ipca_daily = pd.read_pickle(IPCA_PATH)
else:
    t0 = time.time()
    _ci = [cand_names.index(n) for n in RK.IPCA_CHARS]
    _cube = cand_cube[_ci]                                                    # [L, W, N] raw characteristics
    _sec_codes, _sec_names = pd.factorize(pd.Series(sector_map).reindex(stocks).fillna('Unknown'))
    _col = {c: j for j, c in enumerate(stocks)}
    _days = daily_total_ret.index
    ipca_daily = {}
    for dt in oos_weeks:
        inp = cov_store['inputs'][dt]
        if inp is None:
            continue
        j = np.array([_col[c] for c in inp.cols])
        days = _days[_days <= dt][-len(inp.R):]
        wpos = wk.searchsorted(days, side='left') - 1                         # last week end strictly before each day
        inst = {u: RK.instruments(_cube[:, u][:, j].T, _sec_codes[j], len(_sec_names)) for u in np.unique(wpos)}
        Z = np.stack([inst[u] for u in wpos])
        Z_now = RK.instruments(_cube[:, wk.get_loc(dt)][:, j].T, _sec_codes[j], len(_sec_names))
        ipca_daily[dt] = RK.ipca_cov(inp.R, Z, Z_now, K=5)
    pd.to_pickle(ipca_daily, IPCA_PATH)
    print(f"IPCA covariances for {len(ipca_daily)} weeks in {time.time() - t0:.0f}s")
''')
code(r'''
import dataclasses
COV_GAMMAS = [CONFIG.l2_gamma, 0.0]                  # minimum variance: main L2 setting and no L2 at all
G_LABEL = {CONFIG.l2_gamma: 'γ=0.1/52 (main)', 0.0: 'γ=0'}

def covs_for_week(dt):
    inp = cov_store['inputs'][dt]
    if inp is None:
        return {}, None
    r = {n: cov_store['preds'][n][dt][0] for n in LEARNED if dt in cov_store['preds'][n]}
    covs = RK.risk_models_for_week(inp, r)
    if dt in ipca_daily:
        covs['IPCA'] = pd.DataFrame(RK.DAYS_PER_WEEK * ipca_daily[dt], index=inp.cols, columns=inp.cols)
    covs['LW_weekly'] =build_covariance_matrix(weekly_returns.loc[:dt, inp.cols].iloc[-52:].fillna(0.0))
    mu = scores_to_mu(dl_scores, signal_ic['DL_full'], dt)
    keep = [c for c in inp.cols if c in mu.index]
    return {k: covs[k].loc[keep, keep] for k in COV_MODELS if k in covs}, mu.loc[keep]

def cov_week_task(dt, covs, mu, rf, config, sector_map, gammas):
    """Minimum-variance portfolio for every risk model (alpha-free test of Σ)."""
    import warnings, dataclasses
    warnings.filterwarnings('ignore')
    out = {}
    for g in gammas:
        opt = PortfolioOptimizer(dataclasses.replace(config, l2_gamma=g), sector_map)
        for cm, c in covs.items():
            v = opt.optimize_min_variance(mu, c)
            out[(cm, g, 'min_variance')] = (v, float(np.sqrt(v @ c.loc[v.index, v.index] @ v)) if not v.empty else np.nan)
    return dt, out, []

t0 = time.time()
tasks, week_covs, week_mu = [], {}, {}
for dt in oos_weeks:
    covs, mu = covs_for_week(dt)
    if covs:
        tasks.append((dt, (dt, covs, mu, float(ff_weekly.loc[dt, 'RF']), CONFIG, sector_map, COV_GAMMAS)))
        week_covs[dt], week_mu[dt] = covs, mu
cov_solved = TC.optimize_weeks(tasks, cov_week_task, n_jobs=CONFIG.n_jobs)
# DL_full portfolios with each Σ, main optimiser setting (cost-aware, gamma = 0.1/52), chains as in Part 7
cov_weeks = [dt for dt, _ in tasks]
common = dict(weeks=cov_weeks, mus=week_mu, rfs={dt: float(ff_weekly.loc[dt, 'RF']) for dt in cov_weeks},
              sector_map=sector_map, max_weight=CONFIG.max_weight, sector_cap=CONFIG.sector_cap,
              target_vol=CONFIG.target_risk_annual / np.sqrt(52), target_ret=CONFIG.target_return_annual / 52,
              min_stocks=CONFIG.min_stocks, gamma=MAIN_SET[0], kappa=MAIN_SET[1])
cov_chains = TC.run_chains([dict(key=(cm, MAIN_SET[0], s), covs={dt: week_covs[dt][cm] for dt in cov_weeks}, objective=s, **common)
                            for cm in COV_MODELS for s in OBJECTIVES], n_jobs=CONFIG.n_jobs)
for key, ws in cov_chains.items():
    for dt in cov_weeks:
        cov_solved[dt][1][key] = (ws[dt], np.nan)
nwr = weekly_returns.shift(-1)
cov_bt = {}
for key in cov_solved[tasks[0][0]][1]:
    prev, rows = pd.Series(dtype=float), []
    for dt, _ in tasks:
        w, pred_vol = cov_solved[dt][1].get(key, (pd.Series(dtype=float), np.nan))
        if w.empty:
            rows.append({'date': dt, 'return': 0.0, 'gross': 0.0, 'turnover': 0.0, 'cost': 0.0, 'pred_vol': np.nan})
            continue
        cost = compute_transaction_cost(prev, w, CONFIG.cost_bps)
        gross = compute_portfolio_return(w, nwr.loc[dt], 0.0)
        rows.append({'date': dt, 'return': gross - cost, 'gross': gross, 'turnover': cost * 1e4 / CONFIG.cost_bps,
                     'cost': cost, 'pred_vol': pred_vol})
        prev = w
    df = pd.DataFrame(rows).set_index('date')
    df['equity'] = (1 + df['return']).cumprod()
    cov_bt[key] = df
print(f"{len(cov_bt)} portfolio series ({len(tasks)} weeks) in {time.time() - t0:.0f}s")
''')
code(r'''
rows = {}
for g in COV_GAMMAS:
    base = cov_bt[('LW_weekly', g, 'min_variance')]['gross']
    nls = cov_bt[('NLS_daily', g, 'min_variance')]['gross']
    for cm in COV_MODELS:
        d = cov_bt[(cm, g, 'min_variance')]
        x = d['gross'] - d['gross'].mean()
        rows[(G_LABEL[g], cm)] = {
            'realised vol (ann.)': d['gross'].std() * np.sqrt(52),
            'bias ratio': (d['gross'] / d['pred_vol']).std(),
            't(var) vs LW_weekly': nw_t(x ** 2 - (base - base.mean()) ** 2) if cm != 'LW_weekly' else np.nan,
            't(var) vs NLS_daily': nw_t(x ** 2 - (nls - nls.mean()) ** 2) if cm != 'NLS_daily' else np.nan,
            'turnover': d['turnover'].mean()}
cov_minvar = pd.DataFrame(rows).T
print("Minimum-variance portfolios (gross weekly returns, OOS 2006-2020); negative t = lower variance than the reference")
display(cov_minvar.style.format({'realised vol (ann.)': '{:.2%}', 'bias ratio': '{:.2f}', 't(var) vs LW_weekly': '{:+.2f}',
                                 't(var) vs NLS_daily': '{:+.2f}', 'turnover': '{:.2f}'}, na_rep='–'))

prow = {}
for obj in OBJECTIVES:
    for cm in COV_MODELS:
        prow[(obj, cm)] = compute_performance_metrics(cov_bt[(cm, MAIN_SET[0], obj)], rf_annual=avg_rf_annual)
cov_port = pd.DataFrame(prow).T
print("\nDL_full portfolios with each risk model (main optimiser setting: cost-aware, γ = 0.1/52; net of 10 bps costs)")
display(cov_port[['CAGR', 'Volatility', 'Sharpe', 'Max Drawdown', 'Avg Turnover']].style.format(FMT))
cov_minvar.to_csv(RESULTS / 'cov_minvar.csv'); cov_port.to_csv(RESULTS / 'cov_portfolios.csv')
''')
code(r'''
# learned eigenvalue correction by eigen-rank (average over OOS weeks) and the diffusion model's sample spread
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
cols = EV.colors_for(COV_MODELS)
for name in LEARNED:
    R_ = np.array([v[0][:90] for v in cov_store['preds'][name].values() if len(v[0]) >= 90])
    a1.plot(np.arange(1, 91), R_.mean(0), color=cols[name], label=name)
    if name == 'Diffusion':
        S_ = np.array([v[1][:90] for v in cov_store['preds'][name].values() if len(v[1]) >= 90]).mean(0)
        a1.fill_between(np.arange(1, 91), R_.mean(0) - S_, R_.mean(0) + S_, color=cols[name], alpha=0.2, lw=0,
                        label='Diffusion ± sample sd')
a1.axhline(0, color='0.5', lw=1)
a1.set(xlabel='eigenvalue rank (1 = largest)', ylabel='log d̂ − log d^NLS', title='Learned correction on top of NLS')
a1.legend(frameon=False)
vols = cov_minvar.xs('γ=0', level=0)['realised vol (ann.)'].reindex(COV_MODELS)
a2.bar(range(len(vols)), vols.values, color=[cols[m] for m in COV_MODELS], width=0.6)
a2.set_xticks(range(len(vols)), COV_MODELS)
a2.set_ylim(vols.min() * 0.95, vols.max() * 1.02)
a2.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=1))
a2.set(ylabel='realised volatility (annualised)', title='Minimum-variance portfolio, γ = 0, OOS 2006–2020')
EV.save(fig, 'cov_denoising'); plt.show()
''')
md(open(os.path.join(SRC, 'report_final.md'), encoding='utf-8').read())

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = orig.metadata
nb.metadata['kernelspec'] = {'display_name': 'Python 3 (3.11)', 'language': 'python', 'name': 'python3'}
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, 'systematic_equity_strategy.ipynb'))
print('cells:', len(cells))
