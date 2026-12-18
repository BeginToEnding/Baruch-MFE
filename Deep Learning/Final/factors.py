"""Factor library for the DL-enhanced systematic equity strategy.

Contents
--------
1. Daily panel preparation (`prepare_panel`) and a lazy, memory-mapped `Panel` view.
2. Time-series / cross-sectional operators (Alpha101 and classic technical-analysis style).
3. A registry of factor *families* (`@family`) with metadata: category, academic reference (if
   any), formula, proxy notes.
4. Point-in-time handling of stock splits (see `Panel.view`, `_detect_scale_dependence`).
5. Parallel computation with caching (`compute_factor_pool`) -> weekly (Friday) panels.
6. Factor families from the literature and research reports (momentum, volatility, liquidity, technical, relations).
7. The Alpha101 families (Kakushadze 2016).
8. Feature normalisation (rank-gauss, cross-sectional z-score) and the greedy de-correlated selection.

Point-in-time rules
-------------------
* Factors only use data up to and including the sampling day (last trading day of the week).
* `adj_close` is adjusted with *future* split factors, so absolute price/volume LEVELS in the
  past leak information about future splits (i.e. about future price run-ups). Each family is
  tested automatically: outputs are recomputed after multiplying every stock's price history by a
  random constant (volume divided by it). Scale-free families are computed on split-adjusted data.
  Scale-dependent families are computed on raw (as-traded) prices and share volumes, and values
  whose look-back window contains a split are set to NaN.
* Total returns include dividends: r_t = (P_t + D_t) / P_{t-1} - 1.
"""
from __future__ import annotations

import json
import math
import re
import time
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import bottleneck as bn
import numpy as np
import pandas as pd
from scipy.special import ndtri

warnings.filterwarnings('ignore', category=RuntimeWarning)

FF_COLS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
PANEL_FIELDS = ['open', 'high', 'low', 'close', 'volume', 'div', 'ratio', 'resid']


# =============================================================================
# 1. Daily panel
# =============================================================================
def _rolling_ols(Y: pd.DataFrame, X: pd.DataFrame, n: int, minp: int):
    """Closed-form rolling OLS of every column of Y on common regressors X (with intercept).

    Returns dict of ndarrays: beta [T,k,N], alpha [T,N], resid_var [T,N], r2 [T,N], var_y [T,N].
    Moments of X use all days in the window; moments involving Y use available days only.
    """
    T, N = Y.shape
    k = X.shape[1]
    roll = lambda df: df.rolling(n, min_periods=minp)
    mX = roll(X).mean().values                                  # T,k
    XX = np.empty((T, k, k))
    for a in range(k):
        for b in range(a, k):
            v = roll(X.iloc[:, a] * X.iloc[:, b]).mean().values
            XX[:, a, b] = XX[:, b, a] = v
    CXX = XX - mX[:, :, None] * mX[:, None, :]
    mY = roll(Y).mean().values
    CXY = np.empty((T, k, N))
    for a in range(k):
        CXY[:, a, :] = roll(Y.mul(X.iloc[:, a], axis=0)).mean().values - mX[:, a, None] * mY
    vY = roll(Y).var(ddof=0).values
    bad = ~np.isfinite(CXX).all(axis=(1, 2))
    CXX[bad] = np.eye(k)
    inv = np.linalg.pinv(CXX)
    inv[bad] = np.nan
    beta = np.einsum('tab,tbn->tan', inv, CXY)
    explained = np.einsum('tan,tan->tn', beta, CXY)
    resid_var = np.maximum(vY - explained, 0.0)
    alpha = mY - np.einsum('ta,tan->tn', mX, beta)
    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = np.where(vY > 0, explained / vY, np.nan)
    return dict(beta=beta, alpha=alpha, resid_var=resid_var, r2=r2, var_y=vY)


def prepare_panel(data_dir, cache_dir, start='1998-01-01', end='2020-11-24',
                  drop=('GOOG',), force=False) -> Path:
    """Pivot the raw long parquet into daily wide arrays and save them as .npy files.

    Calendar = trading days in the Fama-French file. Prices are forward-filled up to 5 days
    (as in the baseline). Also pre-computes the daily FF5 residual return with betas estimated on
    the previous 252 trading days (strictly lagged by one day).
    """
    data_dir, cache_dir = Path(data_dir), Path(cache_dir) / 'panel'
    if (cache_dir / 'meta.json').exists() and not force:
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cols = ['date', 'ticker', 'open', 'high', 'low', 'adj_close', 'close_unadj', 'volume', 'dividends']
    px = pd.read_parquet(data_dir / 'sp500_prices_with_metadata.parquet', columns=cols)
    px['date'] = pd.to_datetime(px['date'])
    px = px[~px['ticker'].isin(drop)]
    ff = pd.read_csv(data_dir / 'FamaFrench_5_Factors_daily_returns.csv')
    ff['date'] = pd.to_datetime(ff['Date'].astype(str), format='%Y%m%d')
    ff = ff.drop(columns='Date').set_index('date') / 100.0
    ff = ff.loc[start:end]
    cal = ff.index
    px = px[(px['date'] >= cal[0]) & (px['date'] <= cal[-1])]

    def wide(col):
        return px.pivot_table(index='date', columns='ticker', values=col).reindex(cal)

    close = wide('adj_close')
    tickers = close.columns
    close = close.ffill(limit=5)
    unadj = wide('close_unadj').reindex(columns=tickers).ffill(limit=5)
    o, h, l = (wide(c).reindex(columns=tickers) for c in ('open', 'high', 'low'))
    missing = o.isna() & close.notna()           # forward-filled days: flat bar at close
    o, h, l = o.mask(missing, close), h.mask(missing, close), l.mask(missing, close)
    vol = wide('volume').reindex(columns=tickers).where(close.notna()).fillna(0.0).where(close.notna())
    div = wide('dividends').reindex(columns=tickers).fillna(0.0).where(close.notna())
    ratio = (unadj / close).ffill()

    # daily total excess return and lagged-beta FF5 residual
    ret = (close + div.fillna(0.0)) / close.shift(1) - 1.0
    ex = ret.sub(ff['RF'], axis=0)
    reg = _rolling_ols(ex, ff[FF_COLS], 252, 126)
    beta_lag = np.roll(reg['beta'], 1, axis=0)
    beta_lag[0] = np.nan
    resid = ex.values - np.einsum('ta,tan->tn', ff[FF_COLS].values, beta_lag)

    arrays = dict(open=o, high=h, low=l, close=close, volume=vol, div=div, ratio=ratio,
                  resid=pd.DataFrame(resid, index=cal, columns=tickers))
    for k, v in arrays.items():
        np.save(cache_dir / f'{k}.npy', np.ascontiguousarray(v.values, dtype=np.float64))
    np.save(cache_dir / 'ff.npy', ff[FF_COLS + ['RF']].values.astype(np.float64))

    meta = pd.read_csv(data_dir / 'sp500_metadata.csv').set_index('ticker').reindex(tickers)
    info = dict(dates=[d.strftime('%Y-%m-%d') for d in cal], tickers=list(tickers),
                sector=meta['sector'].fillna('Unknown').tolist(),
                industry=meta['industry'].fillna('Unknown').tolist(),
                location=meta['location'].fillna('Unknown').tolist(),
                exchange=meta['exchange'].fillna('Unknown').tolist())
    (cache_dir / 'meta.json').write_text(json.dumps(info), encoding='utf-8')
    return cache_dir


class Panel:
    """Lazy view on the daily panel. Attributes are wide DataFrames (dates x tickers).

    Scale-dependent inputs (O,H,L,C,VWAP,V,DIV) are split-adjusted when raw=False and
    as-traded when raw=True. Scale-free inputs (RET, AMT, RV, RESID, factors) are identical.
    """

    def __init__(self, cache_dir=None, raw=False, _arrays=None, _info=None, _ff=None):
        if _arrays is None:
            d = Path(cache_dir) / 'panel'
            _info = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
            _arrays = {k: np.load(d / f'{k}.npy', mmap_mode='r') for k in PANEL_FIELDS}
            _ff = np.load(d / 'ff.npy')
        self._a, self._info, self._ff, self.raw = _arrays, _info, _ff, raw
        self.dates = pd.DatetimeIndex(_info['dates'])
        self.tickers = pd.Index(_info['tickers'])
        self.sector = np.asarray(_info['sector'])
        self.industry = np.asarray(_info['industry'])
        self.location = np.asarray(_info['location'])
        self.exchange = np.asarray(_info['exchange'])
        self.state = np.asarray([s.split(';')[0].strip() for s in _info['location']])

    # ---------------------------------------------------------------- views
    def view(self, raw: bool) -> 'Panel':
        return Panel(raw=raw, _arrays=self._a, _info=self._info, _ff=self._ff)

    def subset(self, rows: slice, cols: np.ndarray, scale: Optional[np.ndarray] = None) -> 'Panel':
        """In-memory subset; optional per-stock scale c (prices*c, volume/c) for invariance tests."""
        arr = {k: np.array(v[rows][:, cols], dtype=np.float64) for k, v in self._a.items()}
        if scale is not None:
            for k in ('open', 'high', 'low', 'close', 'div'):
                arr[k] = arr[k] * scale[None, :]
            arr['volume'] = arr['volume'] / scale[None, :]
            arr['ratio'] = arr['ratio'] / scale[None, :]
        info = dict(self._info)
        info['dates'] = list(np.asarray(self._info['dates'])[rows])
        for k in ('tickers', 'sector', 'industry', 'location', 'exchange'):
            info[k] = list(np.asarray(self._info[k])[cols])
        return Panel(raw=self.raw, _arrays=arr, _info=info, _ff=self._ff[rows])

    def _df(self, x):
        return pd.DataFrame(np.asarray(x, dtype=np.float64), index=self.dates, columns=self.tickers)

    # ------------------------------------------------------------- raw inputs
    @cached_property
    def _r(self):
        return self._df(self._a['ratio']) if self.raw else None

    def _px(self, key):
        x = self._df(self._a[key])
        return x * self._r if self.raw else x

    @cached_property
    def O(self): return self._px('open')
    @cached_property
    def H(self): return self._px('high')
    @cached_property
    def L(self): return self._px('low')
    @cached_property
    def C(self): return self._px('close')
    @cached_property
    def DIV(self): return self._px('div')

    @cached_property
    def V(self):
        v = self._df(self._a['volume'])
        return v / self._r if self.raw else v

    @cached_property
    def VWAP(self):
        """Typical price (H+L+C)/3 as VWAP proxy (no intraday data)."""
        return (self.H + self.L + self.C) / 3.0

    # ------------------------------------------------------- scale-free inputs
    @cached_property
    def C_adj(self): return self._df(self._a['close'])

    @cached_property
    def RET(self):
        c = self.C_adj
        return (c + self._df(self._a['div']).fillna(0.0)) / c.shift(1) - 1.0

    @cached_property
    def TRI(self):
        """Total-return index (log), NaN before listing."""
        return np.log1p(self.RET.fillna(0.0)).cumsum().where(self.C_adj.notna())

    @cached_property
    def AMT(self):
        """Dollar volume (split factors cancel)."""
        return self._df(self._a['close']) * self._df(self._a['volume'])

    @cached_property
    def RV(self):
        """Relative volume = V / mean_252(V): turnover proxy (no shares outstanding)."""
        v = self._df(self._a['volume'])
        return v / v.rolling(252, min_periods=60).mean().replace(0, np.nan)

    @cached_property
    def RESID(self): return self._df(self._a['resid'])

    @cached_property
    def FF(self):
        return pd.DataFrame(self._ff[:, :5], index=self.dates, columns=FF_COLS)

    @cached_property
    def RF(self): return pd.Series(self._ff[:, 5], index=self.dates)

    @cached_property
    def MKT(self): return self.FF['Mkt-RF'] + self.RF

    @cached_property
    def valid(self): return self.C_adj.notna()

    @cached_property
    def split_event(self):
        lr = np.log(self._df(self._a['ratio']))
        return (lr.diff().abs() > 0.05).astype(float)

    # ------------------------------------------------------------ calendars
    @cached_property
    def week_labels(self):
        return pd.DatetimeIndex(self.dates.to_period('W-FRI').end_time.normalize())

    @cached_property
    def week_pos(self) -> np.ndarray:
        """Row positions of the last trading day of each W-FRI week."""
        lab = self.week_labels
        return np.flatnonzero(np.r_[lab[1:] != lab[:-1], True])

    @cached_property
    def weeks(self) -> pd.DatetimeIndex:
        return self.week_labels[self.week_pos]

    @cached_property
    def month_pos(self) -> np.ndarray:
        m = self.dates.to_period('M')
        return np.flatnonzero(np.r_[m[1:] != m[:-1], True])

    def to_daily(self, monthly: pd.DataFrame) -> pd.DataFrame:
        """Place month-end values on the month-end trading day and forward-fill (known from then)."""
        out = pd.DataFrame(np.nan, index=self.dates, columns=self.tickers)
        out.iloc[self.month_pos] = monthly.values
        return out.ffill()

    def weekly_frame(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=self.weeks, columns=self.tickers)


# =============================================================================
# 2. Operators
# =============================================================================
def _w(n) -> int:
    return max(1, int(math.floor(n)))


def mp(n) -> int:
    n = _w(n)
    return max(1, int(math.ceil(0.8 * n)))


def _roll(x, n):
    n = _w(n)
    return x.rolling(n, min_periods=mp(n))


def MA(x, n): return _roll(x, n).mean()
def SUM(x, n): return _roll(x, n).sum()
def TSMAX(x, n): return _roll(x, n).max()
def TSMIN(x, n): return _roll(x, n).min()
def DELAY(x, d): return x.shift(_w(d))
def DELTA(x, d): return x - x.shift(_w(d))
def RANK(x): return x.rank(axis=1, pct=True)
def SIGN(x): return np.sign(x)
def ABS(x): return x.abs()
def LOG(x): return np.log(x.where(x > 0))


def STD(x, n):
    n = _w(n)
    return x.rolling(n, min_periods=max(2, mp(n))).std()


def VAR(x, n):
    n = _w(n)
    return x.rolling(n, min_periods=max(2, mp(n))).var()


def EMA(x, n): return x.ewm(span=n, adjust=False, min_periods=_w(n)).mean()


def SMA(x, n, m=1):
    """Technical-analysis SMA(X,N,M): Y = (M*X + (N-M)*Y') / N (Wilder-type smoothing)."""
    return x.ewm(alpha=m / n, adjust=False, min_periods=_w(n)).mean()


def CORR(x, y, n):
    """Rolling correlation; windows with enough data but zero variance return 0 (not NaN)."""
    n = max(2, _w(n))
    m = max(2, mp(n))
    r = x.rolling(n, min_periods=m).corr(y)
    if isinstance(x, pd.DataFrame):
        both = x.notna() & (y.notna() if isinstance(y, pd.DataFrame) else True)
    else:
        both = x.notna()
    enough = both.astype(float).rolling(n, min_periods=1).sum() >= m
    return r.where(np.isfinite(r), np.where(enough, 0.0, np.nan))


def COV(x, y, n):
    n = max(2, _w(n))
    return x.rolling(n, min_periods=max(2, mp(n))).cov(y)


def TSRANK(x, n):
    """Time-series percentile of today's value within the last n days, in [0, 1]."""
    n = _w(n)
    if n == 1:
        return x * 0 + 1.0
    v = bn.move_rank(x.values.astype(np.float64), n, min_count=mp(n), axis=0)
    return pd.DataFrame((v + 1.0) / 2.0, index=x.index, columns=x.columns)


def TSARGMAX(x, n):
    """Position (1 = oldest ... n = today) of the window maximum."""
    n = _w(n)
    v = bn.move_argmax(x.values.astype(np.float64), n, min_count=mp(n), axis=0)
    return pd.DataFrame(n - v, index=x.index, columns=x.columns)


def TSARGMIN(x, n):
    n = _w(n)
    v = bn.move_argmin(x.values.astype(np.float64), n, min_count=mp(n), axis=0)
    return pd.DataFrame(n - v, index=x.index, columns=x.columns)


def DECAY(x, n):
    """Linearly decaying weighted mean, weight n on today ... 1 on n-1 days ago."""
    n = _w(n)
    acc = 0.0
    for k in range(n):
        acc = acc + (n - k) * x.shift(k)
    return acc / (n * (n + 1) / 2.0)


def PRODUCT(x, n):
    return np.exp(SUM(np.log(x.where(x > 0)), n))


def SCALE(x, a=1.0):
    return x.div(x.abs().sum(axis=1).replace(0, np.nan), axis=0) * a


def SIGNEDPOWER(x, a):
    return np.sign(x) * x.abs() ** a


def POW(x, y):
    return x.abs() ** y * np.sign(x) if np.isscalar(y) else x ** y


def INDNEUT(x, groups: np.ndarray):
    """Subtract the cross-sectional group mean each day."""
    v = x.values.astype(np.float64).copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        v[:, idx] -= np.nanmean(v[:, idx], axis=1, keepdims=True)
    return pd.DataFrame(v, index=x.index, columns=x.columns)


def WHERE(cond, a, b, like):
    a = a.values if isinstance(a, pd.DataFrame) else a
    b = b.values if isinstance(b, pd.DataFrame) else b
    c = cond.values if isinstance(cond, pd.DataFrame) else cond
    return pd.DataFrame(np.where(c, a, b), index=like.index, columns=like.columns).astype(float)


def MAX2(a, b): return np.maximum(a, b)
def MIN2(a, b): return np.minimum(a, b)


def SLOPE(x, n):
    """OLS slope of x on time over the last n days (closed form)."""
    n = _w(n)
    t = pd.Series(np.arange(len(x), dtype=float), index=x.index)
    mt = MA(t, n)
    cov = MA(x.mul(t, axis=0), n) - MA(x, n).mul(mt, axis=0)
    vt = (n * n - 1) / 12.0
    return cov / vt


def RSQR(x, n):
    n = _w(n)
    t = pd.Series(np.arange(len(x), dtype=float), index=x.index)
    c = CORR(x, pd.DataFrame(np.repeat(t.values[:, None], x.shape[1], 1), index=x.index, columns=x.columns), n)
    return c ** 2


def sliding(x: np.ndarray, pos: np.ndarray, n: int) -> np.ndarray:
    """Windows of length n ending at each position in pos -> array [len(pos), n, N] (NaN-padded)."""
    T, N = x.shape
    out = np.full((len(pos), n, N), np.nan)
    for j, p in enumerate(pos):
        a = max(0, p - n + 1)
        out[j, n - (p - a + 1):] = x[a:p + 1]
    return out


# =============================================================================
# 3. Registry
# =============================================================================
@dataclass
class Family:
    name: str
    fn: Callable
    category: str
    reference: str
    outputs: Dict[str, str]
    lookback: int = 260
    proxy: str = ''


FAMILIES: Dict[str, Family] = {}


def family(name, category, reference, outputs, lookback=260, proxy=''):
    """Register a factor family. `outputs` maps output name -> formula/description;
    `reference` is the academic source of a published definition ('' for own constructions)."""
    def deco(fn):
        FAMILIES[name] = Family(name, fn, category, reference, outputs, lookback, proxy)
        return fn
    return deco


# Families are defined further down in this file (Parts 2 and 3).


# =============================================================================
# 4. Scale-dependence detection and one-family computation
# =============================================================================
_PANEL_CACHE: Dict[str, Panel] = {}


def _panel(cache_dir) -> Panel:
    key = str(cache_dir)
    if key not in _PANEL_CACHE:
        _PANEL_CACHE[key] = Panel(cache_dir)
    return _PANEL_CACHE[key]


def _detect_scale_dependence(fam: Family, P: Panel, seed=0) -> bool:
    """True if outputs change when each stock's prices are multiplied by a random constant."""
    rng = np.random.default_rng(seed)
    T = len(P.dates)
    rows = slice(max(0, T - 1100), T)
    full = np.flatnonzero(np.isfinite(np.asarray(P._a['close'][T - 1100])))
    cols = full[:80]
    c = np.exp(rng.uniform(np.log(0.25), np.log(4.0), size=len(cols)))
    base = P.subset(rows, cols).view(False)
    scal = P.subset(rows, cols, scale=c).view(False)
    a, b = fam.fn(base), fam.fn(scal)
    for k in a:
        x, y = np.asarray(a[k], dtype=float)[-120:], np.asarray(b[k], dtype=float)[-120:]
        x, y = np.where(np.isfinite(x), x, np.nan), np.where(np.isfinite(y), y, np.nan)
        m = np.isfinite(x) & np.isfinite(y)
        if (np.isfinite(x) != np.isfinite(y)).mean() > 0.01:
            return True
        if m.sum():
            # a genuinely level-dependent factor changes (almost) every element; isolated changes come
            # from floating-point ties in comparisons (e.g. H+L vs its lag) and are ignored
            scale = np.nanstd(x[m]) + 1e-12
            if (np.abs(x[m] - y[m]) / scale > 1e-5).mean() > 0.05:
                return True
    return False


def _to_weekly(P: Panel, df) -> np.ndarray:
    v = np.asarray(df, dtype=np.float64)
    if v.shape[0] == len(P.dates):
        v = v[P.week_pos]
    elif v.shape[0] != len(P.week_pos):
        raise ValueError(f'unexpected factor length {v.shape[0]}')
    return v


def run_family(name: str, cache_dir) -> dict:
    """Compute one family on the full panel; returns weekly float32 arrays + diagnostics."""
    t0 = time.time()
    fam = FAMILIES[name]
    P = _panel(cache_dir)
    dep = _detect_scale_dependence(fam, P)
    view = P.view(raw=dep)
    out = fam.fn(view)
    valid_w = P.valid.values[P.week_pos]
    if dep:
        split_recent = (P.split_event.rolling(fam.lookback, min_periods=1).max().values[P.week_pos] > 0)
    res = {}
    for k, df in out.items():
        v = _to_weekly(P, df)
        v = np.where(np.isfinite(v), v, np.nan)
        v[~valid_w] = np.nan
        if dep:
            v[split_recent] = np.nan
        res[k] = v.astype(np.float32)
    return dict(family=name, values=res, scale_dependent=dep, seconds=time.time() - t0)


# =============================================================================
# 5. Pool computation, caching, metadata
# =============================================================================
@dataclass
class FactorPool:
    names: List[str]
    weeks: pd.DatetimeIndex
    tickers: pd.Index
    values: np.ndarray                     # [F, W, N] float32
    meta: pd.DataFrame = field(repr=False)

    def frame(self, name) -> pd.DataFrame:
        return pd.DataFrame(self.values[self.names.index(name)], index=self.weeks, columns=self.tickers)

    def as_dict(self, names=None) -> Dict[str, pd.DataFrame]:
        return {n: self.frame(n) for n in (names or self.names)}


def compute_factor_pool(cache_dir, n_jobs=16, families=None, force=False, progress=True) -> FactorPool:
    """Compute all registered families in parallel (loky) and cache the weekly cube."""
    from joblib import Parallel, delayed
    cache_dir = Path(cache_dir)
    out_f = cache_dir / 'factor_pool.npz'
    meta_f = cache_dir / 'factor_meta.csv'
    if out_f.exists() and meta_f.exists() and not force and families is None:
        z = np.load(out_f, allow_pickle=False)
        cached = pd.read_csv(meta_f).set_index('name')
        names = list(z['names'])
        # descriptive metadata always comes from the live registry; diagnostics from the cache
        reg = registry_table().set_index('name')
        # Ignore retired factors in older caches.
        active = [i for i, name in enumerate(names) if name in reg.index]
        values = z['values']
        if len(active) != len(names):
            names = [names[i] for i in active]
            values = values[active]
        meta = reg.reindex(names).join(cached[['scale_dependent', 'lookback', 'seconds']]).reset_index()
        meta.to_csv(meta_f, index=False)
        return FactorPool(names, pd.DatetimeIndex(z['weeks']), pd.Index(z['tickers']), values, meta)
    names = families or list(FAMILIES)
    P = _panel(cache_dir)
    jobs = Parallel(n_jobs=n_jobs, backend='loky', return_as='generator_unordered')(
        delayed(run_family)(n, str(cache_dir)) for n in names)
    if progress:
        from tqdm.auto import tqdm
        jobs = tqdm(jobs, total=len(names), desc='factor families', leave=False)
    results = {r['family']: r for r in jobs}
    rows, cube, out_names = [], [], []
    for n in names:                                   # deterministic order
        r, fam = results[n], FAMILIES[n]
        for k, v in r['values'].items():
            out_names.append(k)
            cube.append(v)
            rows.append(dict(name=k, family=n, category=fam.category, reference=fam.reference,
                             formula=fam.outputs.get(k, ''), proxy=fam.proxy,
                             scale_dependent=r['scale_dependent'], lookback=fam.lookback,
                             seconds=round(r['seconds'], 2)))
    values = np.stack(cube).astype(np.float32)
    meta = pd.DataFrame(rows)
    if families is None:
        np.savez(out_f, names=np.array(out_names, dtype=str), weeks=P.weeks.values.astype('datetime64[ns]'),
                 tickers=np.array(list(P.tickers), dtype=str), values=values)
        meta.to_csv(meta_f, index=False)
    return FactorPool(out_names, P.weeks, P.tickers, values, meta)


def registry_table() -> pd.DataFrame:
    rows = []
    for f in FAMILIES.values():
        for k, v in f.outputs.items():
            rows.append(dict(name=k, family=f.name, category=f.category, reference=f.reference,
                             formula=v, proxy=f.proxy))
    return pd.DataFrame(rows)


# =====================================================================================================================
# 6. Factor families (non-Alpha101)
# =====================================================================================================================
# Factor families (non-Alpha101), built from daily OHLCV, dividends, Fama-French factors and the
# static sector / industry / location fields. `reference` lists academic work where a factor follows
# a published definition.
#
# Conventions: daily windows 1m=21, 3m=63, 6m=126, 12m=252 trading days. Level-type indicators are
# normalised by price or volume so they are comparable across stocks (noted in `proxy`).
# Every family returns {output_name: DataFrame}; daily frames are sampled on the last trading day of
# each week by the framework; weekly frames (index = P.weeks) are used as-is.
TURN = 'turnover proxied by relative volume RV = V / MA252(V) (no shares outstanding in the data)'
VWAPP = 'VWAP approximated by the typical price (H+L+C)/3'
MKTP = 'market return = Fama-French Mkt-RF + RF'


def _cum(P, a, b):
    """Total return from t-a to t-b (a > b >= 0) via the log total-return index."""
    return np.expm1(P.TRI.shift(b) - P.TRI.shift(a))


def _monthly_returns(P):
    tri = P.TRI.iloc[P.month_pos]
    return np.expm1(tri.diff())


# =============================================================================
# Momentum / reversal
# =============================================================================
@family('momentum', 'Momentum / reversal', 'Jegadeesh-Titman (1993); De Bondt-Thaler (1985); Novy-Marx (2012)', {
    'mom_lag_12_7': 'return from month t-12 to t-7 (lagged momentum)',
    'rev_lt_60_13': 'return from month t-60 to t-13 (long-term reversal)',
    'mom_6_1': 'return from month t-6 to t-1 (skipping the last month)',
    'mom_12_1': 'return from month t-12 to t-1 (12-1 momentum)',
    'mom_rev_18_13': 'return from month t-18 to t-13 (momentum reversal)',
    'ret_5d': 'cumulative return over the last 5 days',
    'ret_20d': 'cumulative return over the last 20 days'}, lookback=1260)
def f_momentum(P):
    return {'mom_lag_12_7': _cum(P, 252, 147), 'rev_lt_60_13': _cum(P, 1260, 273),
            'mom_6_1': _cum(P, 126, 21), 'mom_12_1': _cum(P, 252, 21),
            'mom_rev_18_13': _cum(P, 378, 273), 'ret_5d': _cum(P, 5, 0), 'ret_20d': _cum(P, 20, 0)}


@family('weighted_momentum', 'Momentum / reversal', '', {
    'wmom_1m': 'Σu_d r_d / Σu_d, u = relative volume, last month',
    'wmom_3m': 'same, last 3 months',
    'ewmom_1m': 'Σu_d e^{-x_d/4} r_d / Σu_d e^{-x_d/4} (exponentially decayed turnover weights), N=1',
    'ewmom_3m': 'same, N=3 (decay e^{-x_d/12})'}, lookback=63, proxy=TURN)
def f_weighted_momentum(P):
    u, r = P.RV, P.RET
    out = {'wmom_1m': SUM(u * r, 21) / SUM(u, 21), 'wmom_3m': SUM(u * r, 63) / SUM(u, 63)}
    for N, W in ((1, 21), (3, 63)):
        w = np.exp(-np.arange(W) / (4.0 * N))
        num = sum(w[k] * (u * r).shift(k) for k in range(W))
        den = sum(w[k] * u.shift(k) for k in range(W))
        out[f'ewmom_{N}m'] = num / den
    return out


@family('exp_momentum', 'Momentum / reversal', '', {
    'exp_mom': 'Σ_{k=22}^{504} w_k e_{t-k}, w_k ∝ 2^{-k/126}, e = excess return'}, lookback=504)
def f_exp_momentum(P):
    """Σ_{k=22}^{504} λ^k x_{t-k}, λ=2^{-1/126}, via the geometric recursion G_t = x_t + λ G_{t-1}."""
    from scipy.signal import lfilter
    e = P.RET.sub(P.RF, axis=0)
    lam = 2.0 ** (-1.0 / 126.0)
    x = e.fillna(0.0).values
    c = e.notna().astype(float).values
    Gx = lfilter([1.0], [1.0, -lam], x, axis=0)
    Gc = lfilter([1.0], [1.0, -lam], c, axis=0)

    def window(G):                                   # Σ_{j=0}^{482} λ^j g_{t-22-j}
        a = pd.DataFrame(G).shift(22).values
        b = pd.DataFrame(G).shift(505).fillna(0.0).values
        return lam ** 22 * (a - lam ** 483 * b)
    w_total = lam ** 22 * (1 - lam ** 483) / (1 - lam)
    num, den = window(Gx), window(Gc)
    v = np.where(den > 0.6 * w_total, num / np.maximum(den, 1e-12), np.nan)
    return {'exp_mom': pd.DataFrame(v, index=e.index, columns=e.columns)}


@family('seasonality', 'Momentum / reversal', 'Heston-Sadka (2008)', {
    'season_hs': 'mean return in the same calendar month over the past 1-10 years'}, lookback=2520)
def f_seasonality(P):
    """Published at month-end m for the coming month m+1: mean of returns in months m+1-12k."""
    mr = _monthly_returns(P)                             # month-end rows
    lags_next = [mr.shift(12 * k - 1) for k in range(1, 11)]
    st = np.stack([l.values for l in lags_next])
    cnt = np.isfinite(st).sum(0)
    s = np.where(cnt >= 2, np.nanmean(st, axis=0), np.nan)
    return {'season_hs': P.to_daily(pd.DataFrame(s, columns=P.tickers))}


@family('idio_momentum', 'Momentum / reversal', 'Blitz-Huij-Martens (2011)', {
    'imom_12m': 'mean / std of monthly FF3 residuals (36-month betas) over t-12..t-1',
    'halpha_60m': 'intercept of a 60-month CAPM regression',
    'beta_consist_60m': 'beta × residual std (60 months)',
    'resid_mom_12_1': 'cumulative daily FF5 residual over t-252..t-21 / its std',
    'resid_rev_1m': 'minus the cumulative FF5 residual over the last 21 days'}, lookback=1260, proxy=MKTP)
def f_idio_momentum(P):
    mr = _monthly_returns(P)
    me = P.dates[P.month_pos]
    ff = P.FF.copy()
    ff['RF'] = P.RF
    fm = np.expm1(np.log1p(ff).groupby(P.dates.to_period('M')).sum()).values   # months x 6
    rf_m = fm[:, 5]
    y = mr.values - rf_m[:, None]
    X3 = fm[:, :3]
    T, N = y.shape
    resid = np.full((T, N), np.nan)
    for t in range(36, T):                               # betas from months t-36..t-1
        Xw = np.column_stack([np.ones(36), X3[t - 36:t]])
        Yw = y[t - 36:t]
        ok = np.isfinite(Yw).all(0) & np.isfinite(y[t])
        if ok.sum() == 0:
            continue
        b = np.linalg.lstsq(Xw, Yw[:, ok], rcond=None)[0]
        resid[t, ok] = y[t, ok] - np.r_[1.0, X3[t]] @ b
    R = pd.DataFrame(resid)
    sh = R.shift(1)
    imom = sh.rolling(12, min_periods=10).mean() / sh.rolling(12, min_periods=10).std()
    # 60-month CAPM
    xm = fm[:, 0]
    ha, bc = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for t in range(59, T):
        Xw = np.column_stack([np.ones(60), xm[t - 59:t + 1]])
        Yw = y[t - 59:t + 1]
        ok = np.isfinite(Yw).sum(0) >= 60
        if ok.sum() == 0:
            continue
        b, *_ = np.linalg.lstsq(Xw, Yw[:, ok], rcond=None)
        e = Yw[:, ok] - Xw @ b
        ha[t, ok] = b[0]
        bc[t, ok] = b[1] * e.std(0, ddof=1)
    e = P.RESID
    rm = SUM(e.shift(21), 231) / STD(e.shift(21), 231)
    return {'imom_12m': P.to_daily(imom), 'halpha_60m': P.to_daily(pd.DataFrame(ha)),
            'beta_consist_60m': P.to_daily(pd.DataFrame(bc)), 'resid_mom_12_1': rm,
            'resid_rev_1m': -SUM(e, 21)}


# =============================================================================
# Volatility / tail / beta
# =============================================================================
@family('volatility', 'Volatility / tail / beta', 'Ang-Hodrick-Xing-Zhang (2006)', {
    'std_1m': 'std of daily returns, 21 days', 'std_3m': 'std of daily returns, 63 days',
    'hl_1m': 'max(H,21)/min(L,21)', 'hl_3m': 'max(H,63)/min(L,63)',
    'hvol_1m': 'Std21(H/C_{-1}-1)', 'lvol_1m': 'Std21(L/C_{-1}-1)',
    'dastd': 'exponentially weighted return volatility (half-life 42, 252 days)',
    'cmra': 'max minus min of cumulative log returns over the last 12 months'}, lookback=252)
def f_volatility(P):
    r, C = P.RET, P.C
    lc = C.shift(1)
    lt = P.TRI
    z = np.stack([(lt - lt.shift(21 * k)).values for k in range(1, 13)])
    return {'std_1m': STD(r, 21), 'std_3m': STD(r, 63),
            'hl_1m': TSMAX(P.H, 21) / TSMIN(P.L, 21), 'hl_3m': TSMAX(P.H, 63) / TSMIN(P.L, 63),
            'hvol_1m': STD(P.H / lc - 1, 21), 'lvol_1m': STD(P.L / lc - 1, 21),
            'dastd': r.ewm(halflife=42, min_periods=126).std(),
            'cmra': pd.DataFrame(np.nanmax(z, 0) - np.nanmin(z, 0), index=r.index, columns=r.columns)}


@family('idio_vol', 'Volatility / tail / beta', 'Ang-Hodrick-Xing-Zhang (2006); Roll (1988) on R²', {
    'ivol_capm_1m': 'std of CAPM residuals, 21 days', 'ivol_ff3_1m': 'std of FF3 residuals, 21 days',
    'ivol_ff3_3m': 'std of FF3 residuals, 63 days', 'r2_ff3_1m': 'R² of the FF3 regression, 21 days',
    'r2_ff3_3m': 'R² of the FF3 regression, 63 days', 'beta_mkt_1y': 'CAPM beta, 252 daily returns',
    'resid_up_vol_1m': 'upside semi-std of FF5 residuals, 21 days', 'resid_dn_vol_1m': 'downside semi-std of FF5 residuals, 21 days',
    'idio_skew_3m': 'skewness of FF5 residuals, 63 days'}, lookback=252, proxy=MKTP)
def f_idio_vol(P):
    ex = P.RET.sub(P.RF, axis=0)
    out = {}
    m1 = _rolling_ols(ex, P.FF[['Mkt-RF']], 21, 17)
    out['ivol_capm_1m'] = pd.DataFrame(np.sqrt(m1['resid_var']), index=ex.index, columns=ex.columns)
    for n, tag in ((21, '1m'), (63, '3m')):
        m3 = _rolling_ols(ex, P.FF[['Mkt-RF', 'SMB', 'HML']], n, int(0.8 * n))
        out[f'ivol_ff3_{tag}'] = pd.DataFrame(np.sqrt(m3['resid_var']), index=ex.index, columns=ex.columns)
        out[f'r2_ff3_{tag}'] = pd.DataFrame(m3['r2'], index=ex.index, columns=ex.columns)
    mb = _rolling_ols(ex, P.FF[['Mkt-RF']], 252, 126)
    out['beta_mkt_1y'] = pd.DataFrame(mb['beta'][:, 0, :], index=ex.index, columns=ex.columns)
    e = P.RESID
    out['resid_up_vol_1m'] = np.sqrt(MA((e.clip(lower=0)) ** 2, 21))
    out['resid_dn_vol_1m'] = np.sqrt(MA((e.clip(upper=0)) ** 2, 21))
    out['idio_skew_3m'] = e.rolling(63, min_periods=50).skew()
    return out


@family('coskew_semibeta', 'Volatility / tail / beta', 'Harvey-Siddique (2000); Bollerslev-Patton-Quaedvlieg (2022)', {
    'coskew_1y': 'E[e·(m-m̄)²]/(√E[e²]·E[(m-m̄)²]), e = CAPM residual, 252 days',
    'sbeta_n_60': 'Cov(r⁻,m⁻)/Var(m), 60 days', 'sbeta_p_60': 'Cov(r⁺,m⁺)/Var(m), 60 days',
    'sbeta_mp_60': '-Cov(r⁻,m⁺)/Var(m), 60 days', 'sbeta_mn_60': '-Cov(r⁺,m⁻)/Var(m), 60 days',
    'sbeta_n_120': 'same, 120 days', 'sbeta_p_120': 'same, 120 days',
    'sbeta_mp_120': 'same, 120 days', 'sbeta_mn_120': 'same, 120 days'}, lookback=252, proxy=MKTP)
def f_coskew_semibeta(P):
    r = P.RET
    m = pd.DataFrame(np.repeat(P.MKT.values[:, None], r.shape[1], 1), index=r.index, columns=r.columns)
    n = 252
    mm = MA(m, n)
    dm = m - mm
    beta = COV(r, m, n) / VAR(m, n)
    # E[e (m-m̄)^2] with e = r - a - b m  =>  Cov(r,(m-m̄)^2) - b E[(m-m̄)^3]  (window moments)
    d2 = (m - MA(m, n)) ** 2
    num = COV(r, d2, n) - beta * MA((m - MA(m, n)) ** 3, n)
    ev = (VAR(r, n) - beta ** 2 * VAR(m, n)).clip(lower=0)
    out = {'coskew_1y': num / (np.sqrt(ev) * MA(d2, n))}
    rp, rn, mpos, mneg = r.clip(lower=0), r.clip(upper=0), m.clip(lower=0), m.clip(upper=0)
    for w in (60, 120):
        vm = VAR(m, w)
        out[f'sbeta_n_{w}'] = COV(rn, mneg, w) / vm
        out[f'sbeta_p_{w}'] = COV(rp, mpos, w) / vm
        out[f'sbeta_mp_{w}'] = -COV(rn, mpos, w) / vm
        out[f'sbeta_mn_{w}'] = -COV(rp, mneg, w) / vm
    return out


@family('tail_es_beta', 'Volatility / tail / beta', 'Ang-Chen-Xing (2006)', {
    'tail_up_1y': 'P(r>q90(r) | m>q90(m)), empirical upper-tail dependence, 252 days',
    'tail_dn_1y': 'P(r<q10(r) | m<q10(m)), empirical lower-tail dependence, 252 days',
    'es_beta': 'expected-shortfall downside beta ρ_ES·σ_i/σ_m (α=0.4, w=0.5, 245 days)',
    'downside_beta': 'Cov(r,m|m<μ_m)/Var(m|m<μ_m), 245 days'}, lookback=252, proxy=MKTP)
def f_tail_es_beta(P):
    pos = P.week_pos
    R = sliding(P.RET.values, pos, 252)
    M = sliding(P.MKT.values[:, None], pos, 252)[:, :, 0]
    W, n, N = R.shape
    out = {k: np.full((W, N), np.nan) for k in ('tail_up_1y', 'tail_dn_1y', 'es_beta', 'downside_beta')}
    for j in range(W):
        r, m = R[j], M[j]
        okm = np.isfinite(m)
        if okm.sum() < 200:
            continue
        ok = np.isfinite(r) & okm[:, None]
        cnt = ok.sum(0)
        good = cnt >= 200
        rr = np.where(ok, r, np.nan)
        q9, q1 = np.nanquantile(rr, 0.9, axis=0), np.nanquantile(rr, 0.1, axis=0)
        m9, m1 = np.nanquantile(m, 0.9), np.nanquantile(m, 0.1)
        up_m, dn_m = (m > m9)[:, None], (m < m1)[:, None]
        out['tail_up_1y'][j] = np.where(good, ((rr > q9) & up_m).sum(0) / np.maximum(up_m.sum(), 1), np.nan)
        out['tail_dn_1y'][j] = np.where(good, ((rr < q1) & dn_m).sum(0) / np.maximum(dn_m.sum(), 1), np.nan)
        # ES beta on last 245 obs
        r2, m2 = rr[-245:], m[-245:]
        p2 = 0.5 * r2 + 0.5 * m2[:, None]

        def es(x):
            q = np.nanquantile(x, 0.4, axis=0)
            return np.nanmean(np.where(x <= q, x, np.nan), axis=0)
        ei, em, ep = es(r2), es(m2[:, None])[0], es(p2)
        mi, mmu, mp_ = np.nanmean(r2, 0), np.nanmean(m2), np.nanmean(p2, 0)
        num = (ep - mp_) ** 2 - 0.25 * (ei - mi) ** 2 - 0.25 * (em - mmu) ** 2
        den = 2 * 0.25 * (ei - mi) * (em - mmu)
        rho = num / den
        out['es_beta'][j] = np.where(good, rho * np.nanstd(r2, 0) / np.nanstd(m2), np.nan)
        d = m2 < mmu
        rd, md = r2[d], m2[d]
        cov = np.nanmean((rd - np.nanmean(rd, 0)) * (md - md.mean())[:, None], 0)
        out['downside_beta'][j] = np.where(good, cov / md.var(), np.nan)
    return {k: P.weekly_frame(v) for k, v in out.items()}


# =============================================================================
# Extremes / price position
# =============================================================================
@family('extremes', 'Extremes / price position', 'George-Hwang (2004); Bali-Cakici-Whitelaw (2011)', {
    'high52': 'C / max(C, 252) (distance to the 52-week high)',
    'max_1m': 'largest daily return over 21 days (MAX)', 'max5_1m': 'mean of the 5 largest daily returns over 21 days',
    'high_age_20': 'days since the 20-day high',
    'aroon_up_20': '100(20-d_H)/20', 'aroon_dn_20': '100(20-d_L)/20',
    'ulcer_20': '√mean_20(R_k²), R_k=100(C_k-MAX_20(C))/MAX_20(C)'}, lookback=252)
def f_extremes(P):
    from numpy.lib.stride_tricks import sliding_window_view
    C, r = P.C, P.RET
    v = np.vstack([np.full((20, r.shape[1]), np.nan), r.values])
    win = sliding_window_view(v, 21, axis=0)              # T, N, 21
    s = np.sort(np.where(np.isfinite(win), win, -np.inf), axis=-1)[..., -5:]
    cnt = np.isfinite(win).sum(-1)
    s = np.where(np.isfinite(s), s, np.nan)
    top5 = pd.DataFrame(np.where(cnt >= 17, np.nanmean(s, -1), np.nan), index=r.index, columns=r.columns)
    dd = 100 * (C - TSMAX(C, 20)) / TSMAX(C, 20)
    # TSARG* return the window position 1 (oldest) .. 20 (today); Aroon = 100 (n - days_since)/n
    return {'high52': C / TSMAX(C, 252), 'max_1m': TSMAX(r, 21), 'max5_1m': top5,
            'high_age_20': 20 - TSARGMAX(C, 20), 'aroon_up_20': 100 * TSARGMAX(P.H, 20) / 20,
            'aroon_dn_20': 100 * TSARGMIN(P.L, 20) / 20, 'ulcer_20': np.sqrt(MA(dd ** 2, 20))}


# =============================================================================
# Volume / liquidity
# =============================================================================
@family('liquidity', 'Volume / liquidity', 'Amihud (2002); Datar-Naik-Radcliffe (1998); Chordia-Subrahmanyam-Anshuman (2001)', {
    'pv_corr_10': 'Corr_10(C, turnover) (price-volume correlation)',
    'log_amt_20': 'log(MA20(dollar volume)) (size proxy)', 'amt_cv_20': 'Std20(dollar volume)/MA20(dollar volume)',
    'log_amt_std_36m': 'log(Std_36m(monthly dollar volume))',
    'illiq_20': 'mean_20(|r|/dollar volume)', 'illiq_60': 'mean_60(|r|/dollar volume)', 'illiq_252': 'mean_252(|r|/dollar volume)',
    'turn_5': 'MA5(turnover)', 'turn_1m': 'MA21(turnover)', 'turn_3m': 'MA63(turnover)',
    'turn_bias_1m': 'T_1m/T_24m-1', 'turn_bias_3m': 'T_3m/T_24m-1',
    'turn_std_1m': 'Std21(turnover)', 'turn_std_bias_1m': 'ST_1m/ST_24m-1',
    'davol_5': 'VOL5/VOL120', 'davol_20': 'VOL20/VOL120',
    'pct_turn20': 'mean_20(τ_d/b_d-1), b_d = mean turnover of the previous 40 days',
    'torange_1m': 'max_21(turnover)-min_21(turnover) (turnover range)'}, lookback=756, proxy=TURN)
def f_liquidity(P):
    u, A, r = P.RV, P.AMT, P.RET
    amt_m = A.groupby(P.dates.to_period('M')).sum()
    amt_std = np.log(amt_m.rolling(36, min_periods=30).std())
    T24, ST24 = MA(u, 504), STD(u, 504)
    illiq = (r.abs() / A.replace(0, np.nan)) * 1e9
    b = MA(u.shift(1), 40)
    return {'pv_corr_10': CORR(P.C, u, 10), 'log_amt_20': np.log(MA(A, 20)),
            'amt_cv_20': STD(A, 20) / MA(A, 20),
            'log_amt_std_36m': P.to_daily(pd.DataFrame(amt_std.values, columns=P.tickers)),
            'illiq_20': MA(illiq, 20), 'illiq_60': MA(illiq, 60), 'illiq_252': MA(illiq, 252),
            'turn_5': MA(u, 5), 'turn_1m': MA(u, 21), 'turn_3m': MA(u, 63),
            'turn_bias_1m': MA(u, 21) / T24 - 1, 'turn_bias_3m': MA(u, 63) / T24 - 1,
            'turn_std_1m': STD(u, 21), 'turn_std_bias_1m': STD(u, 21) / ST24 - 1,
            'davol_5': MA(u, 5) / MA(u, 120), 'davol_20': MA(u, 20) / MA(u, 120),
            'pct_turn20': MA(u / b - 1, 20), 'torange_1m': TSMAX(u, 21) - TSMIN(u, 21)}


@family('utr', 'Volume / liquidity', '', {
    'utr': 'ascending rank a of turnover stability (Std20 of turnover); lower half: a + descending turnover rank, '
           'upper half: a + ascending turnover rank'}, lookback=252, proxy=TURN + '; not size-neutralised')
def f_utr(P):
    u = P.RV
    st, tn = STD(u, 20).values[P.week_pos], MA(u, 20).values[P.week_pos]
    out = np.full(st.shape, np.nan)
    for j in range(st.shape[0]):
        ok = np.isfinite(st[j]) & np.isfinite(tn[j])
        if ok.sum() < 20:
            continue
        idx = np.flatnonzero(ok)
        a = pd.Series(st[j, idx]).rank(method='first').values
        half = len(idx) / 2.0
        g1, g2 = a <= half, a > half
        t = pd.Series(tn[j, idx])
        res = np.empty(len(idx))
        res[g1] = a[g1] + t[g1].rank(ascending=False, method='first').values
        res[g2] = a[g2] + t[g2].rank(ascending=True, method='first').values
        out[j, idx] = res
    return {'utr': P.weekly_frame(out)}


@family('turn_position', 'Volume / liquidity', '', {
    'turn_lowpos_20': 'last 20 days split into 5 groups by close; turnover share of the lowest-price group',
    'turn_highpos_20': 'turnover share of the highest-price group'}, lookback=20, proxy=TURN + '; not size-neutralised')
def f_turn_position(P):
    pos = P.week_pos
    Cw, Uw = sliding(P.C.values, pos, 20), sliding(P.RV.values, pos, 20)
    order = np.argsort(np.where(np.isfinite(Cw), Cw, np.inf), axis=1)
    us = np.take_along_axis(Uw, order, axis=1)
    tot = np.nansum(Uw, 1)
    ok = np.isfinite(Cw).sum(1) == 20
    lo = np.where(ok, np.nansum(us[:, :4], 1) / tot, np.nan)
    hi = np.where(ok, np.nansum(us[:, 16:], 1) / tot, np.nan)
    return {'turn_lowpos_20': P.weekly_frame(lo), 'turn_highpos_20': P.weekly_frame(hi)}


@family('volume_tech', 'Volume / liquidity', 'Granville (1963) OBV; Qlib Alpha158 (Yang et al. 2020)', {
    'obv_ratio_20': 'Σ_20 V·sign(ΔC) / Σ_20 V (normalised OBV)',
    'vr_26': '100 Σ_26 V·1[C>C_{-1}] / Σ_26 V·1[C≤C_{-1}]',
    'vrsi_6': '100 SMA(max(ΔV,0),6)/SMA(|ΔV|,6)',
    'vroc_12': '100(V-V_{-12})/V_{-12}',
    'vosc': '100(MA12(V)-MA26(V))/MA26(V)',
    'vmacd': '(EMA12(V)-EMA26(V)-EMA9(DIF)) / EMA26(V)',
    'vema_ratio': 'EMA20(V)/V', 'vstd_cv_20': 'Std20(V)/MA20(V)',
    'mfi_14': 'money flow index MFI(14)', 'cord_20': 'Corr20(C/C_{-1}, log(V/V_{-1}+1))',
    'klinger': 'EMA6(EMA55(SV)-EMA34(SV)) / EMA55(|SV|), SV = V·sign(ΔTYP)',
    'chaikin_co': '(EMA3(AD)-EMA10(AD)) / MA20(V), AD = V((C-L)-(H-C))/(H-L)'}, lookback=60,
    proxy='volume-level indicators are normalised by the volume level')
def f_volume_tech(P):
    V, C, H, L = P.V, P.C, P.H, P.L
    dV = V.diff()
    up = (C > C.shift(1)).astype(float)
    TYP = (H + L + C) / 3
    SV = V * np.sign(TYP.diff())
    mf_up = SUM((TYP > TYP.shift(1)) * TYP * V, 14)
    mf_dn = SUM((TYP < TYP.shift(1)) * TYP * V, 14)
    AD = V * ((C - L) - (H - C)) / (H - L).replace(0, np.nan)
    dif = EMA(V, 12) - EMA(V, 26)
    return {'obv_ratio_20': SUM(V * np.sign(C.diff()), 20) / SUM(V, 20),
            'vr_26': 100 * SUM(V * up, 26) / SUM(V * (1 - up), 26).replace(0, np.nan),
            'vrsi_6': 100 * SMA(dV.clip(lower=0), 6) / SMA(dV.abs(), 6),
            'vroc_12': 100 * (V - V.shift(12)) / V.shift(12).replace(0, np.nan),
            'vosc': 100 * (MA(V, 12) - MA(V, 26)) / MA(V, 26),
            'vmacd': (dif - EMA(dif, 9)) / EMA(V, 26), 'vema_ratio': EMA(V, 20) / V.replace(0, np.nan),
            'vstd_cv_20': STD(V, 20) / MA(V, 20),
            'mfi_14': 100 - 100 / (1 + mf_up / mf_dn.replace(0, np.nan)),
            'cord_20': CORR(C / C.shift(1), np.log(V / V.shift(1).replace(0, np.nan) + 1), 20),
            'klinger': EMA(EMA(SV, 55) - EMA(SV, 34), 6) / EMA(SV.abs(), 55),
            'chaikin_co': (EMA(AD, 3) - EMA(AD, 10)) / MA(V, 20)}


# =============================================================================
# K-line / intraday shape
# =============================================================================
@family('kline', 'Candlestick / intraday', 'Qlib Alpha158 KBAR (Yang et al. 2020)', {
    'ho_1m': 'mean_21 log(H/O) (open-to-high run-up)', 'cl_1m': 'mean_21 log(C/L) (recovery from the low)',
    'vc_1m': 'mean_21 log(VWAP/C) (close vs average price)',
    'candle_up_mean': '20-day mean of upper candle shadow / MA5', 'candle_up_std': 'its 20-day std',
    'candle_lo_mean': '20-day mean of lower candle shadow / MA5', 'candle_lo_std': 'its 20-day std',
    'will_up_mean': '20-day mean of Williams upper shadow (H-C) / MA5', 'will_up_std': 'its 20-day std',
    'will_lo_mean': '20-day mean of Williams lower shadow (C-L) / MA5', 'will_lo_std': 'its 20-day std',
    'kmid_5d': '(C-O_5)/O_5, 5-day bar', 'klen_5d': '(H_5-L_5)/O_5', 'kup_5d': '(H_5-max(O_5,C))/O_5',
    'klow_5d': '(min(O_5,C)-L_5)/O_5', 'ksft_5d': '(2C-H_5-L_5)/O_5'}, lookback=25, proxy=VWAPP)
def f_kline(P):
    O, H, L, C = P.O, P.H, P.L, P.C
    out = {'ho_1m': MA(np.log(H / O), 21), 'cl_1m': MA(np.log(C / L), 21), 'vc_1m': MA(np.log(P.VWAP / C), 21)}
    shadows = {'candle_up': H - np.maximum(O, C), 'candle_lo': np.minimum(O, C) - L,
               'will_up': H - C, 'will_lo': C - L}
    for k, X in shadows.items():
        Xt = X / MA(X, 5).replace(0, np.nan)
        out[f'{k}_mean'] = MA(Xt, 20)
        out[f'{k}_std'] = STD(Xt, 20)
    O5, H5, L5 = O.shift(4), TSMAX(H, 5), TSMIN(L, 5)
    out.update({'kmid_5d': (C - O5) / O5, 'klen_5d': (H5 - L5) / O5, 'kup_5d': (H5 - np.maximum(O5, C)) / O5,
                'klow_5d': (np.minimum(O5, C) - L5) / O5, 'ksft_5d': (2 * C - H5 - L5) / O5})
    return out


@family('overnight', 'Candlestick / intraday', 'Lou-Polk-Skouras (2019)', {
    'coin_cc': 'F^corr(r^cc) = ½(F^vol + F^turn) (close-to-close reversal)', 'coin_oc': 'F^corr(r^oc) (intraday reversal)',
    'coin_co': 'F^corr(x), x = |r^co - cross-sectional mean| (overnight reversal)', 'team_coin': 'equal-weight average of the three',
    'tow_nr_1m': 'frequency of 1[r^co>0, r^oc<0] over 21 days', 'tow_pr_1m': 'frequency of 1[r^co<0, r^oc>0] over 21 days',
    'tow_ab_nr': 'NR_21/NR_252', 'tow_ab_pr': 'PR_21/PR_252',
    'overnight_ret_1m': 'Σ_21 overnight returns', 'intraday_ret_1m': 'Σ_21 intraday returns'}, lookback=252,
    proxy=TURN + '; overnight/intraday tug-of-war on rolling 21/252-day windows')
def f_overnight(P):
    O, C, r = P.O, P.C, P.RET
    roc = C / O - 1
    rco = (1 + r) / (1 + roc) - 1
    rcc = r
    x = (rco.sub(rco.mean(axis=1), axis=0)).abs()
    dtau = P.RV.diff()

    def h(u):
        return np.sign(u.sub(u.mean(axis=1), axis=0))

    def fcorr(series, turn_weight):
        fvol = h(STD(series, 20)) * MA(series, 20)
        fturn = MA(turn_weight * series, 20)
        return 0.5 * (fvol + fturn)
    q = (dtau.shift(1).sub(dtau.shift(1).mean(axis=1), axis=0)).abs()
    out = {'coin_cc': fcorr(rcc, h(dtau)), 'coin_oc': fcorr(roc, h(dtau)), 'coin_co': fcorr(x, h(q))}
    out['team_coin'] = (out['coin_cc'] + out['coin_oc'] + out['coin_co']) / 3
    nr = ((rco > 0) & (roc < 0)).astype(float).where(r.notna())
    pr = ((rco < 0) & (roc > 0)).astype(float).where(r.notna())
    out.update({'tow_nr_1m': MA(nr, 21), 'tow_pr_1m': MA(pr, 21),
                'tow_ab_nr': MA(nr, 21) / MA(nr, 252).replace(0, np.nan),
                'tow_ab_pr': MA(pr, 21) / MA(pr, 252).replace(0, np.nan),
                'overnight_ret_1m': SUM(np.log1p(rco), 21), 'intraday_ret_1m': SUM(np.log1p(roc), 21)})
    return out


# =============================================================================
# Classic technical indicators
# =============================================================================
@family('tech_trend', 'Technical indicators', 'Achelis (2000), Technical Analysis from A to Z', {
    'acd_6': 'ACD_6/C (accumulation/distribution)', 'acd_20': 'ACD_20/C', 'adtm_20': 'dynamic momentum ADTM(20)',
    'arc_20': 'SMA(C_{-1}/C_{-21},20,1)', 'ar_20': '100Σ(H-O)/Σ(O-L), 20 days',
    'br_20': '100Σmax(0,H-C_{-1})/Σmax(0,C_{-1}-L), 20 days',
    'atr_12': 'MA12(TR)/C', 'atr_20': 'MA20(TR)/C', 'bbi_close': '(MA3+MA6+MA12+MA24)/4/C',
    'bias_6': '100(C-MA6)/MA6', 'bias_12': '100(C-MA12)/MA12', 'bias_24': '100(C-MA24)/MA24',
    'cr_20': '100Σmax(0,H-MID_{-1})/Σmax(0,MID_{-1}-L), 20 days',
    'chaikin_cv': '100(EMA10(H-L)-EMA10(H-L)_{-10})/EMA10(H-L)_{-10}',
    'cmo_10': '100(SU-SD)/(SU+SD), 10 days', 'coppock': 'WMA10(ROC14+ROC11) (classic parameters, daily)',
    'dbcd': 'SMA(BIAS5-BIAS5_{-16},17,1)', 'ddi_13': 'DIZ-DIF, 13 days'}, lookback=60,
    proxy='price-level indicators are divided by the close for cross-sectional comparability; standard default parameters')
def f_tech_trend(P):
    O, H, L, C = P.O, P.H, P.L, P.C
    LC = C.shift(1)
    D = C - np.where(C > LC, np.minimum(L, LC), np.maximum(H, LC))
    D = pd.DataFrame(np.where(C != LC, D, 0.0), index=C.index, columns=C.columns).where(C.notna())
    dtm = pd.DataFrame(np.where(O <= O.shift(1), 0.0, np.maximum(H - O, O - O.shift(1))), index=C.index, columns=C.columns)
    dbm = pd.DataFrame(np.where(O >= O.shift(1), 0.0, np.maximum(O - L, O.shift(1) - O)), index=C.index, columns=C.columns)
    stm, sbm = SUM(dtm, 20), SUM(dbm, 20)
    adtm = pd.DataFrame(np.where(stm > sbm, (stm - sbm) / stm, np.where(stm == sbm, 0.0, (stm - sbm) / sbm)),
                        index=C.index, columns=C.columns)
    TR = np.maximum(np.maximum(H - L, (LC - H).abs()), (LC - L).abs())
    MID = (H + L + C) / 3
    hl = H - L
    e10 = EMA(hl, 10)
    su, sd = SUM((C - LC).clip(lower=0), 10), SUM((LC - C).clip(lower=0), 10)
    roc = lambda n: 100 * (C - C.shift(n)) / C.shift(n)
    bias5 = (C - MA(C, 5)) / MA(C, 5)
    U = np.maximum((H - L.shift(1)).abs(), (L - L.shift(1)).abs())
    s = H + L
    dmz = U * (s > s.shift(1))
    dmf = U * (s < s.shift(1))
    z, f = SUM(dmz, 13), SUM(dmf, 13)
    return {'acd_6': SUM(D, 6) / C, 'acd_20': SUM(D, 20) / C, 'adtm_20': adtm,
            'arc_20': SMA(C.shift(1) / C.shift(21), 20, 1), 'ar_20': 100 * SUM(H - O, 20) / SUM(O - L, 20),
            'br_20': 100 * SUM((H - LC).clip(lower=0), 20) / SUM((LC - L).clip(lower=0), 20),
            'atr_12': MA(TR, 12) / C, 'atr_20': MA(TR, 20) / C,
            'bbi_close': (MA(C, 3) + MA(C, 6) + MA(C, 12) + MA(C, 24)) / 4 / C,
            'bias_6': 100 * (C / MA(C, 6) - 1), 'bias_12': 100 * (C / MA(C, 12) - 1), 'bias_24': 100 * (C / MA(C, 24) - 1),
            'cr_20': 100 * SUM((H - MID.shift(1)).clip(lower=0), 20) / SUM((MID.shift(1) - L).clip(lower=0), 20),
            'chaikin_cv': 100 * (e10 - e10.shift(10)) / e10.shift(10),
            'cmo_10': 100 * (su - sd) / (su + sd), 'coppock': DECAY(roc(14) + roc(11), 10),
            'dbcd': SMA(bias5 - bias5.shift(16), 17, 1), 'ddi_13': (z - f) / (z + f)}


@family('tech_osc', 'Technical indicators', 'Wilder (1978); Achelis (2000); Ehlers (2001) on LLT filters', {
    'pdi_14': '+DI(14)', 'mdi_14': '-DI(14)', 'adx_14': 'ADX(14,6)', 'adxr_14': '(ADX+ADX_{-6})/2',
    'elder_13': '(BULL-BEAR)/C, n=13', 'kdj_k': 'K=SMA(RSV9,3,1)', 'kdj_j': 'J=3K-2D',
    'maclose_5': 'MA5/C', 'maclose_60': 'MA60/C', 'maclose_120': 'MA120/C', 'maclose_250': 'MA250/C',
    'llt_20': 'LLT(20)/C', 'macd_dif': '(EMA12-EMA26)/C', 'macd_hist': '2(DIF-DEA)/C',
    'mtmma_12': 'SMA(C-C_{-12},12,1)/C', 'mass_9': 'EMA9(H-L)/EMA9(EMA9(H-L))', 'psy_12': 'share of up days over 12 days',
    'rccd': 'RCCD(59,21,28)', 'rsi_6': 'RSI(6)', 'rsi_14d': 'RSI(14), daily', 'rvi_10': 'RVI(10)',
    'stochrsi_14': '(RSI-min14 RSI)/(max14 RSI-min14 RSI)', 'tema_20': 'TEMA20(log C)-log C',
    'trix_12': 'TRIX(12), triple EMA of the price (a log-price version would depend on the split adjustment)',
    'pamd_20': 'MA20(|C-MA20|)/C', 'slope_c_20': 'slope of the close on time over 20 days / C', 'slope_ma_20': '20-day slope of MA20 / C',
    'rsqr_20': 'R² of the close on time, 20 days', 'rsqr_60': 'same, 60 days', 'asi_20': 'Σ_20 SI (accumulative swing index)'},
    lookback=260, proxy='price-level indicators are divided by the close; standard default parameters')
def f_tech_osc(P):
    O, H, L, C = P.O, P.H, P.L, P.C
    LC = C.shift(1)
    TR = np.maximum(np.maximum(H - L, (H - LC).abs()), (L - LC).abs())
    tri = SUM(TR, 14)
    HD, LD = H - H.shift(1), L.shift(1) - L
    pdi = 100 * SUM(HD.where((HD > 0) & (HD > LD), 0.0), 14) / tri
    mdi = 100 * SUM(LD.where((LD > 0) & (LD > HD), 0.0), 14) / tri
    adx = MA(100 * (mdi - pdi).abs() / (mdi + pdi), 6)
    rsv = 100 * (C - TSMIN(L, 9)) / (TSMAX(H, 9) - TSMIN(L, 9))
    K = SMA(rsv, 3, 1)
    Dk = SMA(K, 3, 1)
    # LLT
    a = 2.0 / 21
    Cv = C.values
    llt = np.full_like(Cv, np.nan)
    llt[:2] = Cv[:2]
    for t in range(2, len(Cv)):
        prev1, prev2 = llt[t - 1], llt[t - 2]
        prev1 = np.where(np.isfinite(prev1), prev1, Cv[t - 1])
        prev2 = np.where(np.isfinite(prev2), prev2, Cv[t - 2])
        llt[t] = ((2 - 2 * a) * prev1 - (1 - a) ** 2 * prev2 + (a - a * a / 4) * Cv[t]
                  + (a * a / 2) * Cv[t - 1] - (a - 3 * a * a / 4) * Cv[t - 2])
    llt = pd.DataFrame(llt, index=C.index, columns=C.columns)
    dif = EMA(C, 12) - EMA(C, 26)
    dea = EMA(dif, 9)
    hl = H - L
    e9 = EMA(hl, 9)

    def rsi(n):
        d = C - LC
        return 100 * SMA(d.clip(lower=0), n, 1) / SMA(d.abs(), n, 1)
    r14 = rsi(14)
    sc = STD(C, 10)
    upv, dnv = sc.where(C > LC, 0.0), sc.where(C <= LC, 0.0)
    au, ad = SMA(upv, 10, 1), SMA(dnv, 10, 1)
    lc = np.log(C)
    e1 = EMA(lc, 20)
    e2 = EMA(e1, 20)
    e3 = EMA(e2, 20)
    t1 = EMA(EMA(EMA(C, 12), 12), 12)          # TRIX on price (log-price version is level-dependent)
    rc = C / C.shift(59)
    arc1 = SMA(rc.shift(1), 59, 1)
    rdif = MA(arc1.shift(1), 21) - MA(arc1.shift(1), 28)
    # ASI (Wilder's accumulative swing index)
    AA, BB = (H - LC).abs(), (L - LC).abs()
    CC, DD = (H - L.shift(1)).abs(), (LC - O.shift(1)).abs()
    R = pd.DataFrame(np.where((AA > BB) & (AA > CC), AA + BB / 2 + DD / 4,
                              np.where((BB > AA) & (BB > CC), BB + AA / 2 + DD / 4, CC + DD / 4)),
                     index=C.index, columns=C.columns)
    X = (C - LC) + (C - O) / 2 + (LC - O.shift(1))
    SI = X / R.replace(0, np.nan)
    return {'pdi_14': pdi, 'mdi_14': mdi, 'adx_14': adx, 'adxr_14': (adx + adx.shift(6)) / 2,
            'elder_13': ((H - EMA(C, 13)) - (L - EMA(C, 13))) / C, 'kdj_k': K, 'kdj_j': 3 * K - 2 * Dk,
            'maclose_5': MA(C, 5) / C, 'maclose_60': MA(C, 60) / C, 'maclose_120': MA(C, 120) / C,
            'maclose_250': MA(C, 250) / C, 'llt_20': llt / C, 'macd_dif': dif / C, 'macd_hist': 2 * (dif - dea) / C,
            'mtmma_12': SMA(C - C.shift(12), 12, 1) / C, 'mass_9': e9 / EMA(e9, 9),
            'psy_12': 100 * MA((C > LC).astype(float).where(C.notna()), 12),
            'rccd': SMA(rdif, 59, 1), 'rsi_6': rsi(6), 'rsi_14d': r14, 'rvi_10': 100 * au / (au + ad),
            'stochrsi_14': (r14 - TSMIN(r14, 14)) / (TSMAX(r14, 14) - TSMIN(r14, 14)),
            'tema_20': 3 * e1 - 3 * e2 + e3 - lc, 'trix_12': t1 / t1.shift(1) - 1,
            'pamd_20': MA((C - MA(C, 20)).abs(), 20) / C, 'slope_c_20': SLOPE(C, 20) / C,
            'slope_ma_20': SLOPE(MA(C, 20), 20) / C, 'rsqr_20': RSQR(C, 20), 'rsqr_60': RSQR(C, 60),
            'asi_20': SUM(SI, 20)}


@family('tech_cci_hurst', 'Technical indicators', 'Lambert (1980) CCI; Hurst (1951)', {
    'cci_14': '(TYP-MA14 TYP)/(0.015·AVEDEV14 TYP)',
    'hurst_rs_60': 'rescaled range (max Z-min Z)/Std(P), 60 days'}, lookback=60)
def f_tech_cci_hurst(P):
    TYP = (P.H + P.L + P.C) / 3
    pos = P.week_pos
    W = sliding(TYP.values, pos, 14)
    mu = np.nanmean(W, 1)
    avedev = np.nanmean(np.abs(W - mu[:, None, :]), 1)
    cci = (W[:, -1] - mu) / (0.015 * avedev)
    Pw = sliding(P.C.values, pos, 60)
    Z = np.cumsum(Pw - np.nanmean(Pw, 1, keepdims=True), axis=1)
    rs = (np.nanmax(Z, 1) - np.nanmin(Z, 1)) / np.nanstd(Pw, 1, ddof=1)
    ok = np.isfinite(Pw).sum(1) == 60
    return {'cci_14': P.weekly_frame(cci), 'hurst_rs_60': P.weekly_frame(np.where(ok, rs, np.nan))}


# =============================================================================
# Formulaic price-volume factors in the style of genetic-programming search
# =============================================================================
@family('gp_formulaic', 'Formulaic price-volume', '', {
    'gp_alpha1': 'Corr10(VWAP/H, H)', 'gp_alpha2': 'Sum20(Rank(Corr20(H,L)))', 'gp_alpha3': '-Std5(V)',
    'gp_alpha4': '-Rank(Cov10(H,V))·Rank(Std10(H))', 'gp_alpha5': '-Sum5(Rank(Cov5(H,V)))·Rank(Std5(H))',
    'gp_alpha6': 'Sum5((H+L)/C)'}, lookback=40, proxy=VWAPP)
def f_gp_formulaic(P):
    H, L, C, V = P.H, P.L, P.C, P.V
    return {'gp_alpha1': CORR(P.VWAP / H, H, 10), 'gp_alpha2': SUM(RANK(CORR(H, L, 20)), 20),
            'gp_alpha3': -STD(V, 5), 'gp_alpha4': -RANK(COV(H, V, 10)) * RANK(STD(H, 10)),
            'gp_alpha5': -SUM(RANK(COV(H, V, 5)), 5) * RANK(STD(H, 5)), 'gp_alpha6': SUM((H + L) / C, 5)}


# =============================================================================
# Relations / networks (sector, industry, geography, correlation network)
# =============================================================================
@family('relations', 'Relations / networks', 'Moskowitz-Grinblatt (1999); Hou (2007); Pirinsky-Wang (2006); Pu et al. (2023)', {
    'sec_mom_1m': 'mean 21-day return of the other stocks in the same sector (sector momentum)',
    'sec_mom_3m': 'mean 63-day return of the other stocks in the same sector',
    'ind_mom_1m': 'mean 21-day return of the other stocks in the same industry',
    'inducorr': 'mean 21-day return correlation with same-sector stocks',
    'inducorr_p': 'mean Corr(R⁺_i,R⁺_j)', 'inducorr_n': 'mean Corr(R⁻_i,R⁻_j)', 'inducorr_chg': 'ρ_1m-ρ_3m',
    'geogcorr': 'mean 21-day return correlation with stocks in the same state but a different sector',
    'geogcorr_p': 'mean Corr(R⁺,R⁺)', 'geogcorr_n': 'mean Corr(R⁻,R⁻)', 'geogcorr_chg': 'ρ_1m-ρ_3m',
    'net_degree': 'degree in the return-correlation network (t-12m..t-1m, top-10% |ρ| edges)',
    'net_eigcent': 'eigenvector centrality in that network', 'net_spill_20': 'mean 20-day return of network neighbours (spill-over)'},
    lookback=252, proxy='sector/industry from the metadata snapshot; geography = US state of the headquarters')
def f_relations(P):
    pos = P.week_pos
    lt = P.TRI
    r21 = (lt - lt.shift(21)).values[pos]
    r63 = (lt - lt.shift(63)).values[pos]
    W, N = r21.shape
    sec, ind, st = P.sector, P.industry, P.state
    S_sec = (sec[:, None] == sec[None, :]).astype(float)
    S_ind = (ind[:, None] == ind[None, :]).astype(float)
    S_geo = ((st[:, None] == st[None, :]) & (sec[:, None] != sec[None, :])).astype(float)
    for S in (S_sec, S_ind):
        np.fill_diagonal(S, 0.0)

    def peer_mean(x, S):
        ok = np.isfinite(x)
        num = np.where(ok, x, 0.0) @ S.T
        den = ok.astype(float) @ S.T
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    out = {'sec_mom_1m': peer_mean(r21, S_sec), 'sec_mom_3m': peer_mean(r63, S_sec),
           'ind_mom_1m': peer_mean(r21, S_ind)}
    keys = ['inducorr', 'inducorr_p', 'inducorr_n', 'inducorr_chg', 'geogcorr', 'geogcorr_p',
            'geogcorr_n', 'geogcorr_chg', 'net_degree', 'net_eigcent', 'net_spill_20']
    for k in keys:
        out[k] = np.full((W, N), np.nan)
    R = P.RET.values
    r20 = (lt - lt.shift(20)).values[pos]

    def corrmat(X):
        ok = np.isfinite(X).all(0)
        Xc = X[:, ok] - X[:, ok].mean(0)
        sd = Xc.std(0)
        good = sd > 0
        idx = np.flatnonzero(ok)[good]
        Z = Xc[:, good] / sd[good]
        Cm = Z.T @ Z / len(Z)
        return idx, Cm

    def avg_peer_corr(idx, Cm, S):
        Ss = S[np.ix_(idx, idx)]
        cnt = Ss.sum(1)
        return idx, np.where(cnt > 0, (Cm * Ss).sum(1) / np.maximum(cnt, 1), np.nan)
    for j, p in enumerate(pos):
        if p < 252:
            continue
        X1, X3 = R[p - 20:p + 1], R[p - 62:p + 1]
        for tag, S in (('inducorr', S_sec), ('geogcorr', S_geo)):
            i1, c1 = corrmat(X1)
            _, v1 = avg_peer_corr(i1, c1, S)
            out[tag][j, i1] = v1
            ip, cp = corrmat(np.clip(X1, 0, None))
            out[tag + '_p'][j, ip] = avg_peer_corr(ip, cp, S)[1]
            iN, cN = corrmat(np.clip(X1, None, 0))
            out[tag + '_n'][j, iN] = avg_peer_corr(iN, cN, S)[1]
            i3, c3 = corrmat(X3)
            _, v3 = avg_peer_corr(i3, c3, S)
            m3 = pd.Series(v3, index=i3)
            m1 = pd.Series(v1, index=i1)
            common = m1.index.intersection(m3.index)
            out[tag + '_chg'][j, common] = (m1[common] - m3[common]).values
        # correlation network on t-252..t-21
        Xn = R[p - 251:p - 20]
        idx, Cm = corrmat(Xn)
        if len(idx) < 30:
            continue
        A = np.abs(Cm)
        np.fill_diagonal(A, 0.0)
        thr = np.quantile(A[np.triu_indices(len(idx), 1)], 0.9)
        E = (A >= thr).astype(float)
        out['net_degree'][j, idx] = E.sum(1) / (len(idx) - 1)
        vals, vecs = np.linalg.eigh(E)
        v = np.abs(vecs[:, -1])
        out['net_eigcent'][j, idx] = v / v.max()
        x = r20[j, idx]
        ok = np.isfinite(x)
        den = E[:, ok].sum(1)
        out['net_spill_20'][j, idx] = np.where(den > 0, E[:, ok] @ x[ok] / np.maximum(den, 1), np.nan)
    return {k: P.weekly_frame(v) for k, v in out.items()}


# =====================================================================================================================
# 7. Alpha101 families
# =====================================================================================================================
# Alpha101 (Kakushadze 2016, "101 Formulaic Alphas", Wilmott).
#
# Conventions: RETURNS = daily total return; VOLUME = share volume; ADVn = mean share volume over
# n days; VWAP ≈ typical price (H+L+C)/3; indneutralize uses the sector label. Fractional windows
# are floored. Alpha#56 needs market cap and is excluded.
def _ctx(P):
    O, H, L, C, V, VW, R = P.O, P.H, P.L, P.C, P.V, P.VWAP, P.RET
    adv = lambda n: MA(V, n)
    ind = lambda x: INDNEUT(x, P.sector)
    return O, H, L, C, V, VW, R, adv, ind


def _f(x):
    return x.astype(float)


A = {}


def a(n):
    def deco(fn):
        A[n] = fn
        return fn
    return deco


@a(1)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    x = WHERE(R < 0, STD(R, 20), C, C)
    return RANK(TSARGMAX(SIGNEDPOWER(x, 2.0), 5)) - 0.5


@a(2)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return -CORR(RANK(DELTA(LOG(V), 2)), RANK((C - O) / O), 6)


@a(3)
def _(P):
    O, H, L, C, V, *_ = _ctx(P)
    return -CORR(RANK(O), RANK(V), 10)


@a(4)
def _(P):
    return -TSRANK(RANK(P.L), 9)


@a(5)
def _(P):
    O, H, L, C, V, VW, *_ = _ctx(P)
    return RANK(O - SUM(VW, 10) / 10) * (-ABS(RANK(C - VW)))


@a(6)
def _(P):
    return -CORR(P.O, P.V, 10)


@a(7)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    d7 = DELTA(C, 7)
    return WHERE(adv(20) < V, -TSRANK(ABS(d7), 60) * SIGN(d7), -1.0, C)


@a(8)
def _(P):
    x = SUM(P.O, 5) * SUM(P.RET, 5)
    return -RANK(x - DELAY(x, 10))


def _a9(P, n):
    d = DELTA(P.C, 1)
    return WHERE(0 < TSMIN(d, n), d, WHERE(TSMAX(d, n) < 0, d, -d, d), d)


@a(9)
def _(P):
    return _a9(P, 5)


@a(10)
def _(P):
    return RANK(_a9(P, 4))


@a(11)
def _(P):
    O, H, L, C, V, VW, *_ = _ctx(P)
    return (RANK(TSMAX(VW - C, 3)) + RANK(TSMIN(VW - C, 3))) * RANK(DELTA(V, 3))


@a(12)
def _(P):
    return SIGN(DELTA(P.V, 1)) * (-DELTA(P.C, 1))


@a(13)
def _(P):
    return -RANK(COV(RANK(P.C), RANK(P.V), 5))


@a(14)
def _(P):
    return -RANK(DELTA(P.RET, 3)) * CORR(P.O, P.V, 10)


@a(15)
def _(P):
    return -SUM(RANK(CORR(RANK(P.H), RANK(P.V), 3)), 3)


@a(16)
def _(P):
    return -RANK(COV(RANK(P.H), RANK(P.V), 5))


@a(17)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return -RANK(TSRANK(C, 10)) * RANK(DELTA(DELTA(C, 1), 1)) * RANK(TSRANK(V / adv(20), 5))


@a(18)
def _(P):
    O, C = P.O, P.C
    return -RANK(STD(ABS(C - O), 5) + (C - O) + CORR(C, O, 10))


@a(19)
def _(P):
    C = P.C
    return -SIGN((C - DELAY(C, 7)) + DELTA(C, 7)) * (1 + RANK(1 + SUM(P.RET, 250)))


@a(20)
def _(P):
    O, H, L, C = P.O, P.H, P.L, P.C
    return -RANK(O - DELAY(H, 1)) * RANK(O - DELAY(C, 1)) * RANK(O - DELAY(L, 1))


@a(21)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    m8, s8, m2 = SUM(C, 8) / 8, STD(C, 8), SUM(C, 2) / 2
    vr = V / adv(20)
    return WHERE(m8 + s8 < m2, -1.0, WHERE(m2 < m8 - s8, 1.0, WHERE(vr >= 1, 1.0, -1.0, C), C), C)


@a(22)
def _(P):
    return -(DELTA(CORR(P.H, P.V, 5), 5) * RANK(STD(P.C, 20)))


@a(23)
def _(P):
    H = P.H
    return WHERE(SUM(H, 20) / 20 < H, -DELTA(H, 2), 0.0, H)


@a(24)
def _(P):
    C = P.C
    x = DELTA(SUM(C, 100) / 100, 100) / DELAY(C, 100)
    return WHERE(x <= 0.05, -(C - TSMIN(C, 100)), -DELTA(C, 3), C)


@a(25)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return RANK(-R * adv(20) * VW * (H - C))


@a(26)
def _(P):
    return -TSMAX(CORR(TSRANK(P.V, 5), TSRANK(P.H, 5), 5), 3)


@a(27)
def _(P):
    x = RANK(SUM(CORR(RANK(P.V), RANK(P.VWAP), 6), 2) / 2.0)
    return WHERE(0.5 < x, -1.0, 1.0, x)


@a(28)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return SCALE(CORR(adv(20), L, 5) + (H + L) / 2 - C)


@a(29)
def _(P):
    C, R = P.C, P.RET
    inner = RANK(RANK(-RANK(DELTA(C - 1, 5))))
    x = RANK(RANK(SCALE(LOG(TSMIN(inner, 2)))))
    return TSMIN(PRODUCT(x, 1), 5) + TSRANK(DELAY(-R, 6), 5)


@a(30)
def _(P):
    C, V = P.C, P.V
    s = SIGN(C - DELAY(C, 1)) + SIGN(DELAY(C, 1) - DELAY(C, 2)) + SIGN(DELAY(C, 2) - DELAY(C, 3))
    return (1.0 - RANK(s)) * SUM(V, 5) / SUM(V, 20)


@a(31)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return (RANK(DECAY(-RANK(DELTA(C, 10)), 10)) + RANK(-DELTA(C, 3))
            + SIGN(SCALE(CORR(adv(20), L, 12))))


@a(32)
def _(P):
    C, VW = P.C, P.VWAP
    return SCALE(SUM(C, 7) / 7 - C) + 20 * SCALE(CORR(VW, DELAY(C, 5), 230))


@a(33)
def _(P):
    return RANK(-(1 - P.O / P.C))


@a(34)
def _(P):
    R, C = P.RET, P.C
    return RANK((1 - RANK(STD(R, 2) / STD(R, 5))) + (1 - RANK(DELTA(C, 1))))


@a(35)
def _(P):
    C, H, L, V, R = P.C, P.H, P.L, P.V, P.RET
    return TSRANK(V, 32) * (1 - TSRANK(C + H - L, 16)) * (1 - TSRANK(R, 32))


@a(36)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return (2.21 * RANK(CORR(C - O, DELAY(V, 1), 15)) + 0.7 * RANK(O - C)
            + 0.73 * RANK(TSRANK(DELAY(-R, 6), 5)) + RANK(ABS(CORR(VW, adv(20), 6)))
            + 0.6 * RANK((SUM(C, 200) / 200 - O) * (C - O)))


@a(37)
def _(P):
    O, C = P.O, P.C
    return RANK(CORR(DELAY(O - C, 1), C, 200)) + RANK(O - C)


@a(38)
def _(P):
    return -RANK(TSRANK(P.C, 10)) * RANK(P.C / P.O)


@a(39)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return -RANK(DELTA(C, 7) * (1 - RANK(DECAY(V / adv(20), 9)))) * (1 + RANK(SUM(R, 250)))


@a(40)
def _(P):
    return -RANK(STD(P.H, 10)) * CORR(P.H, P.V, 10)


@a(41)
def _(P):
    return np.sqrt(P.H * P.L) - P.VWAP


@a(42)
def _(P):
    return RANK(P.VWAP - P.C) / RANK(P.VWAP + P.C)


@a(43)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return TSRANK(V / adv(20), 20) * TSRANK(-DELTA(C, 7), 8)


@a(44)
def _(P):
    return -CORR(P.H, RANK(P.V), 5)


@a(45)
def _(P):
    C, V = P.C, P.V
    return -(RANK(SUM(DELAY(C, 5), 20) / 20) * CORR(C, V, 2) * RANK(CORR(SUM(C, 5), SUM(C, 20), 2)))


def _x46(C):
    return (DELAY(C, 20) - DELAY(C, 10)) / 10 - (DELAY(C, 10) - C) / 10


@a(46)
def _(P):
    C = P.C
    x = _x46(C)
    return WHERE(0.25 < x, -1.0, WHERE(x < 0, 1.0, -(C - DELAY(C, 1)), C), C)


@a(47)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return (RANK(1 / C) * V / adv(20)) * (H * RANK(H - C) / (SUM(H, 5) / 5)) - RANK(VW - DELAY(VW, 5))


@a(48)
def _(P):
    C = P.C
    d1 = DELTA(C, 1)
    num = INDNEUT(CORR(d1, DELTA(DELAY(C, 1), 1), 250) * d1 / C, P.sector)
    return num / SUM((d1 / DELAY(C, 1)) ** 2, 250)


@a(49)
def _(P):
    C = P.C
    return WHERE(_x46(C) < -0.1, 1.0, DELAY(C, 1) - C, C)


@a(50)
def _(P):
    return -TSMAX(RANK(CORR(RANK(P.V), RANK(P.VWAP), 5)), 5)


@a(51)
def _(P):
    C = P.C
    return WHERE(_x46(C) < -0.05, 1.0, DELAY(C, 1) - C, C)


@a(52)
def _(P):
    L, R, V = P.L, P.RET, P.V
    return ((-TSMIN(L, 5) + DELAY(TSMIN(L, 5), 5)) * RANK((SUM(R, 240) - SUM(R, 20)) / 220) * TSRANK(V, 5))


@a(53)
def _(P):
    H, L, C = P.H, P.L, P.C
    return -DELTA(((C - L) - (H - C)) / (C - L), 9)


@a(54)
def _(P):
    O, H, L, C = P.O, P.H, P.L, P.C
    return -((L - C) * O ** 5) / ((L - H) * C ** 5)


@a(55)
def _(P):
    H, L, C, V = P.H, P.L, P.C, P.V
    x = (C - TSMIN(L, 12)) / (TSMAX(H, 12) - TSMIN(L, 12))
    return -CORR(RANK(x), RANK(V), 6)


@a(57)
def _(P):
    return -(P.C - P.VWAP) / DECAY(RANK(TSARGMAX(P.C, 30)), 2)


@a(58)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return -TSRANK(DECAY(CORR(ind(VW), V, 3.92795), 7.89291), 5.50322)


@a(59)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return -TSRANK(DECAY(CORR(ind(VW * 0.728317 + VW * (1 - 0.728317)), V, 4.25197), 16.2289), 8.19648)


@a(60)
def _(P):
    H, L, C, V = P.H, P.L, P.C, P.V
    x = ((C - L) - (H - C)) / (H - L) * V
    return -(2 * SCALE(RANK(x)) - SCALE(RANK(TSARGMAX(C, 10))))


@a(61)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return _f(RANK(VW - TSMIN(VW, 16.1219)) < RANK(CORR(VW, adv(180), 17.9282)))


@a(62)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    rhs = RANK(_f((RANK(O) * 2) < (RANK((H + L) / 2) + RANK(H))))
    return -_f(RANK(CORR(VW, SUM(adv(20), 22.4101), 9.91009)) < rhs)


@a(63)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY(DELTA(ind(C), 2.25164), 8.22237))
    a2 = RANK(DECAY(CORR(VW * 0.318108 + O * (1 - 0.318108), SUM(adv(180), 37.2467), 13.557), 12.2883))
    return (a1 - a2) * -1


@a(64)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.178404
    lhs = RANK(CORR(SUM(O * w + L * (1 - w), 12.7054), SUM(adv(120), 12.7054), 16.6208))
    rhs = RANK(DELTA((H + L) / 2 * w + VW * (1 - w), 3.69741))
    return _f(lhs < rhs) * -1


@a(65)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.00817205
    lhs = RANK(CORR(O * w + VW * (1 - w), SUM(adv(60), 8.6911), 6.40374))
    return _f(lhs < RANK(O - TSMIN(O, 13.635))) * -1


@a(66)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    x = ((L * 0.96633 + L * (1 - 0.96633)) - VW) / (O - (H + L) / 2)
    return (RANK(DECAY(DELTA(VW, 3.51013), 7.23052)) + TSRANK(DECAY(x, 11.4157), 6.72611)) * -1


@a(67)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return -(RANK(H - TSMIN(H, 2.14593)) ** RANK(CORR(ind(VW), ind(adv(20)), 6.02936)))


@a(68)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    lhs = TSRANK(CORR(RANK(H), RANK(adv(15)), 8.91644), 13.9333)
    rhs = RANK(DELTA(C * 0.518371 + L * (1 - 0.518371), 1.06157))
    return _f(lhs < rhs) * -1


@a(69)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(TSMAX(DELTA(ind(VW), 2.72412), 4.79344))
    a2 = TSRANK(CORR(C * 0.490655 + VW * (1 - 0.490655), adv(20), 4.92416), 9.0615)
    return (a1 ** a2) * -1


@a(70)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return (RANK(DELTA(VW, 1.29456)) ** TSRANK(CORR(ind(C), adv(50), 17.8256), 17.9171)) * -1


@a(71)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = TSRANK(DECAY(CORR(TSRANK(C, 3.43976), TSRANK(adv(180), 12.0647), 18.0175), 4.20501), 15.6948)
    a2 = TSRANK(DECAY(RANK((L + O) - (VW + VW)) ** 2, 16.4662), 4.4388)
    return MAX2(a1, a2)


@a(72)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY(CORR((H + L) / 2, adv(40), 8.93345), 10.1519))
    a2 = RANK(DECAY(CORR(TSRANK(VW, 3.72469), TSRANK(V, 18.5188), 6.86671), 2.95011))
    return a1 / a2


@a(73)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.147155
    base = O * w + L * (1 - w)
    a1 = RANK(DECAY(DELTA(VW, 4.72775), 2.91864))
    a2 = TSRANK(DECAY((DELTA(base, 2.03608) / base) * -1, 3.33829), 16.7411)
    return MAX2(a1, a2) * -1


@a(74)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.0261661
    lhs = RANK(CORR(C, SUM(adv(30), 37.4843), 15.1365))
    rhs = RANK(CORR(RANK(H * w + VW * (1 - w)), RANK(V), 11.4791))
    return _f(lhs < rhs) * -1


@a(75)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return _f(RANK(CORR(VW, V, 4.24304)) < RANK(CORR(RANK(L), RANK(adv(50)), 12.4413)))


@a(76)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY(DELTA(VW, 1.24383), 11.8259))
    a2 = TSRANK(DECAY(TSRANK(CORR(ind(L), adv(81), 8.14941), 19.569), 17.1543), 19.383)
    return MAX2(a1, a2) * -1


@a(77)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY(((H + L) / 2 + H) - (VW + H), 20.0451))
    a2 = RANK(DECAY(CORR((H + L) / 2, adv(40), 3.1614), 5.64125))
    return MIN2(a1, a2)


@a(78)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.352233
    a1 = RANK(CORR(SUM(L * w + VW * (1 - w), 19.7428), SUM(adv(40), 19.7428), 6.83313))
    a2 = RANK(CORR(RANK(VW), RANK(V), 5.77492))
    return a1 ** a2


@a(79)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.60733
    lhs = RANK(DELTA(ind(C * w + O * (1 - w)), 1.23438))
    rhs = RANK(CORR(TSRANK(VW, 3.60973), TSRANK(adv(150), 9.18637), 14.6644))
    return _f(lhs < rhs)


@a(80)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.868128
    a1 = RANK(SIGN(DELTA(ind(O * w + H * (1 - w)), 4.04545)))
    a2 = TSRANK(CORR(H, adv(10), 5.11456), 5.53756)
    return (a1 ** a2) * -1


@a(81)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    lhs = RANK(LOG(PRODUCT(RANK(RANK(CORR(VW, SUM(adv(10), 49.6054), 8.47743)) ** 4), 14.9655)))
    rhs = RANK(CORR(RANK(VW), RANK(V), 5.07914))
    return _f(lhs < rhs) * -1


@a(82)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY(DELTA(O, 1.46063), 14.8717))
    a2 = TSRANK(DECAY(CORR(ind(V), O * 0.634196 + O * (1 - 0.634196), 17.4842), 6.92131), 13.4283)
    return MIN2(a1, a2) * -1


@a(83)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    x = (H - L) / (SUM(C, 5) / 5)
    return (RANK(DELAY(x, 2)) * RANK(V)) / (x / (VW - C))


@a(84)
def _(P):
    VW, C = P.VWAP, P.C
    return SIGNEDPOWER(TSRANK(VW - TSMAX(VW, 15.3217), 20.7127), DELTA(C, 4.96796))


@a(85)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.876703
    a1 = RANK(CORR(H * w + C * (1 - w), adv(30), 9.61331))
    a2 = RANK(CORR(TSRANK((H + L) / 2, 3.70596), TSRANK(V, 10.1595), 7.11408))
    return a1 ** a2


@a(86)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    lhs = TSRANK(CORR(C, SUM(adv(20), 14.7444), 6.00049), 20.4195)
    return _f(lhs < RANK((O + C) - (VW + O))) * -1


@a(87)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.369701
    a1 = RANK(DECAY(DELTA(C * w + VW * (1 - w), 1.91233), 2.65461))
    a2 = TSRANK(DECAY(ABS(CORR(ind(adv(81)), C, 13.4132)), 4.89768), 14.4535)
    return MAX2(a1, a2) * -1


@a(88)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY((RANK(O) + RANK(L)) - (RANK(H) + RANK(C)), 8.06882))
    a2 = TSRANK(DECAY(CORR(TSRANK(C, 8.44728), TSRANK(adv(60), 20.6966), 8.01266), 6.65053), 2.61957)
    return MIN2(a1, a2)


@a(89)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = TSRANK(DECAY(CORR(L * 0.967285 + L * (1 - 0.967285), adv(10), 6.94279), 5.51607), 3.79744)
    a2 = TSRANK(DECAY(DELTA(ind(VW), 3.48158), 10.1466), 15.3012)
    return a1 - a2


@a(90)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    return (RANK(C - TSMAX(C, 4.66719)) ** TSRANK(CORR(ind(adv(40)), L, 5.38375), 3.21856)) * -1


@a(91)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = TSRANK(DECAY(DECAY(CORR(ind(C), V, 9.74928), 16.398), 3.83219), 4.8667)
    a2 = RANK(DECAY(CORR(VW, adv(30), 4.01303), 2.6809))
    return (a1 - a2) * -1


@a(92)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = TSRANK(DECAY(_f(((H + L) / 2 + C) < (L + O)), 14.7221), 18.8683)
    a2 = TSRANK(DECAY(CORR(RANK(L), RANK(adv(30)), 7.58555), 6.94024), 6.80584)
    return MIN2(a1, a2)


@a(93)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = TSRANK(DECAY(CORR(ind(VW), adv(81), 17.4193), 19.848), 7.54455)
    a2 = RANK(DECAY(DELTA(C * 0.524434 + VW * (1 - 0.524434), 2.77377), 16.2664))
    return a1 / a2


@a(94)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(VW - TSMIN(VW, 11.5783))
    a2 = TSRANK(CORR(TSRANK(VW, 19.6462), TSRANK(adv(60), 4.02992), 18.0926), 2.70756)
    return (a1 ** a2) * -1


@a(95)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    lhs = RANK(O - TSMIN(O, 12.4105))
    rhs = TSRANK(RANK(CORR(SUM((H + L) / 2, 19.1351), SUM(adv(40), 19.1351), 12.8742)) ** 5, 11.7584)
    return _f(lhs < rhs)


@a(96)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = TSRANK(DECAY(CORR(RANK(VW), RANK(V), 3.83878), 4.16783), 8.38151)
    a2 = TSRANK(DECAY(TSARGMAX(CORR(TSRANK(C, 7.45404), TSRANK(adv(60), 4.13242), 3.65459), 12.6556), 14.0365), 13.4143)
    return MAX2(a1, a2) * -1


@a(97)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    w = 0.721001
    a1 = RANK(DECAY(DELTA(ind(L * w + VW * (1 - w)), 3.3705), 20.4523))
    a2 = TSRANK(DECAY(TSRANK(CORR(TSRANK(L, 7.87871), TSRANK(adv(60), 17.255), 4.97547), 18.5925), 15.7152), 6.71659)
    return (a1 - a2) * -1


@a(98)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    a1 = RANK(DECAY(CORR(VW, SUM(adv(5), 26.4719), 4.58418), 7.18088))
    a2 = RANK(DECAY(TSRANK(TSARGMIN(CORR(RANK(O), RANK(adv(15)), 20.8187), 8.62571), 6.95668), 8.07206))
    return a1 - a2


@a(99)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    lhs = RANK(CORR(SUM((H + L) / 2, 19.8975), SUM(adv(60), 19.8975), 8.8136))
    return _f(lhs < RANK(CORR(L, V, 6.28259))) * -1


@a(100)
def _(P):
    O, H, L, C, V, VW, R, adv, ind = _ctx(P)
    x = RANK(((C - L) - (H - C)) / (H - L) * V)
    a1 = 1.5 * SCALE(ind(ind(x)))
    a2 = SCALE(ind(CORR(C, RANK(adv(20)), 5) - RANK(TSARGMIN(C, 30))))
    return -((a1 - a2) * (V / adv(20)))


@a(101)
def _(P):
    return (P.C - P.O) / ((P.H - P.L) + 0.001)


# ---------------------------------------------------------------- registration
def _register(n, fn):
    name = f'alpha{n:03d}'

    def wrapped(P, _fn=fn, _name=name):
        return {_name: _fn(P)}
    family(name, 'Alpha101', f'Kakushadze (2016) #{n}',
           {name: f'Alpha#{n} (original formula)'}, lookback=300,
           proxy='VWAP approximated by the typical price; ADV = mean share volume; indneutralize by sector')(wrapped)


for _n, _fn in A.items():
    _register(_n, _fn)


# =====================================================================================================================
# 8. Feature normalisation and selection
# =====================================================================================================================
# Cross-sectional normalisation and burn-in feature selection.
#
# All statistics are computed **only on the burn-in window** (weeks strictly before the first
# out-of-sample decision date) and **only inside the point-in-time universe** of each week.
#
# Selection rule:
#     1. the forced features (the 21 baseline features) are always kept;
#     2. baseline-redundancy filter: every candidate with |rho| >= max_corr against ANY baseline
#        feature is dropped outright (it re-measures something the baseline already has);
#     3. the remaining candidates are visited greedily in descending |ICIR|; a candidate is accepted
#        if (a) its mean IC has the same sign in both halves of the burn-in window,
#        (b) |ICIR| >= min_icir, and (c) max |rho| with the features selected so far < max_corr;
#     4. stop at max_features.
# rho is the time-average of weekly cross-sectional Spearman correlations.
# -----------------------------------------------------------------------------
# normalisation
# -----------------------------------------------------------------------------
def _ranks(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average ranks (1..n) along the last axis over entries where mask & finite; NaN elsewhere."""
    x = np.where(mask & np.isfinite(x), x, np.nan)
    out = pd.DataFrame(x.reshape(-1, x.shape[-1])).rank(axis=1, method='average').values
    return out.reshape(x.shape)


def rank_gauss(x: np.ndarray, mask: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Cross-sectional rank -> standard normal quantile, per row of [..., N].

    Entries outside the mask or missing are set to `fill` (0 = cross-sectional median).
    """
    r = _ranks(x, mask)
    n = np.sum(np.isfinite(r), axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        z = ndtri((r - 0.5) / n)
    return np.where(np.isfinite(z), z, fill).astype(np.float32)


def cs_zscore(x: np.ndarray, mask: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Cross-sectional z-score inside the mask (winsorised at +-clip), NaN outside."""
    v = np.where(mask & np.isfinite(x), x, np.nan)
    mu = np.nanmean(v, axis=-1, keepdims=True)
    sd = np.nanstd(v, axis=-1, keepdims=True)
    z = (v - mu) / np.where(sd > 0, sd, np.nan)
    return np.clip(z, -clip, clip)


# -----------------------------------------------------------------------------
# IC statistics
# -----------------------------------------------------------------------------
def weekly_rank_ic(feat: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Spearman IC per week. feat: [F, W, N]; target, mask: [W, N]. Returns [F, W]."""
    F, W, N = feat.shape
    ic = np.full((F, W), np.nan)
    for w in range(W):
        m = mask[w] & np.isfinite(target[w])
        if m.sum() < 20:
            continue
        y = pd.Series(target[w, m]).rank().values
        y = (y - y.mean()) / y.std()
        X = feat[:, w][:, m]
        ok = np.isfinite(X)
        R = pd.DataFrame(np.where(ok, X, np.nan).T).rank().values.T     # [F, n]
        cnt = ok.sum(1)
        Rc = R - np.nanmean(R, 1, keepdims=True)
        sd = np.nanstd(R, 1)
        num = np.nansum(Rc * y[None, :], 1) / np.maximum(cnt, 1)
        good = (cnt >= 20) & (sd > 0)
        ic[good, w] = num[good] / sd[good]
    return ic


def ic_summary(ic: np.ndarray, names: Sequence[str], weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Mean IC, ICIR, t-stat, and half-sample means for each factor."""
    half = len(weeks) // 2
    mean = np.nanmean(ic, 1)
    std = np.nanstd(ic, 1, ddof=1)
    n = np.isfinite(ic).sum(1)
    df = pd.DataFrame({'ic_mean': mean, 'ic_std': std, 'icir': mean / std,
                       't_stat': mean / std * np.sqrt(n), 'n_weeks': n,
                       'ic_h1': np.nanmean(ic[:, :half], 1), 'ic_h2': np.nanmean(ic[:, half:], 1)},
                      index=pd.Index(names, name='factor'))
    df['sign_consistent'] = np.sign(df.ic_h1) == np.sign(df.ic_h2)
    df['abs_icir'] = df.icir.abs()
    return df


def mean_cs_corr(feat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Time-averaged cross-sectional Spearman correlation matrix [F, F]."""
    F, W, _ = feat.shape
    acc, cnt = np.zeros((F, F)), np.zeros((F, F))
    for w in range(W):
        m = mask[w]
        if m.sum() < 20:
            continue
        X = feat[:, w][:, m]
        ok = np.isfinite(X)
        R = pd.DataFrame(np.where(ok, X, np.nan).T).rank().values.T
        R = np.where(ok, R, np.nanmean(R, 1, keepdims=True))       # neutral fill
        Rc = R - R.mean(1, keepdims=True)
        sd = Rc.std(1)
        good = sd > 0
        Z = np.zeros_like(Rc)
        Z[good] = Rc[good] / sd[good, None]
        C = Z @ Z.T / Z.shape[1]
        valid = np.outer(good, good)
        acc[valid] += C[valid]
        cnt[valid] += 1
    with np.errstate(invalid='ignore'):
        out = acc / cnt
    np.fill_diagonal(out, 1.0)
    return out


# -----------------------------------------------------------------------------
# greedy selection
# -----------------------------------------------------------------------------
@dataclass
class Selection:
    selected: List[str]
    forced: List[str]
    stats: pd.DataFrame                    # per-factor IC statistics + decision
    corr: pd.DataFrame                     # full candidate correlation matrix
    params: Dict = field(default_factory=dict)

    @property
    def added(self) -> List[str]:
        return [f for f in self.selected if f not in self.forced]


def greedy_select(feat: np.ndarray, names: Sequence[str], target: np.ndarray, mask: np.ndarray,
                  weeks: pd.DatetimeIndex, forced: Sequence[str], max_corr: float = 0.7,
                  min_icir: float = 0.05, max_features: int = 60) -> Selection:
    names = list(names)
    ic = weekly_rank_ic(feat, target, mask)
    stats = ic_summary(ic, names, weeks)
    C = pd.DataFrame(mean_cs_corr(feat, mask), index=names, columns=names)
    sel = select_from_stats(stats, C, forced, max_corr, min_icir, max_features)
    sel.params.update(start=str(weeks[0].date()), end=str(weeks[-1].date()))
    return sel


def select_from_stats(stats: pd.DataFrame, C: pd.DataFrame, forced: Sequence[str], max_corr: float = 0.7,
                      min_icir: float = 0.05, max_features: Optional[int] = 60) -> Selection:
    """The selection rule on precomputed IC statistics and correlation matrix (cheap; used for sensitivity)."""
    stats = stats.copy()
    names = list(stats.index)
    max_features = max_features or len(names)
    selected = [f for f in forced if f in names]
    decision = {f: 'forced' for f in selected}
    # step 2: drop candidates that duplicate a baseline feature
    rho_base = C.loc[[f for f in names if f not in selected], selected].abs()
    redundant = rho_base.index[rho_base.max(1) >= max_corr]
    for f in redundant:
        decision[f] = f'redundant with baseline {rho_base.loc[f].idxmax()} (|rho|={rho_base.loc[f].max():.2f})'
    # step 3: greedy |ICIR| selection among the rest
    order = stats.drop(index=selected + list(redundant)).sort_values('abs_icir', ascending=False).index
    for f in order:
        s = stats.loc[f]
        if len(selected) >= max_features:
            decision[f] = 'cap reached'
            continue
        if not np.isfinite(s.icir) or s.abs_icir < min_icir:
            decision[f] = f'|ICIR| < {min_icir}'
            continue
        if not s.sign_consistent:
            decision[f] = 'IC sign flips between halves'
            continue
        rho = C.loc[f, selected].abs()
        if rho.max() >= max_corr:
            decision[f] = f'|rho|={rho.max():.2f} with {rho.idxmax()}'
            continue
        selected.append(f)
        decision[f] = 'selected'
    stats['decision'] = pd.Series(decision)
    stats['max_abs_rho_selected'] = [C.loc[f, [g for g in selected if g != f]].abs().max() for f in names]
    return Selection(selected, list(forced), stats, C,
                     dict(max_corr=max_corr, min_icir=min_icir, max_features=max_features,
                          n_redundant_baseline=len(redundant)))


def cluster_order(corr: pd.DataFrame) -> List[str]:
    """Leaf order of average-linkage clustering on 1-|rho| (for heat-map display)."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    d = 1 - corr.abs().fillna(0).values
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(np.clip(d, 0, None), checks=False), 'average')
    return list(corr.index[leaves_list(Z)])
