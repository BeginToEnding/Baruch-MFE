"""Evaluation: signal- and portfolio-level statistics with significance tests, and the project's chart style.

Charts: Unified, uncluttered matplotlib style for the project.

Palette: validated 8-slot categorical palette (dataviz reference instance, light mode; worst
adjacent CVD ΔE 9.1, normal-vision ΔE 19.6). Three slots sit below 3:1 contrast on the surface, so
every chart is paired with a numeric table in the notebook. Sequential = one blue ramp; diverging =
blue <-> red with a neutral grey midpoint. At most 1x2 panels per figure; hairline solid grids.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy import stats


# ----------------------------------------------------------------------------- signal level
def weekly_ic(scores: pd.DataFrame, target: pd.DataFrame, universe: pd.DataFrame, weeks=None) -> pd.Series:
    """Spearman IC of scores at week t vs next-week residual return target[t], inside the universe."""
    idx = scores.index if weeks is None else weeks
    out = {}
    for t in idx:
        s, y, u = scores.loc[t], target.loc[t], universe.loc[t]
        ok = u & s.notna() & y.notna()
        if ok.sum() >= 20:
            out[t] = s[ok].rank().corr(y[ok].rank())
    return pd.Series(out, dtype=float)


def newey_west_t(x: pd.Series, lags: Optional[int] = None) -> float:
    """t-stat of the mean with Newey-West (Bartlett) HAC standard error."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 10:
        return np.nan
    lags = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        s += 2 * w * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(s / n)


def ic_table(ics: Dict[str, pd.Series]) -> pd.DataFrame:
    rows = {}
    for n, s in ics.items():
        s = s.dropna()
        rows[n] = dict(mean_IC=s.mean(), IC_std=s.std(), ICIR=s.mean() / s.std(),
                       ICIR_annual=s.mean() / s.std() * np.sqrt(52), t_NW=newey_west_t(s),
                       hit_rate=(s > 0).mean(), weeks=len(s))
    return pd.DataFrame(rows).T


def quantile_spread(scores: pd.DataFrame, fwd: pd.DataFrame, universe: pd.DataFrame, q=5, weeks=None) -> pd.Series:
    """Mean (annualised) next-week return of each score quintile + Q5-Q1."""
    idx = scores.index if weeks is None else weeks
    acc = []
    for t in idx:
        s, r, u = scores.loc[t], fwd.loc[t], universe.loc[t]
        ok = u & s.notna() & r.notna()
        if ok.sum() < 5 * q:
            continue
        b = pd.qcut(s[ok].rank(method='first'), q, labels=False)
        acc.append(r[ok].groupby(b.values).mean().values)
    m = np.nanmean(np.array(acc), 0) * 52
    out = pd.Series(m, index=[f'Q{i + 1}' for i in range(q)])
    out['Q5−Q1'] = out.iloc[-1] - out.iloc[0]
    return out


# ----------------------------------------------------------------------------- portfolio level
def sharpe(r: pd.Series, rf: Optional[pd.Series] = None, periods=52) -> float:
    x = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    return x.mean() / x.std() * np.sqrt(periods)


def memmel_jk(r1: pd.Series, r2: pd.Series, periods=52):
    """Jobson-Korkie test of equal Sharpe ratios with Memmel (2003) correction. Returns (z, p)."""
    df = pd.concat([r1, r2], axis=1).dropna()
    a, b = df.iloc[:, 0].values, df.iloc[:, 1].values
    T = len(df)
    s1, s2 = a.mean() / a.std(ddof=1), b.mean() / b.std(ddof=1)
    rho = np.corrcoef(a, b)[0, 1]
    theta = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    z = (s1 - s2) / np.sqrt(theta)
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def block_bootstrap(r: pd.Series, r_base: Optional[pd.Series] = None, block=8, n_boot=2000, seed=0, periods=52):
    """Circular block bootstrap of the annualised Sharpe (and of its difference to r_base)."""
    rng = np.random.default_rng(seed)
    if r_base is not None:
        df = pd.concat([r, r_base], axis=1).dropna().values
    else:
        df = r.dropna().values[:, None]
    T = len(df)
    nb = int(np.ceil(T / block))
    sr, diff = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, T, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        x = df[idx]
        s = x.mean(0) / x.std(0, ddof=1) * np.sqrt(periods)
        sr[i] = s[0]
        diff[i] = s[0] - s[1] if df.shape[1] > 1 else np.nan
    return sr, diff


def significance_table(returns: Dict[str, pd.Series], base: str, rf: Optional[pd.Series] = None, block=8,
                       n_boot=2000) -> pd.DataFrame:
    """Per strategy vs `base`: Sharpe & 95% CI, ΔSharpe CI, Memmel-JK p, NW t-stat of the return gap."""
    rows = {}
    rb = returns[base] - (rf.reindex(returns[base].index).fillna(0) if rf is not None else 0)
    for n, r in returns.items():
        x = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
        sr_b, diff_b = block_bootstrap(x, rb if n != base else None, block, n_boot)
        row = dict(sharpe=sharpe(x), lo=np.percentile(sr_b, 2.5), hi=np.percentile(sr_b, 97.5))
        if n != base:
            z, p = memmel_jk(x, rb)
            gap = (x - rb).dropna()
            row.update(d_sharpe=row['sharpe'] - sharpe(rb), d_lo=np.nanpercentile(diff_b, 2.5),
                       d_hi=np.nanpercentile(diff_b, 97.5), jk_p=p, gap_ann=gap.mean() * 52,
                       gap_t_NW=newey_west_t(gap))
        rows[n] = row
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- charts
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
NEUTRAL = '#898781'                  # benchmark / de-emphasised series
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div_br', ['#1c5cab', '#86b6ef', '#f0efec', '#f08f8e', '#b62f2f'])
CRISES = [('2007-10-01', '2009-03-31', 'GFC'), ('2020-02-15', '2020-04-30', 'COVID')]
FIG_DIR = Path('figures')


def setup_style():
    mpl.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'figure.figsize': (14, 5), 'figure.dpi': 110, 'savefig.dpi': 150,
        'figure.constrained_layout.use': True,
        'font.family': ['Segoe UI', 'Microsoft YaHei', 'DejaVu Sans', 'sans-serif'],
        'axes.unicode_minus': False, 'font.size': 10.5,
        'axes.titlesize': 12.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.titlepad': 10, 'axes.labelcolor': INK2, 'axes.labelsize': 10.5,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
        'axes.axisbelow': True, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
        'lines.linewidth': 2.0, 'legend.frameon': False, 'legend.fontsize': 9.5,
        'axes.prop_cycle': mpl.cycler(color=SERIES),
    })


def colors_for(names: Sequence[str], highlight: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Fixed colour per entity in the given order (never re-assigned by rank)."""
    out = {n: SERIES[i % len(SERIES)] for i, n in enumerate(names)}
    out.update(highlight or {})
    return out


def save(fig, name: str):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f'{name}.png', bbox_inches='tight')


def shade_crises(ax, label=True):
    for a, b, lab in CRISES:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        lo, hi = ax.get_xlim()
        if mpl.dates.date2num(b) < lo or mpl.dates.date2num(a) > hi:
            continue
        ax.axvspan(a, b, color='#f0efec', zorder=0, lw=0)
        if label:
            ax.text(a, 1.0, f' {lab}', transform=ax.get_xaxis_transform(), va='top', ha='left',
                    fontsize=8.5, color=MUTED)


# ----------------------------------------------------------------------------- portfolio
def equity_and_drawdown(returns: Dict[str, pd.Series], colors: Dict[str, str], title: str, benchmark=None):
    """Left: log-scale growth of $1; right: drawdown. One series per entity, benchmark in grey."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1.35, 1]))
    allr = dict(returns)
    if benchmark is not None:
        allr = {**allr, benchmark.name: benchmark}
    for n, r in allr.items():
        eq = (1 + r.fillna(0)).cumprod()
        c = NEUTRAL if (benchmark is not None and n == benchmark.name) else colors[n]
        a1.plot(eq.index, eq.values, color=c, lw=2.0 if c != NEUTRAL else 1.6, label=n)
        dd = eq / eq.cummax() - 1
        a2.plot(dd.index, dd.values, color=c, lw=1.4, label=n)
    a1.set_yscale('log')
    a1.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    a1.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a1.set_title(f'{title}: growth of $1 (log scale)')
    a2.set_title('Drawdown')
    a2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for a in (a1, a2):
        shade_crises(a, label=a is a1)
    a1.legend(loc='upper left', ncol=1)
    return fig


def rolling_sharpe(returns: Dict[str, pd.Series], colors, window=52, title='Rolling 52-week Sharpe'):
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for n, r in returns.items():
        rs = r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(52)
        ax.plot(rs.index, rs.values, color=colors[n], lw=1.5, label=n)
    ax.axhline(0, color=AXIS, lw=0.8)
    shade_crises(ax)
    ax.set_title(title)
    ax.legend(loc='upper left', ncol=min(4, len(returns)))
    return fig


def sharpe_bars(table: pd.DataFrame, colors, title='Annualised Sharpe with 95% block-bootstrap CI'):
    """table: index = strategy, columns sharpe, lo, hi (sorted as given)."""
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(table) + 1.6))
    y = np.arange(len(table))
    c = [colors.get(i, NEUTRAL) for i in table.index]
    ax.barh(y, table['sharpe'], color=c, height=0.55)
    ax.errorbar(table['sharpe'], y, xerr=[table['sharpe'] - table['lo'], table['hi'] - table['sharpe']],
                fmt='none', ecolor=INK2, elinewidth=1.0, capsize=3)
    for yi, v in zip(y, table['sharpe']):
        ax.text(max(v, 0) + 0.02, yi, f'{v:.2f}', va='center', fontsize=9, color=INK2)
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.grid(axis='y', visible=False)
    ax.set_title(title)
    return fig


# ----------------------------------------------------------------------------- signals
def cumulative_ic(ics: Dict[str, pd.Series], colors, title='Cumulative weekly Rank IC (out of sample)'):
    fig, ax = plt.subplots(figsize=(14, 4.8))
    for n, s in ics.items():
        c = s.fillna(0).cumsum()
        ax.plot(c.index, c.values, color=colors[n], lw=1.8, label=f'{n}  (mean {s.mean():+.3f})')
    ax.axhline(0, color=AXIS, lw=0.8)
    shade_crises(ax)
    ax.set_title(title)
    ax.set_ylabel('cumulative IC')
    ax.legend(loc='upper left')
    return fig


def quantile_bars(qret: pd.DataFrame, colors, title='Mean next-week residual return by score quintile'):
    """qret: index = model, columns = Q1..Q5 (annualised, decimals)."""
    fig, ax = plt.subplots(figsize=(14, 4.6))
    k = len(qret)
    width = 0.8 / k
    x = np.arange(qret.shape[1])
    for i, (n, row) in enumerate(qret.iterrows()):
        ax.bar(x + (i - (k - 1) / 2) * width, row.values, width=width * 0.9, color=colors[n], label=n)
    ax.set_xticks(x, qret.columns)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.grid(axis='x', visible=False)
    ax.set_title(title + ' (annualised)')
    ax.legend(ncol=min(4, k), loc='upper left')
    return fig


# ----------------------------------------------------------------------------- features
def corr_heatmap(corr: pd.DataFrame, title: str, figsize=(12, 10), labels=True):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1, interpolation='nearest')
    n = len(corr)
    if labels and n <= 80:
        fs = 7 if n > 40 else 8.5
        ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=fs)
        ax.set_yticks(range(n), corr.index, fontsize=fs)
    else:
        ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label('mean cross-sectional Spearman ρ', color=INK2)
    ax.set_title(title)
    return fig


def icir_bars(stats: pd.DataFrame, cat_colors: Dict[str, str], title, top=None):
    """stats: index = factor, columns icir, category. Horizontal bars of ICIR coloured by category."""
    s = stats.sort_values('icir', key=np.abs, ascending=False)
    if top:
        s = s.head(top)
    fig, ax = plt.subplots(figsize=(10, 0.24 * len(s) + 1.5))
    y = np.arange(len(s))
    ax.barh(y, s['icir'], color=[cat_colors.get(c, NEUTRAL) for c in s['category']], height=0.62)
    ax.set_yticks(y, s.index, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.grid(axis='y', visible=False)
    handles = [mpl.patches.Patch(color=c, label=k) for k, c in cat_colors.items() if k in set(s['category'])]
    ax.legend(handles=handles, loc='lower right', fontsize=8.5)
    ax.set_xlabel('ICIR (weekly mean IC / std, burn-in 2001–2005)')
    ax.set_title(title)
    return fig


def ic_scatter_hist(stats: pd.DataFrame, title):
    """Left: ICIR distribution of the pool; right: first- vs second-half mean IC."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    sel = stats['decision'].isin(['selected', 'forced'])
    a1.hist(stats['icir'].dropna(), bins=40, color=SERIES[0], alpha=0.85, edgecolor=SURFACE, lw=1)
    a1.set_title('ICIR distribution of the candidate pool')
    a1.set_xlabel('ICIR')
    a2.scatter(stats.loc[~sel, 'ic_h1'], stats.loc[~sel, 'ic_h2'], s=18, color=NEUTRAL, alpha=0.6,
               label='not selected', edgecolor=SURFACE, lw=0.6)
    a2.scatter(stats.loc[sel, 'ic_h1'], stats.loc[sel, 'ic_h2'], s=26, color=SERIES[1], label='selected',
               edgecolor=SURFACE, lw=0.8)
    lim = np.nanmax(np.abs(stats[['ic_h1', 'ic_h2']].values)) * 1.1
    a2.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.8)
    a2.axhline(0, color=AXIS, lw=0.8), a2.axvline(0, color=AXIS, lw=0.8)
    a2.set_xlim(-lim, lim), a2.set_ylim(-lim, lim)
    a2.set_xlabel('mean IC, 2001–2003'), a2.set_ylabel('mean IC, 2004–2005')
    a2.set_title('IC stability across the two burn-in halves')
    a2.legend(loc='upper left')
    fig.suptitle(title, x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    return fig


# ----------------------------------------------------------------------------- model diagnostics
def retrain_diagnostics(logs: Dict[str, pd.DataFrame], colors, title='Per-retrain Rank IC'):
    """For each model: validation / next-4-week OOS IC per retrain (smoothed)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    kinds = [('val_ic', 'Validation IC (last 52 weeks of the window)'), ('oos_ic', 'Out-of-sample IC (next 4 weeks)')]
    for ax, (col, ttl) in zip(axes, kinds):
        for n, lg in logs.items():
            if col not in lg:
                continue
            s = pd.Series(lg[col].values, index=pd.to_datetime(lg['date'])).rolling(13, min_periods=4).mean()
            ax.plot(s.index, s.values, color=colors[n], lw=1.6, label=n)
        ax.axhline(0, color=AXIS, lw=0.8)
        shade_crises(ax, label=False)
        ax.set_title(ttl + ', 13-retrain moving average')
    axes[0].legend(loc='upper left')
    fig.suptitle(title, x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    return fig


def overfit_gap(table: pd.DataFrame, colors, title='Train vs validation vs out-of-sample IC'):
    """table: index = model, columns train_ic, val_ic, oos_ic (means)."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    cols = [c for c in ('train_ic', 'val_ic', 'oos_ic') if c in table]
    x = np.arange(len(table))
    width = 0.8 / len(cols)
    shades = {'train_ic': '#86b6ef', 'val_ic': '#3987e5', 'oos_ic': '#0d366b'}
    for i, c in enumerate(cols):
        ax.bar(x + (i - (len(cols) - 1) / 2) * width, table[c].values, width=width * 0.9, color=shades[c],
               label={'train_ic': 'train', 'val_ic': 'validation', 'oos_ic': 'out of sample'}[c])
    ax.set_xticks(x, table.index)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.grid(axis='x', visible=False)
    ax.set_title(title)
    ax.legend(loc='upper right')
    return fig
