"""Portfolio construction: cost-aware single-period and multi-period (MPC) optimisers in cvxpy.

The three objectives of the baseline `PortfolioOptimizer` (PyPortfolioOpt) re-written in cvxpy with the same
constraints (0 <= w <= max_weight, sum w = 1, sector sums <= sector_cap, L2 penalty gamma * ||w||^2), plus a
linear transaction-cost term kappa * ||w - w_prev||_1 in *return* units (kappa = one-way cost per unit traded):

- max_sharpe   : max (mu'w - kappa*||w - w_prev||_1 - rf) / sqrt(w' S w), solved with the Cornuejols-Tutuncu
                 transformation y = k w used by PyPortfolioOpt (the L2 penalty acts on y, as there).
- target_risk  : max mu'w - kappa*||w - w_prev||_1 - gamma*||w||^2  s.t.  w' S w <= sigma^2.
- target_return: min w' S w + gamma*||w||^2  s.t.  mu'w - kappa*||w - w_prev||_1 >= target (net of costs).

With kappa = 0 the problems coincide with the PyPortfolioOpt ones, which validates the re-implementation.
Weeks are solved sequentially (w_prev is the previous week's solution); chains run in parallel.
Infeasible or failed problems fall back to the cost-aware minimum-variance problem.
"""
from typing import Dict, List, Optional, Sequence

import cvxpy as cp
import numpy as np
import pandas as pd


def _base(n, sectors, max_weight, sector_cap):
    w = cp.Variable(n)
    cons = [w >= 0, w <= max_weight, cp.sum(w) == 1]
    for s in np.unique(sectors):
        cons.append(cp.sum(w[sectors == s]) <= sector_cap)
    return w, cons


def solve_week(mu: pd.Series, cov: pd.DataFrame, w_prev: pd.Series, objective: str, rf: float, gamma: float,
               kappa: float, sector_map: Dict[str, str], max_weight: float, sector_cap: float,
               target_vol: float, target_ret: float, beta: Optional[np.ndarray] = None,
               ls_sector_cap: float = 0.10, ls_beta_cap: float = 0.05) -> tuple:
    """Returns (weights, fell_back). objective 'long_short': dollar-neutral, gross <= 2, |w_i| <= max_weight,
    |beta'w| <= ls_beta_cap, |sector net| <= ls_sector_cap, max mu'w - kappa*||w - w_prev||_1 s.t. w'Sw <= target_vol^2
    (mu should then be the stock-specific alpha only); failures hold cash."""
    assets = mu.index
    n = len(assets)
    m, S = mu.values, cov.loc[assets, assets].values
    S = (S + S.T) / 2
    wp = w_prev.reindex(assets).fillna(0.0).values
    sectors = np.array([sector_map.get(a, 'Unknown') for a in assets])
    if objective == 'long_short':
        lp, sp = cp.Variable(n, nonneg=True), cp.Variable(n, nonneg=True)    # long and short legs, each fully invested
        w_ = lp - sp
        cons = [cp.sum(lp) == 1, cp.sum(sp) == 1, lp <= max_weight, sp <= max_weight,
                cp.quad_form(w_, cp.psd_wrap(S)) <= target_vol ** 2]
        if beta is not None:
            b = np.nan_to_num(np.asarray(beta, float))
            cons += [b @ w_ <= ls_beta_cap, b @ w_ >= -ls_beta_cap]
        for s in np.unique(sectors):
            cons += [cp.sum(w_[sectors == s]) <= ls_sector_cap, cp.sum(w_[sectors == s]) >= -ls_sector_cap]
        try:
            prob = cp.Problem(cp.Maximize(m @ w_ - kappa * cp.norm1(w_ - wp) - gamma * cp.sum_squares(w_)), cons)
            prob.solve()
            if w_.value is None or prob.status not in ('optimal', 'optimal_inaccurate'):
                raise RuntimeError(prob.status)
        except Exception:
            return pd.Series(dtype=float), True
        w = pd.Series(w_.value, index=assets)
        return w[w.abs() > 1e-6], False
    try:
        if objective == 'max_sharpe':
            y = cp.Variable(n)
            k = cp.Variable(nonneg=True)
            cons = [y >= 0, y <= max_weight * k, cp.sum(y) == k,
                    (m - rf) @ y - kappa * cp.norm1(y - k * wp) >= 1]
            for s in np.unique(sectors):
                cons.append(cp.sum(y[sectors == s]) <= sector_cap * k)
            prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(S)) + gamma * cp.sum_squares(y)), cons)
            prob.solve()
            w = None if y.value is None or k.value is None or k.value <= 0 else y.value / k.value
        else:
            w_, cons = _base(n, sectors, max_weight, sector_cap)
            cost = kappa * cp.norm1(w_ - wp)
            if objective == 'target_risk':
                prob = cp.Problem(cp.Maximize(m @ w_ - cost - gamma * cp.sum_squares(w_)),
                                  cons + [cp.quad_form(w_, cp.psd_wrap(S)) <= target_vol ** 2])
            elif objective == 'target_return':
                prob = cp.Problem(cp.Minimize(cp.quad_form(w_, cp.psd_wrap(S)) + gamma * cp.sum_squares(w_)),
                                  cons + [m @ w_ - cost >= target_ret])
            else:
                raise ValueError(objective)
            prob.solve()
            w = w_.value
        if w is None or prob.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(prob.status)
    except Exception:
        w_, cons = _base(n, sectors, max_weight, sector_cap)   # fallback: minimum variance
        cp.Problem(cp.Minimize(cp.quad_form(w_, cp.psd_wrap(S)) + gamma * cp.sum_squares(w_)), cons).solve()
        if w_.value is None:
            return pd.Series(dtype=float), True
        w = np.clip(w_.value, 0, None)
        w = pd.Series(w / w.sum(), index=assets)
        return w[w > 1e-6], True
    w = np.clip(w, 0, None)
    w = pd.Series(w / w.sum(), index=assets)
    return w[w > 1e-6], False


def solve_week_mpo(mu: pd.Series, alpha: pd.Series, rho: Sequence[float], cov: pd.DataFrame, w_prev: pd.Series,
                   objective: str, rf: float, gamma: float, kappa: float, sector_map: Dict[str, str], max_weight: float,
                   sector_cap: float, target_vol: float, target_ret: float) -> tuple:
    """Multi-period (model-predictive) version of solve_week (Boyd et al. 2017). Plans weights w_1..w_H for the next H
    weeks with forecast mu_h = mu - (1 - rho_h) * alpha (the stock-specific alpha decays with the signal's IC decay
    rho_h, rho_1 = 1; the systematic part beta'lambda persists), pays kappa*||w_h - w_{h-1}||_1 at every step, imposes
    the single-period constraints at every step, and returns w_1 only. Objectives:
    - target_risk  : max sum_h mu_h'w_h - cost_h - gamma||w_h||^2   s.t. w_h'S w_h <= sigma^2
    - target_return: min sum_h w_h'S w_h + gamma||w_h||^2           s.t. mu_h'w_h - cost_h >= target
    - max_sharpe   : mean-variance sum_h mu_h'w_h - cost_h - lam*w_h'S w_h - gamma||w_h||^2, with lam the risk aversion
                     implied by this week's single-period cost-aware max-Sharpe solution w*:
                     lam = (mu'w* - rf - kappa||w* - w_prev||_1) / (2 w*'S w*)  (no free parameter).
    alpha may also be a DataFrame [assets x H] of direct per-horizon alpha forecasts (E39 multi-horizon heads): then
    mu_h = mu - alpha[:, 0] + alpha[:, h] and rho is ignored.
    Failures fall back to the single-period solution. Returns (weights, fell_back)."""
    assets = mu.index
    direct = isinstance(alpha, pd.DataFrame)
    n, H = len(assets), (alpha.shape[1] if direct else len(rho))
    m, S = mu.values, cov.loc[assets, assets].values
    S = (S + S.T) / 2
    a = alpha.reindex(assets).fillna(0.0).values
    wp = w_prev.reindex(assets).fillna(0.0).values
    sectors = np.array([sector_map.get(x, 'Unknown') for x in assets])
    single = lambda: solve_week(mu, cov, w_prev, objective, rf, gamma, kappa, sector_map, max_weight, sector_cap,
                                target_vol, target_ret)
    lam = None
    if objective == 'max_sharpe':
        w_star, fb = single()
        if fb or w_star.empty:
            return w_star, True
        ws = w_star.reindex(assets).fillna(0.0).values
        lam = (m @ ws - rf - kappa * np.abs(ws - wp).sum()) / (2 * ws @ S @ ws)
        if not np.isfinite(lam) or lam <= 0:
            return w_star, True
    try:
        W = cp.Variable((H, n))
        Sw = cp.psd_wrap(S)
        cons, obj = [W >= 0, W <= max_weight, cp.sum(W, axis=1) == 1], 0
        for s in np.unique(sectors):
            cons.append(cp.sum(W[:, sectors == s], axis=1) <= sector_cap)
        for h in range(H):
            m_h = m - a[:, 0] + a[:, h] if direct else m - (1.0 - rho[h]) * a
            cost = kappa * cp.norm1(W[h] - (wp if h == 0 else W[h - 1]))
            risk = cp.quad_form(W[h], Sw)
            if objective == 'target_risk':
                obj += m_h @ W[h] - cost - gamma * cp.sum_squares(W[h])
                cons.append(risk <= target_vol ** 2)
            elif objective == 'target_return':
                obj -= risk + gamma * cp.sum_squares(W[h])
                cons.append(m_h @ W[h] - cost >= target_ret)
            elif objective == 'max_sharpe':
                obj += m_h @ W[h] - cost - lam * risk - gamma * cp.sum_squares(W[h])
            else:
                raise ValueError(objective)
        prob = cp.Problem(cp.Maximize(obj), cons)
        prob.solve()
        if W.value is None or prob.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(prob.status)
        w = np.clip(W.value[0], 0, None)
        w = pd.Series(w / w.sum(), index=assets)
        return w[w > 1e-6], False
    except Exception:
        w, _ = single()
        return w, True


def run_chain_mpo(weeks, mus, alphas, rhos, covs, rfs, objective, gamma, kappa, sector_map, max_weight, sector_cap,
                  target_vol, target_ret, min_stocks):
    """Sequential weekly multi-period solves (only the first planned step is executed). rhos: {week: array of H}."""
    import warnings
    warnings.filterwarnings('ignore')
    prev, out, fallbacks = pd.Series(dtype=float), {}, 0
    for dt in weeks:
        mu, cov = mus.get(dt), covs.get(dt)
        if mu is None or cov is None or len(mu) < min_stocks or cov.empty:
            out[dt], prev = pd.Series(dtype=float), pd.Series(dtype=float)
            continue
        keep = mu.index.intersection(cov.index)
        w, fb = solve_week_mpo(mu.loc[keep], alphas[dt], rhos[dt], cov, prev, objective, rfs[dt], gamma, kappa,
                               sector_map, max_weight, sector_cap, target_vol, target_ret)
        out[dt], prev = w, w
        fallbacks += int(fb)
    return out, fallbacks


def run_chains_mpo(specs: List[dict], n_jobs: int = 16):
    """Like run_chains for run_chain_mpo; returns ({key: {week: weights}}, {key: fallbacks})."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(run_chain_mpo)(**{k: v for k, v in s.items() if k != 'key'}) for s in specs)
    return {s['key']: r[0] for s, r in zip(specs, res)}, {s['key']: r[1] for s, r in zip(specs, res)}


def run_chain(weeks: Sequence[pd.Timestamp], mus: Dict[pd.Timestamp, pd.Series], covs: Dict[pd.Timestamp, pd.DataFrame],
              rfs: Dict[pd.Timestamp, float], objective: str, gamma: float, kappa: float, sector_map: Dict[str, str],
              max_weight: float, sector_cap: float, target_vol: float, target_ret: float, min_stocks: int,
              betas: Optional[Dict[pd.Timestamp, pd.Series]] = None):
    """Sequential weekly solves; returns ({week: weights}, number of min-variance fallbacks).
    Empty weeks (too few signals) hold cash and reset w_prev."""
    import warnings
    warnings.filterwarnings('ignore')
    prev, out, fallbacks = pd.Series(dtype=float), {}, 0
    for dt in weeks:
        mu, cov = mus.get(dt), covs.get(dt)
        if mu is None or cov is None or len(mu) < min_stocks or cov.empty:
            out[dt] = pd.Series(dtype=float)
            prev = pd.Series(dtype=float)
            continue
        keep = mu.index.intersection(cov.index)
        b = betas[dt].reindex(keep).values if betas is not None else None
        w, fb = solve_week(mu.loc[keep], cov, prev, objective, rfs[dt], gamma, kappa, sector_map, max_weight,
                           sector_cap, target_vol, target_ret, beta=b)
        out[dt] = w
        fallbacks += int(fb)
        prev = w
    return out, fallbacks


def run_chains(specs: List[dict], n_jobs: int = 16, with_fallbacks: bool = False):
    """specs: dicts with a 'key' plus the keyword arguments of run_chain.
    Returns {key: {week: weights}}, plus {key: fallback count} if with_fallbacks."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(run_chain)(**{k: v for k, v in s.items() if k != 'key'}) for s in specs)
    weights = {s['key']: r[0] for s, r in zip(specs, res)}
    if with_fallbacks:
        return weights, {s['key']: r[1] for s, r in zip(specs, res)}
    return weights


def optimize_weeks(tasks: List[tuple], optimize_fn, n_jobs: int = 16) -> Dict:
    """tasks: list of (key, args) -> {key: optimize_fn(*args)}, weeks solved in parallel (independent problems).
    optimize_fn must be picklable (cloudpickle handles notebook-defined functions)."""
    from joblib import Parallel, delayed
    from tqdm.auto import tqdm
    keys = [k for k, _ in tasks]
    res = Parallel(n_jobs=n_jobs, backend='loky', return_as='generator', batch_size=8)(
        delayed(optimize_fn)(*a) for _, a in tasks)
    return {k: r for k, r in tqdm(zip(keys, res), total=len(tasks), desc='portfolio optimisation', unit='week')}
