"""Risk models (Part 9): rotation-invariant eigenvalue denoising and a conditional factor model.

Part A - covariance denoising (assignment part 2, option A: diffusion).

Setting
- The correlation matrix is estimated from the trailing 252 daily total returns of the week's universe stocks
  (q = N/T ~ 0.4 instead of ~1.9 with 52 weekly returns). Volatilities are the daily sample stds.
  Weekly covariance = 5 * D C D (daily returns are close to serially uncorrelated for these large caps;
  the bias ratio checks this out of sample).
- Rotation-invariant estimators keep the sample eigenvectors U and replace the eigenvalues. The best
  possible eigenvalues given U (Frobenius and minimum-variance loss, Ledoit-Wolf 2017/2020) are the
  oracle d*_k = u_k' C_future u_k, with C_future the realised correlation over the next 63 trading days.

Estimators
- `lw_cov`        : Ledoit-Wolf linear shrinkage (scaled-identity target) on daily returns.
- `nls_eigs`      : analytical nonlinear shrinkage (Ledoit-Wolf 2020), the non-DL benchmark for the oracle.
- `SpecDenoiser`  : conditional DDPM over the log-eigenvalue correction r_k = log d*_k - log d^NLS_k.
                    The denoiser is a small Transformer over eigenvalue tokens [noisy r_k, log lambda_k,
                    log d^NLS_k, k/N, q] + diffusion-time embedding, so it handles any N (padding mask)
                    and sees the whole spectrum. r = 0 reproduces NLS. Point estimate = mean of samples.
- `kind='det'`    : same network trained by MSE to output r directly (ablation: is the generative part needed?).

Training data: every week from the data start, random subsets of 80-100 stocks with complete windows
(augmentation), past 252 days -> spectrum, next 63 days -> oracle. A model used at date t is trained only on
samples whose 63-day target window ended on or before t.

Part B - IPCA (Kelly, Pruitt & Su 2019), the linear special case of the conditional autoencoder of Gu, Kelly & Xiu
(2021): factor loadings driven by characteristics, which also replaces the sample eigenvectors (see `ipca_cov`).
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DAYS_PER_WEEK = 5


# ----------------------------------------------------------------------------- estimation inputs
def standardize(R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """R [T, N] daily returns with NaN -> standardised Z (missing = 0) and daily stds."""
    mu, sd = np.nanmean(R, 0), np.nanstd(R, 0, ddof=1)
    Z = np.nan_to_num((R - mu) / sd)
    return Z, sd


def sample_corr(Z: np.ndarray) -> np.ndarray:
    C = Z.T @ Z / (Z.shape[0] - 1)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)                        # zero-filled gaps shrink the diagonal slightly -> renormalise


def eig_desc(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lam, U = np.linalg.eigh(C)
    i = np.argsort(lam)[::-1]
    return np.clip(lam[i], 1e-8, None), U[:, i]


def rebuild_corr(U: np.ndarray, d: np.ndarray) -> np.ndarray:
    C = (U * d) @ U.T
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def nls_eigs(lam_desc: np.ndarray, n: int) -> np.ndarray:
    """Analytical nonlinear shrinkage of sample eigenvalues (Ledoit & Wolf 2020, case p <= n).
    lam_desc: eigenvalues in descending order; n: effective sample size (T - 1)."""
    lam = lam_desc[::-1].astype(float)               # ascending, as in the reference code
    p = len(lam)
    c = p / n
    h = n ** (-1 / 3)
    L = lam[:, None]                                 # L[i, j] = lam_i
    H = h * lam[None, :]                             # H[i, j] = h * lam_j
    x = (L - lam[None, :]) / H
    f = (3 / 4 / math.sqrt(5)) * np.mean(np.maximum(1 - x ** 2 / 5, 0) / H, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Hf = (-3 / 10 / math.pi) * x + (3 / 4 / math.sqrt(5) / math.pi) * (1 - x ** 2 / 5) * \
            np.log(np.abs((math.sqrt(5) - x) / (math.sqrt(5) + x)))
    edge = np.isclose(np.abs(x), math.sqrt(5))
    Hf[edge] = (-3 / 10 / math.pi) * x[edge]
    Hf = np.mean(Hf / H, axis=1)
    d = lam / ((math.pi * c * lam * f) ** 2 + (1 - c - math.pi * c * lam * Hf) ** 2)
    return d[::-1]


def lw_cov(R: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (scaled-identity target) covariance of daily returns; missing returns set to the mean."""
    from sklearn.covariance import ledoit_wolf
    X = R - np.nanmean(R, 0)
    return ledoit_wolf(np.nan_to_num(X), assume_centered=True)[0]


# ----------------------------------------------------------------------------- training samples
@dataclass
class SpecSample:
    feats: np.ndarray        # [N, 4]  log lam, log d_nls, k/N, q
    r: np.ndarray            # [N]     log d* - log d_nls
    target_end: pd.Timestamp
    U: Optional[np.ndarray] = None      # [N, N] sample eigenvectors (columns, descending eigenvalues)   } only with
    sd: Optional[np.ndarray] = None     # [N]    past daily stds                                          } keep_eig=True
    R_fut: Optional[np.ndarray] = None  # [L, N] next L daily returns (realised-variance loss)           }


def spectrum_feats(lam: np.ndarray, d_nls: np.ndarray, T: int) -> np.ndarray:
    N = len(lam)
    return np.stack([np.log(lam), np.log(d_nls), np.arange(N) / N, np.full(N, N / T)], 1).astype(np.float32)


def build_samples(daily_ret: pd.DataFrame, weeks: Sequence[pd.Timestamp], window: int = 252, horizon: int = 63,
                  draws: int = 8, n_range: Tuple[int, int] = (80, 100), seed: int = 0,
                  keep_eig: bool = False, loss_days: int = 21) -> List[SpecSample]:
    """Random stock subsets with complete past (window) and future (horizon) daily returns.
    keep_eig=True also stores U, the past stds and the next `loss_days` returns (for the GMV-variance loss)."""
    rng = np.random.default_rng(seed)
    days = daily_ret.index
    V = daily_ret.values
    out = []
    for w in weeks:
        e = days.searchsorted(w, side='right')       # past window ends at the last day <= w
        if e < window or e + horizon > len(days):
            continue
        past, fut = V[e - window:e], V[e:e + horizon]
        ok = np.flatnonzero(np.isfinite(past).all(0) & np.isfinite(fut).all(0))
        if len(ok) < n_range[1]:
            continue
        for _ in range(draws):
            cols = rng.choice(ok, rng.integers(n_range[0], n_range[1] + 1), replace=False)
            Z, sd = standardize(past[:, cols])
            lam, U = eig_desc(sample_corr(Z))
            d_nls = nls_eigs(lam, window - 1)
            Zf, _ = standardize(fut[:, cols])
            d_star = np.clip(np.einsum('ik,ij,jk->k', U, sample_corr(Zf), U), 1e-4, None)
            s = SpecSample(spectrum_feats(lam, d_nls, window), np.log(d_star / d_nls).astype(np.float32),
                           days[e + horizon - 1])
            if keep_eig:
                s.U, s.sd, s.R_fut = U.astype(np.float32), sd.astype(np.float32), fut[:loss_days, cols].astype(np.float32)
            out.append(s)
    return out


def stack_eig(samples: List[SpecSample], n_max: int = 100):
    """Padded U [B, n, n], past stds [B, n] (pad = 1) and future returns [B, L, n] (pad = 0)."""
    B, L = len(samples), samples[0].R_fut.shape[0]
    U = np.zeros((B, n_max, n_max), np.float32)
    S = np.ones((B, n_max), np.float32)
    R = np.zeros((B, L, n_max), np.float32)
    for i, s in enumerate(samples):
        n = len(s.r)
        U[i, :n, :n], S[i, :n], R[i, :, :n] = s.U, s.sd, s.R_fut
    return U, S, R


def gmv_weights_t(r: torch.Tensor, X: torch.Tensor, M: torch.Tensor, U: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Closed-form (long-short) GMV weights from cleaned eigenvalues d = d_NLS * exp(r), batched and differentiable.
    Sigma = D C' D with C' the unit-diagonal correlation rebuilt from (U, d); Sigma^-1 = D^-1 S_c U diag(1/d) U' S_c D^-1."""
    m = M.float()
    d = torch.where(M, torch.exp(X[..., 1] + r), torch.ones_like(r))          # X[..., 1] = log d_NLS
    diagC = torch.einsum('bik,bk->bi', U * U, d)                              # diag(U diag(d) U')
    sc = torch.where(M, diagC.clamp_min(1e-12).sqrt(), torch.ones_like(diagC))
    Cinv = torch.einsum('bik,bk,bjk->bij', U, m / d, U)
    a = m * sc / S                                                            # Sigma^-1 = diag(a) Cinv diag(a)
    w = a * torch.einsum('bij,bj->bi', Cinv, a * m)
    return w / w.sum(-1, keepdim=True)


def gmv_variance_ratio(w: torch.Tensor, R: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Realised variance of w over the future window, relative to the equal-weight portfolio (scale-free per sample)."""
    p = torch.einsum('bln,bn->bl', R, w)
    ew = R.sum(-1) / M.float().sum(-1, keepdim=True)
    return p.var(1) / ew.var(1).clamp_min(1e-12)


def stack(samples: List[SpecSample], n_max: int = 100):
    B = len(samples)
    X = np.zeros((B, n_max, 4), np.float32)
    Y = np.zeros((B, n_max), np.float32)
    M = np.zeros((B, n_max), bool)
    for i, s in enumerate(samples):
        n = len(s.r)
        X[i, :n], Y[i, :n], M[i, :n] = s.feats, s.r, True
    return X, Y, M


# ----------------------------------------------------------------------------- model
def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class SpecNet(nn.Module):
    """Transformer over eigenvalue tokens. diffusion=True: predicts the noise of a noisy correction r_t."""

    def __init__(self, diffusion: bool, d: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.diffusion, self.d = diffusion, d
        self.inp = nn.Linear(4 + int(diffusion), d)
        if diffusion:
            self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)

    def forward(self, feats, mask, y_t=None, t=None):
        x = feats if y_t is None else torch.cat([feats, y_t.unsqueeze(-1)], -1)
        h = self.inp(x)
        if self.diffusion:
            h = h + self.temb(time_embedding(t, self.d)).unsqueeze(1)
        return self.out(self.enc(h, src_key_padding_mask=~mask)).squeeze(-1)


@dataclass
class DenoiserConfig:
    kind: str = 'diffusion'          # 'diffusion' | 'det' | 'gmv' (det network, realised GMV-variance loss)
    steps: int = 3000                # optimiser steps per (re)train, fixed a priori (no validation set)
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    T_diff: int = 100                # diffusion steps (cosine schedule)
    n_samples: int = 32              # samples averaged for the point estimate
    seeds: Tuple[int, ...] = (0, 1, 2)


def cosine_alphas(T: int) -> torch.Tensor:
    s = 0.008
    t = torch.linspace(0, T, T + 1) / T
    ab = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = ab / ab[0]
    beta = (1 - ab[1:] / ab[:-1]).clamp(1e-5, 0.999)
    return beta


class SpecDenoiser:
    """Ensemble of SpecNet (one per seed) for one training cut-off."""

    def __init__(self, cfg: DenoiserConfig, device: str = 'cuda'):
        self.cfg, self.device = cfg, device
        self.beta = cosine_alphas(cfg.T_diff).to(device)
        self.alpha = 1 - self.beta
        self.ab = torch.cumprod(self.alpha, 0)
        self.nets: List[SpecNet] = []
        self.y_scale, self.y_bound = 1.0, 10.0
        self.losses: List[float] = []

    def fit(self, X: np.ndarray, Y: np.ndarray, M: np.ndarray, eig: Optional[tuple] = None):
        """kind 'det'/'diffusion': regress the oracle correction Y. kind 'gmv': Y is ignored; eig = stack_eig(...) and the
        loss is the realised variance of the closed-form GMV portfolio relative to equal weight (Bongiorno et al. 2025)."""
        cfg, dev = self.cfg, self.device
        if cfg.kind == 'gmv':
            self.y_scale, self.y_bound = 1.0, 10.0
            Ut, St, Rt = (torch.tensor(a, device=dev) for a in eig)
        else:
            self.y_scale = float(Y[M].std())
            self.y_bound = float(np.abs(Y[M]).max() / self.y_scale)   # x0 clip range for sampling
        Xt, Yt, Mt = (torch.tensor(a, device=dev) for a in (X, Y / self.y_scale, M))
        self.nets, self.losses = [], []
        for seed in cfg.seeds:
            torch.manual_seed(seed)
            g = torch.Generator(device='cpu').manual_seed(seed)
            net = SpecNet(cfg.kind == 'diffusion').to(dev)
            if cfg.kind == 'gmv':                     # start exactly at NLS (r = 0)
                nn.init.zeros_(net.out.weight); nn.init.zeros_(net.out.bias)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
            run = 0.0
            for it in range(cfg.steps):
                idx = torch.randint(0, len(Xt), (cfg.batch,), generator=g).to(dev)
                x, y, m = Xt[idx], Yt[idx], Mt[idx]
                if cfg.kind == 'diffusion':
                    t = torch.randint(0, cfg.T_diff, (len(idx),), device=dev)
                    eps = torch.randn_like(y)
                    a = self.ab[t].unsqueeze(-1)
                    pred = net(x, m, a.sqrt() * y + (1 - a).sqrt() * eps, t)
                    loss = ((pred - eps) ** 2)[m].mean()
                elif cfg.kind == 'gmv':
                    w = gmv_weights_t(net(x, m), x, m, Ut[idx], St[idx])
                    loss = gmv_variance_ratio(w, Rt[idx], m).mean()
                else:
                    loss = ((net(x, m) - y) ** 2)[m].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                run = 0.98 * run + 0.02 * loss.item() if it else loss.item()
            self.losses.append(run)
            self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray, M: np.ndarray, max_seq: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (mean correction r, its std across samples) in log-eigenvalue units, [B, N].
        Rows are processed in chunks so that at most `max_seq` sequences (rows x samples) are on the GPU at once."""
        rows = max(1, max_seq // (self.cfg.n_samples if self.cfg.kind == 'diffusion' else 1))
        parts = [self._predict(X[i:i + rows], M[i:i + rows]) for i in range(0, len(X), rows)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def _predict(self, X: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cfg, dev = self.cfg, self.device
        x, m = torch.tensor(X, device=dev), torch.tensor(M, device=dev)
        outs = []
        for seed, net in zip(cfg.seeds, self.nets):
            if cfg.kind != 'diffusion':
                outs.append(net(x, m).unsqueeze(0))
                continue
            torch.manual_seed(1000 + seed)
            S = cfg.n_samples
            xs, ms = x.repeat(S, 1, 1), m.repeat(S, 1)
            y = torch.randn(xs.shape[:2], device=dev)
            for t in range(cfg.T_diff - 1, -1, -1):
                tt = torch.full((len(xs),), t, device=dev, dtype=torch.long)
                eps = net(xs, ms, y, tt)
                # x0-clipped posterior step (Ho et al. 2020, "clip_denoised"): the plain eps-form update divides by
                # sqrt(alpha_T) ~ 0.03 at the first step and blows up on out-of-distribution spectra (2008-09, 2020)
                ab = self.ab[t]
                x0 = ((y - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-self.y_bound, self.y_bound)
                if t == 0:
                    y = x0
                    break
                ab_prev = self.ab[t - 1]
                y = (ab_prev.sqrt() * self.beta[t] * x0 + self.alpha[t].sqrt() * (1 - ab_prev) * y) / (1 - ab)
                var = self.beta[t] * (1 - ab_prev) / (1 - ab)
                y = y + var.sqrt() * torch.randn_like(y)
            outs.append(y.view(S, *x.shape[:2]))
        r = torch.cat(outs, 0) * self.y_scale
        sd = r.std(0) if len(r) > 1 else torch.zeros_like(r[0])
        return r.mean(0).cpu().numpy(), sd.cpu().numpy()


# ----------------------------------------------------------------------------- weekly risk models
@dataclass
class WeekInput:
    cols: List[str]
    U: np.ndarray
    lam: np.ndarray
    d_nls: np.ndarray
    sd: np.ndarray           # daily stds
    R: np.ndarray            # daily returns [T, N] (for Ledoit-Wolf)


def week_input(daily_ret: pd.DataFrame, dt: pd.Timestamp, cols: Sequence[str], window: int = 252,
               min_obs: int = 200) -> Optional[WeekInput]:
    R = daily_ret.loc[:dt, list(cols)].iloc[-window:]
    R = R.loc[:, R.notna().sum() >= min_obs]
    if R.shape[1] < 2:
        return None
    Z, sd = standardize(R.values)
    lam, U = eig_desc(sample_corr(Z))
    return WeekInput(list(R.columns), U, lam, nls_eigs(lam, len(R) - 1), sd, R.values)


def to_weekly_cov(inp: WeekInput, C: np.ndarray) -> pd.DataFrame:
    S = DAYS_PER_WEEK * C * np.outer(inp.sd, inp.sd)
    return pd.DataFrame(S, index=inp.cols, columns=inp.cols)


def risk_models_for_week(inp: WeekInput, r_by_model: Dict[str, np.ndarray]) -> Dict[str, pd.DataFrame]:
    """Weekly covariances for one week: daily LW, daily NLS and every learned correction r (log units)."""
    out = {'LW_daily': pd.DataFrame(DAYS_PER_WEEK * lw_cov(inp.R), index=inp.cols, columns=inp.cols),
           'NLS_daily': to_weekly_cov(inp, rebuild_corr(inp.U, inp.d_nls))}
    for name, r in r_by_model.items():
        out[name] = to_weekly_cov(inp, rebuild_corr(inp.U, inp.d_nls * np.exp(r[:len(inp.lam)])))
    return out


def _self_test_denoise():
    rng = np.random.default_rng(0)
    N, T = 60, 252
    true = 0.3 * np.ones((N, N)) + 0.7 * np.eye(N)
    X = rng.multivariate_normal(np.zeros(N), true, size=T)
    Z, _ = standardize(X)
    lam, U = eig_desc(sample_corr(Z))
    d = nls_eigs(lam, T - 1)
    oracle = np.einsum('ik,ij,jk->k', U, true, U)
    err = lambda e: np.linalg.norm(rebuild_corr(U, e) - true)
    assert err(d) < err(lam), 'NLS should beat the sample eigenvalues'
    print(f'self-test: Frobenius error sample {err(lam):.3f}, NLS {err(d):.3f}, oracle {err(oracle):.3f}')
    days = pd.bdate_range('2000-01-03', periods=600)
    df = pd.DataFrame(rng.standard_normal((600, 120)) * 0.01, index=days)
    smp = build_samples(df, days[300:310:5], draws=2)
    Xs, Ys, Ms = stack(smp)
    for kind in ('det', 'diffusion'):
        den = SpecDenoiser(DenoiserConfig(kind=kind, steps=20, seeds=(0,), n_samples=4, T_diff=10),
                           'cuda' if torch.cuda.is_available() else 'cpu').fit(Xs, Ys, Ms)
        r, s = den.predict(Xs, Ms)
        assert r.shape == Ys.shape and np.isfinite(r).all()
    print('self-test passed')

# =====================================================================================================================
# Part B - conditional factor covariance (IPCA)
# =====================================================================================================================
# Conditional factor covariance from characteristics: IPCA (Kelly, Pruitt & Su 2019), the linear special case of
# the conditional autoencoder of Gu, Kelly & Xiu (2021). Experiment E42, Part 9.
#
# Model (daily returns, characteristics updated weekly)
#     r_{d,i} = z_{w(d),i}' Gamma f_d + e_{d,i},     beta_i = Gamma' z_i  (K loadings from L characteristics)
#     z_{w(d)} = characteristics at the last week end strictly before day d (known before the return is realised).
# Estimation on the trailing window of daily returns by alternating least squares:
#     f-step:     f_d = (Gamma' Z_d' Z_d Gamma)^-1 Gamma' Z_d' r_d                (cross-sectional regression per day)
#     Gamma-step: vec(Gamma) solves sum_d (Z_d'Z_d kron f_d f_d') vec(Gamma) = sum_d vec(Z_d' r_d f_d')
# Start: Gamma = top-K eigenvectors of the second-moment matrix of the managed portfolios x_d = Z_d' r_d / n_d.
# Covariance for the next week: Sigma = 5 * (B Sigma_f B' + diag(s2)), B = Z_now Gamma, Sigma_f the sample covariance
# of f over the window, s2 the residual variances. Rotation-invariant (Gamma R, R^-1 f give the same Sigma).
#
# Choices fixed a priori: K = 5 (KPS), 12 style characteristics + sector dummies, ranks mapped to [-0.5, 0.5] each
# week (KPS), 252-day window (same as the other daily estimators), ridge 1e-6 * trace in both steps.
# style characteristics (names in the candidate cube), chosen before any run: CAPM/FF5 betas, downside beta,
# momentum (12-1, 4-week), total and idiosyncratic volatility, liquidity / size proxy, turnover
IPCA_CHARS = ['beta_mkt_1y', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma', 'downside_beta', 'mom_12_1', 'mom_4w',
              'std_3m', 'ivol_ff3_3m', 'log_amt_20', 'turn_3m']


def rank_unit(X: np.ndarray) -> np.ndarray:
    """X [N, L] -> cross-sectional ranks mapped to [-0.5, 0.5] per column; missing -> 0 (the median)."""
    out = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j])
        n = ok.sum()
        if n > 1:
            r = X[ok, j].argsort().argsort()
            out[ok, j] = r / (n - 1) - 0.5
    return out


def ipca_als(R: np.ndarray, Z: np.ndarray, K: int, iters: int = 50, tol: float = 1e-6,
             ridge: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """R [T, N] returns (NaN = missing), Z [T, N, L] instruments per day. Returns Gamma [L, K], F [T, K]."""
    T, N, L = Z.shape
    M = np.isfinite(R)
    Rf = np.where(M, R, 0.0)
    Zm = Z * M[..., None]
    ZZ = np.einsum('tna,tnb->tab', Zm, Zm)                         # [T, L, L]
    Zr = np.einsum('tna,tn->ta', Zm, Rf)                           # [T, L]
    n = np.maximum(M.sum(1), 1)
    X = Zr / n[:, None]                                            # managed portfolios
    _, V = np.linalg.eigh(X.T @ X)
    G = V[:, ::-1][:, :K].copy()

    def f_step(G):
        A = np.einsum('ak,tab,bl->tkl', G, ZZ, G)
        A = A + ridge * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(K)
        return np.linalg.solve(A, (Zr @ G)[..., None])[..., 0]     # [T, K]

    F = f_step(G)
    for _ in range(iters):
        lhs = np.einsum('tab,tk,tl->akbl', ZZ, F, F).reshape(L * K, L * K)
        lhs = lhs + ridge * np.trace(lhs) / (L * K) * np.eye(L * K)
        rhs = np.einsum('ta,tk->ak', Zr, F).reshape(L * K)
        G_new = np.linalg.solve(lhs, rhs).reshape(L, K)
        # normalisation (KPS): Gamma'Gamma = I via QR, factor scale moves into F; Sigma is unaffected
        G_new, _ = np.linalg.qr(G_new)
        F = f_step(G_new)
        change = np.abs(G_new @ G_new.T - G @ G.T).max()
        G = G_new
        if change < tol:
            break
    return G, F


def ipca_cov(R: np.ndarray, Z: np.ndarray, Z_now: np.ndarray, K: int = 5, min_obs: int = 60) -> np.ndarray:
    """Daily covariance [N, N] for the stocks of R from an IPCA fit on the window (R [T, N], Z [T, N, L]) and the
    current characteristics Z_now [N, L]."""
    G, F = ipca_als(R, Z, K)
    Sf = np.cov(F, rowvar=False, ddof=1).reshape(K, K)
    fit = np.einsum('tna,ak,tk->tn', Z, G, F)
    E = np.where(np.isfinite(R), R - fit, np.nan)
    s2 = np.nanvar(E, 0, ddof=1)
    nobs = np.isfinite(E).sum(0)
    s2 = np.where((nobs >= min_obs) & np.isfinite(s2), s2, np.nanmedian(s2))
    B = Z_now @ G
    return B @ Sf @ B.T + np.diag(s2)


def instruments(char_raw: np.ndarray, sector_codes: np.ndarray, n_sectors: int) -> np.ndarray:
    """char_raw [N, L_style] raw characteristics -> [N, L_style + n_sectors] (ranked styles, sector dummies)."""
    D = np.zeros((len(sector_codes), n_sectors))
    D[np.arange(len(sector_codes)), sector_codes] = 1.0
    return np.concatenate([rank_unit(char_raw), D], 1)


def _self_test_ipca(seed: int = 0):
    """Synthetic IPCA data: the estimate recovers the true covariance better than the sample covariance."""
    rng = np.random.default_rng(seed)
    T, N, L, K = 252, 100, 6, 2
    Z0 = np.concatenate([rng.uniform(-0.5, 0.5, (N, L - 1)), np.ones((N, 1))], 1)
    Z = np.repeat(Z0[None], T, 0) + 0.02 * rng.standard_normal((T, N, L))
    G = rng.standard_normal((L, K))
    Sf = np.diag([2e-4, 1e-4])
    F = rng.multivariate_normal(np.zeros(K), Sf, T)
    s2 = rng.uniform(1e-4, 3e-4, N)
    R = np.einsum('tna,ak,tk->tn', Z, G, F) + rng.standard_normal((T, N)) * np.sqrt(s2)
    R[rng.random((T, N)) < 0.03] = np.nan
    true = (Z0 @ G) @ Sf @ (Z0 @ G).T + np.diag(s2)
    est = ipca_cov(R, Z, Z0, K)
    samp = np.cov(np.where(np.isfinite(R), R, np.nanmean(R, 0)), rowvar=False)
    err = lambda S: np.linalg.norm(S - true) / np.linalg.norm(true)
    # minimum-variance check: true variance of the GMV portfolio built from each estimate
    gmv = lambda S: (lambda w: w / w.sum())(np.linalg.solve(S, np.ones(N)))
    v = lambda S: gmv(S) @ true @ gmv(S)
    assert err(est) < err(samp), (err(est), err(samp))
    assert v(est) < v(samp), (v(est), v(samp))
    print(f'IPCA self-test ok: rel. Frobenius error IPCA {err(est):.3f} vs sample {err(samp):.3f}; '
          f'GMV true variance IPCA {v(est):.3e} vs sample {v(samp):.3e} (oracle {v(true):.3e})')


def self_test():
    _self_test_denoise()
    _self_test_ipca()


if __name__ == '__main__':
    self_test()
