"""Alpha models and walk-forward training.

1. AlphaNet: the deep cross-sectional alpha model (frozen design `DL_full`) and the switches used by the comparison
   configurations (relation attention, factor-history Transformer, multi-horizon heads, decision-focused loss).
2. Seed-batched ensemble trainer (E seeds in one forward/backward pass), masked WPCC loss, rank IC.
3. Walk-forward: model tensors on universe slots, retrain schedule, DL on GPU worker processes and ML on CPU workers
   in parallel, result caching.

Tensor conventions (one date = one cross-section; A = max universe size = 100):
    x    [B, A, K]     selected factor exposures (rank-gauss within the universe); [B, A, T, K] with feat_seq
    s    [B, A, T, C]  raw weekly sequences (residual return, return, d log dollar volume), ranked
    m    [B, D]        market state (expanding z-score, past data only)
    rel  dict          sec / ind / geo ids [B, A] (int, -1 = none) and rho [B, A, A] (past 52-week residual corr)
    mask [B, A]        True for valid stocks (padding = False)
    y    [B, A]        next-week FF5 residual return; y_z = z-scored and winsorised (MSE ablation)

Timing (weekly index w, Friday closes): label y[d] is the residual return from d to d+1, known at the close of d+1.
At decision week t the model trains on labels d <= t-1: train weeks, a 1-week embargo, the last 52 weeks for
validation (early stopping), then a refit on the full window. A retrain at t scores weeks t .. t+retrain_every-1.
"""
from __future__ import annotations

import math
import os
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from factors import rank_gauss

# the seed-batched GRU builds its weights on the fly (expected, harmless)
warnings.filterwarnings('ignore', message='RNN module weights are not part of single contiguous chunk')

RELATIONS = ('sector', 'industry', 'geo', 'rho')      # learnable attention biases of the relation layer


# =============================================================================
# 1. Model
# =============================================================================
@dataclass
class ModelConfig:
    n_features: int
    seq_channels: int = 3
    d_market: int = 5
    hidden: int = 64
    seq_hidden: int = 32
    heads: int = 4
    dropout: float = 0.1
    use_gate: bool = True        # market gate x * 2 sigmoid(W m) (MASTER); False = factors enter the MLP unscaled
    use_gru: bool = True         # GRU over the raw weekly sequences
    use_relation: bool = False   # DL_relation: attention across the stocks of a date with learnable relation biases
    feat_seq: int = 0            # DL_tfeat: > 0 = one Transformer layer over the last feat_seq weekly factor snapshots
                                 # (x is [.., A, feat_seq, K]) replaces the feature MLP
    n_out: int = 1               # DL_mh: n_out heads, channel h = forecast of the residual return of week t+1+h


class CSNorm(nn.Module):
    """Cross-sectional normalisation over the valid stocks of each date (+ optional affine). Same statistics in
    training and inference (no running averages), padding excluded."""

    def __init__(self, dim: Optional[int] = None, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.affine = dim is not None
        if self.affine:
            self.weight = nn.Parameter(torch.ones(dim))
            self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, h: Tensor, mask: Tensor) -> Tensor:
        squeeze = h.dim() == 2
        if squeeze:
            h = h.unsqueeze(-1)
        w = mask.unsqueeze(-1).to(h.dtype)
        n = w.sum(1, keepdim=True).clamp_min(1.0)
        mu = (h * w).sum(1, keepdim=True) / n
        var = (((h - mu) * w) ** 2).sum(1, keepdim=True) / n
        out = (h - mu) / torch.sqrt(var + self.eps)
        if self.affine:
            out = out * self.weight + self.bias
        out = out * w
        return out.squeeze(-1) if squeeze else out


class MarketGate(nn.Module):
    """x * 2 sigmoid(W m): market-state-dependent factor re-weighting, initialised to the identity."""

    def __init__(self, k: int, d_market: int):
        super().__init__()
        self.lin = nn.Linear(d_market, k)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x: Tensor, m: Tensor) -> Tensor:
        g = 2.0 * torch.sigmoid(self.lin(m))                              # [B, K]
        return x * g.view(g.shape[0], *([1] * (x.dim() - 2)), g.shape[-1])


def relation_tensors(rel: Dict[str, Tensor]) -> Tensor:
    """Relation indicators [..., R, A, A]: same sector, same industry, same state & different sector, rho."""
    def same(ids):
        return ((ids.unsqueeze(-1) == ids.unsqueeze(-2)) & (ids.unsqueeze(-1) >= 0)).float()
    ss = same(rel['sec'])
    return torch.stack([ss, same(rel['ind']), same(rel['geo']) * (1.0 - ss), rel['rho'].float()], -3)


class RelationalAttention(nn.Module):
    """Multi-head attention across the stocks of one date: logit_ij = q_i k_j / sqrt(d) + sum_r b_{r,h} R_r[i, j].
    With b = 0 a cross-sectional Transformer layer; large b turn it into graph attention on the prior graph."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.h, self.dk = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.rel_bias = nn.Parameter(torch.zeros(len(RELATIONS), heads))

    def forward(self, h: Tensor, mask: Tensor, rel: Dict[str, Tensor]) -> Tensor:
        B, A, D = h.shape
        q, k, v = self.qkv(h).view(B, A, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)    # B,H,A,dk
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        logits = logits + torch.einsum('brij,rh->bhij', relation_tensors(rel), self.rel_bias)
        logits = logits.masked_fill(~mask[:, None, None, :], float('-inf'))
        attn = torch.nan_to_num(torch.softmax(logits, -1), nan=0.0)
        z = (self.drop(attn) @ v).transpose(1, 2).reshape(B, A, D)
        return self.out(z)


class AlphaNet(nn.Module):
    """market gate -> feature MLP (or factor-history Transformer) | GRU over raw sequences -> fuse -> CSNorm
    [-> relation attention + FFN] -> head -> CSNorm(score). Used to initialise each seed of EnsembleAlphaNet."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden
        if cfg.use_gate:
            self.gate = MarketGate(cfg.n_features, cfg.d_market)
        if cfg.feat_seq:
            self.ft_emb = nn.Linear(cfg.n_features, H)
            self.ft_pos = nn.Parameter(0.02 * torch.randn(cfg.feat_seq, H))
            self.ft_ln1, self.ft_ln2 = nn.LayerNorm(H), nn.LayerNorm(H)
            self.ft_qkv, self.ft_out = nn.Linear(H, 3 * H), nn.Linear(H, H)
            self.ft_ffn0, self.ft_ffn1 = nn.Linear(H, 2 * H), nn.Linear(2 * H, H)
        else:
            self.feat = nn.Sequential(nn.Linear(cfg.n_features, H), nn.GELU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(H, H))
        fuse_in = H
        if cfg.use_gru:
            self.gru = nn.GRU(cfg.seq_channels, cfg.seq_hidden, batch_first=True)
            fuse_in += cfg.seq_hidden
        self.fuse = nn.Linear(fuse_in, H)
        self.norm0 = CSNorm(H)
        if cfg.use_relation:
            self.attn = RelationalAttention(H, cfg.heads, cfg.dropout)
            self.ln1 = nn.LayerNorm(H)
            self.ffn = nn.Sequential(nn.Linear(H, 2 * H), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * H, H))
            self.ln2 = nn.LayerNorm(H)
        self.head = nn.Sequential(nn.Linear(H, H // 2), nn.GELU(), nn.Linear(H // 2, cfg.n_out))
        self.out_norm = CSNorm(None)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, s, m, rel, mask) -> Tensor:
        B, A = x.shape[:2]
        cfg = self.cfg
        xg = self.gate(x, m) if cfg.use_gate else x
        h = self._factor_seq(xg) if cfg.feat_seq else self.feat(xg)
        if cfg.use_gru:
            _, hs = self.gru(s.reshape(B * A, s.shape[2], s.shape[3]))
            h = torch.cat([h, hs[-1].view(B, A, -1)], -1)
        h = F.gelu(self.norm0(self.fuse(h), mask))
        if cfg.use_relation:
            h = self.ln1(h + self.drop(self.attn(h, mask, rel)))
            h = self.ln2(h + self.drop(self.ffn(h)))
        score = self.head(h)
        if cfg.n_out == 1:
            return self.out_norm(score.squeeze(-1), mask)
        return torch.stack([self.out_norm(score[..., j], mask) for j in range(cfg.n_out)], -1)

    def _factor_seq(self, x: Tensor) -> Tensor:
        """x [B, A, T, K] -> [B, A, H]: one pre-norm Transformer layer over the T weekly snapshots, last token."""
        B, A, T, K = x.shape
        H, nh = self.cfg.hidden, self.cfg.heads
        z = (self.ft_emb(x) + self.ft_pos).reshape(B * A, T, H)
        q, k, v = self.ft_qkv(self.ft_ln1(z)).view(B * A, T, 3, nh, H // nh).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.cfg.dropout if self.training else 0.0)
        z = z + self.drop(self.ft_out(o.transpose(1, 2).reshape(B * A, T, H)))
        z = z + self.drop(self.ft_ffn1(self.drop(F.gelu(self.ft_ffn0(self.ft_ln2(z))))))
        return z[:, -1].view(B, A, H)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# 2. Losses and metrics (vectorised over dates, masked)
# =============================================================================
def _head_weights(pred: Tensor, mask: Tensor) -> Tensor:
    """WPCC weights 0.5^{rank/(n-1)} by descending prediction rank among valid stocks (no grad)."""
    with torch.no_grad():
        p = pred.masked_fill(~mask, float('-inf'))
        order = p.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(p.shape[1], device=p.device).expand_as(order))
        n = mask.sum(1, keepdim=True).clamp_min(2)
        w = torch.pow(0.5, rank.float() / (n - 1).float()) * mask
        return w / w.sum(1, keepdim=True).clamp_min(1e-12)


def _wpcc_dates(pred: Tensor, y: Tensor, mask: Tensor, eps: float = 1e-8):
    """Per-date weighted Pearson correlation [B] and validity flag [B]."""
    mask = mask & torch.isfinite(y)
    y = torch.where(mask, y, torch.zeros_like(y))
    w = _head_weights(pred, mask)
    pm, ym = (w * pred).sum(1, keepdim=True), (w * y).sum(1, keepdim=True)
    cov = (w * (pred - pm) * (y - ym)).sum(1)
    pv = (w * (pred - pm) ** 2).sum(1).clamp_min(eps)
    yv = (w * (y - ym) ** 2).sum(1)
    ok = (mask.sum(1) >= 2) & (yv > eps)
    corr = cov / (pv.sqrt() * yv.clamp_min(eps).sqrt())
    return corr, ok


def wpcc_loss(pred: Tensor, y: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    """Negative head-weighted Pearson correlation (weighted means in covariance and variances, a proper correlation
    in [-1, 1]), per date, equal-weighted across dates."""
    corr, ok = _wpcc_dates(pred, y, mask, eps)
    if not ok.any():
        return pred.sum() * 0.0
    return -corr[ok].mean()


def rank_ic(pred: Tensor, y: Tensor, mask: Tensor) -> Tensor:
    """Spearman IC per date (ties broken arbitrarily). Returns [B] (NaN where < 3 valid)."""
    mask = mask & torch.isfinite(y)

    def ranks(v):
        v = v.masked_fill(~mask, float('inf'))
        r = torch.empty_like(v)
        order = v.argsort(1)
        r.scatter_(1, order, torch.arange(v.shape[1], device=v.device, dtype=v.dtype).expand_as(v))
        return r
    rp, ry = ranks(pred), ranks(torch.where(mask, y, torch.zeros_like(y)))
    n = mask.sum(1).clamp_min(1).to(pred.dtype)
    w = mask.to(pred.dtype)
    mp, my = (rp * w).sum(1) / n, (ry * w).sum(1) / n
    cov = ((rp - mp[:, None]) * (ry - my[:, None]) * w).sum(1)
    vp = (((rp - mp[:, None]) ** 2) * w).sum(1)
    vy = (((ry - my[:, None]) ** 2) * w).sum(1)
    ic = cov / torch.sqrt(vp * vy).clamp_min(1e-12)
    return torch.where(mask.sum(1) >= 3, ic, torch.full_like(ic, float('nan')))


def capped_simplex_proj(v: Tensor, mask: Tensor, cap: float, iters: int = 30) -> Tensor:
    """Euclidean projection of each row of v (valid slots = mask) onto {sum w = 1, 0 <= w <= cap}; invalid -> 0.
    The shift tau is found by bisection without gradient and then re-expressed through the free coordinates,
    so autograd sees the exact Jacobian of the projection."""
    big = torch.finfo(v.dtype).max / 4
    with torch.no_grad():
        lo = torch.where(mask, v, torch.full_like(v, big)).min(-1, keepdim=True).values - cap
        hi = torch.where(mask, v, torch.full_like(v, -big)).max(-1, keepdim=True).values
        for _ in range(iters):
            tau = (lo + hi) / 2
            s = torch.where(mask, (v - tau).clamp(0, cap), torch.zeros_like(v)).sum(-1, keepdim=True)
            lo, hi = torch.where(s > 1, tau, lo), torch.where(s > 1, hi, tau)
        tau = (lo + hi) / 2
        free = mask & ((v - tau) > 0) & ((v - tau) < cap)
        capped = (mask & ((v - tau) >= cap)).to(v.dtype)
    n_free = free.to(v.dtype).sum(-1, keepdim=True)
    tau_free = (torch.where(free, v, torch.zeros_like(v)).sum(-1, keepdim=True)
                - (1 - cap * capped.sum(-1, keepdim=True))) / n_free.clamp_min(1)
    tau = torch.where(n_free > 0, tau_free, tau)        # no free coordinate (all held names at the cap): tau is flat
    return torch.where(mask, (v - tau).clamp(0, cap), torch.zeros_like(v))


# =============================================================================
# 3. Data container on the GPU
# =============================================================================
class TensorData:
    """All model inputs for every week, gathered to the universe (A slots) and kept on `device`."""

    def __init__(self, arrays: Dict[str, np.ndarray], device):
        self.device = device
        t = lambda k, dt=torch.float32: torch.as_tensor(arrays[k], dtype=dt, device=device)
        self.x, self.s, self.m = t('x'), t('s'), t('m')
        self.y, self.y_z = t('y'), t('y_z')
        self.y_mh = t('y_mh') if 'y_mh' in arrays else None          # [W, A, H] labels of the multi-horizon heads
        self.mask = t('mask', torch.bool)
        self.rel = {'sec': t('sec', torch.long), 'ind': t('ind', torch.long),
                    'geo': t('geo', torch.long), 'rho': t('rho', torch.float16)}

    def batch(self, idx: Sequence[int]):
        i = torch.as_tensor(np.asarray(idx), device=self.device, dtype=torch.long)
        rel = {k: v[i] for k, v in self.rel.items()}
        return self.x[i], self.s[i], self.m[i], rel, self.mask[i], self.y[i], self.y_z[i]


# =============================================================================
# 4. Training: E seeds of AlphaNet trained in ONE forward/backward pass
# =============================================================================
@dataclass
class TrainConfig:
    loss: str = 'wpcc'                  # 'wpcc' | 'mse' (DL_mse)
    lr: float = 4e-4
    weight_decay: float = 1e-4
    batch_dates: int = 32
    max_epochs: int = 30
    patience: int = 5
    grad_clip: float = 1.0
    seeds: Sequence[int] = tuple(range(10))
    refit: bool = True                  # after early stopping, refit on train + validation for the best epochs
    # Zero-initialised conditioning parameters (market gate, relation biases) would barely move at the global lr in the
    # ~60 optimiser steps before early stopping (E08): they get their own lr and no weight decay.
    gate_lr: Optional[float] = 1e-2
    rel_bias_lr: Optional[float] = 1e-2
    # DL_port, decision-focused loss (Lee et al. 2025): (1 - port_weight) * WPCC + port_weight * portfolio loss.
    # Portfolio layer: w = projection of score / port_temp onto {sum w = 1, 0 <= w <= port_cap} (MVO with identity
    # residual risk under the long-only cap); portfolio loss = -(w'y - mean y) / std y per date.
    port_weight: float = 0.0
    port_temp: float = 10.0             # fixed a priori: ~28 names held, ~13 at the 5% cap for N(0,1) scores
    port_cap: float = 0.05
    # DL_mh, multi-horizon heads: loss = sum_h mh_weights[h] * WPCC(score_h, residual of week t+1+h); head-h labels
    # whose week ends after the last label week of the training set are dropped
    mh_weights: Optional[Tuple[float, ...]] = None


class EnsembleAlphaNet(nn.Module):
    """E independent AlphaNets whose parameters are stacked on a leading seed axis.

    The model is tiny, so training time is dominated by per-step dispatch overhead; batching the seeds makes E
    models cost about as much as one. Each copy is initialised exactly like an AlphaNet built under its own seed and
    has its own data order, optimiser state (AdamW is element-wise), gradient clipping and early stopping, so the
    ensemble is equivalent to training the E models separately (checked in _self_test).
    """

    def __init__(self, cfg: ModelConfig, seeds: Sequence[int]):
        super().__init__()
        self.cfg, self.seeds, self.E = cfg, tuple(seeds), len(seeds)
        self.params = nn.ParameterDict()
        self.reinit()

    def reinit(self):
        """Cold start: re-draw the initial weights of every copy from its own seed."""
        states = []
        for s in self.seeds:
            torch.manual_seed(s)
            states.append(AlphaNet(self.cfg).state_dict())
        self.load_singles(states)

    def load_singles(self, states: List[Dict[str, Tensor]]):
        dev = next(iter(self.params.values())).device if len(self.params) else 'cpu'
        for name in states[0]:
            stacked = torch.stack([st[name].float() for st in states]).to(dev)
            k = name.replace('.', '__')
            if k in self.params:
                with torch.no_grad():
                    self.params[k].copy_(stacked)
            else:
                self.params[k] = nn.Parameter(stacked)

    def to_single(self, e: int) -> Dict[str, Tensor]:
        return {k.replace('__', '.'): v[e].detach().clone() for k, v in self.params.items()}

    def n_params_single(self) -> int:
        return sum(v[0].numel() for v in self.params.values())

    # ---- functional building blocks with a leading seed axis E ----
    def P(self, name):
        return self.params[name.replace('.', '__')]

    def lin(self, x: Tensor, name: str) -> Tensor:
        W, b = self.P(name + '.weight'), self.P(name + '.bias')          # [E,out,in], [E,out]
        shp = x.shape
        y = torch.baddbmm(b.unsqueeze(1), x.reshape(self.E, -1, shp[-1]), W.transpose(1, 2))
        return y.view(*shp[:-1], W.shape[1])

    def _bshape(self, v: Tensor, nd: int) -> Tensor:                      # [E,D] -> [E,1,..,1,D]
        return v.view(self.E, *([1] * (nd - 2)), v.shape[-1])

    def csnorm(self, h: Tensor, mask: Tensor, name: Optional[str], eps: float = 1e-5) -> Tensor:
        squeeze = h.dim() == 3                                              # [E,B,A]
        if squeeze:
            h = h.unsqueeze(-1)
        w = mask.unsqueeze(-1).to(h.dtype)
        n = w.sum(2, keepdim=True).clamp_min(1.0)
        mu = (h * w).sum(2, keepdim=True) / n
        var = (((h - mu) * w) ** 2).sum(2, keepdim=True) / n
        out = (h - mu) / torch.sqrt(var + eps)
        if name is not None:
            out = out * self._bshape(self.P(name + '.weight'), out.dim()) + self._bshape(self.P(name + '.bias'), out.dim())
        out = out * w
        return out.squeeze(-1) if squeeze else out

    def layernorm(self, h: Tensor, name: str) -> Tensor:
        out = F.layer_norm(h, (h.shape[-1],))
        return out * self._bshape(self.P(name + '.weight'), h.dim()) + self._bshape(self.P(name + '.bias'), h.dim())

    def gru(self, s: Tensor) -> Tensor:
        """s [E, n, T, C] -> last hidden state [E, n, Hs]: one fused cuDNN GRU call per seed with that seed's weights
        (a block-diagonal GRU over all seeds is faster but needs ~1.3 GB of cuDNN workspace)."""
        E, n, T, C = s.shape
        Wih, Whh = self.P('gru.weight_ih_l0'), self.P('gru.weight_hh_l0')   # [E,3H,C], [E,3H,H]
        bih, bhh = self.P('gru.bias_ih_l0'), self.P('gru.bias_hh_l0')        # [E,3H]
        h0 = s.new_zeros(1, n, Whh.shape[-1])
        out = []
        for e in range(E):
            _, hn = torch._VF.gru(s[e], h0, [Wih[e], Whh[e], bih[e], bhh[e]], True, 1, 0.0, self.training, False, True)
            out.append(hn[0])
        return torch.stack(out)

    def attention(self, h: Tensor, mask: Tensor, rel: Dict[str, Tensor]) -> Tensor:
        E, B, A, D = h.shape
        H = self.cfg.heads
        dk = D // H
        q, k, v = self.lin(h, 'attn.qkv').view(E, B, A, 3, H, dk).permute(3, 0, 1, 4, 2, 5)   # E,B,H,A,dk
        logits = q @ k.transpose(-1, -2) / math.sqrt(dk)                                     # E,B,H,A,A
        R = relation_tensors(rel).to(h.dtype)                                               # E,B,R,A,A
        logits = logits + torch.einsum('ebrij,erh->ebhij', R, self.P('attn.rel_bias'))
        logits = logits.masked_fill(~mask[:, :, None, None, :], float('-inf'))
        attn = torch.nan_to_num(torch.softmax(logits, -1), nan=0.0)
        attn = F.dropout(attn, self.cfg.dropout, self.training)
        z = (attn @ v).transpose(2, 3).reshape(E, B, A, D)
        return self.lin(z, 'attn.out')

    def forward(self, x, s, m, rel, mask) -> Tensor:
        """Inputs carry a leading seed axis E: x [E,B,A,K], s [E,B,A,T,C], m [E,B,D], mask [E,B,A].
        Returns [E,B,A] (or [E,B,A,n_out] with multi-horizon heads)."""
        cfg, p = self.cfg, self.cfg.dropout
        E, B, A = x.shape[:3]
        if cfg.use_gate:
            g = 2.0 * torch.sigmoid(self.lin(m, 'gate.lin'))                              # [E, B, K]
            x = x * g.view(E, B, *([1] * (x.dim() - 3)), g.shape[-1])
        if cfg.feat_seq:
            h = self._factor_seq(x)
        else:
            h = self.lin(F.dropout(F.gelu(self.lin(x, 'feat.0')), p, self.training), 'feat.3')
        if cfg.use_gru:
            hs = self.gru(s.reshape(E, B * A, s.shape[-2], s.shape[-1])).view(E, B, A, -1)
            h = torch.cat([h, hs], -1)
        h = F.gelu(self.csnorm(self.lin(h, 'fuse'), mask, 'norm0'))
        if cfg.use_relation:
            h = self.layernorm(h + F.dropout(self.attention(h, mask, rel), p, self.training), 'ln1')
            f = self.lin(F.dropout(F.gelu(self.lin(h, 'ffn.0')), p, self.training), 'ffn.3')
            h = self.layernorm(h + F.dropout(f, p, self.training), 'ln2')
        score = self.lin(F.gelu(self.lin(h, 'head.0')), 'head.2')
        if cfg.n_out == 1:
            return self.csnorm(score.squeeze(-1), mask, None)
        return torch.stack([self.csnorm(score[..., j], mask, None) for j in range(cfg.n_out)], -1)

    def _factor_seq(self, x: Tensor) -> Tensor:
        """x [E, B, A, T, K] -> [E, B, A, H] (same computation as AlphaNet._factor_seq, per seed). In training the
        block is gradient-checkpointed: only its input is stored and the token activations are recomputed in the
        backward pass (identical result, ~3x less memory)."""
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            step = max(1, 8 * 26 // x.shape[3])            # dates per chunk: the recomputation peak scales with the chunk
            return torch.cat([checkpoint(self._factor_seq_block, x[:, b:b + step], use_reentrant=False)
                              for b in range(0, x.shape[1], step)], 1)
        return self._factor_seq_block(x)

    def _factor_seq_block(self, x: Tensor) -> Tensor:
        E, B, A, T, K = x.shape
        H, nh, p = self.cfg.hidden, self.cfg.heads, self.cfg.dropout
        z = (self.lin(x, 'ft_emb') + self.P('ft_pos').view(E, 1, 1, T, H)).reshape(E, B * A, T, H)
        q, k, v = self.lin(self.layernorm(z, 'ft_ln1'), 'ft_qkv').view(E, B * A, T, 3, nh, H // nh).permute(3, 0, 1, 4, 2, 5)
        o = F.scaled_dot_product_attention(q.reshape(-1, T, H // nh), k.reshape(-1, T, H // nh), v.reshape(-1, T, H // nh),
                                           dropout_p=p if self.training else 0.0)
        o = o.view(E, B * A, nh, T, H // nh).transpose(2, 3).reshape(E, B * A, T, H)
        z = z + F.dropout(self.lin(o, 'ft_out'), p, self.training)
        f = self.lin(F.dropout(F.gelu(self.lin(self.layernorm(z, 'ft_ln2'), 'ft_ffn0')), p, self.training), 'ft_ffn1')
        z = z + F.dropout(f, p, self.training)
        return z[:, :, -1].view(E, B, A, H)


def _param_groups(named_params, tc: TrainConfig) -> List[Dict]:
    """AdamW groups: the market gate and the relation biases get their own lr and no weight decay."""
    def kind(name):                     # names: 'attn__rel_bias', 'gate__lin__weight', ...
        if 'rel_bias' in name:
            return 'rel_bias'
        return 'gate' if name.startswith('gate') else None
    lrs = {'rel_bias': tc.rel_bias_lr, 'gate': tc.gate_lr}
    groups = {'rel_bias': [], 'gate': [], None: []}
    for n, p in named_params:
        k = kind(n)
        groups[k if k is not None and lrs[k] is not None else None].append(p)
    out = [dict(params=groups[None])]
    out += [dict(params=groups[k], lr=lrs[k], weight_decay=0.0) for k in ('rel_bias', 'gate') if groups[k]]
    return out


def _expand(t: Tensor, E: int) -> Tensor:
    return t.unsqueeze(0).expand(E, *t.shape)


def _seed_batch(data: TensorData, idx: np.ndarray):
    """idx [E,B] (one data order per seed) or [B] (shared, broadcast to every seed)."""
    i = torch.as_tensor(np.asarray(idx), device=data.device, dtype=torch.long)
    rel = {k: v[i] for k, v in data.rel.items()}
    return data.x[i], data.s[i], data.m[i], rel, data.mask[i], data.y[i], data.y_z[i]


def _per_seed_loss(pred: Tensor, y: Tensor, y_z: Tensor, mask: Tensor, kind: str) -> Tensor:
    """Sum over seeds of each seed's own mean loss (seeds have separate parameters -> separate gradients)."""
    E, B, A = pred.shape
    if kind == 'wpcc':
        corr, ok = _wpcc_dates(pred.reshape(E * B, A), y.reshape(E * B, A), mask.reshape(E * B, A))
        corr, ok = corr.view(E, B), ok.view(E, B)
        w = ok.to(corr.dtype)
        per = -((torch.where(ok, corr, torch.zeros_like(corr)) * w).sum(1) / w.sum(1).clamp_min(1e-8))
    else:
        mk = mask & torch.isfinite(y_z)
        d = torch.where(mk, pred - y_z, torch.zeros_like(pred))
        per = (d ** 2).sum((1, 2)) / mk.sum((1, 2)).clamp_min(1)
    return per.sum()


def _per_seed_port_loss(pred: Tensor, y: Tensor, mask: Tensor, tc: TrainConfig) -> Tensor:
    E, B, A = pred.shape
    mk = (mask & torch.isfinite(y)).reshape(E * B, A)
    p = pred.reshape(E * B, A)
    yy = torch.where(mk, y.reshape(E * B, A), torch.zeros_like(p))
    w = capped_simplex_proj(p / tc.port_temp, mk, tc.port_cap)
    n = mk.sum(1).clamp_min(2).to(p.dtype)
    ym = yy.sum(1) / n
    ysd = (((yy - ym[:, None]) ** 2 * mk).sum(1) / (n - 1)).sqrt().clamp_min(1e-8)
    act = ((w * yy).sum(1) - ym) / ysd
    ok = (mk.sum(1) >= 20).view(E, B).to(p.dtype)
    return -((act.view(E, B) * ok).sum(1) / ok.sum(1).clamp_min(1)).sum()


def _clip_per_seed(params, max_norm: float, E: int):
    grads = [p.grad for p in params if p.grad is not None]
    sq = torch.stack([g.pow(2).reshape(E, -1).sum(1) for g in grads]).sum(0)
    coef = (max_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef.view(E, *([1] * (g.dim() - 1))))


@torch.no_grad()
def ens_predict(net: EnsembleAlphaNet, data: TensorData, idx, bs: int = 16, all_heads: bool = False) -> Tensor:
    """Scores of every seed [E, len(idx), A] on shared dates (multi-horizon heads: channel 0 unless all_heads,
    then [E, len(idx), A, n_out])."""
    net.eval()
    out = []
    for a in range(0, len(idx), bs):
        x, s, m, rel, mask, *_ = _seed_batch(data, idx[a:a + bs])
        E = net.E
        p = net(_expand(x, E), _expand(s, E), _expand(m, E), {k: _expand(v, E) for k, v in rel.items()},
                _expand(mask, E))
        out.append(p if (all_heads or p.dim() == 3) else p[..., 0])
    return torch.cat(out, 1)


def _seed_ics(net, data, idx) -> np.ndarray:
    """Per-seed mean rank IC over dates idx."""
    p = ens_predict(net, data, idx)
    E, B, A = p.shape
    _, _, _, _, mask, y, _ = _seed_batch(data, idx)
    ic = rank_ic(p.reshape(E * B, A), _expand(y, E).reshape(E * B, A), _expand(mask, E).reshape(E * B, A)).view(E, B)
    return torch.nanmean(ic, 1).cpu().numpy()


def _ens_ic(net, data, idx) -> float:
    """Rank IC of the seed-averaged score."""
    p = ens_predict(net, data, idx).mean(0)
    _, _, _, _, mask, y, _ = _seed_batch(data, idx)
    return float(torch.nanmean(rank_ic(p, y, mask)).item())


def _train_epochs(net: EnsembleAlphaNet, data: TensorData, train_idx: np.ndarray, tc: TrainConfig,
                  max_epochs: int, rngs, on_epoch) -> int:
    """Shared epoch loop; `on_epoch(ep)` returns True to stop. Each seed shuffles with its own rng."""
    params = list(net.parameters())
    opt = torch.optim.AdamW(_param_groups(net.params.items(), tc), lr=tc.lr, weight_decay=tc.weight_decay)
    last = int(np.max(train_idx))
    ep = 0
    for ep in range(1, max_epochs + 1):
        net.train()
        perms = np.stack([r.permutation(train_idx) for r in rngs])          # E, n
        for a in range(0, perms.shape[1], tc.batch_dates):
            bi = perms[:, a:a + tc.batch_dates]
            x, s, m, rel, mask, y, y_z = _seed_batch(data, bi)
            pred = net(x, s, m, rel, mask)
            if pred.dim() == 4:                                             # multi-horizon heads
                ti = torch.as_tensor(bi, device=data.device, dtype=torch.long)
                n_h = pred.shape[-1]
                wts = tc.mh_weights or (1.0 / n_h,) * n_h
                loss = wts[0] * _per_seed_loss(pred[..., 0], y, y_z, mask, tc.loss)
                for j in range(1, n_h):                                     # label of head j known at week d+1+j
                    yj = data.y_mh[ti][..., j]
                    mj = mask & (ti <= last - j).unsqueeze(-1)
                    loss = loss + wts[j] * _per_seed_loss(pred[..., j], yj, yj, mj, 'wpcc')
                pred = pred[..., 0]
            else:
                loss = _per_seed_loss(pred, y, y_z, mask, tc.loss)
            if tc.port_weight > 0:
                loss = (1 - tc.port_weight) * loss + tc.port_weight * _per_seed_port_loss(pred, y, mask, tc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            _clip_per_seed(params, tc.grad_clip, net.E)
            opt.step()
        if on_epoch(ep):
            break
    return ep


def fit_ensemble(net: EnsembleAlphaNet, data: TensorData, train_idx, val_idx, tc: TrainConfig, rngs) -> Dict:
    """Early stopping on validation rank IC, independently per seed; restores each seed's best weights."""
    E = net.E
    best = np.full(E, -np.inf)
    best_ep = np.zeros(E, dtype=int)
    bad = np.zeros(E, dtype=int)
    stopped = np.zeros(E, dtype=bool)
    best_state = {k: v.detach().clone() for k, v in net.params.items()}

    def on_epoch(ep):
        ics = _seed_ics(net, data, val_idx)
        for e in range(E):
            if stopped[e]:
                continue
            if np.isfinite(ics[e]) and ics[e] > best[e]:
                best[e], best_ep[e], bad[e] = ics[e], ep, 0
                for k, v in net.params.items():
                    best_state[k][e] = v.detach()[e]
            else:
                bad[e] += 1
                stopped[e] = bad[e] >= tc.patience
        return bool(stopped.all())

    ep = _train_epochs(net, data, train_idx, tc, tc.max_epochs, rngs, on_epoch)
    with torch.no_grad():
        for k, v in net.params.items():
            v.copy_(best_state[k])
    return dict(best_epoch=np.maximum(best_ep, 1), early_stopped=stopped.copy(), epochs_run=ep)


def refit_ensemble(net: EnsembleAlphaNet, data: TensorData, idx, tc: TrainConfig, epochs: np.ndarray, rngs):
    """Train on idx for max(epochs) epochs; keep seed e's weights after exactly epochs[e] epochs."""
    snap = {k: v.detach().clone() for k, v in net.params.items()}

    def on_epoch(ep):
        for k, v in net.params.items():
            for e in np.where(epochs == ep)[0]:
                snap[k][e] = v.detach()[e]
        return False

    _train_epochs(net, data, idx, tc, int(epochs.max()), rngs, on_epoch)
    with torch.no_grad():
        for k, v in net.params.items():
            v.copy_(snap[k])


class EnsembleTrainer:
    """Per retrain (cold start): (1) train E seeds with early stopping on the validation block (gives the validation
    IC and the best epoch per seed); (2) if tc.refit, re-train from the same start on train + validation for each
    seed's best epoch count and score with the refitted models."""

    def __init__(self, mcfg: ModelConfig, tc: TrainConfig, data: TensorData):
        self.mcfg, self.tc, self.data = mcfg, tc, data
        self.net = EnsembleAlphaNet(mcfg, tc.seeds).to(data.device)

    def retrain(self, train_idx, val_idx, full_idx=None) -> Dict:
        tc = self.tc
        self.net.reinit()
        st = fit_ensemble(self.net, self.data, train_idx, val_idx, tc, [np.random.default_rng(s) for s in tc.seeds])
        out = dict(val_ic=_ens_ic(self.net, self.data, val_idx), train_ic=_ens_ic(self.net, self.data, train_idx),
                   best_epoch=float(st['best_epoch'].mean()), early_stopped=float(st['early_stopped'].mean()),
                   epochs_run=st['epochs_run'], refit_ic=float('nan'))
        if tc.refit and full_idx is not None:
            self.net.reinit()
            rngs = [np.random.default_rng(s + 10_000) for s in tc.seeds]
            refit_ensemble(self.net, self.data, full_idx, tc, st['best_epoch'], rngs)
            out['refit_ic'] = _ens_ic(self.net, self.data, full_idx)
        return out

    def predict(self, idx, all_heads: bool = False) -> np.ndarray:
        """Seed-averaged scores [len(idx), A] (all_heads: [len(idx), A, n_out])."""
        return ens_predict(self.net, self.data, idx, all_heads=all_heads).mean(0).float().cpu().numpy()

    def singles(self) -> List[Dict[str, Tensor]]:
        return [self.net.to_single(e) for e in range(self.net.E)]


def _self_test(device='cpu'):
    """Padding invariance, and every seed of the batched ensemble reproduces a separately built AlphaNet."""
    torch.manual_seed(0)
    A, K, T, C = 30, 12, 26, 3
    arrays = dict(x=np.random.randn(8, A, K), s=np.random.randn(8, A, T, C), m=np.random.randn(8, 5),
                  y=np.random.randn(8, A), y_z=np.random.randn(8, A), y_mh=np.random.randn(8, A, 4),
                  mask=np.random.rand(8, A) > 0.2, sec=np.random.randint(0, 4, (8, A)),
                  ind=np.random.randint(0, 8, (8, A)), geo=np.random.randint(0, 5, (8, A)),
                  rho=np.random.rand(8, A, A) * 2 - 1)
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False          # cuDNN's GRU uses TF32 by default (~1e-3 differences)
    for flags in (dict(), dict(use_gru=False), dict(use_gate=False), dict(use_relation=True), dict(n_out=4),
                  dict(feat_seq=4)):
        data = TensorData({**arrays, 'x': np.random.randn(8, A, 4, K)} if flags.get('feat_seq') else arrays, device)
        x, s, m, rel, mask, y, _ = data.batch(range(4))
        cfg = ModelConfig(n_features=K, **flags)
        states = []
        for seed in (3, 7):                          # randomise the zero-initialised gate so that it is exercised
            torch.manual_seed(seed)
            single = AlphaNet(cfg).to(device).eval()
            with torch.no_grad():
                for p in (single.gate.parameters() if cfg.use_gate else []):
                    p.normal_(0, 0.3)
            states.append(single.state_dict())
        ens = EnsembleAlphaNet(cfg, seeds=(3, 7)).to(device).eval()
        ens.load_singles(states)
        p_ens = ens_predict(ens, data, np.arange(4), all_heads=True)
        x2 = x.clone()
        x2[~mask] = 99.0
        with torch.no_grad():
            p1 = single(x, s, m, rel, mask)
            assert torch.allclose(p1[mask], single(x2, s, m, rel, mask)[mask], atol=1e-5), f'padding leak {flags}'
            assert (p1[~mask] == 0).all(), f'padding must be zero {flags}'
        assert torch.allclose(p_ens[1], p1, atol=1e-4), f'ensemble copy differs from the single model {flags}'
    for flags, tkw in ((dict(), {}), (dict(n_out=4), dict(mh_weights=(0.5, 1 / 6, 1 / 6, 1 / 6))),
                       (dict(), dict(port_weight=0.5)), (dict(use_relation=True), dict(loss='mse'))):
        data = TensorData(arrays, device)
        tc = TrainConfig(max_epochs=2, patience=1, seeds=(0, 1), batch_dates=4, **tkw)
        tr = EnsembleTrainer(ModelConfig(n_features=K, **flags), tc, data)
        st = tr.retrain(np.arange(5), np.arange(5, 8), full_idx=np.arange(8))
        assert np.isfinite(tr.predict(np.arange(8))).all() and np.isfinite(st['val_ic']), (flags, tkw)
    torch.backends.cudnn.allow_tf32 = tf32
    print(f'models self-test ok: {AlphaNet(ModelConfig(n_features=60)).n_params():,} parameters (60 features); '
          'padding invariance, ensemble == single models, training steps ✓')


# =============================================================================
# 5. Model tensors gathered to universe slots
# =============================================================================
def universe_slots(mask: np.ndarray, A: int = 100) -> np.ndarray:
    """[W, A] stock column index of each slot (-1 = padding), stocks in column order."""
    W, N = mask.shape
    slots = np.full((W, A), -1, dtype=np.int64)
    for w in range(W):
        idx = np.flatnonzero(mask[w])[:A]
        slots[w, :len(idx)] = idx
    return slots


def _gather(panel: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """panel [W, N, ...] -> [W, A, ...] (zeros at padding)."""
    W, A = slots.shape
    safe = np.where(slots >= 0, slots, 0)
    out = np.take_along_axis(panel, safe.reshape(W, A, *([1] * (panel.ndim - 2))), axis=1)
    out[slots < 0] = 0
    return out


def build_model_arrays(feat_std: np.ndarray, seq_panels: Dict[str, np.ndarray], target: np.ndarray,
                       universe: np.ndarray, resid_weekly: np.ndarray, market_ret: np.ndarray,
                       sector: np.ndarray, industry: np.ndarray, state: np.ndarray,
                       T: int = 26, A: int = 100, rho_window: int = 52, feat_hist: int = 0,
                       target_mh: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Assemble every model input on the weekly grid.

    feat_std     [W, N, K] factor exposures already rank-gaussed inside the universe
    seq_panels   {name: [W, N]} weekly raw series; each is rank-gaussed across all valid stocks
    target       [W, N] next-week residual return (NaN where unknown)
    universe     [W, N] bool point-in-time universe
    resid_weekly [W, N] realised weekly residual return (known at week end) for rho
    market_ret   [W] weekly market return (Mkt-RF + RF)
    feat_hist    > 0: also store 'xh' [W, A, feat_hist, K] (float16), the last feat_hist weekly factor snapshots of
                 each slot's stock (0 before the data start or outside the universe then)
    target_mh    optional [W, N, H] labels of the multi-horizon heads (channel h = residual of week t+1+h) -> 'y_mh'
    """
    W, N, K = feat_std.shape
    slots = universe_slots(universe, A)
    valid_slot = slots >= 0
    x = _gather(feat_std, slots).astype(np.float32)
    # sequences: [W, N, C] ranked per week -> windows of T weeks for the stocks in each week's slots
    S = np.stack([rank_gauss(p, np.isfinite(p)) for p in seq_panels.values()], -1)      # W, N, C
    s = np.zeros((W, A, T, S.shape[-1]), dtype=np.float32)
    for w in range(W):
        idx = slots[w][valid_slot[w]]
        win = S[max(0, w - T + 1):w + 1][:, idx]                    # t, n, C
        s[w, :len(idx), T - win.shape[0]:] = np.transpose(win, (1, 0, 2))
    # target: raw and cross-sectionally z-scored (winsorised) inside the universe
    y = _gather(np.where(np.isfinite(target), target, np.nan), slots)
    y[~valid_slot] = np.nan
    mu = np.nanmean(y, 1, keepdims=True)
    sd = np.nanstd(y, 1, keepdims=True)
    y_z = np.clip((y - mu) / np.where(sd > 0, sd, np.nan), -4, 4)
    # relations
    codes = lambda a: pd.factorize(a)[0]
    ids = {k: np.where(valid_slot, codes(v)[np.where(valid_slot, slots, 0)], -1)
           for k, v in (('sec', sector), ('ind', industry), ('geo', state))}
    rho = np.zeros((W, A, A), dtype=np.float16)
    avg_corr = np.full(W, np.nan)
    for w in range(rho_window, W):
        idx = slots[w][valid_slot[w]]
        R = resid_weekly[w - rho_window + 1:w + 1][:, idx]          # past 52 weeks incl. week w
        ok = np.isfinite(R).sum(0) >= int(0.8 * rho_window)
        Rf = np.where(np.isfinite(R), R, 0.0)
        Rc = Rf - Rf.mean(0)
        sdv = Rc.std(0)
        Z = np.where(sdv > 0, Rc / np.where(sdv > 0, sdv, 1), 0.0)
        Cm = Z.T @ Z / len(Z)
        Cm[~ok] = 0
        Cm[:, ~ok] = 0
        np.fill_diagonal(Cm, 1.0)
        rho[w, :len(idx), :len(idx)] = Cm.astype(np.float16)
        if ok.sum() > 2:
            sub = Cm[np.ix_(ok, ok)]
            avg_corr[w] = (sub.sum() - ok.sum()) / (ok.sum() * (ok.sum() - 1))
    # market state (past data only) -> expanding z-score with >= 52 weeks of history
    mret = pd.Series(market_ret)
    disp = pd.Series(np.nanstd(np.where(universe, seq_panels['ret'], np.nan), 1))
    state_df = pd.DataFrame({'mkt_4w': mret.rolling(4).sum(), 'mkt_12w': mret.rolling(12).sum(),
                             'mkt_vol_12w': mret.rolling(12).std(), 'cs_disp': disp,
                             'avg_corr': pd.Series(avg_corr)})
    m = ((state_df - state_df.expanding(52).mean()) / state_df.expanding(52).std()).clip(-4, 4).fillna(0.0)
    out = dict(x=x, s=s, m=m.values.astype(np.float32), y=y.astype(np.float32),
               y_z=np.nan_to_num(y_z).astype(np.float32), mask=valid_slot, rho=rho, slots=slots, **ids)
    if feat_hist > 0:
        xh = np.zeros((W, A, feat_hist, K), dtype=np.float16)
        for w in range(W):
            idx = slots[w][valid_slot[w]]
            win = feat_std[max(0, w - feat_hist + 1):w + 1][:, idx]  # t, n, K
            xh[w, :len(idx), feat_hist - win.shape[0]:] = np.transpose(win, (1, 0, 2))
        out['xh'] = xh
    if target_mh is not None:
        ym = _gather(np.where(np.isfinite(target_mh), target_mh, np.nan), slots)
        ym[~valid_slot] = np.nan
        out['y_mh'] = ym.astype(np.float32)
    return out


# =============================================================================
# 6. Schedule
# =============================================================================
@dataclass
class Schedule:
    weeks: pd.DatetimeIndex                 # full weekly index
    oos_start: str = '2006-01-06'
    oos_end: Optional[str] = None
    retrain_every: int = 4
    lookback: Optional[int] = 520           # rolling window in weeks (None = expanding from the first week)
    val_weeks: int = 52
    embargo: int = 1
    refit: bool = False                     # also return the full window (train + embargo + val) for a refit

    @property
    def oos_pos(self) -> np.ndarray:
        """Decision weeks t with a known next-week return (t <= W-2)."""
        w = self.weeks
        end = len(w) - 2 if self.oos_end is None else min(len(w) - 2, w.get_indexer([pd.Timestamp(self.oos_end)], method='ffill')[0])
        start = w.get_indexer([pd.Timestamp(self.oos_start)], method='bfill')[0]
        return np.arange(start, end + 1)

    @property
    def retrain_pos(self) -> np.ndarray:
        return self.oos_pos[::self.retrain_every]

    def split(self, t: int):
        """(train label weeks, validation label weeks) for a retrain at decision week t."""
        lo = 0 if self.lookback is None else max(0, t - self.lookback)
        return np.arange(lo, t - self.val_weeks - self.embargo), np.arange(t - self.val_weeks, t)

    def full(self, t: int) -> np.ndarray:
        """Every label week known at decision week t (used by the refit after early stopping)."""
        lo = 0 if self.lookback is None else max(0, t - self.lookback)
        return np.arange(lo, t)

    def score_weeks(self, t: int) -> np.ndarray:
        oos = self.oos_pos
        return oos[(oos >= t) & (oos < t + self.retrain_every)]


# =============================================================================
# 7. DL walk-forward (runs inside a GPU worker process)
# =============================================================================
def _scatter(pred_slots: np.ndarray, slots_rows: np.ndarray, N: int) -> np.ndarray:
    out = np.full((len(pred_slots), N), np.nan, dtype=np.float32)
    for j in range(len(pred_slots)):
        ok = slots_rows[j] >= 0
        out[j, slots_rows[j][ok]] = pred_slots[j][ok]
    return out


def dl_walk_forward(arrays_path: str, cfg: Dict, sched: Dict, out_dir: str, N: int, queue=None) -> str:
    """Train one DL configuration over the whole schedule; saves scores (+ extra heads) and the per-retrain log."""
    name = cfg['name']
    out_dir = Path(out_dir)
    try:
        z = np.load(arrays_path)
        arr = {k: z[k] for k in z.files}
        mkw = cfg.get('model', {})
        if mkw.get('feat_seq'):                             # factor-history encoder: x = last feat_seq weekly snapshots
            arr['x'] = arr['xh'][:, :, -mkw['feat_seq']:].astype(np.float32)
        arr.pop('xh', None)
        if mkw.get('n_out', 1) == 1:
            arr.pop('y_mh', None)
        if cfg.get('features') is not None:                # feature subset (DL_base21)
            arr['x'] = arr['x'][..., cfg['features']]
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(1)                            # GPU workers share the CPU with ML
        torch.backends.cudnn.benchmark = True
        if device == 'cuda':                                # two DL workers share an 8 GB GPU that also drives the display:
            torch.cuda.set_per_process_memory_fraction(0.45)  # an overflow raises in this worker instead of stalling the driver
        data = TensorData(arr, device)
        mcfg = ModelConfig(n_features=arr['x'].shape[-1], seq_channels=arr['s'].shape[-1], d_market=arr['m'].shape[-1],
                           **mkw)
        tc = TrainConfig(**cfg.get('train', {}))
        S = Schedule(**sched)
        trainer = EnsembleTrainer(mcfg, tc, data)
        mask = arr['mask']
        scores = np.full((len(S.weeks), N), np.nan, dtype=np.float32)
        heads = {j: np.full((len(S.weeks), N), np.nan, dtype=np.float32) for j in range(1, mcfg.n_out)}
        logs = []
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for t in S.retrain_pos:
            t0 = time.time()
            tr, va = S.split(t)
            tr = tr[mask[tr].sum(1) >= 30]
            va = va[mask[va].sum(1) >= 30]
            full = S.full(t) if (S.refit and tc.refit) else None
            if full is not None:
                full = full[mask[full].sum(1) >= 30]
            st = trainer.retrain(tr, va, full)
            sw = S.score_weeks(t)
            ph = trainer.predict(sw, all_heads=True)
            p = ph[..., 0] if heads else ph
            for j in heads:
                heads[j][sw] = _scatter(ph[..., j], arr['slots'][sw], N)
            scores[sw] = _scatter(p, arr['slots'][sw], N)
            logs.append(dict(retrain_week=int(t), date=str(S.weeks[t].date()), train_ic=st['train_ic'],
                             val_ic=st['val_ic'], refit_ic=st['refit_ic'], best_epoch=st['best_epoch'],
                             early_stopped=st['early_stopped'], n_train=len(tr), n_val=len(va),
                             n_refit=0 if full is None else len(full), seconds=time.time() - t0))
            if queue is not None:
                queue.put((name, 1, st['val_ic']))
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device == 'cuda' else 0.0
        torch.save(trainer.singles(), out_dir / f'{name}_last_models_all_seeds.pt')   # final retrain, every seed
        for j, hs in heads.items():                         # DL_mh extra heads (forecast of week t+1+j), used by the MPC
            pd.DataFrame(hs, index=S.weeks).to_parquet(out_dir / f'{name}_head{j}.parquet')
        pd.DataFrame(scores, index=S.weeks).to_parquet(out_dir / f'{name}_scores.parquet')
        lg = pd.DataFrame(logs)
        lg['peak_vram_mb'] = peak
        lg['n_params'] = trainer.net.n_params_single()
        lg.to_parquet(out_dir / f'{name}_log.parquet')
        return name
    except Exception:
        (out_dir / f'{name}_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if queue is not None:
            queue.put((name, -1, float('nan')))
        raise


# =============================================================================
# 8. ML walk-forward (one task per retrain date, runs in a loky worker)
# =============================================================================
def _make_ml(factory: Callable, threads: int, n_rows: int, xgb_device: Optional[str], rf_max_samples: Optional[int]):
    model = factory()
    ms = getattr(model, 'models', {})
    for m in ms.values():
        if 'n_jobs' in m.get_params():
            m.set_params(n_jobs=threads)
    if xgb_device and 'xgboost' in ms:
        ms['xgboost'].set_params(device=xgb_device)
    if rf_max_samples and 'rf' in ms and n_rows > rf_max_samples:
        ms['rf'].set_params(max_samples=int(rf_max_samples))      # bootstrap size per tree
    return model


def ml_retrain_task(factory: Callable, X_train, y_train, X_val, y_val, val_mask, X_pred, threads=2,
                    X_full=None, y_full=None, xgb_device=None, rf_max_samples=None):
    """Fit factory() on train rows -> validation rank IC; if X_full is given, refit a fresh model on
    train + validation rows and score with it. Returns (val rank IC, scores for prediction weeks)."""
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings('ignore', message='.*Falling back to prediction using DMatrix.*')
    with threadpool_limits(threads):
        model = _make_ml(factory, threads, len(X_train), xgb_device, rf_max_samples)
        model.fit(X_train, y_train)
        val_ic = np.nan
        if X_val is not None:
            pv = model.predict(X_val.reshape(-1, X_val.shape[-1]))['ensemble'].reshape(X_val.shape[:2])
            ics = []
            for j in range(len(pv)):
                ok = val_mask[j] & np.isfinite(y_val[j])
                if ok.sum() >= 20:
                    ics.append(pd.Series(pv[j, ok]).corr(pd.Series(y_val[j, ok]), method='spearman'))
            val_ic = float(np.nanmean(ics)) if ics else np.nan
        if X_full is not None:
            model = _make_ml(factory, threads, len(X_full), xgb_device, rf_max_samples)
            model.fit(X_full, y_full)
        P = model.predict(X_pred.reshape(-1, X_pred.shape[-1]))['ensemble'].reshape(X_pred.shape[:2])
    return val_ic, P


def ml_tasks(feat: np.ndarray, target: np.ndarray, universe: np.ndarray, sched: Schedule, use_val: bool = True):
    """Yield (t, score weeks, kwargs) for every retrain date. feat [W, N, K]; target [W, N]."""
    def rows(weeks):
        X, y = feat[weeks], target[weeks]
        m = universe[weeks] & np.isfinite(y) & np.isfinite(X).all(-1)
        return X[m], y[m]
    for t in sched.retrain_pos:
        tr, va = sched.split(t) if use_val else (sched.full(t), None)
        Xtr, ytr = rows(tr)
        sw = sched.score_weeks(t)
        kw = dict(X_train=Xtr, y_train=ytr, X_pred=np.where(np.isfinite(feat[sw]), feat[sw], 0.0))
        if use_val and sched.refit:
            kw['X_full'], kw['y_full'] = rows(sched.full(t))
        if va is not None:
            kw.update(X_val=np.where(np.isfinite(feat[va]), feat[va], 0.0), y_val=target[va], val_mask=universe[va])
        else:
            kw.update(X_val=None, y_val=None, val_mask=None)
        yield t, sw, kw


# =============================================================================
# 9. Run everything concurrently: ML on CPU workers, DL on GPU worker processes
# =============================================================================
def run_models(ml_jobs: Dict[str, Dict], dl_jobs: List[Dict], arrays_path: str, sched: Schedule,
               out_dir: str, N: int, n_ml_workers=5, ml_threads=2, n_dl_workers=2, force=False):
    """ml_jobs: {name: dict(factory, feat, target, universe, use_val, sched)}; dl_jobs: [cfg dicts with 'name'].
    Results are cached in out_dir; finished configurations are skipped."""
    from joblib.externals.loky import ProcessPoolExecutor
    from multiprocessing import Manager
    from tqdm.auto import tqdm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = lambda n: (out_dir / f'{n}_scores.parquet').exists() and not force
    ml_todo = {k: v for k, v in ml_jobs.items() if not done(k)}
    dl_todo = [c for c in dl_jobs if not done(c['name'])]
    sched_d = dict(weeks=sched.weeks, oos_start=sched.oos_start, oos_end=sched.oos_end,
                   retrain_every=sched.retrain_every, lookback=sched.lookback,
                   val_weeks=sched.val_weeks, embargo=sched.embargo, refit=sched.refit)
    t0 = time.time()
    q = Manager().Queue()
    dl_ex = ProcessPoolExecutor(max_workers=max(1, n_dl_workers)) if dl_todo else None
    ml_ex = ProcessPoolExecutor(max_workers=n_ml_workers) if ml_todo else None
    dl_futs = [dl_ex.submit(dl_walk_forward, arrays_path, c, sched_d, str(out_dir), N, q) for c in dl_todo]

    def ml_gen():                                         # ML tasks generated lazily, a bounded number in flight
        for name, job in ml_todo.items():
            for t, sw, kw in ml_tasks(job['feat'], job['target'], job['universe'], job.get('sched', sched),
                                      job.get('use_val', True)):
                yield name, t, sw, kw, job
    n_ml_total = sum(len(job.get('sched', sched).retrain_pos) for job in ml_todo.values())
    gen, ml_futs = ml_gen(), {}

    def refill():
        while len(ml_futs) < 2 * n_ml_workers:
            nxt = next(gen, None)
            if nxt is None:
                return
            name, t, sw, kw, job = nxt
            ml_futs[ml_ex.submit(ml_retrain_task, job['factory'], threads=ml_threads, **kw,
                                 **job.get('ml_kw', {}))] = (name, t, sw)
    if ml_todo:
        refill()
    bars = {}
    if dl_todo:
        bars['dl'] = tqdm(total=len(sched.retrain_pos) * len(dl_todo), desc=f'DL  ({len(dl_todo)} configs, GPU)',
                          unit='retrain')
    if ml_todo:
        bars['ml'] = tqdm(total=n_ml_total, desc=f'ML  ({len(ml_todo)} configs, CPU)', unit='retrain')
    ml_res = {k: [] for k in ml_todo}
    last_val = {}
    while ml_futs or any(not f.done() for f in dl_futs):
        while not q.empty():
            name, k, v = q.get()
            if k > 0 and 'dl' in bars:
                bars['dl'].update(k)
                last_val[name] = v
                bars['dl'].set_postfix_str(' '.join(f'{n}:{x:+.3f}' for n, x in last_val.items()), refresh=False)
        finished = [f for f in ml_futs if f.done()]
        for f in finished:
            name, t, sw = ml_futs.pop(f)
            val_ic, P = f.result()
            ml_res[name].append((t, sw, val_ic, P))
            bars['ml'].update(1)
        if finished:
            refill()
        time.sleep(0.5)
    for f in dl_futs:
        f.result()                                         # re-raise worker errors
    for b in bars.values():
        b.close()
    weeks = sched.weeks
    for name, rows in ml_res.items():
        scores = np.full((len(weeks), N), np.nan, dtype=np.float32)
        logs = []
        for t, sw, val_ic, P in sorted(rows, key=lambda r: r[0]):
            scores[sw] = P
            logs.append(dict(retrain_week=int(t), date=str(weeks[t].date()), val_ic=val_ic))
        pd.DataFrame(scores, index=weeks).to_parquet(out_dir / f'{name}_scores.parquet')
        pd.DataFrame(logs).to_parquet(out_dir / f'{name}_log.parquet')
    for ex in (dl_ex, ml_ex):
        if ex is not None:
            ex.shutdown(wait=True)
    return time.time() - t0


def load_results(out_dir, names, tickers) -> Dict[str, Dict]:
    out = {}
    for n in names:
        s = pd.read_parquet(Path(out_dir) / f'{n}_scores.parquet')
        s.columns = tickers
        out[n] = dict(scores=s, log=pd.read_parquet(Path(out_dir) / f'{n}_log.parquet'))
    return out


if __name__ == '__main__':
    _self_test('cuda' if torch.cuda.is_available() else 'cpu')
