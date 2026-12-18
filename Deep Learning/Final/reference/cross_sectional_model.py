"""Cross-sectional stock-selection model in pure PyTorch (no Lightning / pandas / torchmetrics).

Input x: [D, A, F] = dates x assets x factors; output score: [D, A].
The date axis is a batch of independent cross-sections, not a history window; the model has no attention across dates.
Asset order within a date is arbitrary and need not match across dates.
Slots beyond the available assets are marked valid_mask=False; never infer padding from zero values.

Usage (x already standardised cross-sectionally per date and factor):
    model = CrossSectionalModel(num_factors=x.shape[-1]).to(x.device)
    criterion = WPCCLoss(mode="legacy")  # matches the early benchmark; also test "weighted"
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-4)
    model.train()
    # stocks with invalid labels are also excluded from the BN statistics.
    train_mask = valid_mask & torch.isfinite(y)
    optimizer.zero_grad(set_to_none=True)
    score = model(x, train_mask)
    loss = criterion(score, y, train_mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        score = model(x, valid_mask)

WPCC is computed per date and averaged with equal weights; assets of different dates are never ranked together.
Raw returns are used for backtesting; the WPCC target y may be returns or per-date standardised returns.
The model does not standardise its inputs: use cross_sectional_zscore in this file or the original preprocessing.
The example data in this file only checks that the code runs; it says nothing about real performance.
"""

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _asset_mask(x: Tensor, valid_mask: Optional[Tensor]) -> Tensor:
    if x.ndim != 3 or min(x.shape) < 1:
        raise ValueError("x must be a non-empty [date, asset, factor] tensor")
    if valid_mask is None:
        return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    if valid_mask.dtype != torch.bool or valid_mask.shape != x.shape[:2]:
        raise ValueError("valid_mask must be bool [date, asset]")
    if valid_mask.device != x.device:
        raise ValueError("valid_mask and x must be on the same device")
    return valid_mask


@torch.no_grad()
def cross_sectional_zscore(
    x: Tensor,
    valid_mask: Optional[Tensor] = None,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    eps: float = 1e-6,
) -> Tensor:
    """Per date and factor: quantile clipping, z-score, missing -> 0; no statistics are fitted across dates.

    Quantiles, means and sample std ignore non-finite values and padding. Factors that are all missing,
    constant or have one valid observation output 0. Inputs must be known at prediction time.
    """
    mask = _asset_mask(x, valid_mask)
    if not 0 <= lower_quantile < upper_quantile <= 1 or eps <= 0:
        raise ValueError("invalid quantile range or eps")
    values = x.float()
    result = torch.zeros_like(values)
    for d in range(values.shape[0]):
        day = values[d, mask[d]]
        if day.shape[0] == 0:
            continue
        finite = torch.isfinite(day)
        day = torch.where(finite, day, torch.nan)
        q = torch.tensor([lower_quantile, upper_quantile], device=x.device)
        limits = torch.nanquantile(day, q, dim=0)
        clipped = torch.minimum(torch.maximum(day, limits[0]), limits[1])
        count = finite.sum(dim=0)
        mean = torch.nan_to_num(clipped).sum(dim=0) / count.clamp_min(1)
        centered = torch.where(finite, clipped - mean, 0.0)
        variance = centered.square().sum(dim=0) / (count - 1).clamp_min(1)
        normalized = centered / variance.sqrt().clamp_min(eps)
        result[d, mask[d]] = torch.nan_to_num(normalized)
    return result


class SafeBatchNorm1d(nn.BatchNorm1d):
    """Per-date statistics over valid assets; with a single asset the stored statistics are used."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.shape[0] == 1:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, momentum=0.0, eps=self.eps,
            )
        return super().forward(x)


def _norm(width: int, normalization: str) -> nn.Module:
    if normalization == "batch":
        return SafeBatchNorm1d(width)
    if normalization == "layer":
        return nn.LayerNorm(width)
    raise ValueError("normalization must be 'batch' or 'layer'")


class FeatureGate(nn.Module):
    """Per-asset factor gate, initialised to the identity; never mixes assets or dates."""

    def __init__(self, num_factors: int, bottleneck: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_factors, bottleneck), nn.GELU(),
            nn.Linear(bottleneck, num_factors),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * (2.0 * torch.sigmoid(self.net(x)))


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float, normalization: str):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(width, width), _norm(width, normalization), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, width),
            _norm(width, normalization),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x + self.branch(x))


class CrossSectionalModel(nn.Module):
    """Gate + equal-width residual MLP; valid assets of the same date enter BN, padding does not.

    normalization='batch' follows the meeting design with a per-date forward pass; the training order affects
    the BN running stats. 'layer' uses no cross-sectional BN statistics and serves as an independent comparison.
    Invalid assets output 0; valid_mask must still be passed to any ranking or loss.
    The model does not use stock IDs and needs neither a fixed number nor fixed positions of assets.
    """

    def __init__(
        self,
        num_factors: int,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        head_dim: int = 64,
        dropout: float = 0.1,
        use_gate: bool = True,
        gate_dim: int = 64,
        normalization: str = "batch",
    ):
        super().__init__()
        if min(num_factors, hidden_dim, head_dim, gate_dim) < 1 or num_blocks < 0:
            raise ValueError("dimensions must be positive and num_blocks non-negative")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        self.num_factors = num_factors
        self.gate = FeatureGate(num_factors, gate_dim) if use_gate else nn.Identity()
        self.stem = nn.Sequential(
            nn.Linear(num_factors, hidden_dim), _norm(hidden_dim, normalization),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.blocks = nn.Sequential(*[
            ResidualBlock(hidden_dim, dropout, normalization)
            for _ in range(num_blocks)
        ])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, 1),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        if isinstance(self.gate, FeatureGate):
            nn.init.zeros_(self.gate.net[-1].weight)
            nn.init.zeros_(self.gate.net[-1].bias)

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        mask = _asset_mask(x, valid_mask)
        if x.shape[-1] != self.num_factors:
            raise ValueError(f"expected {self.num_factors} factors, got {x.shape[-1]}")
        # only missing factors are neutral-filled; valid assets are defined by the explicit mask.
        values = torch.nan_to_num(x.to(dtype=self.head[0].weight.dtype),
                                  nan=0.0, posinf=0.0, neginf=0.0)
        output = values.new_zeros(values.shape[:2])
        for d in range(values.shape[0]):
            if not mask[d].any():
                continue
            h = self.gate(values[d, mask[d]])
            output[d, mask[d]] = self.head(self.blocks(self.stem(h))).squeeze(-1)
        # an all-padding batch still touches the parameters so that a zero loss can be back-propagated safely.
        return output + self.head[-1].weight.sum() * 0.0


class WPCCLoss(nn.Module):
    """Negative head-weighted correlation per date, averaged with equal weights over valid dates.

    Weights 0.5 ** (rank / (n-1)) by descending predicted rank, as in the benchmark.
    mode='legacy': weighted means in the covariance, plain means in the variances (original formula).
    mode='weighted': weighted means in both covariance and variances (default).
    The hard-rank weights are not differentiated; gradients flow through the predictions in the correlation.
    Dates with n<2 or constant targets are skipped; if all are skipped a graph-connected zero loss is returned.
    A variance floor avoids NaN for constant predictions, whose correlation counts as 0.
    Accepts [D,A] or [D,A,1]; mask is bool [D,A].
    """

    def __init__(self, mode: str = "weighted", eps: float = 1e-8):
        super().__init__()
        if mode not in ("legacy", "weighted") or eps <= 0:
            raise ValueError("mode must be legacy/weighted and eps positive")
        self.mode = mode
        self.eps = eps

    def forward(
        self, preds: Tensor, targets: Tensor, valid_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if preds.ndim == 3 and preds.shape[-1] == 1:
            preds = preds.squeeze(-1)
        if targets.ndim == 3 and targets.shape[-1] == 1:
            targets = targets.squeeze(-1)
        if preds.ndim != 2 or preds.shape != targets.shape or min(preds.shape) < 1:
            raise ValueError("preds and targets must have the same non-empty [date, asset] shape")
        if preds.device != targets.device:
            raise ValueError("preds and targets must be on the same device")
        mask = _asset_mask(preds.unsqueeze(-1), valid_mask)
        if not torch.isfinite(preds[mask]).all():
            raise ValueError("predictions of valid assets contain NaN/Inf; check the model")
        mask = mask & torch.isfinite(targets)
        # accumulate in FP32 even for half precision; FP64 is kept for numerical comparisons.
        dtype = torch.float64 if preds.dtype == torch.float64 else torch.float32
        p, y = preds.to(dtype), targets.to(dtype)
        losses = []
        for d in range(p.shape[0]):
            pd, yd = p[d, mask[d]], y[d, mask[d]]
            n = pd.numel()
            if n < 2 or (yd - yd.mean()).square().mean() <= self.eps:
                continue
            with torch.no_grad():
                order = pd.argsort(descending=True, stable=True)
                sorted_weights = torch.exp(
                    torch.arange(n, device=p.device, dtype=dtype)
                    * (math.log(0.5) / (n - 1))
                )
                weights = torch.empty_like(pd)
                weights[order] = sorted_weights
                weights = weights / weights.sum()
            pm, ym = (weights * pd).sum(), (weights * yd).sum()
            covariance = (weights * (pd - pm) * (yd - ym)).sum()
            pc = pd - (pd.mean() if self.mode == "legacy" else pm)
            yc = yd - (yd.mean() if self.mode == "legacy" else ym)
            pv = (weights * pc.square()).sum().clamp_min(self.eps)
            yv = (weights * yc.square()).sum().clamp_min(self.eps)
            losses.append(-covariance / (pv.sqrt() * yv.sqrt()))
        if not losses:
            return torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
        return torch.stack(losses).mean()


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(3253)
    x = torch.randn(4, 80, 20)
    mask = torch.ones(4, 80, dtype=torch.bool)
    mask[1, 55:] = False
    x[1, 55:] = torch.nan
    y = torch.randn(4, 80)
    y[~mask] = torch.nan
    x = cross_sectional_zscore(x, mask)
    model = CrossSectionalModel(num_factors=20)
    loss_fn = WPCCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-4)
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        scores = model(x, mask)
        loss = loss_fn(scores, y, mask)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"step={step + 1}, loss={loss.item():.6f}, shape={tuple(scores.shape)}")
    model.eval()
    with torch.no_grad():
        scores = model(x, mask)
    print("inference done; mask invalid assets before ranking, e.g. scores.masked_fill(~mask, -torch.inf)")
