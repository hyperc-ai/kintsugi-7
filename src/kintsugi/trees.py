"""Batched gradient boosting of symmetric trees, in plain PyTorch.

One call fits ``M`` models at once on the same rows. The models differ only in their row weights, targets, loss, feature
masks and hyper-parameters, so a held-out fold is one more row of a weight matrix and costs almost nothing extra.

Histograms are dense matrix products of the (model, leaf) gradient table with a thermometer coding of
the binned features. That is faster than scattering on a GPU for this many models, and it does not use
the non-deterministic CUDA scatter kernels. On a CPU a compiled loop adds the same sums up row by row, which is several times faster there.

Columns are cut at quantiles of the history and compared by order only. A column may be rescaled,
shifted or passed through any increasing function without changing one split. A missing value has a
bin of its own, below every number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

SQUARED, LOGISTIC, HUBER = 0, 1, 2


@dataclass(frozen=True)
class Bins:
    """Cut points of each column, taken from reference rows."""

    edges: Tensor  # (F, B - 2) ascending, padded with +inf

    @property
    def count(self) -> int:
        return self.edges.shape[1] + 2

    def code(self, x: Tensor) -> Tensor:
        """Bin of every cell: 0 is missing, 1.. are the intervals."""
        out = torch.searchsorted(self.edges, x.T.contiguous(), right=False) + 1
        return torch.where(torch.isfinite(x.T), out, torch.zeros_like(out)).T.to(torch.uint8)


def make_bins(x: Tensor, count: int = 32, max_rows: int = 100_000) -> Bins:
    """Quantile cut points that are themselves data values, so any increasing map keeps the coding."""
    if len(x) > max_rows:
        x = x[torch.linspace(0, len(x) - 1, max_rows, device=x.device).long()]
    n, f = x.shape
    k = count - 2
    order = torch.where(torch.isfinite(x), x, torch.full_like(x, float("inf"))).sort(0).values
    have = torch.isfinite(order).sum(0)
    q = (torch.arange(1, k + 1, device=x.device)[:, None] * have[None, :]) // (k + 1)
    edges = order.gather(0, q.clamp(max=max(n - 1, 0)))
    distinct = torch.cat([torch.ones(1, f, dtype=torch.bool, device=x.device), edges[1:] > edges[:-1]])
    # the largest value never separates anything: "x <= max" holds for every row
    top = torch.where(
        have > 0, order.gather(0, (have - 1).clamp(min=0)[None, :]), torch.full_like(order[:1], float("inf"))
    )
    distinct &= edges < top
    edges = torch.where(distinct, edges, torch.full_like(edges, float("inf"))).sort(0).values
    # a column that is almost always at its maximum still gets the one cut that sets the rare lower values apart
    below = (
        torch.where(torch.isfinite(order) & (order < top), order, torch.full_like(order, -float("inf"))).max(0).values
    )
    edges[0] = torch.where(torch.isinf(edges[0]) & torch.isfinite(below), below, edges[0])
    return Bins(edges.T.contiguous())


@dataclass
class Forest:
    """Splits and leaf values of M boosted models over R rounds."""

    base: Tensor  # (M,)
    feature: Tensor  # (R, D, M)
    cut: Tensor  # (R, D, M): goes right when the code is above it
    value: Tensor  # (R, M, 2**D)
    loss: Tensor  # (M,)

    def part(self, models: Tensor) -> Forest:
        return Forest(
            self.base[models],
            self.feature[:, :, models],
            self.cut[:, :, models],
            self.value[:, models],
            self.loss[models],
        )

    def raw(self, code: Tensor, chunk: int = 0) -> Tensor:
        """Additive score of every row under every model, (M, N)."""
        rounds, depth, m = self.feature.shape
        chunk = chunk or max(1024, 20_000_000 // m)
        out = []
        for part in code.split(chunk):
            score = self.base[:, None].expand(m, len(part)).clone()
            part = part.to(torch.int16)
            for r in range(rounds):
                leaf = torch.zeros(m, len(part), dtype=torch.long, device=code.device)
                for d in range(depth):
                    leaf = leaf * 2 + (part[:, self.feature[r, d]] > self.cut[r, d]).T
                score += self.value[r].gather(1, leaf)
            out.append(score)
        return torch.cat(out, 1) if out else self.base.new_zeros(m, 0)

    def predict(self, code: Tensor, chunk: int = 0) -> Tensor:
        s = self.raw(code, chunk)
        return torch.where(self.loss[:, None] == LOGISTIC, torch.sigmoid(s), s)


try:
    import numba

    @numba.njit(cache=True, nogil=True, boundscheck=False)
    def _add_up(sub, leaf, g, h, leaves, bins, out):
        """Per model, first child of every leaf, column and cut: the sums of g and h over the rows that go left. ``out``: (2, M, leaves / 2, C * (bins - 1))."""
        n, c = sub.shape
        half = max(1, leaves // 2)
        for m in range(g.shape[0]):
            hist = np.zeros((half, c * bins, 2))
            for i in range(n):
                hi, at = h[m, i], leaf[m, i]
                if hi < 1e-9 or at & 1:  # rows of another fold, and second children
                    continue
                gi, row = g[m, i], hist[at >> 1]
                k = 0
                for j in range(c):
                    cell = k + sub[i, j]
                    row[cell, 0] += gi
                    row[cell, 1] += hi
                    k += bins
            for a in range(half):
                for j in range(c):
                    sg = sh = 0.0
                    for b in range(bins - 1):
                        sg += hist[a, j * bins + b, 0]
                        sh += hist[a, j * bins + b, 1]
                        out[0, m, a, j * (bins - 1) + b] = sg
                        out[1, m, a, j * (bins - 1) + b] = sh

    @numba.njit(cache=True, nogil=True, boundscheck=False)
    def _tally(code, w, v, bins, out):
        """Per set of rows, column and bin: the sums of w and of v. ``out``: (2, S, C, bins)."""
        n, c = code.shape
        for s in range(w.shape[0]):
            hist = np.zeros((c, bins, 2))
            for i in range(n):
                wi, vi = w[s, i], v[s, i]
                if wi > 0:
                    for j in range(c):
                        hist[j, code[i, j], 0] += wi
                        hist[j, code[i, j], 1] += vi
            out[0, s], out[1, s] = hist[:, :, 0], hist[:, :, 1]
except ImportError:  # the dense products below work everywhere
    _add_up = _tally = None


def _vec(v, m: int, like: Tensor) -> Tensor:
    t = torch.as_tensor(v, dtype=like.dtype, device=like.device)
    return t.expand(m).clone() if t.ndim == 0 else t


@torch.no_grad()
def boost(
    code: Tensor,
    target: Tensor,
    weight: Tensor,
    *,
    bins: int,
    loss: Tensor | int = SQUARED,
    rounds: int = 120,
    depth: int = 5,
    rate: Tensor | float = 0.1,
    l2: Tensor | float = 1.0,
    min_weight: Tensor | float = 5.0,
    colsample: float = 0.6,
    max_columns: int = 48,
    always: tuple[int, ...] = (),
    allowed: Tensor | None = None,
    huber: float = 1.0,
    support: Tensor | None = None,
    seed: int = 0,
    model_chunk: int = 0,
) -> Forest:
    """Fit M boosted models. ``target`` is (N,) or (M, N), ``weight`` is (M, N).

    ``always`` columns enter every round (the quantity must always be available to a split).
    ``allowed`` (M, F) switches columns off per model. ``support`` (M,) is the number of independent
    observations behind the weights (offers, not sizes of offers); ``min_weight`` and ``l2`` count those.
    """
    m, n = weight.shape
    f = code.shape[1]
    dev = code.device
    w = weight.to(torch.float32)
    # weights are relative: the effective number of rows stays what min_weight and l2 refer to
    total = w.sum(1).clamp(min=1e-12)
    eff = total.square() / w.square().sum(1).clamp(min=1e-12) if support is None else support.to(w)
    w = w * (eff / total)[:, None]
    y = target.to(torch.float32)
    y = y.expand(m, n) if y.ndim == 1 else y
    kind = torch.as_tensor(loss, device=dev)
    kind = kind.expand(m).clone() if kind.ndim == 0 else kind
    rate, l2, min_weight = _vec(rate, m, w), _vec(l2, m, w), _vec(min_weight, m, w)
    mean = (w * y).sum(1) / w.sum(1).clamp(min=1e-12)
    p0 = mean.clamp(1e-4, 1 - 1e-4)
    base = torch.where(kind == LOGISTIC, torch.log(p0 / (1 - p0)), mean)
    score = base[:, None].expand(m, n).clone()

    gen = torch.Generator().manual_seed(seed)
    free = torch.tensor([i for i in range(f) if i not in always], dtype=torch.long)
    take = min(max(1, int(round(colsample * len(free)))), max(1, max_columns - len(always))) if len(free) else 0
    cuts = bins - 1
    levels = torch.arange(cuts, device=dev, dtype=torch.uint8)
    if model_chunk <= 0:
        budget = 400_000_000
        model_chunk = max(1, budget // max(1, n * 4 * 2**depth))

    feats, cutps, values = [], [], []
    logit = (kind == LOGISTIC)[:, None]
    robust = (kind == HUBER)[:, None]
    # one transfer for all rounds: a shared card makes every small one wait
    fixed = torch.tensor(always, dtype=torch.long)
    draws = torch.stack(
        [
            torch.cat([fixed, free[torch.randperm(len(free), generator=gen)[:take]] if take else free])
            for _ in range(rounds)
        ]
    ).to(dev)
    slots = torch.arange(2**depth, device=dev)[None, :, None]
    loop = _add_up is not None and dev.type == "cpu"
    for cols in draws.unbind(0):
        prob = torch.sigmoid(score)
        res = torch.where(logit, y - prob, y - score)
        res = torch.where(robust, res.clamp(-huber, huber), res)
        g = res * w
        h = torch.where(logit, (prob * (1 - prob)).clamp(min=1e-6), torch.ones_like(prob)) * w
        sub = code[:, cols]  # (N, C)
        therm = None if loop else (sub[:, :, None] <= levels).reshape(n, -1).to(torch.float32)  # goes left at this cut
        mask = None if allowed is None else allowed[:, cols].repeat_interleave(cuts, 1)
        leaf = torch.zeros(m, n, dtype=torch.long, device=dev)
        r_feat, r_cut = [], []
        above: list = []  # sums of the parent leaves, per chunk of models
        for d in range(depth):
            leaves = 2**d
            best = torch.empty(m, dtype=torch.long, device=dev)
            here = []
            for i, a in enumerate(range(0, m, model_chunk)):
                b = min(m, a + model_chunk)
                # only the first child of every leaf is summed, the second is what remains of its parent
                if loop:
                    sums = torch.empty(2, b - a, max(1, leaves // 2), sub.shape[1] * cuts)
                    _add_up(sub.numpy(), leaf[a:b].numpy(), g[a:b].numpy(), h[a:b].numpy(), leaves, bins, sums.numpy())
                    first = torch.where(
                        leaf[a:b] % 2 == 0, leaf[a:b] // 2, sums.shape[2]
                    )  # second children go to a place of their own
                    whole = [
                        torch.zeros(b - a, sums.shape[2] + 1).scatter_add_(1, first, v[a:b])[:, :-1] for v in (g, h)
                    ]
                    parts = [whole[0], sums[0], whole[1], sums[1]]
                else:
                    onehot = leaf[a:b, None, :] == slots[:, :leaves:2] if d else leaf[a:b, None, :] == slots[:, :1]
                    parts = []
                    for v in (g, h):
                        vl = torch.where(onehot, v[a:b, None, :], 0.0)
                        parts += [vl.sum(2), (vl.reshape(-1, n) @ therm).view(b - a, vl.shape[1], -1)]
                if d:
                    parts = [
                        torch.stack([one, up - one], 2).flatten(1, 2) for one, up in zip(parts, above[i], strict=True)
                    ]
                here.append(parts)
                gsum, left_g, hsum, left_h = parts
                right_g, right_h = gsum[:, :, None] - left_g, hsum[:, :, None] - left_h
                lam = l2[a:b, None, None]
                parent = gsum.square() / (hsum + l2[a:b, None])
                gain = left_g.square() / (left_h + lam) + right_g.square() / (right_h + lam)
                ok = (left_h >= min_weight[a:b, None, None]) & (right_h >= min_weight[a:b, None, None])
                gain = torch.where(ok, gain - parent[:, :, None], 0.0).sum(1)
                if mask is not None:
                    gain = torch.where(mask[a:b], gain, torch.full_like(gain, -1.0))
                # a relative tie goes to the first column and the lowest cut, on any device
                top = gain.max(1, keepdim=True).values
                best[a:b] = (gain >= top - 1e-5 * top.abs() - 1e-12).to(torch.uint8).argmax(1)
            above = here
            leaf = leaf * 2 + (sub[:, best // cuts] > (best % cuts).to(torch.uint8)).T
            r_feat.append(cols[best // cuts])
            r_cut.append((best % cuts).to(torch.int16))
        leaf_g, leaf_h = [], []
        for a in range(0, m, model_chunk):
            if loop:
                at = leaf[a : a + model_chunk]
                leaf_g.append(torch.zeros(len(at), 2**depth).scatter_add_(1, at, g[a : a + model_chunk]))
                leaf_h.append(torch.zeros(len(at), 2**depth).scatter_add_(1, at, h[a : a + model_chunk]))
                continue
            onehot = leaf[a : a + model_chunk, None, :] == slots
            leaf_g.append(torch.where(onehot, g[a : a + model_chunk, None, :], 0.0).sum(2))
            leaf_h.append(torch.where(onehot, h[a : a + model_chunk, None, :], 0.0).sum(2))
        onehot_g, onehot_h = torch.cat(leaf_g), torch.cat(leaf_h)
        val = rate[:, None] * onehot_g / (onehot_h + l2[:, None])
        score += val.gather(1, leaf)
        feats.append(torch.stack(r_feat))
        cutps.append(torch.stack(r_cut))
        values.append(val)
    return Forest(base, torch.stack(feats), torch.stack(cutps), torch.stack(values), kind)
