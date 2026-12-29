"""Normal scores and batched weighted ridge regression, in plain PyTorch.

Trees go flat outside the range they were fitted on. The ridge learner continues a trend, so it is the
second family of outcome learners, and the one that carries a small history.
"""

from __future__ import annotations

import torch
from torch import Tensor


def rank_normal(x: Tensor, reference: Tensor, weight: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Normal scores of each column relative to reference rows, and a missing-value flag.

    Beyond the reference range the score is one step further out than any score inside, so an offer outside the history does not look like the
    edge of the history. The step is the same however far outside: only the order of values matters, never their distance.
    """
    ref, order = torch.where(torch.isfinite(reference), reference, torch.full_like(reference, float("inf"))).sort(0)
    have = torch.isfinite(ref).sum(0).clamp(min=1)
    at = x.T.contiguous()
    grid = ref.T.contiguous()
    lo = torch.searchsorted(grid, at, right=False).T
    hi = torch.searchsorted(grid, at, right=True).T
    w = torch.ones(len(reference), dtype=torch.float64, device=x.device) if weight is None else weight.double()
    below = torch.where(torch.isfinite(reference), w[:, None], 0.0).gather(0, order).cumsum(0)
    below = torch.cat([torch.zeros_like(below[:1]), below])  # weight of the reference up to each place
    q = (0.5 * (below.gather(0, lo) + below.gather(0, hi)) + 0.5) / (below[-1:] + 1)
    z = torch.special.ndtri(q.clamp(1e-3, 1 - 1e-3).to(torch.float64))
    top, bottom = ref.gather(0, (have - 1)[None, :]), ref[:1]
    some = torch.isfinite(bottom)  # a column the past never had says nothing
    z = torch.where(some, z + 0.7 * (x > top) - 0.7 * (x < bottom), torch.zeros_like(z))
    missing = ~torch.isfinite(x)
    z = torch.where(missing | ~torch.isfinite(z), torch.zeros_like(z), z)
    return z.to(torch.float32), missing.to(torch.float32)


@torch.no_grad()
def ridge(
    design: Tensor,
    target: Tensor,
    weight: Tensor,
    l2: Tensor | float,
    free: int = 1,
    support: Tensor | None = None,
    off: Tensor | None = None,
) -> Tensor:
    """Coefficients (M, P) of M weighted ridge fits. The first ``free`` columns are not penalised; ``off`` (M, P) switches
    columns off per model."""
    m, n = weight.shape
    p = design.shape[1]
    x = design.to(torch.float64)
    w = weight.to(torch.float64)
    total = w.sum(1).clamp(min=1e-12)
    eff = total.square() / w.square().sum(1).clamp(min=1e-12) if support is None else support.to(w)
    w = w * (eff / total)[:, None]
    y = target.to(torch.float64)
    y = y.expand(m, n) if y.ndim == 1 else y
    gram = x.new_zeros(m, p, p)
    step = max(1, 200_000_000 // max(1, n * p))
    for a in range(0, m, step):
        part = w[a : a + step, :, None] * x[None]
        gram[a : a + step] = part.transpose(1, 2) @ x
    rhs = (w * y) @ x
    lam = torch.as_tensor(l2, dtype=torch.float64, device=x.device).expand(m)
    pen = torch.ones(p, dtype=torch.float64, device=x.device)
    pen[:free] = 1e-6
    pen = lam[:, None] * pen[None, :] + 1e-9
    gram = gram + torch.diag_embed(pen if off is None else torch.where(off, 1e12, pen))
    chol, info = torch.linalg.cholesky_ex(gram)
    beta = torch.cholesky_solve(rhs[:, :, None], chol)[:, :, 0]
    return torch.where((info == 0)[:, None], beta, torch.zeros_like(beta)).to(torch.float32)
