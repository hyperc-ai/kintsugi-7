"""A request as flat tensors: one row per offered size, and the sampling, folds and look-backs that work on whole offers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from . import trees

# where a reported outcome comes from; the place in this list is the code, 0 = not said
SOURCES = ("", "observed", "calculated", "estimated", "replayed")


@dataclass
class Rows:
    qty: Tensor  # (R,) float64
    cost: Tensor  # signed unit cost; negative when the deal starts with a sale
    price: Tensor
    x: Tensor  # (R, F)
    y: Tensor  # total profit, NaN when unknown
    offer: Tensor  # (R,) ascending offer number
    date: Tensor  # (O,)
    menu: Tensor
    key: Tensor
    task: Tensor  # (O,) bool
    chosen: Tensor  # (R,) bool, the size the business executed
    now: float
    lag: float = 0.0
    names: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    source: Tensor | None = None  # (R,) uint8, a place in ``SOURCES``; None when the request says it of no outcome

    @property
    def offers(self) -> int:
        return len(self.date)

    def to(self, device) -> Rows:
        return Rows(**{k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in self.__dict__.items()})

    def keep(self, offers: Tensor) -> Rows:
        """The same request with a subset of offers (bool mask)."""
        r = offers[self.offer]
        new = torch.cumsum(offers.long(), 0) - 1
        pick = lambda v, m: None if v is None else v[m]
        meta = dict(self.meta)
        meta.setdefault(
            "row", torch.arange(len(self.qty), device=self.qty.device)
        )  # rows of the request as first given
        for k, m in (("order", r), ("row", r), ("label", offers), ("weight", offers)):
            if isinstance(meta.get(k), Tensor):
                meta[k] = meta[k][m.to(meta[k].device)]
        return Rows(
            self.qty[r],
            self.cost[r],
            self.price[r],
            self.x[r],
            self.y[r],
            new[self.offer[r]],
            self.date[offers],
            self.menu[offers],
            self.key[offers],
            self.task[offers],
            self.chosen[r],
            self.now,
            self.lag,
            self.names,
            meta,
            pick(self.source, r),
        )


def from_long(
    key,
    date,
    qty,
    cost,
    price,
    x,
    y,
    task,
    *,
    menu=None,
    chosen=None,
    now=None,
    lag=0.0,
    names=(),
    source=None,
    device="cpu",
) -> Rows:
    """A long table in any row order. An offer is one key on one date (and menu)."""
    f = lambda v: torch.as_tensor(v, dtype=torch.float64, device=device)
    key, date, qty, cost, price, x, y = map(f, (key, date, qty, cost, price, x, y))
    task = torch.as_tensor(task, dtype=torch.bool, device=device)
    menu = date if menu is None else f(menu)
    ch = (
        torch.zeros(len(qty), dtype=torch.bool, device=device)
        if chosen is None
        else torch.as_tensor(chosen, dtype=torch.bool, device=device)
    )
    source = None if source is None else torch.as_tensor(source, dtype=torch.uint8, device=device)
    # a size of zero is no option, and neither is one at an unknown cost; ``order`` keeps the original places
    real = ((qty > 0) & torch.isfinite(qty) & torch.isfinite(cost)).nonzero().flatten()
    if len(real) < len(qty):
        key, date, qty, cost, price, x, y, task, menu, ch = (
            v[real] for v in (key, date, qty, cost, price, x, y, task, menu, ch)
        )
        source = None if source is None else source[real]
    kid = torch.unique(key, return_inverse=True)[1]
    mid = torch.unique(torch.stack([task.double(), date, menu], 1), dim=0, return_inverse=True)[1]
    gid = torch.unique(mid * (len(key) + 1) + kid, return_inverse=True)[1]
    order = torch.arange(
        len(qty), device=device
    )  # by size within an offer; equal sizes by their terms, not by their place in the table
    for v in (price, cost, qty, gid):
        v = torch.nan_to_num(v, nan=-1e300) if v.is_floating_point() else v
        order = order[torch.argsort(v[order], stable=True)]
    gid = gid[order]
    # offers of a menu stand in an order drawn from their terms: every random draw goes by position, so the name of a key
    # must not decide the position
    first = torch.ones(len(gid), dtype=torch.bool, device=device)
    first[1:] = gid[1:] != gid[:-1]
    at = order[first]
    sign = torch.zeros(len(at), dtype=torch.long, device=device).index_add_(
        0, gid, _scramble(qty[order], cost[order], price[order])
    )
    seat = torch.argsort(sign, stable=True)
    seat = seat[torch.argsort(mid[at][seat], stable=True)]
    new = torch.empty_like(seat)
    new[seat] = torch.arange(len(seat), device=device)
    again = torch.argsort(new[gid], stable=True)
    gid, order, at = new[gid][again], order[again], at[seat]
    t = task[at]
    now = float(date[task].min()) if now is None else float(now)
    return Rows(
        qty[order],
        cost[order],
        price[order],
        x[order],
        y[order],
        gid,
        date[at],
        mid[at],
        kid[at],
        t,
        ch[order],
        now,
        float(lag),
        list(names),
        dict(order=real[order]),
        None if source is None else source[order],
    )


def _scramble(*columns: Tensor) -> Tensor:
    """A pseudo-random whole number per row that depends on the ranks of its values only."""
    h = torch.zeros(len(columns[0]), dtype=torch.long, device=columns[0].device)
    for v in columns:
        h = (h + torch.unique(torch.nan_to_num(v, nan=-1e300), return_inverse=True)[1] + 1) * -7046029254386353131
        h = h ^ ((h >> 29) & 0x7FFFFFFFF)
    return h


def surely(r: Rows, usable: Tensor) -> Tensor | None:
    """(O,) offers with an outcome that was observed, or worked out from what was observed of the same deal."""
    if r.source is None:
        return None
    out = torch.zeros(r.offers, dtype=torch.bool, device=r.qty.device)
    out[r.offer[usable & ((r.source == 1) | (r.source == 2))]] = True
    return out


def thin(r: Rows, rows: int, seed: int = 0) -> Rows:
    """At most about ``rows`` rows: whole past offers are left out, evenly over time, and the rest carry their weight."""
    if len(r.qty) <= rows:
        return r
    gen = torch.Generator().manual_seed(seed + 5)
    has = torch.zeros(r.offers, dtype=torch.bool)
    has[r.offer[torch.isfinite(r.y)]] = True
    did = torch.unique(r.date, return_inverse=True)[1]
    room = max(rows - int(r.task[r.offer].sum()), rows // 4) / max(len(r.qty) / r.offers, 1.0)
    k1, w1 = _sample_known(has & ~r.task, surely(r, torch.isfinite(r.y)), int(room * 0.6), did, gen)
    k2, w2 = _sample(~has & ~r.task, int(room * 0.4), did, gen)
    out = r.keep(k1 | k2 | r.task)  # with a meta of its own
    old = r.meta["weight"] if isinstance(r.meta.get("weight"), Tensor) else torch.ones(r.offers, dtype=torch.float64)
    out.meta["weight"] = (old * torch.where(k1, w1, torch.where(k2, w2, 1.0)))[k1 | k2 | r.task]
    return out


def group_rank(value: Tensor, group: Tensor) -> Tensor:
    """Rank within the group in (0, 1); ties share the middle rank; NaN stays NaN."""
    ok = torch.isfinite(value)
    out = torch.full_like(value, float("nan"))
    v, g = value[ok], group[ok]
    if not len(v):
        return out
    order = torch.argsort(v, stable=True)
    order = order[torch.argsort(g[order], stable=True)]
    v2, g2 = v[order], g[order]
    n = len(v2)
    idx = torch.arange(n, device=v.device)
    new_g = torch.ones(n, dtype=torch.bool, device=v.device)
    new_g[1:] = g2[1:] != g2[:-1]
    new_v = new_g.clone()
    new_v[1:] |= v2[1:] != v2[:-1]
    gs = idx[new_g]
    gi = torch.cumsum(new_g.long(), 0) - 1
    size = torch.diff(torch.cat([gs, idx.new_tensor([n])]))
    ts = idx[new_v]
    ti = torch.cumsum(new_v.long(), 0) - 1
    te = torch.cat([ts[1:], idx.new_tensor([n])]) - 1
    mid = 0.5 * (ts[ti] + te[ti]).double() - gs[gi].double()
    r = torch.empty(n, dtype=value.dtype, device=v.device)
    r[order] = ((mid + 0.5) / size[gi]).to(value.dtype)
    out[ok] = r
    return out


def ladder_index(offer: Tensor, offers: int) -> Tensor:
    """(O, L) row numbers of each offer's sizes, -1 where there is none. ``offer`` must be ascending."""
    count = torch.bincount(offer, minlength=offers)
    start = torch.cumsum(count, 0) - count
    l = int(count.max()) if len(offer) else 1
    pos = torch.arange(len(offer), device=offer.device) - start[offer]
    out = torch.full((offers, l), -1, dtype=torch.long, device=offer.device)
    out[offer, pos] = torch.arange(len(offer), device=offer.device)
    return out


def pad(v: Tensor, index: Tensor, fill: float) -> Tensor:
    """Row values (..., R) laid out per offer (..., O, L)."""
    return torch.where(index >= 0, v[..., index.clamp(min=0)], torch.full((), fill, dtype=v.dtype, device=v.device))


def wmean(v: Tensor, w: Tensor, dim: int = -1) -> Tensor:
    return (v * w).sum(dim) / w.sum(dim).clamp(min=1e-12)


FOLDS = 6  # everything known; forward at 3/4 and at 1/2 of the history; three key-disjoint parts


@dataclass
class Folds:
    train: Tensor  # (6, K) bool over known offers
    test: Tensor
    now: Tensor  # (6,) decision date of the fold
    valid: Tensor  # (6,) bool
    gap_kept: float  # share of the real gap the forward replays keep


RATE_CUTS = (
    -1.0,
    -0.8,
    -0.6,
    -0.45,
    -0.35,
    -0.25,
    -0.18,
    -0.12,
    -0.08,
    -0.04,
    -0.015,
    0.0,
    0.015,
    0.04,
    0.08,
    0.12,
    0.18,
    0.25,
    0.35,
    0.45,
    0.6,
    0.8,
    1.0,
    1.3,
    1.7,
    2.2,
    3.0,
    4.0,
    6.0,
    10.0,
)  # profit per unit of capital
COUNT_CUTS = (
    *map(float, range(12)),
    13.0,
    15.0,
    17.0,
    20.0,
    24.0,
    28.0,
    33.0,
    40.0,
    50.0,
    65.0,
    80.0,
    100.0,
    150.0,
    200.0,
    300.0,
    500.0,
    1000.0,
    3000.0,
)


def make_folds(d: Tensor, key: Tensor, gap: float, decide: float, seed: int) -> Folds:
    home, d, key = d.device, d.cpu(), key.cpu()  # a few hundred small steps: a shared card would make each one wait
    k = len(d)
    dev = d.device
    train = torch.ones(FOLDS, k, dtype=torch.bool, device=dev)
    test = torch.zeros(FOLDS, k, dtype=torch.bool, device=dev)
    now = torch.full((FOLDS,), decide, dtype=torch.float64, device=dev)
    valid = torch.zeros(FOLDS, dtype=torch.bool, device=dev)
    valid[0] = True
    kept = 0.0
    if k:
        days, n = torch.unique(d, return_counts=True)
        share = torch.cumsum(n.double(), 0) / k
        cuts = [
            days[min(int(torch.searchsorted(share, 1 - q)) + (1 if q < 1 else 0), len(days) - 1)] for q in (0.25, 0.5)
        ]
        upper = [torch.inf, float(cuts[0])]
        for f, (cut, up) in enumerate(zip(cuts, upper, strict=True), start=1):
            for shrink in (1.0, 0.5, 0.0):
                tr = (d <= cut - gap * shrink) & (d < cut)
                te = (d >= cut) & (d < up)
                if f == 2 and bool(valid[1]) and shrink < kept:
                    break  # a record across a shorter gap than the first replay's would flatter the forecasts
                if int(tr.sum()) >= 8 and int(te.sum()) >= 4:
                    train[f], test[f], valid[f], now[f] = tr, te, True, cut
                    kept = shrink if f == 1 or not bool(valid[1]) else kept
                    break
        # keys are dealt in the order they first appear, not by their names
        names, kid = torch.unique(key, return_inverse=True)
        if len(names) < 6 or int(torch.bincount(kid).max()) > 0.5 * k:  # hardly any keys: offers are dealt instead
            names = kid = torch.arange(k, device=dev)
        first = torch.full((len(names),), k, dtype=torch.long, device=dev).scatter_reduce_(
            0, kid, torch.arange(k, device=dev), "amin"
        )
        part = torch.randint(3, (len(names),), generator=torch.Generator().manual_seed(seed + 5)).to(dev)[
            first.argsort().argsort()[kid]
        ]
        for f in range(3):
            te = part == f
            if int(te.sum()) >= 3 and int((~te).sum()) >= 6:
                train[3 + f], test[3 + f], valid[3 + f] = ~te, te, True
    return Folds(train.to(home), test.to(home), now.to(home), valid.to(home), kept)


def _sample(mask: Tensor, limit: int, date: Tensor, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """Keep at most about ``limit`` of the marked offers, spread evenly over time, and the weight of every kept one.

    Neighbouring dates are merged into strata of at least four kept offers; each kept offer stands for its share of its own
    stratum, so a sparse old period neither vanishes nor grows.
    """
    n = int(mask.sum())
    one = torch.ones(len(mask), dtype=torch.float64, device=mask.device)
    if n <= limit:
        return mask, one
    limit = max(int(limit), 1)
    size = torch.zeros(int(date.max()) + 1, dtype=torch.float64, device=mask.device).index_add_(
        0, date[mask], one[mask]
    )
    before = torch.cumsum(size, 0) - size
    layer = (before / (n / max(1, limit // 4))).long()[date]
    u = torch.rand(len(mask), generator=gen, dtype=torch.float64).to(mask.device)
    r = group_rank(torch.where(mask, u, torch.nan), layer)
    total = torch.zeros(int(layer.max()) + 1, dtype=torch.float64, device=mask.device).index_add_(
        0, layer[mask], one[mask]
    )
    take = (total * limit / n).round().clamp(min=1)
    keep = mask & (torch.nan_to_num(r, nan=2.0) * total[layer] + 0.5 <= take[layer] + 1e-9)
    return keep, torch.where(keep, (total / torch.minimum(take, total).clamp(min=1))[layer], 1.0)


def _sample_known(
    mask: Tensor, sure: Tensor | None, limit: int, date: Tensor, gen: torch.Generator
) -> tuple[Tensor, Tensor]:
    """``_sample`` of offers with outcomes. Where some have a result and the others only estimates, those with a result (``sure``) fill up
    to a third of the places before the others get theirs: a few own trades must not get lost among thousands of guesses."""
    n, mine = int(mask.sum()), 0 if sure is None else int((sure & mask).sum())
    if n <= limit or mine in (0, n):
        return _sample(mask, limit, date, gen)
    room = min(mine, max(limit // 3, round(limit * mine / n)))
    (k1, w1), (k2, w2) = _sample(mask & sure, room, date, gen), _sample(mask & ~sure, limit - room, date, gen)
    return k1 | k2, torch.where(k1, w1, w2)


def _prior_mean(key, date, value, has, lag, when) -> tuple[Tensor, Tensor]:
    """Mean value of the same key over outcomes at least ``lag`` old at ``when``, never of the same date, and how many there were."""
    k = torch.unique(key, return_inverse=True)[1]
    span = float(when.max() - when.min()) + lag + 1.0
    lag = max(lag, 1e-6 * span)
    known_at = torch.where(has, date + lag, torch.nan)
    ev = has.nonzero().flatten()
    pos = k.double() * 4 * span + (known_at - when.min())
    order = ev[torch.argsort(pos[ev])]
    ps = pos[order]
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=key.device), torch.cumsum(value[order], 0)])
    q = k.double() * 4 * span + (when - when.min())
    hi = torch.searchsorted(ps, q + 1e-8 * span, right=True)
    lo = torch.searchsorted(ps, k.double() * 4 * span - span, right=False)
    n = (hi - lo).clamp(min=0)
    m = (cs[hi] - cs[lo]) / n.clamp(min=1)
    return torch.where(n > 0, m, torch.nan), n.double()


def _pulse(date, rate, offer, usable, lag, when, window: int = 4) -> Tensor:
    """Level of known outcomes over the last few dates that were at least ``lag`` ago at ``when``."""
    d = date[offer[usable]]
    if not len(d):
        return torch.full_like(date, float("nan"))
    days, inv = torch.unique(d, return_inverse=True)
    s = torch.zeros(len(days), dtype=torch.float64, device=d.device).index_add_(0, inv, rate[usable].clamp(-3, 3))
    n = torch.zeros_like(s).index_add_(0, inv, torch.ones_like(d))
    cs, cn = (torch.cat([s.new_zeros(1), torch.cumsum(v, 0)]) for v in (s, n))
    span = float(when.max() - when.min()) + lag + 1.0
    hi = torch.searchsorted(days - days[0] + max(lag, 1e-6 * span), when - days[0] + 1e-8 * span, right=True)
    lo = (hi - window).clamp(min=0)
    m = cn[hi] - cn[lo]
    return torch.where(m > 0, (cs[hi] - cs[lo]) / m.clamp(min=1), torch.nan)


def _relevance(x: Tensor, target: Tensor, offer: Tensor, train: Tensor, bins: int = 16) -> Tensor:
    """(S, P) share of target rank variance between bins of each column, less what chance gives, on S sets of rows."""
    n, f = x.shape
    if n > 20_000:
        at = torch.linspace(0, n - 1, 20_000, device=x.device).long()
        x, target, offer, train, n = x[at], target[at], offer[at], train[:, at], len(at)
    size = torch.bincount(offer)[offer].double().clamp(min=1)
    w = (1.0 / size).float() * train  # (S, n)
    zero = torch.zeros(n, dtype=torch.long, device=x.device)
    t = torch.stack([torch.nan_to_num(group_rank(torch.where(s, target, torch.nan), zero)).float() for s in train])
    t = t - wmean(t, w)[:, None]
    var = wmean(t.square(), w)[:, None]
    out = []
    for part in torch.arange(f, device=x.device).split(256):
        code = trees.make_bins(x[:, part], bins, max_rows=5_000).code(x[:, part])
        if trees._tally is not None and x.device.type == "cpu":
            both = torch.empty(2, len(train), len(part), bins)
            trees._tally(code.numpy(), w.numpy(), (w * t).numpy(), bins, both.numpy())
            mass, total = both
            out.append((total.square() / mass.clamp(min=1e-9)).sum(2) - ((mass > 0).sum(2) - 1) * var)
            continue
        code = code.long()
        hot = (code[:, :, None] == torch.arange(bins, device=x.device)).float().flatten(1)
        mass = (w @ hot).view(len(train), len(part), bins)
        total = ((w * t) @ hot).view(len(train), len(part), bins)
        between = (total.square() / mass.clamp(min=1e-9)).sum(2)
        out.append(between - ((mass > 0).sum(2) - 1) * var)
    return torch.cat(out, 1)
