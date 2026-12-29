"""One request as the model reads it: a small set of fixed-shape tables without a unit.

A request arrives as ``request.Rows`` (one row per offered size, any currency, any columns). ``build`` turns it into a
``Sheet``:

* offers in rows: history offers with a known outcome, a sample of history offers without one, and the task menu;
* the request's columns as normal scores against the history, so only their order matters;
* up to ``RUNGS`` representative sizes per offer, with the outcome the business reported, if any;
* out-of-sample forecasts of a small boosted-tree fit and of a ridge fit, made for this request only;
* time in units of the history's own length, and the time bins the walk-forward replay runs over;
* where the request says so, which outcomes were observed and which are only worked out or estimated.

Outcomes are read as return on the money tied up, passed through ``asinh(return / scale)``. Nothing is clipped away, so a
total loss stays visible next to a two percent gain, and every number can be turned back into money exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from . import linear, request, trees
from .request import Rows

KNOWN, DARK, TASK = 0, 1, 2
PARTS = [0, 3, 4, 5]  # the final fold and the three key-disjoint ones
RUNGS = 8  # representative sizes per offer that the encoder and the refit see
BINS = 16  # time bins of the walk-forward replay
DAYS = 8  # task dates that get a common shock of their own; later ones share the last
MIN_KNOWN = 12  # offers with a known outcome below which a request is refused
CONTRACT = (
    "cost",
    "price",
    "margin",
    "capital",
    "cost_in_menu",
    "margin_in_menu",
    "sizes",
    "key_before",
    "key_count",
    "pulse",
)
ROW_ONLY = ("qty", "size_step", "side", "date")
FROM_OUTCOMES = ("key_before", "key_count", "pulse")
STATS, WHERE, FEAT, REQ = 12, 12, 16, 21  # numbers per column, offer, size and request
NEVER = 1e-4  # a size reported this much more rarely than the best-reported one of its offer counts as never reported
TOP = 60.0  # returns beyond this multiple of the scale are read as this multiple


@dataclass(frozen=True)
class Effort:
    known: int = 900  # offers with a known outcome that the network reads
    fit: int = 20_000  # offers with a known outcome that the request's own trees and ridge learn from
    dark: int = 600  # history offers without one
    columns: int = 64
    rounds: int = 25  # of boosting with 2,500 offers; more offers get more
    depth: int = 4
    wide: int = 200_000  # rows that the fits on every size may use


@dataclass
class Sheet:
    # offers: N = known + dark + task, in this order
    kind: Tensor  # (N,) KNOWN, DARK or TASK
    z: Tensor  # (N, P) normal scores against the history, 0 where blank
    miss: Tensor  # (N, P) bool
    stats: Tensor  # (P, STATS) what a column has to do with time, reporting, the task and the outcomes
    where: Tensor  # (N, WHERE) time, side, weight, reporting pattern
    bin: Tensor  # (N,) time bin, BINS for anything later than the last known outcome
    day: Tensor  # (N,) number of the offer's date among the dates of its kind
    weight: Tensor  # (N,) history offers it stands for
    # sizes that the encoder and the refit see
    exists: Tensor  # (N, RUNGS) bool
    feat: Tensor  # (N, RUNGS, FEAT)
    seen: Tensor  # (N, RUNGS) reported outcomes in model units, NaN = not reported
    # every size of the task menu
    ask_exists: Tensor  # (T, A) bool
    ask_feat: Tensor  # (T, A, FEAT)
    ask_capital: Tensor  # (T, A) money tied up by the option, float64
    ask_row: Tensor  # (T, A) row of the request behind the option, -1 = none
    avail: Tensor  # (BINS + 1,) number of leading bins whose outcomes were known when a bin's offers were decided
    req: Tensor  # (REQ,) request-level numbers
    origin: Tensor  # (N, RUNGS) uint8 where a reported outcome comes from, a place in ``request.SOURCES``; 0 = not said, or no outcome
    scale: float  # return that maps to asinh(1)
    meta: dict = field(default_factory=dict)


def squash(ret: Tensor, scale: float) -> Tensor:
    return torch.asinh((ret / scale).clamp(-TOP, TOP))


def _corr(a: Tensor, b: Tensor, w: Tensor) -> Tensor:
    """Weighted correlation of every column of ``a`` (n, P) with ``b`` (n,); 0 where either does not vary."""
    if len(b) < 4:
        return a.new_zeros(a.shape[1])
    w = w / w.sum().clamp(min=1e-9)
    a = a - (w[:, None] * a).sum(0)
    b = b - (w * b).sum()
    return (w[:, None] * a * b[:, None]).sum(0) / (
        (w[:, None] * a.square()).sum(0) * (w * b.square()).sum()
    ).sqrt().clamp(min=1e-6)


def _representatives(idx: Tensor, labeled: Tensor, limit: int, sure: Tensor | None = None) -> Tensor:
    """(N, limit) positions into the ladder ``idx`` (N, L), -1 = none. Sizes are taken evenly over the ladder; where outcomes
    are reported for some sizes only, up to five of the reported ones come first in line. Where an offer has results beside
    estimates (``sure``), up to three of the results are always among them, and never fewer reported sizes than without that word."""
    n, l = idx.shape
    if l <= limit:
        pos = torch.arange(l).expand(n, l)
        out = torch.where(idx >= 0, pos, -1)
        return torch.cat([out, torch.full((n, limit - l), -1)], 1) if l < limit else out
    exists = idx >= 0
    pick = torch.zeros(n, l, dtype=torch.bool)

    def spread(mask: Tensor, most: int) -> None:
        count = mask.sum(1)
        rank = torch.cumsum(mask.long(), 1) - 1
        k = torch.arange(most, dtype=torch.float64) / max(most - 1, 1)
        at = torch.round(
            k[None] * (count - 1).clamp(min=0)[:, None]
        ).long()  # evenly spaced ranks, first and last included
        want = torch.zeros(n, l + 1, dtype=torch.bool)
        want.scatter_(1, at, True)
        pick.__ior__(mask & want.gather(1, rank.clamp(min=0)))

    lab = labeled & exists
    if sure is not None and bool((both := (sure & lab).any(1) & (lab & ~sure).any(1)).any()):

        def fill(mask: Tensor, upto) -> None:
            room = (upto - pick.sum(1)).clamp(min=0) * both
            for k in range(1, limit + 1):
                spread(mask & ~pick & (room == k)[:, None], k)

        told = torch.where((lab == exists).all(1), limit, 5)  # as many reported ones as below
        for mask, upto in ((sure & lab, 3), (lab & ~sure, told), (lab, told), (exists & ~lab, limit), (exists, limit)):
            fill(mask, upto)
        exists = exists & ~both[:, None]
        lab = lab & exists
    part = lab.any(1) & (lab != exists).any(1)
    spread(lab & part[:, None], 5)
    dark = exists & ~(lab & part[:, None])
    spread(dark & part[:, None], limit - 5)
    spread(exists & ~part[:, None], limit)
    order = torch.where(pick, torch.arange(l).expand(n, l), l).sort(1).values[:, :limit]
    return torch.where(order < l, order, -1)


def _pattern(lad_y: Tensor, exists: Tensor) -> Tensor:
    """(N, 3) how an offer's outcomes were reported: share of sizes, whether they stop short of the top, whether they skip some."""
    ok = torch.isfinite(lad_y) & exists
    n = exists.sum(1).clamp(min=1).float()
    k = ok.sum(1).float()
    last = torch.where(ok, torch.arange(ok.shape[1]).expand_as(ok), -1).max(1).values
    prefix = (last + 1 < exists.sum(1)) & (k > 0)
    holes = (k > 0) & (k < (last + 1).float())
    return torch.stack([k / n, prefix.float(), holes.float()], 1)


@torch.no_grad()
def build(r: Rows, effort: Effort = Effort(), seed: int = 0) -> Sheet | None:
    """None when the request has too few known outcomes to learn anything from."""
    gen = torch.Generator().manual_seed(seed + 17)
    O = r.offers
    cost = r.cost.abs()
    pos_cost = cost[torch.isfinite(cost) & (cost > 0)]
    some_price = r.price.abs()[torch.isfinite(r.price) & (r.price != 0)]
    typical = (
        float(pos_cost.median()) if len(pos_cost) else float(some_price.median()) if len(some_price) else 1.0
    )  # free goods: what they sell for
    cost = torch.where(torch.isfinite(cost), cost, typical)
    capital = r.qty * torch.maximum(cost, torch.tensor(0.02 * typical, dtype=torch.float64))
    settled = (r.date + r.lag <= r.now) & ~r.task
    usable = torch.isfinite(r.y) & settled[r.offer]
    source = torch.where(usable, r.source, 0) if r.source is not None else torch.zeros(len(r.qty), dtype=torch.uint8)
    sure = (source == 1) | (source == 2)  # observed, or worked out from what was observed of the same deal
    has = torch.zeros(O, dtype=torch.bool)
    has[r.offer[usable]] = True
    if int(has.sum()) < MIN_KNOWN or not bool(r.task.any()):
        return None
    last_known = float(r.date[has].max())
    gap = max(r.now - last_known, 0.0)
    did = torch.unique(r.date, return_inverse=True)[1]

    # ---- the unit of outcomes
    rate = torch.where(usable, r.y / capital, torch.nan)
    level = rate[usable].abs()
    scale = float(
        torch.quantile(level[torch.linspace(0, len(level) - 1, min(len(level), 200_000)).long()], 0.8).clamp(0.02, 1e4)
    )
    g = lambda v: squash(v, scale).float()

    # ---- columns made of outcomes: read from the full history, before anything is thinned out
    calm = rate / max(
        scale, 1.0
    )  # where goods cost next to nothing beside what they bring, returns run into the hundreds
    n_lab = torch.zeros(O, dtype=torch.float64).index_add_(
        0, r.offer[usable], torch.ones(int(usable.sum()), dtype=torch.float64)
    )
    off_rate = torch.zeros(O, dtype=torch.float64).index_add_(
        0, r.offer[usable], calm[usable].clamp(-5, 20)
    ) / n_lab.clamp(min=1)
    wait = max(r.lag, gap)
    repeats = bool(torch.isin(r.key[r.task], r.key[has]).any())

    def earlier(when: Tensor) -> dict[str, Tensor]:
        out = {}
        if repeats:
            out["key_before"], out["key_count"] = request._prior_mean(r.key, r.date, off_rate, has, wait, when)
        out["pulse"] = request._pulse(r.date, calm, r.offer, usable, wait, when)
        return out

    when = torch.where(r.task, torch.full_like(r.date, r.now), r.date)
    known_all = has.nonzero().flatten()
    folds_all = request.make_folds(r.date[known_all], r.key[known_all], gap, r.now, seed)
    then = when.clone()  # a replayed offer knows what was known when its forward fold decided
    for f in (1, 2):
        then[known_all] = torch.where(folds_all.test[f], folds_all.now[f], then[known_all])
    now_cols, then_cols = earlier(when), earlier(then)

    # ---- columns made of the terms: read on full ladders and full menus
    idx_all = request.ladder_index(r.offer, O)
    head = idx_all[:, 0]
    count = (idx_all >= 0).sum(1)
    price = r.price.abs()
    side = torch.where(r.cost < 0, -1.0, 1.0).double()
    margin = torch.round(side * (price - cost) / torch.maximum(price, cost).clamp(min=1e-12), decimals=10)
    smallest = r.qty[head][r.offer]
    ref_q = r.qty[usable].median()
    digits = lambda v: _digits(v)
    menu_rank = lambda v: request.group_rank(digits(v[head]), r.menu)[r.offer]
    cols = {
        "qty": r.qty,
        "size_step": r.qty / smallest,
        "cost": cost,
        "price": price,
        "margin": margin,
        "capital": capital,
        "side": side,
        "cost_in_menu": menu_rank(cost),
        "margin_in_menu": menu_rank(margin),
        "sizes": count.double()[r.offer],
    }
    cols["date"] = when[r.offer] - float(
        r.date[~r.task].min()
    )  # the request's own trees then end at the latest regime, not at the average of all

    # ---- thinning by whole offers, evenly over time; a reader that already thinned leaves its weights behind
    full = r.meta["weight"].double() if isinstance(r.meta.get("weight"), Tensor) else torch.ones(O, dtype=torch.float64)
    menu_n = torch.bincount(r.menu, full, minlength=int(r.menu.max()) + 1).double()
    unseen = ~has & ~r.task
    k_all, d_all, t_all = float(full[has].sum()), float(full[unseen].sum()), int(r.task.sum())
    result = request.surely(r, usable)
    keep_f, w_f = request._sample_known(has, result, max(effort.fit, effort.known), did, gen)
    keep_k, w_k = request._sample_known(keep_f & has, result, effort.known, did, gen)
    w_k = w_k * w_f
    keep_d, w_d = request._sample(unseen, effort.dark, did, gen)
    known, dark, todo = (keep_k & has).nonzero().flatten(), keep_d.nonzero().flatten(), r.task.nonzero().flatten()
    learn = (keep_f & has).nonzero().flatten()  # what the request's own fits learn from; ``known`` is a part of it
    L, mine = len(learn), torch.searchsorted(learn, known)
    offers = torch.cat([known, dark, todo])
    K, U, T = len(known), len(dark), len(todo)
    kind = torch.cat([torch.full((K,), KNOWN), torch.full((U,), DARK), torch.full((T,), TASK)])
    weight = (torch.where(has, w_k, w_d) * full)[offers].float()
    weight[K + U :] = 1.0

    # ---- representative sizes, and every size of the task menu
    lad_y = request.pad(rate, idx_all, float("nan"))
    lad_sure = sure[idx_all] & (idx_all >= 0) if bool(sure.any()) else None
    known_as = lambda at: None if lad_sure is None else lad_sure[at]
    rep = _representatives(idx_all[offers], torch.isfinite(lad_y[offers]), RUNGS, known_as(offers))
    row = torch.where(rep >= 0, idx_all[offers].gather(1, rep.clamp(min=0)), -1)
    rep_l = _representatives(idx_all[learn], torch.isfinite(lad_y[learn]), RUNGS, known_as(learn))
    row_l = torch.where(rep_l >= 0, idx_all[learn].gather(1, rep_l.clamp(min=0)), -1)
    # two more fits read every size of an offer: which sizes were reported at all, and what every reported one brought
    told_n = torch.isfinite(lad_y[learn]).sum(1)
    uneven = bool((told_n != count[learn]).any())  # some sizes of recorded offers are not known
    mixed = (
        lad_sure is not None
        and bool(lad_sure[learn].any())
        and bool((torch.isfinite(lad_y[learn]) & ~lad_sure[learn]).any())
    )
    again = (
        uneven or bool((told_n != told_n[0]).any()) or mixed
    )  # or offers differ in how many are, or in how they are known
    broad, broad_w = torch.arange(L if again else 0), torch.ones(L)
    if again and (total := int(count[learn].sum())) > effort.wide:  # whole offers, evenly over time
        kept, kept_w = request._sample_known(
            torch.ones(L, dtype=torch.bool),
            None if result is None else result[learn],
            max(round(L * effort.wide / total), 2 * MIN_KNOWN),
            did[learn],
            gen,
        )
        broad, broad_w = kept.nonzero().flatten(), kept_w.float()
    row_w = idx_all[learn[broad]] if again else idx_all[:0]
    ask = idx_all[todo]
    ask = ask[
        :, : int((ask >= 0).sum(1).max())
    ]  # as wide as the longest ladder on the menu, not as the longest one of the whole record
    exists, ask_exists = row >= 0, ask >= 0

    # ---- the table of columns; each fold screens on its own training offers
    pick = lambda names, src: [src[n] for n in names]
    made = [n for n in FROM_OUTCOMES if n in now_cols]
    names = (
        list(cols) + made + [f"own:{n}" for n in (r.names if r.names else [f"x{j}" for j in range(r.x.shape[1])])]
    )  # a request may have a column named cost
    fixed = len(cols) + len(made)
    used = torch.zeros(len(r.qty), dtype=torch.bool)
    used[row[exists]] = True
    used[row_l[row_l >= 0]] = True
    used[row_w[row_w >= 0]] = True
    used[ask[ask_exists]] = True
    rows = used.nonzero().flatten()  # the rows any table refers to
    back = torch.full((len(r.qty),), -1, dtype=torch.long)
    back[rows] = torch.arange(len(rows))
    of = r.offer[rows]
    table = torch.cat(
        [torch.stack([v[rows] for v in pick(cols, cols)] + [now_cols[n][of] for n in made], 1), r.x[rows]], 1
    )
    table = _digits(torch.where(torch.isfinite(table), table, torch.nan))
    frozen = {n: then_cols[n][of] for n in made}
    told = (row_l >= 0) & usable[row_l.clamp(min=0)]
    lab = back[row_l[told]]  # rows of the table with a known outcome
    lab_offer = torch.arange(L)[:, None].expand(L, RUNGS)[told]
    target = g(rate[rows[lab]])
    in_known = torch.searchsorted(known_all, learn)
    folds = request.Folds(
        folds_all.train[:, in_known], folds_all.test[:, in_known], folds_all.now, folds_all.valid, folds_all.gap_kept
    )
    allowed = torch.ones(request.FOLDS, table.shape[1], dtype=torch.bool)
    if table.shape[1] - fixed > effort.columns:
        score = request._relevance(
            table[lab, fixed:], torch.round(rate[rows[lab]], decimals=9), lab_offer, folds.train[:, lab_offer]
        )
        top = torch.zeros_like(score, dtype=torch.bool).scatter_(1, score.topk(effort.columns, 1).indices, True)
        top = torch.where(folds.valid[:, None], top, top[:1])
        # every fold fits on its own choice, made from what it may know; the network reads the choice of the final fit
        some = torch.cat([torch.ones(fixed, dtype=torch.bool), top.any(0)])
        allowed[:, fixed:] = top
        allowed, table = allowed[:, some], table[:, some]
        names = [n for n, s in zip(names, some.tolist(), strict=True) if s]
    P = table.shape[1]

    # ---- the request's own fits: everything, forward at 3/4 and at 1/2, three key-disjoint thirds
    hist_rows = torch.cat([back[row[: K + U][exists[: K + U]]], lab])
    bins = trees.make_bins(table[hist_rows], 32, max_rows=20_000)
    moving = [names.index(n) for n in made]
    for j, n in zip(moving, made, strict=True):
        bins.edges[j] = torch.tensor(request.COUNT_CUTS if n == "key_count" else request.RATE_CUTS, dtype=torch.float64)
    code = bins.code(table)
    table_then = table.clone()
    for j, n in zip(moving, made, strict=True):
        table_then[:, j] = torch.where(torch.isfinite(frozen[n]), frozen[n], torch.nan)
    code_then = bins.code(table_then)
    per = torch.bincount(lab_offer, minlength=L).clamp(min=1).float()
    w = (((w_f * full)[learn].float() * folds.train.float()) / per)[:, lab_offer] + 1e-12
    support = folds.train.sum(1).float().clamp(min=1)
    usable_cols = float(allowed.sum(1).float().mean())
    forest = trees.boost(
        code[lab],
        target,
        w,
        bins=bins.count,
        loss=trees.HUBER,
        rounds=round(effort.rounds * max(1.0, L / 2500) ** 0.5),
        depth=effort.depth + (L > 8000),
        rate=0.18,
        l2=1.0,
        min_weight=5.0,
        colsample=0.6,
        max_columns=min(72, round(40 * P / max(usable_cols, 1.0))),
        always=(0,),
        allowed=allowed,
        huber=2.0,
        support=support,
        seed=seed,
    )
    # ---- which sizes of a recorded offer were ever reported, by its terms and columns; no outcome is read
    there = row_w >= 0
    at_w, of_w = back[row_w[there]], broad[:, None].expand_as(row_w)[there]
    stands = (w_f * full)[learn].float() * broad_w * folds.train.float()  # (FOLDS, L)
    if uneven:
        by_terms = allowed[PARTS]
        by_terms[:, moving] = False
        w_s = stands[PARTS][:, of_w] / count[learn].float()[of_w] + 1e-12
        chance = trees.boost(
            code[at_w],
            usable[row_w[there]].float(),
            w_s,
            bins=bins.count,
            loss=trees.LOGISTIC,
            rounds=40,
            depth=4,
            rate=0.25,
            l2=1.0,
            min_weight=2.0,
            colsample=0.6,
            max_columns=24,
            always=(0,),
            allowed=by_terms,
            support=folds.train[PARTS][:, broad].sum(1).float().clamp(min=1),
            seed=seed,
        )
    # ---- the trees once more, now with every reported size and every one of them counted: what is known in full is rare and says most about large orders
    if again:
        ok_w = usable[row_w[there]]
        on, of_r = at_w[ok_w], of_w[ok_w]
        # where the request tells results from estimates, these trees see which is which and are asked for results
        guess = lambda c, v: torch.cat([c, v.to(torch.uint8)[:, None] + 1], 1) if mixed else c
        asked = lambda c: guess(c, torch.zeros(len(c)))
        by_row = trees.boost(
            guess(code[on], ~sure[rows[on]]),
            g(rate[rows[on]]),
            stands[:, of_r] + 1e-12,
            bins=bins.count,
            loss=trees.HUBER,
            rounds=round(effort.rounds * max(1.0, len(broad) / 2500) ** 0.5),
            depth=effort.depth + (len(broad) > 8000),
            rate=0.18,
            l2=1.0,
            min_weight=5.0,
            colsample=0.6,
            max_columns=min(72, round(40 * P / max(usable_cols, 1.0))) + mixed,
            always=(0, P) if mixed else (0,),
            allowed=torch.cat([allowed, torch.ones(request.FOLDS, 1, dtype=torch.bool)], 1) if mixed else allowed,
            huber=2.0,
            support=folds.train[:, of_r].sum(1).float().clamp(min=1),
            seed=seed,
        )
    z_all, _ = linear.rank_normal(_digits(table), _digits(table[lab]))
    design = _design(z_all, table, names, r.qty[rows] / ref_q, lab)
    then_design = design.clone()
    for j, n in zip(moving, made, strict=True):  # columns made of outcomes keep a fixed scale
        for d, t in ((design, table), (then_design, table_then)):
            d[:, 4 + j] = _outcome_column(t[:, j], n)
    linear_ok = allowed.clone()
    if "date" in names:
        linear_ok[:, names.index("date")] = (
            False  # trees stop at the latest regime; a straight line would run on beyond it
        )
    # the same for a column that grows with the order ("stock left after it"): beyond the sizes ever reported the line would run on
    lead = torch.full((O,), len(table), dtype=torch.long).scatter_reduce_(0, of, torch.arange(len(table)), "amin")[of]
    now, one = torch.nan_to_num(table, nan=-1e300), torch.tensor([n.startswith("own:") for n in names])
    moved = torch.zeros(O, table.shape[1]).index_add_(0, of, (now != now[lead]).float()) > 0
    several = torch.bincount(of, minlength=O) > 1
    for part in (
        r.task & several,
        ~r.task & several,
    ):  # in a real share of the offers: one odd row or a key listed twice does not take a column away
        if bool(part.any()):
            linear_ok &= ~((moved[part].float().mean(0) >= 0.05) & one)
    off = torch.cat([torch.zeros(request.FOLDS, 4, dtype=torch.bool), ~linear_ok], 1)
    beta = linear.ridge(design[lab], target, w, 3.0, support=support, off=off)

    def forecasts(models: Tensor, t_code: Tensor, t_design: Tensor) -> Tensor:
        return torch.stack([forest.part(models).predict(t_code), beta[models] @ t_design.T]).clamp(
            -5, 5
        )  # (2, m, rows)

    final = forecasts(torch.tensor([0]), code, design)[:, 0]
    known_rows = back[row[:K].clamp(min=0)]  # (K, RUNGS)
    fwd = forecasts(torch.tensor([1, 2]), code_then[known_rows.flatten()], then_design[known_rows.flatten()]).view(
        2, 2, K, RUNGS
    )
    dis = forecasts(torch.tensor([3, 4, 5]), code[known_rows.flatten()], design[known_rows.flatten()]).view(
        2, 3, K, RUNGS
    )
    test = folds.test[:, mine]
    t1, t2 = test[1] & folds.valid[1], test[2] & folds.valid[2]
    third = torch.full((K,), -1, dtype=torch.long)
    for j in range(3):
        if bool(folds.valid[3 + j]):
            third[test[3 + j]] = j
    apart = torch.where(third[None, :, None] >= 0, dis[:, third.clamp(min=0), torch.arange(K)], 0.0)  # (2, K, RUNGS)
    ahead = torch.where(t1[None, :, None], fwd[:, 0], torch.where(t2[None, :, None], fwd[:, 1], apart))
    how = torch.where(t1 | t2, 1, torch.where(third >= 0, 2, 3))  # 0 final, 1 forward, 2 disjoint, 3 none

    def by_fold(final_: Tensor, forward: Tensor | None, parts: Tensor) -> Tensor:
        """(K, RUNGS) what a fit says about each known offer when it may not have learned from it."""
        own = torch.where(third[:, None] >= 0, parts[third.clamp(min=0), torch.arange(K)], final_)
        return (
            own if forward is None else torch.where(t1[:, None], forward[0], torch.where(t2[:, None], forward[1], own))
        )

    kr = known_rows.flatten()
    if uneven:
        seen_now = chance.part(torch.tensor([0])).predict(code)[0]
        seen_k = by_fold(
            seen_now[known_rows], None, chance.part(torch.tensor([1, 2, 3])).predict(code[kr]).view(3, K, RUNGS)
        )
    if again:
        row_now = by_row.part(torch.tensor([0])).predict(asked(code))[0].clamp(-5, 5)
        row_k = by_fold(
            torch.zeros(K, RUNGS),
            by_row.part(torch.tensor([1, 2])).predict(asked(code_then[kr])).view(2, K, RUNGS).clamp(-5, 5),
            by_row.part(torch.tensor([3, 4, 5])).predict(asked(code[kr])).view(3, K, RUNGS).clamp(-5, 5),
        )

    # ---- what the encoder and the decoder read about a size
    unit = torch.log(r.qty / ref_q).clamp(-7, 7).float()
    step = torch.log((r.qty / smallest).clamp(min=1)).clamp(0, 9).float()
    place = torch.zeros(len(r.qty)).index_copy_(
        0, idx_all[idx_all >= 0], (torch.cumsum((idx_all >= 0).long(), 1) - 1)[idx_all >= 0].float()
    )
    place = place / (count - 1).clamp(min=1)[r.offer]
    rel_cap = torch.log(capital / capital[usable].median()).clamp(-9, 9).float()

    def features(ix: Tensor, first: Tensor, second: Tensor, kinds: Tensor) -> Tensor:
        p = lambda v: request.pad(v.float(), ix, 0.0)
        hot = torch.nn.functional.one_hot(kinds.long(), 4)[:, 1:].float()[:, None].expand(-1, ix.shape[1], -1)
        parts = [
            p(place),
            p(step) / 3,
            p(unit) / 3,
            p(torch.nan_to_num(margin)).clamp(-2, 2),
            p(torch.isfinite(r.price)),
            p(rel_cap) / 3,
            first[0],
            first[1],
            second[0],
            second[1],
            torch.log1p(count[r.offer].float())[ix.clamp(min=0)] / 3,
        ]
        return torch.cat([torch.stack(parts, -1), hot], -1) * (ix >= 0)[..., None]

    at = back[row.clamp(min=0)]
    fin = final[:, at]  # (2, N, RUNGS)
    first, second = fin.clone(), fin.clone()
    first[:, :K], second[:, :K] = ahead, apart
    kinds = torch.cat([how, torch.zeros(U + T, dtype=torch.long)])
    feat = features(row, first, second, kinds)
    feat[..., 11] *= folds.gap_kept  # a replay that had to shorten the wait knew more than today's forecast does
    ask_fin = final[:, back[ask.clamp(min=0)]]
    ask_feat = features(ask, ask_fin, ask_fin, torch.zeros(T, dtype=torch.long))

    def rare(p: Tensor, ix: Tensor) -> Tensor:
        """0 where a size is reported as often as the best-reported one of its offer, down to -2 where it practically never is."""
        p = p.masked_fill(ix < 0, 0.0)
        return (
            torch.log((p / p.max(1, keepdim=True).values.clamp(min=1e-9)).clamp(min=NEVER)) / -math.log(NEVER) * 2
        ).masked_fill(ix < 0, 0.0)

    more, ask_more = torch.zeros(len(offers), RUNGS, 2), torch.zeros(*ask.shape, 2)
    if uneven:
        p_all = seen_now[at]
        p_all[:K] = seen_k
        more[..., 0], ask_more[..., 0] = rare(p_all, row), rare(seen_now[back[ask.clamp(min=0)]], ask)
    second_tree = first[0].clone()  # where it would be the same fit it is the same number
    ask_second = ask_fin[0].clone()
    if again:
        second_tree, ask_second = row_now[at], row_now[back[ask.clamp(min=0)]]
        second_tree[:K] = row_k
    more[..., 1], ask_more[..., 1] = second_tree.masked_fill(row < 0, 0.0), ask_second.masked_fill(ask < 0, 0.0)
    feat, ask_feat = torch.cat([feat, more], -1), torch.cat([ask_feat, ask_more], -1)

    # ---- cells: the terms have fixed places, the request's own columns follow
    at_name = {n: j for j, n in enumerate(names)}
    order = [at_name.get(n, -1) for n in CONTRACT] + [
        j for j, n in enumerate(names) if n not in CONTRACT and n not in ROW_ONLY and bool(allowed[0, j])
    ]
    first_row = back[idx_all[offers][:, 0].clamp(min=0)]
    miss_first = first_row < 0  # the smallest size may not be a representative one
    first_row = torch.where(miss_first, back[row[:, 0]], first_row)
    wide = torch.cat([table, torch.full((len(table), 1), float("nan"), dtype=torch.float64)], 1)
    wide_then = torch.cat([table_then, torch.full((len(table), 1), float("nan"), dtype=torch.float64)], 1)
    x = wide[first_row][:, order]
    x[:K] = torch.where((t1 | t2)[:, None], wide_then[first_row[:K]][:, order], x[:K])
    hist = kind != TASK
    z, gone = linear.rank_normal(_digits(x), _digits(x[hist]), weight[hist])
    for n in FROM_OUTCOMES:
        if n in at_name:
            j = CONTRACT.index(n)
            z[:, j] = _outcome_column(x[:, j], n)
    miss = gone.bool() | ~torch.isfinite(x)
    z = torch.where(miss, torch.zeros_like(z), z.clamp(-6, 6))

    # ---- time
    date = r.date[offers]
    d0 = float(r.date[~r.task].min())
    span = max(last_known - d0, 1e-9)
    t = ((date - last_known) / span).float()  # the history runs from -1 to 0, the wait and the task lie beyond
    lab_days, per_day = torch.unique(date[:K], return_counts=True)
    share = (torch.cumsum(per_day.double(), 0) - 0.5 * per_day) / K
    day_bin = (share * BINS).long().clamp(0, BINS - 1)
    day_bin = torch.unique(day_bin, return_inverse=True)[1]  # no empty bins in between
    at_day = torch.searchsorted(lab_days, date).clamp(max=len(lab_days) - 1)
    tbin = torch.where((date > last_known) | (kind == TASK), BINS, day_bin[at_day])
    first_of = torch.full((BINS,), float("inf"), dtype=torch.float64).scatter_reduce_(0, day_bin, lab_days, "amin")
    last_of = torch.full((BINS,), -float("inf"), dtype=torch.float64).scatter_reduce_(0, day_bin, lab_days, "amax")
    in_use = int(day_bin.max()) + 1
    avail = torch.tensor(
        [
            int((last_of[:in_use] <= first_of[b] - gap + 1e-9 * span).sum()) if b < in_use else in_use
            for b in range(BINS + 1)
        ]
    )
    avail = torch.minimum(avail, torch.cat([torch.arange(BINS), torch.tensor([in_use])]))  # never its own outcomes
    day = torch.zeros(len(offers), dtype=torch.long)
    for code_, most in ((KNOWN, 10**9), (DARK, 10**9), (TASK, DAYS)):
        m = kind == code_
        if m.any():
            day[m] = torch.unique(date[m], return_inverse=True)[1].clamp(max=most - 1)

    pattern = _pattern(lad_y[offers], idx_all[offers] >= 0)
    done = r.chosen & usable
    chose = torch.zeros(O).index_add_(0, r.offer[done], torch.ones(int(done.sum()))) > 0
    where = torch.cat(
        [
            torch.stack(
                [
                    t.clamp(-1, 4),
                    t.clamp(-1, 4).square().clamp(max=9),
                    (t > 0).float(),
                    side[row[:, 0]].float(),
                    torch.log2(weight.clamp(min=1)).clamp(max=9) / 4,
                    (kind == KNOWN).float(),
                    (kind == DARK).float(),
                    (kind == TASK).float(),
                    (chose[offers] & hist).float(),
                ],
                1,
            ),
            pattern * hist[:, None],
        ],
        1,
    )

    # ---- what each column has to do with time, reporting, the task and the outcomes this request holds
    wh = weight[hist]
    level_k = torch.nan_to_num(
        torch.nanmean(torch.where(exists[:K], request.pad(g(rate), row[:K], float("nan")), torch.nan), 1)
    )
    early = t[:K] <= t[:K].median()
    zk, wk = z[:K], weight[:K]
    base = first[0].masked_fill(~exists, 0).sum(1) / exists.sum(1).clamp(min=1)
    zt, mt = z[K + U :], miss[K + U :]
    ok_t = (~mt).float()
    mean_t = (zt * ok_t).sum(0) / ok_t.sum(0).clamp(min=1)
    sd_t = ((zt - mean_t).square() * ok_t).sum(0).div(ok_t.sum(0).clamp(min=1)).sqrt()
    ones = torch.ones(T)
    stats = torch.stack(
        [
            _corr(zk, level_k, wk),
            _corr(zk[early], level_k[early], wk[early]),
            _corr(zk[~early], level_k[~early], wk[~early]),
            _corr(zk, level_k - base[:K], wk),
            _corr(z[hist], (kind[hist] == KNOWN).float(), wh),
            _corr(z[hist], t[hist], wh),
            _corr(zt, base[K + U :], ones) if T > 3 else z.new_zeros(z.shape[1]),
            (miss[hist].float() * wh[:, None]).sum(0) / wh.sum(),
            mt.float().mean(0),
            mean_t / 2,
            sd_t,
            _corr(miss[hist].float(), t[hist], wh),
        ],
        1,
    )

    log = lambda v: math.log1p(max(float(v), 0.0))
    past_n = menu_n[torch.unique(r.menu[~r.task])]
    task_n = menu_n[torch.unique(r.menu[r.task])]
    ks = rate[usable]
    req = torch.tensor(
        [
            log(k_all) / 8,
            log(d_all) / 8,
            log(t_all) / 8,
            k_all / max(k_all + d_all, 1.0),
            K / max(k_all, 1.0),
            min(log(L) / 8, 0.98),
            log(float(task_n.median() / past_n.median())) - 0.69,
            log(float(task_n.median() / past_n.max())) - 0.69,
            log(len(torch.unique(r.date[~r.task]))) / 5,
            min(gap / span, 4.0),
            min(float(r.lag) / span, 4.0),
            log(r.x.shape[1]) / 5,
            min(math.log(scale), 1.5),
            float((ks > 0).double().mean()),
            float(ks.clamp(-2, 2).mean()),
            float((ks <= -0.95).double().mean()),
            *(float((source[usable] == i).double().mean()) for i in range(1, len(request.SOURCES))),
            log(torch.unique(r.offer[sure]).numel()) / 8,
        ]
    )
    seen = torch.full((len(offers), RUNGS), float("nan"))
    seen[:K] = torch.where(exists[:K], request.pad(g(rate), row[:K], float("nan")), torch.nan)
    origin = torch.zeros(len(offers), RUNGS, dtype=torch.uint8)
    origin[:K] = torch.where(exists[:K], source[row[:K].clamp(min=0)], 0)
    meta = dict(
        columns=[CONTRACT[i] if i < len(CONTRACT) else names[order[i]] for i in range(len(order))],
        known=k_all,
        dark=d_all,
        task=t_all,
        gap=gap,
        bins=in_use,
        offers=offers,
    )
    return Sheet(
        kind=kind,
        z=z,
        miss=miss,
        stats=stats.float(),
        where=where.float(),
        bin=tbin,
        day=day,
        weight=weight,
        exists=exists,
        feat=feat.float(),
        seen=seen,
        ask_exists=ask_exists,
        ask_feat=ask_feat.float(),
        ask_capital=torch.where(ask_exists, capital[ask.clamp(min=0)], 0.0),
        ask_row=ask,
        avail=avail,
        req=req.float(),
        origin=origin,
        scale=scale,
        meta=meta,
    )


def _digits(x: Tensor, digits: int = 10) -> Tensor:
    """Ten significant digits: in another currency equal values can come out one rounding step apart, and ranks must not split."""
    mag = torch.floor(torch.log10(x.abs().clamp(min=1e-300)))
    s = torch.pow(torch.tensor(10.0, dtype=x.dtype), digits - 1 - mag)
    return torch.where(torch.isfinite(x) & (x != 0), torch.round(x * s) / s, x)


def _outcome_column(v: Tensor, name: str) -> Tensor:
    v = torch.log1p(v) - 1 if name == "key_count" else torch.asinh(4 * v)
    return torch.nan_to_num(v).clamp(-6, 6).float()


def _design(z: Tensor, table: Tensor, names: list[str], unit: Tensor, lab: Tensor) -> Tensor:
    lq = torch.log(unit).float()
    lq = lq - lq[lab].mean()
    mz = z[:, names.index("margin")] if "margin" in names else torch.zeros_like(lq)
    return torch.cat([torch.ones(len(z), 1), lq[:, None], lq[:, None].square(), (lq * mz)[:, None], z.clamp(-6, 6)], 1)
