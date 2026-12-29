"""From joint scenarios to orders.

The model's answer is a set of joint draws of what every size of every offer would earn. ``search`` picks at most one size per
offer so that

    mean(total) - charge * mean(money lost in the scenarios where the total is negative)

is as large as it can make it. Buying nothing scores zero and is always allowed. There is no learned selector: a scenario in
which a whole market falls is in the draws, so an order that only pays when that does not happen has to earn it.

``CHARGES`` holds the charge of each of the nine levels of caution, from the most daring to the most careful. The orders of a more
careful level are chosen among those of the level before it, never larger ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

CHARGES = (0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0)


def value(total: Tensor, charge: float) -> Tensor:
    return total.mean(0) + charge * total.clamp(max=0).mean(0)


@dataclass
class Options:
    """What every size of every offer would earn, ready for the search. The last of the A + 1 columns is "no order"."""

    flat: Tensor  # (M, S) the scenarios of one option side by side
    row: Tensor  # (T, A + 1) where an option stands in ``flat``
    sound: Tensor  # (T, A) options without a broken draw
    mean: Tensor  # (T, A + 1)
    std: Tensor  # (T, A + 1)


def options(draws: Tensor, slot: Tensor | None = None) -> Options:
    """draws (S, T, A) money; or (S, M) with ``slot`` (T, A), the column of an option or -1, for menus where most sizes are missing."""
    if slot is None:
        s, t, a = draws.shape
        sound = torch.isfinite(draws).all(0)
        x = torch.cat([draws.masked_fill(~sound[None], 0.0), draws.new_zeros(s, t, 1)], 2)
        return Options(
            x.permute(1, 2, 0).reshape(-1, s).contiguous(),
            torch.arange(t * (a + 1), device=x.device).view(t, a + 1),
            sound,
            x.mean(0),
            x.std(0),
        )
    fine = torch.isfinite(draws).all(0)
    x = torch.cat([draws.masked_fill(~fine[None], 0.0), draws.new_zeros(len(draws), 1)], 1)
    none = x.shape[1] - 1
    row = torch.cat([torch.where(slot >= 0, slot, none), slot.new_full((len(slot), 1), none)], 1)
    return Options(x.T.contiguous(), row, (slot >= 0) & fine[slot.clamp(min=0)], x.mean(0)[row], x.std(0)[row])


@torch.no_grad()
def search(
    o: Options, allowed: Tensor, charge: float, *, margin: float = 0.0, rounds: int = 80, exact: int = 128
) -> Tensor:
    """(T,) size index per offer, -1 = no order.

    ``margin`` asks every order for that share of its own scenario spread as extra expected money. The search runs twice, from the orders
    that pay on their own and from none. In each round all changes of one offer are priced at once against the present total and the best ones
    are made together while that helps; when no group helps, the most promising single changes are tried exactly."""
    (t, a), s, flat, row = allowed.shape, o.flat.shape[1], o.flat, o.row
    fee = margin * o.std
    ok = torch.cat(
        [allowed & o.sound, torch.ones(t, 1, dtype=torch.bool, device=allowed.device)], 1
    )  # an option with a broken draw is no option
    mean = (o.mean - fee).masked_fill(~ok, -torch.inf)
    alone = mean.argmax(1)
    alone = torch.where(mean.gather(1, alone[:, None])[:, 0] > 0, alone, a)
    if charge == 0:
        return torch.where(alone == a, -1, alone)
    line = torch.arange(t, device=flat.device)
    score = lambda v, p: float(value(v, charge)) - float(fee[line, p].sum())

    def climb(pick: Tensor) -> tuple[Tensor, float]:
        total = flat[row[line, pick]].sum(0)
        now, take = score(total, pick), max(1, t // 4)
        for _ in range(rounds):
            w = (
                1.0 + charge * torch.sigmoid(-total / total.std().clamp(min=1e-9) * 8)
            ) / s  # what a coin is worth in each scenario
            gain = ((flat @ w)[row] - fee).masked_fill(~ok, -torch.inf)
            better = gain - gain[line, pick][:, None]
            best, to = better.max(1)
            order = best.argsort(descending=True)
            least = 1e-9 * (1 + abs(now))
            k, moved = take, False
            while k >= 2:
                some = order[:k]
                some = some[best[some] > least]
                if not len(some):
                    break
                new = pick.clone()
                new[some] = to[some]
                v = flat[row[line, new]].sum(0)
                if (got := score(v, new)) > now + least:
                    pick, total, now, moved = new, v, got, True
                    break
                k //= 2
            if not moved:  # single changes, priced exactly
                hope = better.masked_fill(~ok, -torch.inf).flatten()
                at = hope.topk(min(exact, len(hope))).indices
                at = at[torch.isfinite(hope[at])]
                i, j = at // (a + 1), at % (a + 1)
                v = total - flat[row[i, pick[i]]] + flat[row[i, j]]
                got = v.mean(1) + charge * v.clamp(max=0).mean(1) - fee[line, pick].sum() + fee[i, pick[i]] - fee[i, j]
                n = int(got.argmax())
                if float(got[n]) <= now + least:
                    break
                pick = pick.clone()
                pick[i[n]] = j[n]
                total = flat[row[line, pick]].sum(0)
                now = score(total, pick)
            take = max(2, min(take, 2 * k))
        return pick, now

    none = torch.full_like(alone, a)
    (p1, v1), (p2, v2) = climb(alone), climb(none)
    pick = p1 if v1 >= v2 else p2
    if max(v1, v2) <= 0:
        pick = none
    return torch.where(pick == a, -1, pick)


@torch.no_grad()
def levels(draws: Tensor, allowed: Tensor, charges=CHARGES, margin: float = 0.0, slot: Tensor | None = None) -> Tensor:
    """(levels, T) size per offer. Every level only keeps, shrinks or drops the orders of the one before. ``slot``: see ``options``."""
    out, room, o = [], allowed, options(draws, slot)
    for c in charges:
        pick = search(o, room, c, margin=margin)
        out.append(pick)
        size = torch.arange(allowed.shape[1], device=allowed.device)[None]
        room = allowed & (size <= pick[:, None])
    return torch.stack(out)
