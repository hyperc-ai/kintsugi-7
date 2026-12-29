"""One request through the networks: joint scenarios of what every size of every offer on the menu would earn.

A menu may be far wider than anything seen in training. It is read in pieces of the trained size, each beside the same history; the pieces
share the common shocks, so the scenarios of the whole menu still belong together.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from . import batch, orders
from .encode import DAYS, NEVER, TASK, Sheet
from .network import Network, scenarios

PIECE = 160  # offers of the menu that a network reads at a time
DENSE = 100_000  # offers times sizes; a larger menu is answered ``SLICE`` sizes at a time and kept without its holes
SLICE = 128
RARE = 0.03  # "hardly ever reported": this much more rarely than offers like this one were reported at their usual size


@dataclass
class Answer:
    draws: Tensor  # (S, T, A) money; (S, M) where ``slot`` says which column is which option
    exists: Tensor  # (T, A) sizes that may be ordered
    row: Tensor  # (T, A) row of the request, -1 = none
    slot: Tensor | None = None  # (T, A) column of ``draws``, -1 = no such size

    def mean(self) -> Tensor:
        """(T, A) expected money."""
        m = self.draws.mean(0)
        return m if self.slot is None else torch.where(self.slot >= 0, m[self.slot.clamp(min=0)], 0.0)

    def orders(self, charges: Sequence[float] = orders.CHARGES) -> Tensor:
        """(charges, T) size index per offer, -1 = no order. The search is many small steps, so it always runs on the processor."""
        return orders.levels(
            self.draws.cpu(), self.exists.cpu(), charges, slot=None if self.slot is None else self.slot.cpu()
        )

    def drawn(self, pick: Tensor) -> Tensor:
        """(S, T) what the chosen sizes (T,) earn in every scenario."""
        line, at = torch.arange(len(pick)), pick.clamp(min=0)
        draws = self.draws.cpu()
        got = draws[:, line, at] if self.slot is None else draws[:, self.slot.cpu()[line, at]]
        return torch.where(pick >= 0, got, 0.0)


def pieces(s: Sheet, seed: int, limit: int = PIECE) -> tuple[list[dict], list[Tensor]]:
    """The sheet cut into packed sheets of at most ``limit`` offers of the menu each, and which offers each one holds."""
    p = batch.pack(s)
    past = int((s.kind != TASK).sum())
    t = len(s.kind) - past
    n = max(1, -(-t // limit))
    order = torch.randperm(t, generator=torch.Generator().manual_seed(seed)) if n > 1 else torch.arange(t)
    parts = [order[i::n].sort().values for i in range(n)]
    out = []
    for part in parts:
        at = torch.cat([torch.arange(past), past + part])
        d = dict(p)
        for k in ("kind", "z", "where", "bin", "day", "weight", "exists", "feat", "seen", "origin"):
            d[k] = p[k][at]
        for k in ("ask_exists", "ask_feat", "ask_capital"):
            d[k] = p[k][part]
        out.append(d)
    return out, parts


def allowed(s: Sheet, rare: float = RARE) -> Tensor:
    """(T, A) sizes that may be ordered; ``rare`` = 0 allows every size on offer. A size that no past offer lists is not judged."""
    least = 2 * math.log(rare) / -math.log(NEVER) if rare > 0 else -torch.inf  # the scale of the feature in ``encode``
    return s.ask_exists & (s.ask_feat[..., 14] >= least)


@torch.no_grad()
def answer(
    s: Sheet, networks: Sequence[Network], *, draws: int = 400, seed: int = 0, together: int = 8, rare: float = RARE
) -> Answer:
    device = next(networks[0].parameters()).device
    parts, where = pieces(s, seed)
    t, a = s.ask_exists.shape
    each, wide, slot = max(1, draws // len(networks)), t * a > DENSE, None
    if wide:
        slot, together = torch.full((t, a), -1, device=device), 1
        slot[s.ask_exists.to(device)] = torch.arange(int(s.ask_exists.sum()), device=device)
    out = torch.zeros(each * len(networks), *((int(s.ask_exists.sum()),) if wide else (t, a)), device=device)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    half = torch.autocast(device.type, torch.float16, enabled=device.type == "cuda")
    many = float((s.day[s.kind == TASK] > 0).any())
    capital = s.ask_capital.float().to(device)
    # every shock is a shuffled set of evenly spaced normal quantiles: 400 of them place an expected loss as well as 1,600 independent draws do
    even = torch.special.ndtri((torch.arange(each, dtype=torch.float64) + 0.5) / each).float().to(device)

    def shocks(n: int, *k: int) -> Tensor:
        return even[torch.rand(1, n, *k, device=device, generator=gen).argsort(1)]

    for i, net in enumerate(networks):
        luck = dict(
            level=shocks(each), date=shocks(each, DAYS), common=shocks(each, net.c.common)
        )  # the whole menu lives through the same ones
        own = shocks(each, t)
        mine = slice(i * each, (i + 1) * each)
        for j in range(0, len(parts), together):
            x = batch.collate(parts[j : j + together], seed=seed)
            x["many"][:] = many
            x = batch.to(x, device)
            x["code"] = x["code"][:1].expand_as(x["code"])  # the same request, the same names for its columns
            with half:
                o = net(x, slices=SLICE if wide else 0)
            day = x["day"][:, x["K"] + x["U"] :]
            if wide:
                at = where[j].to(device)
                while True:
                    with half:
                        if (got := next(o["ask"], None)) is None:
                            break
                    lo, who, one = got
                    of = at[who]
                    g = scenarios(
                        one, o["level"], o["date"], day[:, who], x["many"], each, luck=luck | dict(own=own[:, :, of])
                    )[0]
                    to = slot[of, lo : lo + g.shape[2]]
                    out[mine, to[to >= 0]] = (torch.sinh(g) * s.scale * capital[of, lo : lo + g.shape[2]][None])[
                        :, to >= 0
                    ]
                continue
            for b, at in enumerate(where[j : j + together]):
                at, n = at.to(device), len(at)
                one = {k: v[b : b + 1, :n] for k, v in o["ask"].items()}
                level, date = o["level"][b : b + 1], o["date"][b : b + 1]
                g = scenarios(
                    one,
                    level,
                    date,
                    day[b : b + 1, :n],
                    x["many"][b : b + 1],
                    each,
                    luck=luck | dict(own=own[:, :, at]),
                )[0]
                w = g.shape[2]
                out[mine, at, :w] = torch.sinh(g) * s.scale * capital[at, :w][None]
    return Answer(out, allowed(s, rare).to(device), s.ask_row.to(device), slot)
