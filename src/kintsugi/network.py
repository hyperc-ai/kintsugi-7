"""The network: mend the record, refit exactly, replay honestly, answer jointly.

    read      columns and terms of every offer become one vector: offers with a known outcome, offers without, and the task
    mend      for every known outcome a trust and a shift; for the request, how far to believe each basis function
    refit     an exact Bayesian regression of the mended outcomes on the basis functions, solved in closed form inside the network
    replay    the same regression for every point in time, from what was known then; its errors go back into the next round
    origins   where the request says which outcomes were observed and which are estimates, each kind has a weight and a shift of its own,
              and the replay is scored on the observed ones as well
    answer    for every size of every task offer: a centre, luck of its own, and the level that all offers share

Two streams run side by side. The first never sees an outcome and makes the basis functions; so the replay's forecasts for a
past offer cannot have read that offer's own result. The second reads outcomes and replay errors, and decides whom to believe.

An answer is  centre + level + level of the date + own luck, every part with a distribution of any shape. "One chance in ten
that everything falls" is a statement this can make; correlated normal shocks cannot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .encode import BINS, CONTRACT, DAYS, FEAT, REQ, STATS, TOP, WHERE
from .request import SOURCES

LEVELS = (0.01, 0.03, 0.07, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 0.93, 0.97, 0.99)
SCORES = tuple(float(torch.special.ndtri(torch.tensor(p, dtype=torch.float64))) for p in LEVELS)
MID = LEVELS.index(0.5)


@dataclass(frozen=True)
class Config:
    d: int = 192
    dc: int = 48
    slots: int = 8
    heads: int = 6
    rounds: int = 3
    latents: int = 24
    basis: int = 40
    common: int = 4  # factors that parts of a menu share beyond its level
    code: int = 8


class FF(nn.Module):
    def __init__(self, d: int, mult: int = 2):
        super().__init__()
        self.norm, self.up, self.down = nn.LayerNorm(d), nn.Linear(d, mult * d), nn.Linear(mult * d, d)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.down(F.gelu(self.up(self.norm(x))))


class Read(nn.Module):
    """x reads y; ``mask`` (B, Y) marks the entries of y that exist."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.nx, self.ny = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.out = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d)

    def forward(self, x: Tensor, y: Tensor, mask: Tensor | None) -> Tensor:
        b, n, d = x.shape
        q = self.q(self.nx(x)).view(b, n, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.ny(y)).view(b, y.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        m = None if mask is None else mask[:, None, None, :]
        got = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return x + self.out(got.transpose(1, 2).reshape(b, n, d))


def steps(z: Tensor, bins: int = 12) -> Tensor:
    """Piecewise-linear coding of a normal score: how much of each interval of [-3, 3] lies below it, plus the score."""
    edge = torch.linspace(-3, 3, bins + 1, device=z.device, dtype=z.dtype)
    part = ((z[..., None] - edge[:-1]) / (edge[1:] - edge[:-1])).clamp(0, 1)
    return torch.cat([part, z[..., None] / 3], -1)


class Cells(nn.Module):
    """The request's table: any number of nameless columns, read by what they have to do with this request."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.known = nn.Embedding(len(CONTRACT) + 1, c.dc)
        self.about = nn.Sequential(nn.Linear(STATS + c.code, 2 * c.dc), nn.GELU(), nn.Linear(2 * c.dc, c.dc))
        self.value, self.blank = nn.Linear(13, c.dc), nn.Parameter(torch.zeros(c.dc))
        self.gate, self.key = nn.Linear(c.dc, c.dc), nn.Linear(c.dc, c.slots)
        self.look, self.keep = nn.Linear(c.dc, c.slots), nn.Linear(c.dc, c.dc)
        self.out = nn.Linear(c.slots * c.dc, c.d)

    def forward(self, z: Tensor, miss: Tensor, stats: Tensor, columns: Tensor, code: Tensor) -> Tensor:
        p = z.shape[2]
        ident = torch.arange(p, device=z.device).clamp(max=len(CONTRACT))
        about = self.known(ident)[None] + self.about(torch.cat([stats, code], -1))  # (B, P, dc)
        cell = torch.where(miss[..., None], self.blank, self.value(steps(z)))
        cell = F.gelu(cell * (1 + self.gate(about))[:, None] + about[:, None])
        a = self.look(cell) + self.key(about)[:, None]  # (B, N, P, slots)
        a = a.float().masked_fill(~columns[:, None, :, None], -1e4).softmax(2).to(cell.dtype)
        return self.out(torch.einsum("bnps,bnpc->bnsc", a, self.keep(cell)).flatten(2))


class Round(nn.Module):
    """One pass of reading and mending."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        d, kinds = c.d, len(SOURCES) - 1
        self.evidence = nn.Sequential(nn.Linear(8 + kinds, d), nn.GELU(), nn.Linear(d, d))
        self.past = nn.Sequential(nn.Linear(15, d), nn.GELU(), nn.Linear(d, d))
        self.gather, self.think, self.ff_z = Read(d, c.heads), Read(d, c.heads), FF(d)
        self.told, self.near, self.ff_h = Read(d, c.heads), Read(d, c.heads), FF(d)
        self.day = nn.Linear(d, d)
        m = c.basis
        self.turn = nn.Linear(d, d)
        self.phi_h, self.phi_f, self.phi = nn.Linear(d, d), nn.Linear(FEAT, d), nn.Linear(d, m)
        self.norm = nn.LayerNorm(d)
        self.trust, self.shift, self.prior = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, m)
        self.grade = nn.Linear(
            d, 2 * kinds
        )  # per kind of origin: how much its outcomes count, and what they are off by


class Quiet(nn.Module):
    """Reads the whole request without a single outcome: who is on offer, who was recorded, how the task differs from the past."""

    def __init__(self, c: Config):
        super().__init__()
        self.latent = nn.Parameter(torch.randn(c.latents, c.d) * 0.02)
        self.gather, self.think, self.ff_z = Read(c.d, c.heads), Read(c.d, c.heads), FF(c.d)
        self.told, self.ff_h = Read(c.d, c.heads), FF(c.d)

    def forward(self, h: Tensor, mask: Tensor) -> Tensor:
        z = self.gather(self.latent.expand(len(h), -1, -1), h, mask)
        z = self.ff_z(self.think(z, z, None))
        return self.ff_h(self.told(h, z, None))


def solve(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Cholesky factor of ``a`` and the solution of a x = b, in single precision with a safe diagonal."""
    m = a.shape[-1]
    a = a + 1e-4 * torch.eye(m, device=a.device, dtype=a.dtype)
    chol = torch.linalg.cholesky_ex(a).L
    return chol, torch.cholesky_solve(b[..., None], chol)[..., 0]


@dataclass
class Fit:
    """What one refit says about every size of every offer the encoder sees."""

    mean: Tensor  # (B, N, R)
    sd: Tensor  # (B, N, R)
    alone: Tensor  # (B, K, R) error on a known outcome when its own offer is left out
    ahead: Tensor  # (B, K, R) error of the forecast made from what was known at the time
    trust: Tensor  # (B, K, 1) or (B, K, R), where the sizes of an offer are known in different ways
    shift: Tensor  # the same
    beta: Tensor  # (B, m)
    chol: Tensor  # (B, m, m)


class Network(nn.Module):
    def __init__(self, c: Config = Config()):
        super().__init__()
        self.c = c
        d = c.d
        self.cells = Cells(c)
        self.where = nn.Sequential(nn.Linear(WHERE + 10, d), nn.GELU(), nn.Linear(d, d))
        self.ladder = nn.Sequential(nn.Linear(FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.first, self.quiet = FF(d), Quiet(c)
        self.latent = nn.Parameter(torch.randn(c.latents, d) * 0.02)
        self.bin = nn.Parameter(torch.randn(BINS + 1, d) * 0.02)
        self.today = nn.Parameter(torch.randn(DAYS, d) * 0.02)
        self.req = nn.Sequential(nn.Linear(REQ, d), nn.GELU(), nn.Linear(d, d))
        self.rounds = nn.ModuleList(Round(c) for _ in range(c.rounds))
        self.log_prior = nn.Parameter(torch.full((c.basis,), math.log(3.0)))
        k = len(LEVELS)
        self.dec_h, self.dec_f = nn.Linear(d, 2 * d), nn.Linear(FEAT + 4, 2 * d)
        self.dec = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU()
        )
        self.dist, self.load = nn.Linear(2 * d, k + 2), nn.Linear(2 * d, c.common + 1)
        self.level_q = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, k))
        self.date_q = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, k))
        self.reach = nn.Linear(2 * d, 1)

    # ------------------------------------------------------------------------------------------------ the parts

    def basis(self, layer: Round, h0: Tensor, feat: Tensor, about: Tensor) -> Tensor:
        """(..., m) basis functions of offers at sizes ``feat`` (B, N, R, F). ``h0`` (B, N, d) has seen no outcome; ``about`` (B, d), the
        summary of the request, may turn the functions, but says the same to every offer."""
        v = layer.phi_h(layer.norm(h0)) * (1 + torch.tanh(layer.turn(about)))[:, None]
        v = F.gelu(v[:, :, None] + layer.phi_f(feat))
        return torch.tanh(layer.phi(v).float() / 2) * 4 / math.sqrt(self.c.basis)

    def refit(self, layer: Round, h: Tensor, h0: Tensor, x: dict, state: Tensor) -> Fit:
        k = x["K"]
        phi = self.basis(layer, h0, x["feat"], state)
        with torch.autocast(h.device.type, enabled=False):
            norm = layer.norm(h.float())
            phi = phi.float()
            phi_k = phi[:, :k]
            b, m = len(h), phi_k.shape[-1]
            start = x["feat"][..., 6].float()  # the tree forecast is the prior mean of the regression
            seen = x["seen_ok"]  # (B, K, R)
            trust = torch.exp(4 * torch.tanh(layer.trust(norm[:, :k])[..., 0].float() / 4))[..., None]
            shift = (3 * torch.tanh(layer.shift(norm[:, :k])[..., 0].float() / 3))[..., None]
            much, off = (4 * torch.tanh(layer.grade(layer.norm(state.float())).float() / 4)).chunk(2, -1)
            by = lambda v: (
                F.pad(v, (1, 0)).gather(1, x["origin"].flatten(1)).view_as(seen)
            )  # nothing for an outcome whose origin is not said
            trust, shift = trust * torch.exp(by(much)), shift + by(off)
            y = torch.where(seen, x["seen"] - start[:, :k] - shift, 0.0)
            w = (
                trust / seen.sum(-1).clamp(min=1)[..., None] * seen
            )  # sizes of one offer count as one observation together
            prior = torch.exp(self.log_prior + layer.prior(layer.norm(state.float())).float().clamp(-6, 6))
            wp = w[..., None] * phi_k  # (B, K, R, m)
            block = wp.flatten(0, 1).transpose(1, 2) @ phi_k.flatten(0, 1)  # what each offer adds
            slot = (x["bin"][:, :k].clamp(max=BINS - 1) + torch.arange(b, device=h.device)[:, None] * BINS).flatten()
            gram = block.new_zeros(b * BINS, m, m).index_add(0, slot, block).view(b, BINS, m, m)
            rhs = (
                block.new_zeros(b * BINS, m)
                .index_add(0, slot, (wp * y[..., None]).sum(2).flatten(0, 1))
                .view(b, BINS, m)
            )
            zero = gram.new_zeros(b, 1, m, m)
            gram = torch.cat([zero, gram.cumsum(1)], 1)  # what the first 0, 1, ... bins say
            rhs = torch.cat([zero[..., 0], rhs.cumsum(1)], 1)
            chol, beta = solve(gram + torch.diag_embed(prior)[:, None], rhs)
            mean = start + (phi @ beta[:, -1, None, :, None])[..., 0]
            root = torch.linalg.solve_triangular(chol[:, -1], phi.flatten(1, 2).transpose(1, 2), upper=False)
            var = root.square().sum(1).view(phi.shape[:3])
            # the error on an offer had it not been there, exactly: (1 - W^1/2 H W^1/2)^-1 on the weighted errors of its sizes
            mine = (
                root[:, :, : k * w.shape[2]].unflatten(2, (k, w.shape[2])) * w.clamp(min=0).add(1e-12).sqrt()[:, None]
            )  # (B, m, K, R)
            left = torch.eye(w.shape[2], device=h.device) * (1 + 1e-4) - torch.einsum("bmkr,bmks->bkrs", mine, mine)
            e = torch.where(seen, x["seen"] - mean[:, :k] - shift, 0.0)
            c = torch.linalg.cholesky_ex(left).L
            half = w.add(1e-12).sqrt()
            alone = torch.cholesky_solve((e * half)[..., None], c)[..., 0] / half
            alone = torch.where(seen, alone, 0.0).clamp(-3 * CAP, 3 * CAP)
            then = x["avail"].gather(1, x["bin"][:, :k])  # how many bins were known when this one was decided
            b_then = beta.gather(1, then[..., None].expand(-1, -1, m))
            ahead = torch.where(seen, x["seen"] - shift - start[:, :k] - (phi_k @ b_then[..., None])[..., 0], 0.0)
        return Fit(mean, (var + 1e-6).sqrt(), alone, ahead, trust, shift, beta[:, -1], chol[:, -1])

    def evidence(self, layer: Round, x: dict, fit: Fit | None) -> Tensor:
        """(B, K, d) what is known about each reported outcome so far."""
        k = x["K"]
        seen, ok = x["seen"], x["seen_ok"].float()
        start = x["feat"][:, :k, :, 6]
        if fit is None:
            z = torch.zeros_like(seen)
            parts = [seen, start, seen - start * ok, seen - start * ok, z, z, z, ok]
        else:
            parts = [
                seen,
                fit.mean[:, :k],
                fit.alone,
                fit.ahead,
                fit.sd[:, :k],
                torch.log(fit.trust).expand_as(seen) / 4,
                fit.shift.expand_as(seen),
                ok,
            ]
        e = torch.stack(parts, -1).float()
        e = layer.evidence(torch.cat([e, F.one_hot(x["origin"], len(SOURCES))[..., 1:].to(e)], -1))
        return (e * ok[..., None]).sum(2) / ok.sum(2).clamp(min=1)[..., None]

    def past(self, layer: Round, x: dict, fit: Fit | None) -> Tensor:
        """(B, BINS + 1, d) the errors of the replay by time bin."""
        k = x["K"]
        ok, seen = x["seen_ok"].float(), x["seen"]
        start = x["feat"][:, :k, :, 6]
        ahead = (seen - start) * ok if fit is None else fit.ahead
        alone = ahead if fit is None else fit.alone
        per = lambda v: (v * ok).sum(2) / ok.sum(2).clamp(min=1)
        hot = F.one_hot(x["bin"][:, :k], BINS + 1).float() * x["mask"][:, :k, None]
        n = hot.sum(1)
        avg = lambda v: torch.einsum("bkt,bk->bt", hot, v.float()) / n.clamp(min=1)
        a, l, y = per(ahead), per(alone), per(seen)
        when = avg(x["where"][:, :k, 0])
        ma, ml, my = avg(a), avg(l), avg(y)
        sa = ((avg(a.square()) - ma.square()).clamp(min=0) + 1e-4).sqrt()
        sl = ((avg(l.square()) - ml.square()).clamp(min=0) + 1e-4).sqrt()
        have = (n > 0).float()
        pos = avg((y > 0).float())
        honest = avg(x["feat"][:, :k, 0, 11])  # share of the bin whose tree forecasts were made from the past alone
        told = [
            ma,
            ml,
            my,
            sa,
            sl,
            ma / (sa / n.clamp(min=1).sqrt() + 0.1) / 5,
            torch.log1p(n) / 5,
            when,
            have,
            pos,
            honest,
        ]
        # the same errors on observed outcomes alone: the only ones that say how good a forecast was
        sure = ((x["origin"] == 1) | (x["origin"] == 2)).float() * ok
        m = hot * (sure.sum(2) > 0)[..., None]
        count = m.sum(1)
        mean = lambda v: (
            torch.einsum("bkt,bk->bt", m, ((v * sure).sum(2) / sure.sum(2).clamp(min=1)).float()) / count.clamp(min=1)
        )
        m1 = mean(ahead)
        s1 = ((mean(ahead.square()) - m1.square()).clamp(min=0) + 1e-4).sqrt() * (count > 0)
        told += [m1, m1 * count / (count + 5), s1, torch.log1p(count) / 5]
        return layer.past(torch.stack(told, -1))

    # ------------------------------------------------------------------------------------------------ the whole

    def encode(self, x: dict) -> tuple[Tensor, Tensor, Tensor, Fit]:
        k, u = x["K"], x["U"]
        t = x["where"][..., :1]
        waves = torch.cat([f(t * math.pi * 2**j) for j in range(5) for f in (torch.sin, torch.cos)], -1)
        code = x["code"]
        ex = x["exists"].float()
        lad = self.ladder(x["feat"])
        lad = (lad * ex[..., None]).sum(2) / ex.sum(2).clamp(min=1)[..., None]
        h = self.first(
            self.cells(x["z"], x["miss"], x["stats"], x["columns"], code)
            + self.where(torch.cat([x["where"], waves], -1))
            + lad
        )
        mask = x["mask"]
        h0 = h = self.quiet(h, mask)
        b = len(h)
        req = self.req(x["req"])
        state = torch.cat(
            [
                req[:, None],
                self.latent.expand(b, -1, -1) + req[:, None],
                self.bin.expand(b, -1, -1),
                self.today.expand(b, -1, -1),
            ],
            1,
        )
        s1 = 1 + self.c.latents
        fit = None
        last = torch.arange(h.shape[1], device=h.device) >= k + u
        for layer in self.rounds:
            e = self.evidence(layer, x, fit)
            hk = h[:, :k] + e
            full = torch.cat([hk, h[:, k:]], 1)
            old = self.past(layer, x, fit)
            state = torch.cat([state[:, :s1], state[:, s1 : s1 + BINS + 1] + old, state[:, s1 + BINS + 1 :]], 1)
            state = layer.gather(state, full, mask)
            state = layer.ff_z(layer.think(state, state, None))
            h = layer.told(full, state, None)
            h = layer.near(h, hk, x["mask"][:, :k])
            days = layer.day(state[:, s1 + BINS + 1 :])  # what is said about a task date reaches exactly its offers
            h = h + torch.where(
                last[None, :, None],
                days.gather(1, x["day"].clamp(max=DAYS - 1)[..., None].expand(-1, -1, days.shape[-1])),
                0.0,
            )
            h = layer.ff_h(h)
            fit = self.refit(layer, h, h0, x, state[:, 0])
        return h, h0, state, fit

    def answer(self, h: Tensor, h0: Tensor, feat: Tensor, side: Tensor, state: Tensor, fit: Fit) -> dict:
        """What sizes ``feat`` (B, N, A, F) of offers ``h`` would earn, before anything they share: ``centre`` (B, N, A), ``own`` (B, N, A,
        levels) luck around it, ``load`` (B, N, A, common + 1) factors in that luck, ``with_level`` (B, N, A) how far a level moves
        the option: when demand falls the last units of a large order are lost while a small one still sells."""
        start = feat[..., 6].float()
        phi = self.basis(self.rounds[-1], h0, feat, state[:, 0])
        with torch.autocast(h.device.type, enabled=False):
            phi = phi.float()
            mean = start + (phi @ fit.beta[:, None, :, None])[..., 0]
            root = torch.linalg.solve_triangular(fit.chol, phi.flatten(1, 2).transpose(1, 2), upper=False)
            sd = (root.square().sum(1).view(phi.shape[:3]) + 1e-6).sqrt()
        extra = torch.stack([mean, sd, start - mean, torch.sinh(mean.clamp(-4, 4)) / 10], -1).to(feat.dtype)
        v = self.dec(self.dec_h(h)[:, :, None] + self.dec_f(torch.cat([feat, extra], -1)))
        out, load = self.dist(v).float(), self.load(v).float()
        load = load / load.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        alone = load[..., -1:].abs().clamp(min=0.3)
        shared = load[..., :-1] * (
            (1 - alone.square() + 1e-6) / load[..., :-1].square().sum(-1, keepdim=True).clamp(min=1e-6)
        ).sqrt().clamp(max=1)
        alone = (1 - shared.square().sum(-1, keepdim=True)).clamp(min=0.09).sqrt()
        far = torch.tanh(self.reach(v)[..., 0].float() / 1.5) * 1.5
        with_level = torch.where(
            side[..., None] < 0, far, torch.exp(far)
        )  # a sale first may gain when the market falls
        return dict(
            centre=mean * (1 + out[..., 0]) + out[..., 1],
            own=fan(out[..., 2:]),
            load=torch.cat([shared, alone], -1),
            with_level=with_level,
        )

    def levels(self, state: Tensor) -> tuple[Tensor, Tensor]:
        """(B, levels) of the level of the whole menu, (B, DAYS, levels) of what a date adds to it."""
        s1 = 1 + self.c.latents
        return fan(self.level_q(state[:, 0]).float()), fan(self.date_q(state[:, s1 + BINS + 1 :]).float())

    def forward(self, x: dict, slices: int = 0) -> dict:
        """``slices`` > 0: the answers for the menu's sizes come as an iterator over that many sizes at a time (see ``sliced``)."""
        past = x["K"] + x["U"]
        h, h0, state, fit = self.encode(x)
        level, date = self.levels(state)
        h, h0 = h[:, past:], h0[:, past:]
        ask = (
            self.sliced(h, h0, x, state, fit, slices)
            if slices
            else self.answer(h, h0, x["ask_feat"], x["where"][:, past:, 3], state, fit)
        )
        return dict(ask=ask, level=level, date=date)

    def sliced(self, h: Tensor, h0: Tensor, x: dict, state: Tensor, fit: Fit, width: int):
        """For a batch of one: (first size, offers that have it, their answer) for ``width`` sizes at a time. Nothing in ``answer`` looks from one size to another."""
        there, feat, side = x["ask_exists"], x["ask_feat"], x["where"][:, x["K"] + x["U"] :, 3]
        for lo in range(0, there.shape[2], width):
            who = there[0, :, lo : lo + width].any(1).nonzero().flatten()
            if len(who):
                yield (
                    lo,
                    who,
                    self.answer(h[:, who], h0[:, who], feat[:, who, lo : lo + width], side[:, who], state, fit),
                )


# ------------------------------------------------------------------------------------------------ distributions


def fan(v: Tensor) -> Tensor:
    """(..., levels) rising values from a middle and the logs of the gaps around it."""
    gap = F.softplus(v[..., 1:]) + 1e-3
    low, high = gap[..., :MID].flip(-1).cumsum(-1).flip(-1), gap[..., MID:].cumsum(-1)
    mid = v[..., :1]
    return torch.cat([mid - low, mid, mid + high], -1)


def _scores(like: Tensor) -> Tensor:
    return torch.tensor(SCORES, dtype=like.dtype, device=like.device)


CAP = math.asinh(TOP)


def at_score(q: Tensor, s: Tensor) -> Tensor:
    """Value of the quantile function ``q`` (..., levels) at normal scores ``s`` (..., n); straight lines go on beyond the ends."""
    z = _scores(q)
    i = torch.searchsorted(z, s.detach().contiguous()).clamp(1, len(z) - 1)
    z0, z1 = z[i - 1], z[i]
    q0, q1 = q.gather(-1, i - 1), q.gather(-1, i)
    return (q0 + (s - z0) / (z1 - z0) * (q1 - q0)).clamp(-CAP, CAP)


def scenarios(
    a: dict,
    level: Tensor,
    date: Tensor,
    day: Tensor,
    many: Tensor,
    count: int,
    *,
    gen: torch.Generator | None = None,
    luck: dict | None = None,
) -> Tensor:
    """(B, S, N, A) joint draws in model units. The sizes of one offer share its own luck. ``luck`` gives the shocks from outside."""
    b, n, _ = a["centre"].shape
    q = a["own"]
    c = a["load"].shape[-1] - 1
    rn = lambda *s: torch.randn(*s, device=q.device, dtype=q.dtype, generator=gen)
    w = luck or dict(level=rn(b, count), date=rn(b, count, DAYS), common=rn(b, count, c), own=rn(b, count, n))
    lv = at_score(level, w["level"])  # (B, S)
    dv = at_score(date, w["date"].transpose(1, 2)).transpose(1, 2) * many[:, None, None]  # (B, S, DAYS)
    dv = dv.gather(2, day.clamp(max=DAYS - 1)[:, None].expand(-1, count, -1))  # (B, S, N)
    z = (
        torch.einsum("bnak,bsk->bsna", a["load"][..., :-1], w["common"])
        + a["load"][..., -1][:, None] * w["own"][..., None]
    )
    v = at_score(q, z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    return (a["centre"][:, None] + (lv[:, :, None] + dv)[..., None] * a["with_level"][:, None] + v).clamp(-CAP, CAP)
