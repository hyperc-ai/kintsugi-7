"""Encoded requests in batches.

Cells are held as bytes and the rest in half precision, as the network saw them in training. A batch is padded block by block
(known | dark | task), so the network runs one dense graph without a data-dependent index.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .encode import DARK, KNOWN, RUNGS, TASK, Sheet

HALF = ("stats", "where", "weight", "feat", "seen", "ask_feat")
BLANK = -128


def pack(s: Sheet) -> dict:
    d = {k: getattr(s, k).half() for k in HALF}
    z = torch.round(s.z.clamp(-6, 6) * 20).to(torch.int8)
    d["z"] = torch.where(s.miss, torch.full_like(z, BLANK), z)
    d |= dict(
        kind=s.kind.to(torch.uint8),
        bin=s.bin.to(torch.uint8),
        day=s.day.to(torch.int16),
        exists=s.exists,
        ask_exists=s.ask_exists,
        ask_capital=s.ask_capital,
        avail=s.avail.to(torch.uint8),
        req=s.req,
        origin=s.origin,
        scale=s.scale,
    )
    return d


def collate(sheets: list[dict], seed: int = 0, code: int = 8) -> dict:
    """Packed sheets as one padded batch in single precision."""
    b = len(sheets)
    kinds = [p["kind"] for p in sheets]
    ks, us, ts = ([int((k == v).sum()) for k in kinds] for v in (KNOWN, DARK, TASK))
    K, U, T = max(ks), max(max(us), 1), max(ts)
    N, P = K + U + T, max(p["z"].shape[1] for p in sheets)
    A = max(p["ask_exists"].shape[1] for p in sheets)
    f = torch.float32
    x = dict(
        z=torch.zeros(b, N, P),
        miss=torch.ones(b, N, P, dtype=torch.bool),
        columns=torch.zeros(b, P, dtype=torch.bool),
        mask=torch.zeros(b, N, dtype=torch.bool),
        bin=torch.full((b, N), 16, dtype=torch.long),
        day=torch.zeros(b, N, dtype=torch.long),
        exists=torch.zeros(b, N, RUNGS, dtype=torch.bool),
        ask_exists=torch.zeros(b, T, A, dtype=torch.bool),
        ask_capital=torch.zeros(b, T, A, dtype=torch.float64),
        seen=torch.full((b, K, RUNGS), float("nan")),
        origin=torch.zeros(b, K, RUNGS, dtype=torch.long),
    )
    for k in ("stats", "where", "feat", "ask_feat"):
        v = sheets[0][k]
        x[k] = torch.zeros(
            b,
            *((P,) if k == "stats" else (T, A) if k == "ask_feat" else (N, RUNGS) if k == "feat" else (N,)),
            v.shape[-1],
        )
    for i, p in enumerate(sheets):
        k, u, t = ks[i], us[i], ts[i]
        c = p["z"].shape[1]
        a = p["ask_exists"].shape[1]
        x["columns"][i, :c] = True
        x["stats"][i, :c] = p["stats"].to(f)
        gone = p["z"] == BLANK
        z = torch.where(gone, torch.zeros((), dtype=torch.int8), p["z"]).to(f) / 20
        for to, frm, n in ((0, 0, k), (K, k, u), (K + U, k + u, t)):
            to_, frm_ = slice(to, to + n), slice(frm, frm + n)
            x["z"][i, to_, :c], x["miss"][i, to_, :c] = z[frm_], gone[frm_]
            x["mask"][i, to_] = True
            for name in ("where", "feat"):
                x[name][i, to_] = p[name][frm_].to(f)
            x["bin"][i, to_], x["day"][i, to_], x["exists"][i, to_] = (
                p["bin"][frm_].long(),
                p["day"][frm_].long(),
                p["exists"][frm_],
            )
        x["seen"][i, :k], x["origin"][i, :k] = p["seen"][:k].to(f), p["origin"][:k].long()
        x["ask_exists"][i, :t, :a], x["ask_feat"][i, :t, :a] = p["ask_exists"], p["ask_feat"].to(f)
        x["ask_capital"][i, :t, :a] = p["ask_capital"]
    x["seen_ok"] = torch.isfinite(x["seen"])
    x["seen"] = torch.nan_to_num(x["seen"])
    x["avail"] = torch.stack([p["avail"].long() for p in sheets])
    x["req"] = torch.stack([p["req"] for p in sheets])
    x["scale"] = torch.tensor([p["scale"] for p in sheets], dtype=torch.float64)
    x["code"] = torch.randn(b, P, code, generator=torch.Generator().manual_seed(seed))
    x["many"] = torch.tensor([float(p.get("many", bool((p["day"][p["kind"] == TASK] > 0).any()))) for p in sheets])
    x["K"], x["U"], x["T"] = K, U, T
    return x


def to(x: dict, device, non_blocking: bool = True) -> dict:
    return {k: v.to(device, non_blocking=non_blocking) if isinstance(v, Tensor) else v for k, v in x.items()}
