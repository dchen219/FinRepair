"""A filing's own accounting identities as an exact linear system on symbols (concept, context, unit).

An identity pack is {"contexts": {context id: canonical context}, "zeros": [symbol], "rows": [[[symbol, weight], ...]]}: each row is a signed sum of facts
that is zero in the filing (a calculation link that holds exactly, or a complete sum of members).  A canonical context is "<period>|<dimensions>", with
period "@end" for an instant and "start~end" for a duration.

The builder that derives packs from XBRL packages is not part of this repository; examples/synthetic_tasks.json holds a synthetic pack.
"""
from __future__ import annotations

from fractions import Fraction


def period(ctx: str) -> str:
    return ctx.split("|", 1)[0]


def with_period(ctx: str, per: str) -> str:
    return per + "|" + ctx.split("|", 1)[1]


class System:
    """Span of the identities.  reduce(v) is zero exactly when v follows from them."""

    def __init__(self, pack: dict):
        self.ctx = pack["contexts"]
        self.zero = {tuple(v) for v in pack["zeros"]}
        self.basis: dict[tuple, dict] = {}
        for r in pack["rows"]:
            v = self.reduce({tuple(x): Fraction(w) for x, w in r})
            if v:
                piv = max(v)
                self.basis[piv] = {k: w / v[piv] for k, w in v.items()}

    def reduce(self, v: dict) -> dict:
        v = {k: w for k, w in v.items() if w and k not in self.zero}
        out = {}
        while v:
            k = max(v)                                                                        # rows only hold symbols below their pivot, so each step removes the largest one for good
            w = v.pop(k)
            b = self.basis.get(k)
            if b is None:
                out[k] = w
                continue
            for x, y in b.items():
                if x != k:
                    s = v.get(x, 0) - w * y
                    if s:
                        v[x] = s
                    else:
                        v.pop(x, None)
        return out

    def var(self, rec: dict) -> tuple:
        return rec["concept"].split(":")[-1], self.ctx.get(rec["context"], "?" + rec["context"] + "|"), rec["unit"]


def combine(parts: list[tuple[Fraction, dict]]) -> dict:
    out: dict = {}
    for a, v in parts:
        for k, w in v.items():
            s = out.get(k, 0) + a * w
            if s:
                out[k] = s
            else:
                out.pop(k, None)
    return out
