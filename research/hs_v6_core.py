"""Shoulder picker v6 (research; locked hs_v6_meta.json). Price-only pivots, causal RS.
LS = most prominent (deepest independent pullback) swing on the rising leg (as v3).
RS = highest bar of the rebound segment after the first post-head pullback low (open interval).
Spans/amplitudes measured leg-to-leg (三栋 2026-11-14 LINK annotation).

2026-12-05 MYX dual-HS candidate (t450u):
- RightWalker: if a provisional RS is still inside the head spike complex
  ((R-H) <= MIN_SEP) and price then pulls back k*u from that RS, clear it and
  keep walking outward for an independent rebound RS.
- local_leg_ok: alternate left-shoulder rising-leg check (local ls_start), so a
  nearer independent LS is not dropped solely because a taller earlier peak
  sits on the global leg into H.

2026-12-05 head-pullback / RS selection candidate (t452u / 统筹交办):
- On first deep-enough rebound, if the trigger bar also makes a new low (low[t] < m),
  do NOT lock rt0/RS; extend m,mp and keep walking (head pullback continuation).
- After a clean lock, rebound segment for RS is the open interval (rt0, break),
  excluding the rt0 bar high. Deeper lows after a clean lock do NOT clear RS
  (protects OKX AAVE 1H RS @ 14:00). MIN_SEP outward seek retained.
"""
from __future__ import annotations
import numpy as np
import hs_shoulder_v3_core as V

K = 1.5
MAX_RS_TO_BREAK = 24


def ls_start(high, low, L, A, thr):
    """Walk left from LS tracking the min low; stop at the first bar whose high is >=
    min + max(thr, 0.5*(high[L]-min)) (a counter-rally of half the LS rally). Bounded by A."""
    m = low[L]; mp = L
    for i in range(L - 1, max(A, 0) - 1, -1):
        if low[i] < m:
            m, mp = low[i], i
        elif high[i] - m >= max(thr, 0.5 * (high[L] - m)):
            break
    return mp


def local_leg_ok(high, low, L, u, k=K) -> bool:
    """L sits on its own rising micro-leg (independent of the global leg origin into H).

    Uses ls_start bounded by MAX_SIDE before L: rise L-p0 >= k*u and no high >= L in (p0, L).
    """
    if L is None or L < 1:
        return False
    thr = k * u
    if not (np.isfinite(thr) and thr > 0):
        return False
    A_bound = max(0, int(L) - int(V.MAX_SIDE))
    p0 = int(ls_start(high, low, int(L), A_bound, thr))
    if not (p0 < L):
        return False
    if L > p0 + 1 and float(high[p0 + 1:L].max()) >= float(high[L]):
        return False
    return float(high[L] - low[p0]) >= thr


def pick_ls(high, low, sw, nge, H, u, k=K):
    A = V.leg_origin(high, low, H)
    best = None
    for p in range(max(V.SW_LEFT, A + 1), H - V.MIN_SEP + 1):
        if not sw[p] or high[p] >= high[H]:
            continue
        e = min(int(nge[p]), H)
        d = float(high[p] - low[p:e + 1].min())
        if d < k * u:
            continue
        if not V.cobbled_ok(high, low, p, H, u, k):
            continue
        if best is None or d > best[1] + 1e-15 or (abs(d - best[1]) <= 1e-15 and p > best[0]):
            best = (p, d)
    if best is None:
        return None
    L = best[0]
    return dict(L=L, A=A, p0=ls_start(high, low, L, A, k * u), lt=L + int(np.argmin(low[L:H + 1])))


class RightWalker:
    """Feed bars t = H+1, H+2, ...; rs() before update(t) gives the RS using bars < t only.

    2026-12-05: a provisional RS with (R-H) <= MIN_SEP is treated as still inside the
    head spike complex. After a k*u pullback from that provisional RS high, clear and
    continue walking for an outward independent rebound. Once (R-H) >= MIN_SEP, the
    normal post-RS decline toward neck break must NOT reset RS.

    2026-12-05 head-pullback continuation: when the first deep-enough rebound bar also
    prints a new low (low[t] < m), treat the head pullback as unfinished — do not lock
    rt0/RS; set m,mp to that bar and keep walking. Only a clean rebound (low[t] >= m)
    locks. After lock, higher highs update RS (open interval after rt0). Deeper lows
    after a clean lock never clear RS by themselves.
    """
    def __init__(self, high, low, H, u, k=K):
        self.h, self.l, self.H, self.thr = high, low, H, k * u
        self.m = np.inf; self.mp = None; self.rt0 = None; self.RS = None

    def rs(self):
        return self.RS

    def update(self, t):
        h, l = self.h, self.l
        if self.rt0 is None:
            # rebound is measured from the min of EARLIER bars only (a bar cannot be its own trough)
            if self.mp is not None and h[t] - self.m >= self.thr and h[self.H] - self.m >= self.thr:
                if l[t] < self.m:
                    # Head pullback not finished: trigger bar also makes a new low → extend, do not lock.
                    self.m, self.mp = l[t], t
                else:
                    self.rt0 = self.mp; self.RS = t
            elif l[t] < self.m:
                self.m, self.mp = l[t], t
        elif h[t] >= h[self.RS]:
            self.RS = t
        elif (self.RS - self.H) <= V.MIN_SEP and (h[self.RS] - l[t] >= self.thr):
            # Still inside head spike complex: drop provisional RS, seek outer independent rebound.
            self.rt0 = None
            self.RS = None
            self.m = float(l[t])
            self.mp = t

    def release_locked_rs(self, t):
        """Drop a locked RS after a neckline break + reclaim so a new independent RS can form.

        Same-RS re-crosses stay locked until this release. Does not change the
        clean-lock rule that deeper lows alone never clear RS.
        """
        self.rt0 = None
        self.RS = None
        self.m = float(self.l[t])
        self.mp = int(t)


def props(high, low, P, H, RS, t):
    L, p0, lt = P["L"], P["p0"], P["lt"]
    rt = H + int(np.argmin(low[H:RS + 1]))
    spL, spH, spR = max(1, lt - p0), max(1, rt - lt), max(1, t - rt)
    aL = (2 * high[L] - low[p0] - low[lt]) / 2
    aH = (2 * high[H] - low[lt] - low[rt]) / 2
    aR = (2 * high[RS] - low[rt] - low[t]) / 2
    return dict(rt=rt, span_L=spL, span_H=spH, span_R=spR, tL=spL / spH, tR=spR / spH,
                aL=aL / aH if aH > 0 else np.nan, aR=aR / aH if aH > 0 else np.nan)


def prop_ok(m):
    return (0.25 <= m["tL"] <= 1.5 and 0.25 <= m["tR"] <= 1.5 and 0.30 <= m["aL"] <= 1.0 and 0.30 <= m["aR"] <= 1.0)
