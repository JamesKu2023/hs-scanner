"""Inverse head-and-shoulders (IHS) long picker — mirror of short hs_v6_core.

Strategy (README): price-negate (fh, fl) = (-low, -high), then reuse short
hs_v6_core / hs_shoulder_v3_core walkers and filters. Endpoints map 1:1; formulas
for stop/TP/break live in scan_ihs_long / ihs_same_hr_ls (not here).

2026-12-08 T-33 candidate only. Does not touch production short path.
Does not place orders. Tests passing ≠ profit validation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import hs_shoulder_v3_core as V  # noqa: E402
import hs_v6_core as C6  # noqa: E402

K = C6.K
MAX_RS_TO_BREAK = C6.MAX_RS_TO_BREAK


def flip_hl(high, low):
    """Map original OHLC highs/lows to short-walker space: peaks↔troughs."""
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    return -low, -high


def unflip_price(x):
    return -float(x)


def ls_start(high, low, L, A, thr):
    """IHS left-shoulder start: mirror of short ls_start via flip."""
    fh, fl = flip_hl(high, low)
    return C6.ls_start(fh, fl, L, A, thr)


def local_leg_ok(high, low, L, u, k=K) -> bool:
    fh, fl = flip_hl(high, low)
    return C6.local_leg_ok(fh, fl, L, u, k)


def pick_ls(high, low, sw_low, nle, H, u, k=K):
    """Pick most prominent left shoulder (deepest independent rebound) on the
    falling leg into the IHS head. sw_low / nle are swing-low mask and next-lower
    index on the *original* series (equivalent to swing_high / next_greater on flip).
    """
    fh, fl = flip_hl(high, low)
    # On flip, swing highs == original swing lows.
    return C6.pick_ls(fh, fl, sw_low, nle, H, u, k)


class RightWalker:
    """IHS right-shoulder walker: mirror of short RightWalker via flip.

    Tracks the post-head rebound high M on the original series (= min low on flip).
    First deep-enough pullback that also prints a new high → head bounce not finished;
    do not lock. Clean lock → RS = lowest of the open interval after rt0. MIN_SEP
    outward seek retained. Clean lock is not cleared solely by a later lower low.
    """

    def __init__(self, high, low, H, u, k=K):
        fh, fl = flip_hl(high, low)
        self._w = C6.RightWalker(fh, fl, H, u, k)
        self.high, self.low, self.H = high, low, H

    def rs(self):
        return self._w.rs()

    @property
    def RS(self):
        return self._w.RS

    @property
    def rt0(self):
        return self._w.rt0

    @property
    def m(self):
        # flip min-low ↔ original max-high being tracked
        m = self._w.m
        if m is None or not np.isfinite(m):
            return m
        return -float(m)

    @property
    def mp(self):
        return self._w.mp

    def update(self, t):
        self._w.update(t)

    def release_locked_rs(self, t):
        """Mirror of short RightWalker.release_locked_rs after neck reclaim."""
        self._w.release_locked_rs(t)


def props(high, low, P, H, RS, t):
    fh, fl = flip_hl(high, low)
    return C6.props(fh, fl, P, H, RS, t)


def prop_ok(m):
    return C6.prop_ok(m)


def swing_lows(low: np.ndarray) -> np.ndarray:
    """Confirmed swing lows on the original series (= swing highs on flip)."""
    return V.swing_highs((-np.asarray(low, dtype=float)))


def next_lower(low: np.ndarray) -> np.ndarray:
    """First later bar with a strictly lower low (mirror of next_greater on highs)."""
    low = np.asarray(low, dtype=float)
    n = len(low)
    out = np.full(n, n - 1, dtype=int)
    st: list[int] = []
    for i in range(n):
        while st and low[i] < low[st[-1]]:
            out[st.pop()] = i
        st.append(i)
    return out


def leg_origin_ihs(high, low, H):
    """Start of the falling leg into the IHS head (mirror of V.leg_origin)."""
    fh, fl = flip_hl(high, low)
    return V.leg_origin(fh, fl, H)
