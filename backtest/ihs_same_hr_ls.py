"""IHS long structure packing — mirror of same_hr_ls for short.

Official long formulas (T-33):
  stop = low[R] - STOP_ATR * ATR14_SMA(break bar)
  t1   = nk + hgt
  RR   = (t1 - brk) / (brk - stop); RR_MIN = 1.0 inclusive
  suggested risk 0.5% (scanner label only; this module does not size)
S2 notify hard gate stays False (see ihs_notify_gate).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np

_HERE = Path(__file__).resolve().parent
_RS = _HERE.parent / "research"
for _p in (_HERE, _RS):
    s = str(_p)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)

import hs_shoulder_v3_core as V  # noqa: E402
import ihs_v6_core as I6  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402  # lock-step constants from short baseline copy

FIELD_PREFIX = "ihs_same_hr_ls_"
RR_MIN = SHLS.RR_MIN  # 1.0
STOP_ATR = SHLS.STOP_ATR  # 0.5
SHOULDER_HEIGHT_BAL_MAX = 0.65
HEAD_EXCESS_MIN = 0.2
MIN_SPAN = 12
MAX_SPAN = 80
MIN_PEAK_GAP = 3  # mirror of MIN_TROUGH_GAP


def neck_at(x1, y1, x2, y2, x: float) -> float:
    x1, x2 = float(x1), float(x2)
    if x2 == x1:
        return float(y1)
    return float(y1 + (y2 - y1) * (float(x) - x1) / (x2 - x1))


def ihs_break_level(lt, y1, rt, y2, t, atr_t=None) -> tuple[float, float]:
    """(sloped IHS neck at t, break level). Break = close above neck itself (no band)."""
    nk = float(neck_at(lt, y1, rt, y2, t))
    return nk, nk


def geo_ihs(high, low, L, H, R):
    """IHS price geometry (mirror of scan_v6.geo_head / scan_htf.price_geometry).

    Returns (lt, y1, rt, y2, hgt) where lt/rt are the two post-shoulder rebound
    highs (neck anchors), y1/y2 their highs, hgt = neck_at(H) - low[H].
    """
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    if not (MIN_SPAN <= R - L <= MAX_SPAN):
        return None
    if float(np.min(low[L:R + 1])) < low[H] - 1e-15:
        return None
    if (H > L and float(np.min(low[L:H])) <= low[H] + 1e-15) or (
        R > H and float(np.min(low[H + 1:R + 1])) <= low[H] + 1e-15
    ):
        return None
    lt = L + int(np.argmax(high[L:H + 1]))
    rt = H + int(np.argmax(high[H:R + 1]))
    if rt - lt < MIN_PEAK_GAP:
        return None
    y1, y2 = float(high[lt]), float(high[rt])
    hgt = float(neck_at(lt, y1, rt, y2, H) - low[H])
    if hgt <= 0:
        return None
    if abs(low[R] - low[L]) > SHOULDER_HEIGHT_BAL_MAX * hgt:
        return None
    if min(low[L], low[R]) - low[H] < HEAD_EXCESS_MIN * hgt:
        return None
    return lt, y1, rt, y2, hgt


def _rr_at_long(entry, stop, t1) -> float:
    risk = float(entry) - float(stop)
    if risk <= 0 or not np.isfinite(risk):
        return 0.0
    return float((float(t1) - float(entry)) / risk)


def pack_structure(high, low, L, H, R, t, g, *, atrv, stop_atr=STOP_ATR, rr_min=RR_MIN,
                   role: str = "primary") -> dict:
    lt, y1, rt, y2, hgt = g
    nk, brk = ihs_break_level(lt, y1, rt, y2, t)
    atr_t = float(atrv[t]) if atrv is not None and np.isfinite(atrv[t]) else 0.0
    stop = float(low[R] - stop_atr * atr_t) if atr_t > 0 else float("nan")
    t1 = float(nk + hgt)
    t2 = float(nk + 1.5 * hgt)
    rr_est = _rr_at_long(float(brk), stop, t1) if np.isfinite(stop) else 0.0
    time_sym = float((R - H) / (H - L)) if H != L else float("nan")
    return dict(
        structure_id=f"L{int(L)}_H{int(H)}_R{int(R)}",
        side="long",
        pattern="ihs",
        ls_role=role,
        L=int(L), H=int(H), R=int(R),
        lt=int(lt), y1=float(y1), rt=int(rt), y2=float(y2),
        head_height=float(hgt),
        head_low=float(low[H]),
        neck=float(nk), break_level=float(brk),
        stop=float(stop) if np.isfinite(stop) else None,
        t1=t1, t2=t2,
        time_sym=time_sym,
        span_lr=int(R - L),
        rr_est=float(rr_est),
        watch_rr_ok=bool(
            np.isfinite(stop) and t1 > brk > stop and rr_est >= rr_min
            and SHLS.rr_tp1_within_max(rr_est)  # PR-2 F1: RR_tp1 < 3.0 (mirror short)
        ),
        ls_low=float(low[L]),
        rs_low=float(low[R]),
        preferred_ref=False,
        wave_label="",
        entry_discipline="未回踩不追多（入场纪律标注，不是扣发/否决通知的理由）",
        suggested_risk_pct=0.5,
    )


def time_symmetry_ok(L, H, R) -> bool:
    if H == L:
        return False
    s = (R - H) / (H - L)
    return bool(V.SYM_LO <= s <= V.SYM_HI)


def iter_qualified_ls(high, low, sw_low, nle, H, u, k=I6.K, *, include_local_leg: bool = False):
    """Every IHS-qualified left shoulder on the falling leg into H."""
    fh, fl = I6.flip_hl(high, low)
    return SHLS.iter_qualified_ls(
        fh, fl, sw_low, nle, H, u, k, include_local_leg=include_local_leg
    )


def collect_same_hr_ls_ihs(high, low, sw_low, nle, H, u, k, primary_L, R, t, *,
                         atrv=None, stop_atr=STOP_ATR, rr_min=RR_MIN) -> list[dict]:
    """IHS mirror of same_hr_ls.collect_same_hr_ls: primary LS first, then other
    independently qualified LS on the same H+R (annotation + companion trigger source)."""
    g0 = geo_ihs(high, low, int(primary_L), int(H), int(R))
    if g0 is None or not time_symmetry_ok(int(primary_L), int(H), int(R)):
        return []
    out = [pack_structure(high, low, int(primary_L), H, R, t, g0, atrv=atrv,
                          stop_atr=stop_atr, rr_min=rr_min, role="primary_pick_ls")]
    seen = {int(primary_L)}
    for cand in iter_qualified_ls(high, low, sw_low, nle, H, u, k):
        L = int(cand["L"])
        if L in seen:
            continue
        if not time_symmetry_ok(L, int(H), int(R)):
            continue
        g = geo_ihs(high, low, L, int(H), int(R))
        if g is None:
            continue
        out.append(pack_structure(high, low, L, H, R, t, g, atrv=atrv,
                                  stop_atr=stop_atr, rr_min=rr_min, role="companion"))
        seen.add(L)
    return out


def companion_break_trigger_long(close_t, open_t, structs, primary_L: int) -> dict | None:
    """IHS mirror of same_hr_ls.companion_break_trigger: a companion may trigger only on a
    bullish close above its own neck AND if it independently meets R:R >= RR_MIN at its neck."""
    if not (close_t > open_t):
        return None
    hits = [s for s in structs
            if int(s["L"]) != int(primary_L)
            and s.get("watch_rr_ok")
            and close_t > float(s["break_level"])]
    if not hits:
        return None
    return hits[0]
