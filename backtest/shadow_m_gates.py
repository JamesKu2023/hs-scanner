"""PR-3: P1 morphology gates M1-M4a/b + N1 as pure Shadow labels.

Frozen spec: SYSTEM_REVISION_FINAL.md (v1.2-approved) section 1.2 / 1.3 and PR table row PR-3.

Switches
  HS_SHADOW_M_GATES  default "1": compute and record shadow fields on scan rows.
  HS_HARD_M_GATES    default "0": locked. Only an explicit "1" turns M1/M2/M3/M4a
                     failures into a notify block (shadow_m_hard_blocked=True).
                     M4b (shadow_r_eq_rt) and N1 (shadow_newcoin_90d) never block.

Shadow never changes status, tier, quality grade, stop, RR or any frozen gate.
Missing data is recorded as pending ("待核"), never raised, never treated as 0.
"""
from __future__ import annotations

import math
import os

import numpy as np

M1_MIN = 0.80
M1_PREF = 1.00
M2_MIN = 0.35
M3_MAX = 0.50
MA_N = 20
FALLBACK_MIN_K = 5

SHADOW_FIELDS = (
    "shadow_m_version",
    "shadow_m_side",
    "shadow_tags",
    "shadow_m_pending",
    "m1_vol_ratio",
    "m1_vol_window_n",
    "m1_fallback_used",
    "m1_status",
    "m1_tier",
    "shadow_m1_low_vol",
    "m2_rs_rebound_ratio",
    "m2_status",
    "shadow_m2_weak_rs",
    "m3_head_prominence_ratio",
    "m3_status",
    "shadow_m3_spike_head",
    "m4a_status",
    "shadow_m4_no_vertical",
    "m4b_status",
    "shadow_r_eq_rt",
    "shadow_grade_note",
    "shadow_cluster_head_eligible",
    "listing_ts_utc",
    "listing_source",
    "coin_age_days",
    "shadow_newcoin_90d",
    "n1_status",
    "atr_pct_14",
    "ls_price",
    "rs_price",
    "shadow_m_hard_enabled",
    "shadow_m_hard_would_block",
    "shadow_m_hard_blocked",
    "shadow_m_hard_reasons",
    "signal_id",
)

PENDING = "pending"


def _flag(name: str, default: str) -> bool:
    return str(os.environ.get(name, default)).strip().lower() not in ("0", "false", "off", "no", "")


def shadow_enabled() -> bool:
    return _flag("HS_SHADOW_M_GATES", "1")


def hard_enabled() -> bool:
    # Locked off unless explicitly "1"/"true".
    return str(os.environ.get("HS_HARD_M_GATES", "0")).strip().lower() in ("1", "true", "on", "yes")


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _i(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def _arr(df, col):
    try:
        if df is None or col not in df.columns:
            return None
        return df[col].to_numpy(dtype=float)
    except Exception:  # noqa: BLE001
        return None


def _side_of(row: dict, side: str | None) -> str:
    s = str(side or row.get("side") or "").lower()
    if s in ("long", "short"):
        return s
    if str(row.get("pattern") or "").lower() == "ihs":
        return "long"
    return "short"


def _break_index(row: dict):
    for k in ("break_i",):
        v = _i(row.get(k))
        if v is not None:
            return v
    # HTF rows carry the event bar in _ev_t; only a broken row is a neck break.
    if row.get("break_bar_shanghai") or row.get("status") in ("可入场", "已破位·等回踩"):
        return _i(row.get("_ev_t"))
    return None


def _m1(df, t):
    out = {"m1_vol_ratio": None, "m1_vol_window_n": 0, "m1_fallback_used": False,
           "m1_status": PENDING, "m1_tier": None, "shadow_m1_low_vol": False}
    vol = _arr(df, "volume")
    if vol is None or t is None or t < 0 or t >= len(vol):
        out["m1_status"] = "no_break_bar" if t is None else PENDING
        return out
    vt = _f(vol[t])
    if vt is None:
        return out
    if t >= MA_N:
        win = vol[t - MA_N:t]
        out["m1_vol_window_n"] = int(len(win))
        if not np.all(np.isfinite(win)):
            return out
        base = float(np.mean(win))
    else:
        k = t - 1  # bars vol[1..t-1], excluding bar_0 and t
        out["m1_vol_window_n"] = int(max(k, 0))
        if k < FALLBACK_MIN_K:
            out["m1_status"] = "insufficient_history"
            return out
        win = vol[1:t]
        if not np.all(np.isfinite(win)):
            return out
        base = float(np.median(win))
        out["m1_fallback_used"] = True
    if not (base > 0):
        return out
    ratio = vt / base
    out["m1_vol_ratio"] = round(ratio, 6)
    if ratio < M1_MIN - 1e-9:
        out.update(m1_status="low_vol", m1_tier="低量", shadow_m1_low_vol=True)
    elif ratio < M1_PREF - 1e-9:
        out.update(m1_status="pass", m1_tier="中等封顶")
    else:
        out.update(m1_status="preferred", m1_tier="量能优选")
    return out


def _m2(side, rs, h, y2):
    out = {"m2_rs_rebound_ratio": None, "m2_status": PENDING, "shadow_m2_weak_rs": False}
    if rs is None or h is None or y2 is None:
        return out
    if side == "short":
        num, den = rs - y2, h - y2
    else:
        num, den = y2 - rs, y2 - h
    if den <= 0:
        out.update(m2_status="fail_closed", shadow_m2_weak_rs=True)
        return out
    ratio = num / den
    out["m2_rs_rebound_ratio"] = round(ratio, 6)
    if ratio < M2_MIN - 1e-9:  # inclusive boundary, float-safe
        out.update(m2_status="weak", shadow_m2_weak_rs=True)
    else:
        out["m2_status"] = "pass"
    return out


def _m3(side, ls, rs, h, hgt):
    out = {"m3_head_prominence_ratio": None, "m3_status": PENDING, "shadow_m3_spike_head": False}
    if hgt is None or hgt <= 0:
        out.update(m3_status="fail_closed", shadow_m3_spike_head=True)
        return out
    if ls is None or rs is None or h is None:
        return out
    num = (h - max(ls, rs)) if side == "short" else (min(ls, rs) - h)
    ratio = num / hgt
    out["m3_head_prominence_ratio"] = round(ratio, 6)
    if ratio >= M3_MAX - 1e-9:  # boundary 0.50 fails the strict < 0.50 rule
        out.update(m3_status="spike", shadow_m3_spike_head=True)
    else:
        out["m3_status"] = "pass"
    return out


def _m4(side, ls, y2, L, lt, H, rt, R, brk):
    out = {"m4a_status": PENDING, "shadow_m4_no_vertical": False,
           "m4b_status": PENDING, "shadow_r_eq_rt": False}
    if None not in (L, lt, H, rt):
        order_ok = L < lt < H < rt
    else:
        order_ok = None
    if rt is not None and R is not None:
        out["shadow_r_eq_rt"] = not (rt < R)
        out["m4b_status"] = "same_bar" if out["shadow_r_eq_rt"] else "pass"
    if ls is None or y2 is None or order_ok is None:
        return out
    if brk is None or R is None:
        out["m4a_status"] = "no_break_bar" if brk is None else PENDING
        # still evaluate the structural part; only the R < break_i leg is unknown
        ls_ok = (ls > y2) if side == "short" else (ls < y2)
        if not (ls_ok and order_ok):
            out.update(m4a_status="no_vertical", shadow_m4_no_vertical=True)
        return out
    ls_ok = (ls > y2) if side == "short" else (ls < y2)
    ok = ls_ok and order_ok and (R < brk)
    if ok:
        out["m4a_status"] = "pass"
    else:
        out.update(m4a_status="no_vertical", shadow_m4_no_vertical=True)
    return out


def _n1(row: dict) -> dict:
    out = {"listing_ts_utc": None, "listing_source": None, "coin_age_days": None,
           "shadow_newcoin_90d": False, "n1_status": PENDING}
    try:
        import review_ledger as RL
        got = RL.coin_age_from_cache(row.get("symbol"), row.get("exchange"))
        out.update({k: got.get(k) for k in ("listing_ts_utc", "listing_source", "coin_age_days", "shadow_newcoin_90d")})
        if got.get("coin_age_days") is not None:
            out["n1_status"] = "newcoin_lt_90d" if got.get("shadow_newcoin_90d") else "seasoned"
    except Exception:  # noqa: BLE001
        pass
    return out


def compute(row: dict, df=None, side: str | None = None) -> dict:
    """Pure computation. Never raises."""
    res: dict = {}
    try:
        sd = _side_of(row, side)
        high, low = _arr(df, "high"), _arr(df, "low")
        L, lt, H, rt, R = (_i(row.get(k)) for k in ("L", "lt", "H", "rt", "R"))
        y2 = _f(row.get("y2"))
        n = len(high) if high is not None else 0

        def px(arr, i):
            if arr is None or i is None or i < 0 or i >= len(arr):
                return None
            return _f(arr[i])

        shoulder_arr = high if sd == "short" else low
        head_arr = high if sd == "short" else low
        ls = px(shoulder_arr, L)
        rs = px(shoulder_arr, R)
        h = px(head_arr, H)
        if ls is None:
            ls = _f(row.get("ls_high" if sd == "short" else "ls_low")) or _f(row.get("left_high"))
        if rs is None:
            rs = _f(row.get("rs_high" if sd == "short" else "rs_low"))
        if h is None:
            h = _f(row.get("head_high" if sd == "short" else "head_low"))
        hgt = _f(row.get("head_height"))
        brk = _break_index(row)
        res["shadow_m_version"] = "pr3-shadow-v1"
        res["shadow_m_side"] = sd
        res.update(_m1(df, brk))
        res.update(_m2(sd, rs, h, y2))
        res.update(_m3(sd, ls, rs, h, hgt))
        res.update(_m4(sd, ls, y2, L, lt, H, rt, R, brk))
        res.update(_n1(row))
        res["ls_price"] = ls
        res["rs_price"] = rs
        atr = None
        a = _arr(df, "atr")
        if a is not None and brk is not None and 0 <= brk < len(a):
            atr = _f(a[brk])
        if atr is None:
            atr = _f(row.get("atr14") or row.get("atr"))
        ref = _f(row.get("official_entry")) or _f(row.get("break_level")) or _f(row.get("neck"))
        res["atr_pct_14"] = round(atr / ref * 100.0, 4) if atr is not None and ref else None
        tags = []
        if res["shadow_m1_low_vol"]:
            tags.append("shadow_m1_low_vol")
        if res["shadow_m2_weak_rs"]:
            tags.append("shadow_m2_weak_rs")
        if res["shadow_m3_spike_head"]:
            tags.append("shadow_m3_spike_head")
        if res["shadow_m4_no_vertical"]:
            tags.append("shadow_m4_no_vertical")
        if res["shadow_r_eq_rt"]:
            tags.append("shadow_r_eq_rt")
        if res["shadow_newcoin_90d"]:
            tags.append("shadow_newcoin_90d")
        res["shadow_tags"] = tags
        pend = []
        for key, name in (("m1_status", "M1"), ("m2_status", "M2"), ("m3_status", "M3"),
                          ("m4a_status", "M4a"), ("m4b_status", "M4b"), ("n1_status", "N1")):
            if res.get(key) in (PENDING, "insufficient_history", "no_break_bar"):
                pend.append(f"{name}:{res.get(key)}")
        res["shadow_m_pending"] = pend
        notes = []
        if res["m1_tier"] == "中等封顶":
            notes.append("M1量能0.80~1.00：形态分级封顶「中等」（影子标注）")
        elif res["m1_tier"] == "量能优选":
            notes.append("M1量能优选（影子标注）")
        weak = res["shadow_m2_weak_rs"] or res["shadow_m3_spike_head"] or res["shadow_m4_no_vertical"]
        if weak:
            notes.append("命中M2/M3/M4a影子标签：分级降「一般/观察参考」，不参与同批簇头牌竞争（影子标注）")
        res["shadow_grade_note"] = "；".join(notes) if notes else None
        res["shadow_cluster_head_eligible"] = not weak
        reasons = []
        if res["shadow_m1_low_vol"]:
            reasons.append("M1")
        for flag, name in (("shadow_m2_weak_rs", "M2"), ("shadow_m3_spike_head", "M3"),
                           ("shadow_m4_no_vertical", "M4a")):
            if res[flag]:
                reasons.append(name)
        res["shadow_m_hard_would_block"] = bool(reasons)
        res["shadow_m_hard_reasons"] = reasons
    except Exception as e:  # noqa: BLE001
        res["shadow_m_error"] = f"{type(e).__name__}"
    return res


def _signal_id(row: dict) -> str | None:
    for k in ("canonical_signal_id", "signal_id"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    try:
        import paper_journal as PJ
        return PJ.pattern_id(row)
    except Exception:  # noqa: BLE001
        return None


def attach(row: dict, df=None, side: str | None = None) -> dict:
    """Attach shadow fields in place. Never raises, never changes gate fields."""
    try:
        hard = hard_enabled()
        if not shadow_enabled() and not hard:
            return row
        res = compute(row, df, side)
        row.update(res)
        row["shadow_m_hard_enabled"] = bool(hard)
        row["shadow_m_hard_blocked"] = bool(hard and res.get("shadow_m_hard_would_block"))
        if not row.get("signal_id"):
            sid = _signal_id(row)
            if sid:
                row["signal_id"] = sid
    except Exception:  # noqa: BLE001
        pass
    return row


def hard_blocked(row: dict) -> bool:
    """True only when HS_HARD_M_GATES is explicitly on and the row failed M1/M2/M3/M4a."""
    try:
        return bool(hard_enabled() and isinstance(row, dict) and row.get("shadow_m_hard_blocked"))
    except Exception:  # noqa: BLE001
        return False


def copy_fields(dst: dict, src: dict) -> None:
    """Copy shadow fields (and signal_id) from a scan row into a ledger record."""
    try:
        if not isinstance(dst, dict) or not isinstance(src, dict):
            return
        for k in SHADOW_FIELDS:
            if k in src and (k != "signal_id" or not dst.get("signal_id")):
                v = src.get(k)
                dst[k] = list(v) if isinstance(v, list) else v
    except Exception:  # noqa: BLE001
        pass
