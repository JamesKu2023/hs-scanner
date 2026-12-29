"""Package 3 / PR #27: 大周期定骨架与官方止损，小周期前置紧盯回踩入场 + 40/60 微让价限价拆单。

单真源纯函数模块。覆盖三组周期映射（15m→5m、1H→15m、4H→1H）与多空严格镜像。
只计算、只通知、不下单。不改官方止损公式（RS ± 0.5×ATR）、RR_MIN=1.0、夹角硬门、
五浪只标注、方案 B 红/黄牌硬门。候选数值一律标注「未验证候选参数」。

触发（形态已过冻结硬门且方案 B 红牌未拦）：
  (a) 主周期首根收盘站到颈线外侧；或
  (b) 小周期连续 2 根放量实体收盘站稳颈线外侧（过滤单根影线假突破）。
满足其一即进入小周期回踩择时窗口，不必再等主周期满 3 根收盘。
首次轻仓入场仍由既有本周期站稳确认（T-87）发出，本模块不替代该硬确认。
"""
from __future__ import annotations

import math
from typing import Any

# ---- 周期映射（与 T-85 / T-87 同一套）----
TF_PAIRS = {
    "15m": ("5m", 300_000, 900_000),
    "1h": ("15m", 900_000, 3_600_000),
    "4h": ("1h", 3_600_000, 14_400_000),
}

# 未验证候选参数：小周期放量实体门槛。量比复用仓库既有 1.2×MA20 确认口径；
# 实体占比复用 4H 放量实体突破 0.50；反向影线复用 0.40。
LTF_VOL_MULT = 1.2
LTF_BODY_MIN = 0.50
LTF_REV_WICK_MAX = 0.40
LTF_VOL_MA_N = 20
LTF_CONSECUTIVE_N = 2

# 未验证候选参数：微让价区 = 官方止损距的 2%–5%，落在颈线目标侧，避免差几个价位踏空。
CONCESSION_LO = 0.02
CONCESSION_HI = 0.05
CONCESSION_DEFAULT = 0.035  # 区间中值，仅作挂单参考价

# 未验证候选参数：40/60 拆单（参考，只通知不下单）。
TRANCHE1_FRAC = 0.40  # 允许 40%–50%，默认 40%
TRANCHE2_FRAC = 0.60  # 允许 50%–60%，默认 60%
TRANCHE1_FRAC_MIN = 0.40
TRANCHE1_FRAC_MAX = 0.50

# 未验证候选参数：回踩窗口超时（主周期根数）。
WINDOW_TIMEOUT_HTF_BARS = 8

# 既有纪律：偏离颈线超过官方止损距 15% 视为已离开，禁止追价（与贴颈 15% 口径一致）。
NO_CHASE_DEV_FRAC = 0.15
RR_MIN = 1.0
BUFFER_MULT = 1.25
MMR_REF = 0.005  # 未验证候选参数：无交易所档位时的维持保证金率参考
FEE_REF = 0.0005

# 方案 B 风险预算（两笔合计）：黄牌 ≤5U；顺风 ≤10U；若既有第一档上限更低则取更低。
YELLOW_RISK_CAP_U = 5.0
TAILWIND_RISK_CAP_U = 10.0
TIER1_CAP_U = {"15m": 10.0, "1h": 30.0, "4h": 50.0}

KIND_WINDOW = "stage_ltf_preentry_window"
KIND_CANCEL = "stage_ltf_preentry_cancel"
AUDIT_KEY = "ltf_preentry"
PARAM_MARK = "未验证候选参数"
REF_MARK = "参考"

STATE_KEYS = (
    "ltf_preentry_window_open",
    "ltf_preentry_trigger",
    "ltf_preentry_trigger_ms",
    "ltf_preentry_cancelled",
    "ltf_preentry_cancel_reason",
    "ltf_preentry_snapshot",
)


def _f(v):
    try:
        if v is None:
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _norm_tf(tf) -> str:
    s = str(tf or "15m").strip().lower()
    if s.startswith("nested-"):
        s = s[len("nested-"):]
    if s in ("60m", "1hour"):
        return "1h"
    if s in ("15", "15min"):
        return "15m"
    if s in ("4hour", "240m"):
        return "4h"
    return s if s in TF_PAIRS else "15m"


def _norm_side(side) -> str:
    return "long" if str(side or "").strip().lower() == "long" else "short"


def ltf_pair(tf) -> tuple[str, int, int]:
    return TF_PAIRS[_norm_tf(tf)]


def neck_at_time(t1, y1, t2, y2, t) -> float | None:
    """Dynamic neckline extension at time t. Falls back to y2 / y1 when anchors missing."""
    t1, y1, t2, y2, t = _f(t1), _f(y1), _f(t2), _f(y2), _f(t)
    if y1 is None and y2 is None:
        return None
    if t1 is None or t2 is None or t is None or t2 == t1:
        return y2 if y2 is not None else y1
    return y1 + (y2 - y1) * (t - t1) / (t2 - t1)


def official_stop_distance(entry, stop) -> float | None:
    en, st = _f(entry), _f(stop)
    if en is None or st is None:
        return None
    d = abs(st - en)
    return d if d > 0 else None


def rr_one_price(stop, tp1) -> float | None:
    """Exact RR=1.0 price given official stop and official TP1.

    Long: max chase price; short: min chase price. Same formula both sides:
    entry = (stop + tp1) / 2.
    """
    st, tp = _f(stop), _f(tp1)
    if st is None or tp is None:
        return None
    return (st + tp) / 2.0


def rr_at(entry, stop, tp1) -> float | None:
    en, st, tp = _f(entry), _f(stop), _f(tp1)
    if en is None or st is None or tp is None or st == en:
        return None
    den = abs(st - en)
    if den <= 0:
        return None
    return abs(en - tp) / den


def micro_concession_zone(*, side, neck, stop, entry=None) -> dict:
    """Trend-aligned micro-concession limit zone, 2%–5% of official stop distance.

    Short: zone sits just below the neckline (target side).
    Long:  zone sits just above the neckline (target side).
    """
    side_s = _norm_side(side)
    nk = _f(neck)
    ref = _f(entry) if _f(entry) is not None else nk
    dist = official_stop_distance(ref, stop)
    out = {
        "ok": False,
        "side": side_s,
        "neck": nk,
        "stop_distance": dist,
        "lo_frac": CONCESSION_LO,
        "hi_frac": CONCESSION_HI,
        "default_frac": CONCESSION_DEFAULT,
        "zone_near": None,
        "zone_far": None,
        "limit_ref": None,
        "param_mark": PARAM_MARK,
    }
    if nk is None or dist is None:
        return out
    near_off = CONCESSION_LO * dist
    far_off = CONCESSION_HI * dist
    mid_off = CONCESSION_DEFAULT * dist
    if side_s == "short":
        zone_near = nk - near_off  # closer to neck
        zone_far = nk - far_off    # further toward target
        limit_ref = nk - mid_off
    else:
        zone_near = nk + near_off
        zone_far = nk + far_off
        limit_ref = nk + mid_off
    out.update(
        ok=True,
        zone_near=zone_near,
        zone_far=zone_far,
        zone_lo=min(zone_near, zone_far),
        zone_hi=max(zone_near, zone_far),
        limit_ref=limit_ref,
    )
    return out


def price_in_concession_zone(price, zone: dict) -> bool:
    px = _f(price)
    if px is None or not zone or not zone.get("ok"):
        return False
    return float(zone["zone_lo"]) - 1e-12 <= px <= float(zone["zone_hi"]) + 1e-12


def deviation_frac_from_neck(*, side, price, neck, stop, entry=None) -> float | None:
    """How far price has travelled from neck toward the target, as a fraction of stop distance."""
    side_s = _norm_side(side)
    px, nk = _f(price), _f(neck)
    ref = _f(entry) if _f(entry) is not None else nk
    dist = official_stop_distance(ref, stop)
    if px is None or nk is None or dist is None:
        return None
    if side_s == "short":
        moved = nk - px
    else:
        moved = px - nk
    return moved / dist


def no_chase_guard(
    *,
    side,
    price,
    neck,
    stop,
    tp1,
    fib10=None,
    reached_fib10: bool = False,
    entry=None,
) -> dict:
    """Forbid market chase when RR=1.0 ceiling is breached, deviation >15% stop-dist, or fib 1.0 tagged."""
    side_s = _norm_side(side)
    px = _f(price)
    ceiling = rr_one_price(stop, tp1)
    reasons = []
    if reached_fib10:
        reasons.append("fib10")
    f1 = _f(fib10)
    if px is not None and f1 is not None:
        if side_s == "short" and px <= f1:
            reasons.append("fib10")
        if side_s == "long" and px >= f1:
            reasons.append("fib10")
    if px is not None and ceiling is not None:
        if side_s == "short" and px < ceiling - 1e-12:
            reasons.append("rr_ceiling")
        if side_s == "long" and px > ceiling + 1e-12:
            reasons.append("rr_ceiling")
    dev = deviation_frac_from_neck(side=side_s, price=px, neck=neck, stop=stop, entry=entry)
    if dev is not None and dev > NO_CHASE_DEV_FRAC + 1e-12:
        reasons.append("deviation_gt_15pct")
    # unique preserve order
    seen = []
    for r in reasons:
        if r not in seen:
            seen.append(r)
    return {
        "forbid_chase": bool(seen),
        "reasons": seen,
        "rr_ceiling": ceiling,
        "deviation_frac": dev,
        "price": px,
        "side": side_s,
    }


def _bar_ohlcv(bar) -> tuple[int, float, float, float, float, float | None] | None:
    if not bar or len(bar) < 5:
        return None
    vol = _f(bar[5]) if len(bar) > 5 else None
    return int(bar[0]), float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4]), vol


def vol_ma(bars: list, idx: int, n: int = LTF_VOL_MA_N) -> float | None:
    vols = []
    for b in (bars or [])[max(0, idx - n):idx]:
        parsed = _bar_ohlcv(b)
        if parsed and parsed[5] is not None and parsed[5] >= 0:
            vols.append(parsed[5])
    if not vols:
        return None
    return sum(vols) / len(vols)


def classify_ltf_bar(
    bar,
    *,
    side,
    neck,
    vol_ma20=None,
    vol_mult: float = LTF_VOL_MULT,
    body_min: float = LTF_BODY_MIN,
    rev_wick_max: float = LTF_REV_WICK_MAX,
) -> dict:
    """Classify one LTF bar vs dynamic neckline. Single-wick fakeouts are not firm closes."""
    side_s = _norm_side(side)
    parsed = _bar_ohlcv(bar)
    nk = _f(neck)
    out = {
        "ok_firm": False,
        "wick_only": False,
        "high_vol": False,
        "real_body": False,
        "outside": False,
        "inside_reclaim": False,
        "side": side_s,
        "neck": nk,
        "param_mark": PARAM_MARK,
    }
    if parsed is None or nk is None:
        return out
    t, o, h, l, cl, vol = parsed
    rng = max(h - l, 0.0)
    body = abs(cl - o)
    body_ratio = (body / rng) if rng > 0 else 0.0
    if side_s == "short":
        outside = cl < nk
        wick_pierce = l < nk
        directional = cl < o  # bearish body
        rev_wick = ((cl - l) / rng) if rng > 0 else 1.0
        reclaim_dir = cl > o  # bullish body back inside
        inside = cl >= nk
    else:
        outside = cl > nk
        wick_pierce = h > nk
        directional = cl > o
        rev_wick = ((h - cl) / rng) if rng > 0 else 1.0
        reclaim_dir = cl < o
        inside = cl <= nk
    vr = (vol / vol_ma20) if (vol is not None and vol_ma20 is not None and vol_ma20 > 0) else None
    high_vol = bool(vr is not None and vr + 1e-12 >= float(vol_mult))
    real_body = bool(
        rng > 0
        and directional
        and body_ratio + 1e-12 >= float(body_min)
        and rev_wick <= float(rev_wick_max) + 1e-12
    )
    wick_only = bool(wick_pierce and not outside)
    firm = bool(outside and real_body and high_vol)
    reclaim = bool(inside and high_vol and rng > 0 and reclaim_dir and body_ratio + 1e-12 >= float(body_min))
    out.update(
        t=t, open=o, high=h, low=l, close=cl, vol=vol,
        body_ratio=round(body_ratio, 6),
        vol_ratio=None if vr is None else round(vr, 6),
        high_vol=high_vol,
        real_body=real_body,
        outside=outside,
        wick_only=wick_only,
        ok_firm=firm,
        inside_reclaim=reclaim,
        rev_wick=round(rev_wick, 6),
    )
    return out


def htf_first_close_outside(*, side, close, neck) -> bool:
    side_s = _norm_side(side)
    cl, nk = _f(close), _f(neck)
    if cl is None or nk is None:
        return False
    return cl > nk if side_s == "long" else cl < nk


def find_htf_first_close(htf_bars: list, *, side, neck_fn, tb_ms: int | None = None) -> dict | None:
    """First primary-TF closed bar at/after tb whose close is firmly across the neckline."""
    if not htf_bars:
        return None
    side_s = _norm_side(side)
    for b in htf_bars:
        parsed = _bar_ohlcv(b)
        if not parsed:
            continue
        t, _o, _h, _l, cl, _v = parsed
        if tb_ms is not None and t < int(tb_ms):
            continue
        nk = neck_fn(t) if callable(neck_fn) else _f(neck_fn)
        if htf_first_close_outside(side=side_s, close=cl, neck=nk):
            return {"t": t, "close": cl, "neck": nk, "trigger": "htf_first_close"}
    return None


def find_ltf_two_bar_trigger(
    ltf_bars: list,
    *,
    side,
    neck_fn,
    start_ms: int | None = None,
    vol_mult: float = LTF_VOL_MULT,
    body_min: float = LTF_BODY_MIN,
) -> dict | None:
    """Two consecutive high-volume real-body LTF closes firmly outside the neckline."""
    if not ltf_bars:
        return None
    side_s = _norm_side(side)
    run = []
    ordered = sorted(ltf_bars, key=lambda r: int(r[0]))
    for i, b in enumerate(ordered):
        parsed = _bar_ohlcv(b)
        if not parsed:
            run = []
            continue
        t = parsed[0]
        if start_ms is not None and t < int(start_ms):
            continue
        nk = neck_fn(t) if callable(neck_fn) else _f(neck_fn)
        ma = vol_ma(ordered, i)
        info = classify_ltf_bar(b, side=side_s, neck=nk, vol_ma20=ma, vol_mult=vol_mult, body_min=body_min)
        if info.get("ok_firm"):
            run.append(info)
            if len(run) >= LTF_CONSECUTIVE_N:
                return {
                    "trigger": "ltf_two_bar_body",
                    "bars": run[-LTF_CONSECUTIVE_N:],
                    "t": info["t"],
                    "close": info["close"],
                    "neck": nk,
                }
        else:
            run = []
    return None


def find_ltf_reclaim_cancel(
    ltf_bars: list,
    *,
    side,
    neck_fn,
    start_ms: int | None = None,
) -> dict | None:
    """Immediate cancel: LTF high-volume real-body close back inside the neckline."""
    if not ltf_bars:
        return None
    side_s = _norm_side(side)
    ordered = sorted(ltf_bars, key=lambda r: int(r[0]))
    for i, b in enumerate(ordered):
        parsed = _bar_ohlcv(b)
        if not parsed:
            continue
        t = parsed[0]
        if start_ms is not None and t < int(start_ms):
            continue
        nk = neck_fn(t) if callable(neck_fn) else _f(neck_fn)
        ma = vol_ma(ordered, i)
        info = classify_ltf_bar(b, side=side_s, neck=nk, vol_ma20=ma)
        if info.get("inside_reclaim"):
            return {"reason": "ltf_body_reclaim", "t": t, "close": info["close"], "neck": nk, "bar": info}
    return None


def plan_b_blocked(row: dict | None) -> bool:
    row = row or {}
    if row.get("htf_strict_blocked") is True:
        return True
    audit = row.get("htf_strict_gate")
    if isinstance(audit, dict) and audit.get("blocked") is True:
        return True
    return False


def plan_b_yellow(row: dict | None) -> bool:
    row = row or {}
    if row.get("htf_strict_yellow") is True:
        return True
    audit = row.get("htf_strict_gate")
    if isinstance(audit, dict) and audit.get("yellow") is True:
        return True
    return False


def is_tailwind(row: dict | None, side: str) -> bool:
    row = row or {}
    side_s = _norm_side(side)
    if side_s == "long":
        if row.get("htf_supports_long") is True:
            return True
        if row.get("htf_supports_long") is False:
            return False
    else:
        if row.get("htf_supports_short") is True:
            return True
        if row.get("htf_supports_short") is False:
            return False
    wind = str(row.get("btc_wind") or row.get("wind") or "")
    if "顺" in wind and "逆" not in wind:
        return True
    return False


def risk_budget_u(*, tf, yellow: bool, tailwind: bool) -> dict:
    tf_s = _norm_tf(tf)
    tier = float(TIER1_CAP_U.get(tf_s, 10.0))
    if yellow:
        cap = min(YELLOW_RISK_CAP_U, tier)
        basis = "plan_b_yellow"
    elif tailwind:
        cap = min(TAILWIND_RISK_CAP_U, tier)
        basis = "tailwind"
    else:
        cap = min(TAILWIND_RISK_CAP_U, tier)
        basis = "default_tailwind_cap"
    return {
        "total_u": cap,
        "tier1_u": tier,
        "yellow": bool(yellow),
        "tailwind": bool(tailwind),
        "basis": basis,
        "yellow_cap_u": YELLOW_RISK_CAP_U,
        "tailwind_cap_u": TAILWIND_RISK_CAP_U,
    }


def max_safe_integer_leverage(*, entry, stop, buffer_mult: float = BUFFER_MULT) -> dict:
    """Highest integer leverage whose isolated liq distance stays ≥ buffer_mult × stop distance.

    Uses a documented isolated approximation (未验证候选参数 MMR/fee). Notify-only.
    """
    en, st = _f(entry), _f(stop)
    out = {
        "ok": False,
        "leverage": None,
        "buffer_mult": float(buffer_mult),
        "liq_price": None,
        "liq_multiple": None,
        "param_mark": PARAM_MARK,
    }
    if en is None or st is None or en <= 0:
        return out
    stop_dist = abs(st - en)
    if stop_dist <= 0:
        return out
    need = float(buffer_mult) * stop_dist
    chosen = None
    chosen_liq = None
    for lev in range(125, 0, -1):
        # Isolated approximation: liq distance ≈ entry/lev - entry*mmr - entry*fee
        liq_dist = en / float(lev) - en * MMR_REF - en * FEE_REF
        if liq_dist + 1e-12 < need:
            continue
        if st > en:  # short
            liq = en + liq_dist
            if liq <= st:
                continue
        else:
            liq = en - liq_dist
            if liq >= st:
                continue
        chosen = lev
        chosen_liq = liq
        break
    if chosen is None:
        return out
    liq_mult = abs(chosen_liq - en) / stop_dist if stop_dist else None
    out.update(
        ok=True,
        leverage=int(chosen),
        liq_price=chosen_liq,
        liq_multiple=None if liq_mult is None else round(liq_mult, 4),
        stop_distance=stop_dist,
    )
    return out


def split_plan(
    *,
    tf,
    side,
    neck,
    stop,
    tp1,
    entry_ref,
    yellow: bool,
    tailwind: bool,
    tranche1_frac: float = TRANCHE1_FRAC,
) -> dict:
    tf_s = _norm_tf(tf)
    side_s = _norm_side(side)
    t1 = min(TRANCHE1_FRAC_MAX, max(TRANCHE1_FRAC_MIN, float(tranche1_frac)))
    t2 = 1.0 - t1
    budget = risk_budget_u(tf=tf_s, yellow=yellow, tailwind=tailwind)
    total = float(budget["total_u"])
    u1 = round(total * t1, 4)
    u2 = round(total * t2, 4)
    # keep the sum exact
    u2 = round(total - u1, 4)
    lev = max_safe_integer_leverage(entry=entry_ref, stop=stop)
    dist = official_stop_distance(entry_ref, stop)
    qty = (total / dist) if dist else None
    return {
        "label": f"40/60 拆单{REF_MARK}",
        "param_mark": PARAM_MARK,
        "notify_only": True,
        "places_orders": False,
        "tranche1_frac": t1,
        "tranche2_frac": t2,
        "tranche1_u": u1,
        "tranche2_u": u2,
        "total_u": total,
        "budget": budget,
        "entry_ref": _f(entry_ref),
        "official_stop": _f(stop),
        "official_stop_locked": True,
        "stop_formula": "RS ± 0.5×ATR",
        "never_ltf_narrow_stop": True,
        "qty_ref": qty,
        "leverage": lev,
        "rr_at_entry": rr_at(entry_ref, stop, tp1),
        "side": side_s,
        "tf": tf_s,
    }


def _neck_fn_from_ticket(x: dict):
    t1, y1, t2, y2 = x.get("t1"), x.get("y1"), x.get("t2"), x.get("y2")
    fallback = x.get("entry") or x.get("neck") or x.get("official_entry")

    def _fn(t):
        nk = neck_at_time(t1, y1, t2, y2, t)
        if nk is not None:
            return nk
        return _f(fallback)

    return _fn


def _ticket_side(x: dict) -> str:
    if str(x.get("side") or "").lower() == "long":
        return "long"
    if str(x.get("pattern") or "").lower() in ("ihs", "ihs_long"):
        return "long"
    if str(x.get("signal_id") or "").startswith("ihs-long"):
        return "long"
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    if str(row.get("side") or "").lower() == "long" or str(row.get("pattern") or "").lower() == "ihs":
        return "long"
    return "short"


def _row_of(x: dict) -> dict:
    row = dict(x.get("row") or {}) if isinstance(x.get("row"), dict) else {}
    for k, v in (x or {}).items():
        if k == "row":
            continue
        if v is not None and row.get(k) is None:
            row[k] = v
    return row


def path_touched_fib10(*, side, bars, fib10, tb_ms=None, step_ms=None) -> bool:
    f1 = _f(fib10)
    if f1 is None or not bars:
        return False
    side_s = _norm_side(side)
    for b in bars:
        parsed = _bar_ohlcv(b)
        if not parsed:
            continue
        t, _o, h, l, _c, _v = parsed
        if tb_ms is not None and t < int(tb_ms):
            continue
        if side_s == "short" and l <= f1:
            return True
        if side_s == "long" and h >= f1:
            return True
    return False


def evaluate_preentry(
    *,
    tf,
    side,
    neck=None,
    stop=None,
    tp1=None,
    entry=None,
    price=None,
    fib10=None,
    reached_fib10: bool = False,
    htf_bars: list | None = None,
    ltf_bars: list | None = None,
    tb_ms: int | None = None,
    now_ms: int | None = None,
    t1=None, y1=None, t2=None, y2=None,
    row: dict | None = None,
    gates_passed: bool = True,
    window_open_ms: int | None = None,
    tranche1_frac: float = TRANCHE1_FRAC,
) -> dict:
    """Full pre-entry snapshot. Pure; never places orders."""
    tf_s = _norm_tf(tf)
    side_s = _norm_side(side)
    ltf_tf, ltf_step, htf_step = ltf_pair(tf_s)
    row = row or {}
    blocked = plan_b_blocked(row)
    yellow = plan_b_yellow(row)
    tailwind = is_tailwind(row, side_s)
    neck_fn = (lambda t: neck_at_time(t1, y1, t2, y2, t)) if (t1 is not None and y1 is not None and t2 is not None and y2 is not None) else (lambda t: _f(neck) if neck is not None else _f(entry))

    asof_t = None
    if htf_bars:
        asof_t = int(htf_bars[-1][0])
    elif ltf_bars:
        asof_t = int(sorted(ltf_bars, key=lambda r: int(r[0]))[-1][0])
    elif tb_ms is not None:
        asof_t = int(tb_ms)
    dyn_neck = neck_fn(asof_t) if asof_t is not None else (_f(neck) if neck is not None else _f(entry))
    if dyn_neck is None:
        dyn_neck = _f(entry) or _f(neck)

    official_entry = _f(entry) if _f(entry) is not None else dyn_neck
    stop_f = _f(stop)
    tp_f = _f(tp1)
    px = _f(price)
    if px is None and ltf_bars:
        px = _f(sorted(ltf_bars, key=lambda r: int(r[0]))[-1][4])
    if px is None and htf_bars:
        px = _f(htf_bars[-1][4])

    htf_hit = find_htf_first_close(htf_bars or [], side=side_s, neck_fn=neck_fn, tb_ms=tb_ms)
    ltf_hit = find_ltf_two_bar_trigger(
        ltf_bars or [], side=side_s, neck_fn=neck_fn,
        start_ms=(int(tb_ms) if tb_ms is not None else None),
    )
    trigger = None
    trigger_ms = None
    if htf_hit and ltf_hit:
        # earlier of the two
        htf_close_ms = int(htf_hit["t"]) + int(htf_step)
        ltf_close_ms = int(ltf_hit["t"]) + int(ltf_step)
        if ltf_close_ms <= htf_close_ms:
            trigger, trigger_ms = "ltf_two_bar_body", ltf_close_ms
        else:
            trigger, trigger_ms = "htf_first_close", htf_close_ms
    elif ltf_hit:
        trigger, trigger_ms = "ltf_two_bar_body", int(ltf_hit["t"]) + int(ltf_step)
    elif htf_hit:
        trigger, trigger_ms = "htf_first_close", int(htf_hit["t"]) + int(htf_step)

    allow_open = bool(gates_passed) and (not blocked) and trigger is not None
    zone = micro_concession_zone(side=side_s, neck=dyn_neck, stop=stop_f, entry=official_entry)
    ceiling = rr_one_price(stop_f, tp_f)
    fib_hit = bool(reached_fib10) or path_touched_fib10(
        side=side_s, bars=(ltf_bars or []) + (htf_bars or []), fib10=fib10, tb_ms=tb_ms,
    )
    guard = no_chase_guard(
        side=side_s, price=px, neck=dyn_neck, stop=stop_f, tp1=tp_f,
        fib10=fib10, reached_fib10=fib_hit, entry=official_entry,
    )
    limit_ref = zone.get("limit_ref") if zone.get("ok") else official_entry
    split = split_plan(
        tf=tf_s, side=side_s, neck=dyn_neck, stop=stop_f, tp1=tp_f,
        entry_ref=limit_ref, yellow=yellow, tailwind=tailwind, tranche1_frac=tranche1_frac,
    )

    start_ms = window_open_ms if window_open_ms is not None else trigger_ms
    reclaim = None
    if allow_open or window_open_ms is not None:
        reclaim = find_ltf_reclaim_cancel(
            ltf_bars or [], side=side_s, neck_fn=neck_fn, start_ms=start_ms,
        )
    timeout = False
    if start_ms is not None and now_ms is not None:
        timeout = int(now_ms) >= int(start_ms) + int(WINDOW_TIMEOUT_HTF_BARS) * int(htf_step)
    cancel_reason = None
    if reclaim:
        cancel_reason = "ltf_body_reclaim"
    elif fib_hit:
        cancel_reason = "fib10"
    elif timeout:
        cancel_reason = "window_timeout"

    window_open = bool(allow_open) and cancel_reason is None
    return {
        "ok": True,
        "notify_only": True,
        "places_orders": False,
        "tf": tf_s,
        "ltf_tf": ltf_tf,
        "side": side_s,
        "gates_passed": bool(gates_passed),
        "plan_b_blocked": blocked,
        "plan_b_yellow": yellow,
        "tailwind": tailwind,
        "dynamic_neck": dyn_neck,
        "official_stop": stop_f,
        "official_stop_locked": True,
        "stop_formula": "RS ± 0.5×ATR",
        "never_ltf_narrow_stop": True,
        "tp1": tp_f,
        "official_entry": official_entry,
        "price": px,
        "micro_concession": zone,
        "rr_ceiling": ceiling,
        "rr_min": RR_MIN,
        "no_chase": guard,
        "forbid_chase": bool(guard.get("forbid_chase")),
        "split": split,
        "trigger": trigger,
        "trigger_ms": trigger_ms,
        "htf_first_close": htf_hit,
        "ltf_two_bar": ltf_hit,
        "window_open": window_open,
        "allow_open": allow_open,
        "cancel_reason": cancel_reason,
        "reclaim": reclaim,
        "reached_fib10": fib_hit,
        "timeout": timeout,
        "window_timeout_htf_bars": WINDOW_TIMEOUT_HTF_BARS,
        "param_mark": PARAM_MARK,
        "audit_key": AUDIT_KEY,
    }


def evaluate_ticket_preentry(
    x: dict,
    htf_bars: list | None,
    ltf_bars: list | None,
    ticket_state: dict | None = None,
    *,
    now_ms: int | None = None,
) -> dict:
    x = x or {}
    ts = ticket_state if isinstance(ticket_state, dict) else {}
    row = _row_of(x)
    side = _ticket_side(x)
    tf = x.get("tf") or x.get("timeframe") or row.get("timeframe") or "15m"
    fib = x.get("fib_ext") or row.get("fib_ext") or {}
    fib10 = fib.get("1.0") if isinstance(fib, dict) else None
    snap = evaluate_preentry(
        tf=tf,
        side=side,
        neck=x.get("neck") or row.get("neck") or x.get("entry"),
        stop=x.get("stop") or row.get("stop"),
        tp1=x.get("tp1") or x.get("target_1h") or row.get("target_1h") or row.get("tp1"),
        entry=x.get("entry") or x.get("official_entry") or row.get("official_entry") or row.get("entry"),
        price=x.get("current") or row.get("current"),
        fib10=fib10,
        reached_fib10=bool(ts.get("reached_fib10")),
        htf_bars=htf_bars,
        ltf_bars=ltf_bars,
        tb_ms=x.get("tb") or row.get("tb"),
        now_ms=now_ms,
        t1=x.get("t1") or row.get("t1"),
        y1=x.get("y1") or row.get("y1"),
        t2=x.get("t2") or row.get("t2"),
        y2=x.get("y2") or row.get("y2"),
        row=row,
        gates_passed=True,
        window_open_ms=ts.get("ltf_preentry_trigger_ms"),
    )
    return snap


def persist_snapshot(ticket_state: dict, snap: dict) -> None:
    if not isinstance(ticket_state, dict) or not isinstance(snap, dict):
        return
    ticket_state["ltf_preentry_snapshot"] = {
        k: snap.get(k)
        for k in (
            "tf", "ltf_tf", "side", "dynamic_neck", "official_stop", "rr_ceiling",
            "micro_concession", "split", "trigger", "trigger_ms", "window_open",
            "cancel_reason", "forbid_chase", "no_chase", "plan_b_yellow",
            "plan_b_blocked", "reached_fib10", "param_mark",
        )
    }
    # T-95：独立持久化 ltf_two_bar 是否出现过（htf_first_close 先触发时 trigger 会掩盖它）。
    _two = snap.get("ltf_two_bar")
    ticket_state["ltf_preentry_snapshot"]["ltf_two_bar"] = bool(_two) if not isinstance(_two, dict) else bool(_two)
    if isinstance(_two, dict) and _two:
        ticket_state["ltf_preentry_snapshot"]["ltf_two_bar_detail"] = {
            k: _two.get(k) for k in ("trigger", "t", "close", "neck") if k in _two
        }

    if snap.get("window_open") or snap.get("allow_open"):
        ticket_state["ltf_preentry_window_open"] = bool(snap.get("window_open"))
        if snap.get("trigger"):
            ticket_state["ltf_preentry_trigger"] = snap.get("trigger")
        if snap.get("trigger_ms") is not None:
            ticket_state.setdefault("ltf_preentry_trigger_ms", snap.get("trigger_ms"))
    if snap.get("cancel_reason"):
        ticket_state["ltf_preentry_cancelled"] = True
        ticket_state["ltf_preentry_cancel_reason"] = snap.get("cancel_reason")
        ticket_state["ltf_preentry_window_open"] = False


def _px(v) -> str:
    x = _f(v)
    return "—" if x is None else f"{x:.8g}"


def format_notify_lines(snap: dict, *, side: str | None = None) -> list[str]:
    """Concise Chinese wording for tickets / notifications. Notify-only."""
    if not isinstance(snap, dict):
        return []
    side_s = _norm_side(side or snap.get("side"))
    chase = "不追多" if side_s == "long" else "不追空"
    ltf = snap.get("ltf_tf") or ""
    tf = snap.get("tf") or ""
    zone = snap.get("micro_concession") or {}
    split = snap.get("split") or {}
    guard = snap.get("no_chase") or {}
    rr = split.get("rr_at_entry")
    if rr is None:
        rr = rr_at(split.get("entry_ref") or snap.get("official_entry"), snap.get("official_stop"), snap.get("tp1"))
    if rr is None:
        rr = rr_at(snap.get("official_entry"), snap.get("official_stop"), snap.get("tp1"))
    rr_s = f"{float(rr):.2f}" if rr is not None else "—"
    lev = ((split.get("leverage") or {}) if isinstance(split.get("leverage"), dict) else {})
    lev_s = str(lev.get("leverage") or "—")
    budget = (split.get("budget") or {})
    lines = [
        f"大周期定骨架、官方止损锁定 {_px(snap.get('official_stop'))}（{snap.get('stop_formula') or 'RS ± 0.5×ATR'}），不改用小周期窄止损。",
        f"小周期前置回踩窗口（{tf}→{ltf}）：动态颈线 {_px(snap.get('dynamic_neck'))}。",
        (
            f"微让价限价区 {_px(zone.get('zone_lo'))}–{_px(zone.get('zone_hi'))}"
            f"（止损距 {int(CONCESSION_LO*100)}%–{int(CONCESSION_HI*100)}%，{PARAM_MARK}），"
            f"挂单参考 {_px(zone.get('limit_ref'))}。"
        ),
        f"RR=1.0 上限价 {_px(snap.get('rr_ceiling'))}｜盈亏比 {rr_s}。",
        (
            f"40/60 拆单{REF_MARK}（{PARAM_MARK}，只通知不下单）："
            f"第一笔 {int(float(split.get('tranche1_frac') or TRANCHE1_FRAC)*100)}% "
            f"小周期贴颈回踩限价；"
            f"第二笔 {int(float(split.get('tranche2_frac') or TRANCHE2_FRAC)*100)}% "
            f"本周期确认加仓；"
            f"仓位参考（双所账户总净值）逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%。"
        ),
        f"按实际入场参考重算最高安全整数杠杆 {lev_s}×（强平缓冲 ≥{BUFFER_MULT:.2f}×）。",
    ]
    if snap.get("plan_b_yellow"):
        lines.append("方案 B 黄牌：仓位参考逆风黄牌 4%（双所账户总净值）。")
    elif snap.get("tailwind"):
        lines.append("顺风：仓位参考常规顺风 8%（双所账户总净值；既有档位上限更低时取更低）。")
    if snap.get("forbid_chase") or guard.get("forbid_chase"):
        why = "、".join(guard.get("reasons") or []) or "no_chase"
        lines.append(f"禁止追价（{why}）：现价已越过 RR=1.0 上限、偏离颈线超过止损距 15%、或已触 fib 1.0。{chase}，不市价追。")
    else:
        lines.append(f"未回踩不追；仅在微让价区挂限价{REF_MARK}。{chase}。")
    if snap.get("cancel_reason") == "ltf_body_reclaim":
        lines.append("小周期放量实体收回颈线内侧，立即撤销未成交拆单并作废本窗口。")
    elif snap.get("cancel_reason") == "fib10":
        lines.append("已触 fib 1.0，剩余未成交拆单自动撤销。")
    elif snap.get("cancel_reason") == "window_timeout":
        lines.append("回踩窗口超时，剩余未成交拆单自动撤销。")
    lines.append("只通知不下单。")
    return lines


def attach_to_row(row: dict, *, htf_bars=None, ltf_bars=None, now_ms=None) -> dict:
    """Stamp structured read-only fields onto a scan / ticket row."""
    if not isinstance(row, dict):
        return row
    try:
        snap = evaluate_ticket_preentry(row, htf_bars, ltf_bars, {}, now_ms=now_ms)
        row[AUDIT_KEY] = snap
        row["ltf_preentry_dynamic_neck"] = snap.get("dynamic_neck")
        row["ltf_preentry_concession"] = snap.get("micro_concession")
        row["ltf_preentry_rr_ceiling"] = snap.get("rr_ceiling")
        row["ltf_preentry_split"] = snap.get("split")
        row["ltf_preentry_trigger"] = snap.get("trigger")
        row["ltf_preentry_window_open"] = snap.get("window_open")
        row["ltf_preentry_cancel_reason"] = snap.get("cancel_reason")
        row["ltf_preentry_forbid_chase"] = snap.get("forbid_chase")
        row["ltf_preentry_lines"] = format_notify_lines(snap, side=snap.get("side"))
    except Exception:
        pass
    return row


def mirror_price(p, pivot: float) -> float:
    return float(pivot) - float(p)


def flip_snapshot_prices(snap: dict, pivot: float) -> dict:
    """Price-flip a snapshot for long/short mirror invariance checks."""
    out = dict(snap)
    for k in ("dynamic_neck", "official_stop", "tp1", "official_entry", "price", "rr_ceiling"):
        if out.get(k) is not None:
            out[k] = mirror_price(out[k], pivot)
    zone = dict(out.get("micro_concession") or {})
    for k in ("neck", "zone_near", "zone_far", "zone_lo", "zone_hi", "limit_ref"):
        if zone.get(k) is not None:
            zone[k] = mirror_price(zone[k], pivot)
    if zone.get("zone_lo") is not None and zone.get("zone_hi") is not None:
        lo, hi = zone["zone_lo"], zone["zone_hi"]
        zone["zone_lo"], zone["zone_hi"] = min(lo, hi), max(lo, hi)
    out["micro_concession"] = zone
    guard = dict(out.get("no_chase") or {})
    if guard.get("rr_ceiling") is not None:
        guard["rr_ceiling"] = mirror_price(guard["rr_ceiling"], pivot)
    if guard.get("price") is not None:
        guard["price"] = mirror_price(guard["price"], pivot)
    out["no_chase"] = guard
    split = dict(out.get("split") or {})
    if split.get("entry_ref") is not None:
        split["entry_ref"] = mirror_price(split["entry_ref"], pivot)
    if split.get("official_stop") is not None:
        split["official_stop"] = mirror_price(split["official_stop"], pivot)
    out["split"] = split
    out["side"] = "long" if _norm_side(snap.get("side")) == "short" else "short"
    return out
