"""Valid-break action line: 贴颈可入 / 已离开挂回踩 / 已兑现放弃.

Mirror-safe. Short and long use the same absolute-distance tests.
Does not change official stop, RR_MIN, or the silent fib-1.0 void.
"""
from __future__ import annotations

NEAR_REL = 0.003
NEAR_STOP_FRAC = 0.15
SPACE_LEFT_FRAC = 0.20


def _f(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _entry_ratio_denom(en: float, entry_denom) -> float:
    """Denominator for the |price - entry| / entry ratio.

    entry_denom, when given, is the REAL (unmirrored) official entry. Under the
    IHS-long mirror y' = P - y (P = 2*hi + 1.0) price differences are preserved
    but the mirrored entry sits near ~1, which dilutes |close - entry| / entry
    for low-priced coins. Dividing by the real entry keeps the ratio identical
    to real price space. None keeps the legacy behaviour (short side unchanged).
    """
    d = _f(entry_denom)
    if d is None:
        return abs(en)
    return abs(d)


def near_official_entry(price, entry, stop, *, entry_denom=None) -> bool:
    px, en, st = _f(price), _f(entry), _f(stop)
    if px is None or en is None or en == 0:
        return False
    dist = abs(px - en)
    denom = _entry_ratio_denom(en, entry_denom)
    if denom > 0 and dist / denom <= NEAR_REL:
        return True
    if st is None:
        return False
    return dist <= NEAR_STOP_FRAC * abs(st - en)


def fib_space_exhausted(price, entry, fib10) -> bool:
    """True when remaining room from price to fib 1.0 is < 20% of |entry - fib 1.0|."""
    px, en, f1 = _f(price), _f(entry), _f(fib10)
    if px is None or en is None or f1 is None:
        return False
    full = abs(en - f1)
    if full <= 0:
        return False
    remain = abs(px - f1)
    return (remain / full) < SPACE_LEFT_FRAC


def classify_break_action(*, price, entry, stop, fib10=None, reached_fib10: bool = False,
                          entry_denom=None) -> str:
    """Return neck_ok | left | space_exhausted | fib_void.

    entry_denom: optional REAL official entry used only as the denominator of the
    <=0.3% proximity ratio when price/entry/stop are mirrored (IHS long).
    """
    if reached_fib10:
        return "fib_void"
    if fib_space_exhausted(price, entry, fib10):
        return "space_exhausted"
    if near_official_entry(price, entry, stop, entry_denom=entry_denom):
        return "neck_ok"
    return "left"


def wind_label(row: dict | None, side: str) -> str:
    row = row or {}
    if side == "long":
        flag = row.get("htf_supports_long")
        if flag is True:
            return "顺风"
        if flag is False:
            return "逆风"
    else:
        flag = row.get("htf_supports_short")
        if flag is True:
            return "顺风"
        if flag is False:
            return "逆风"
    btc = str(row.get("btc_wind") or row.get("btc_line") or "")
    if "逆" in btc:
        return "逆风"
    if "顺" in btc:
        return "顺风"
    return "顺逆风待核"


def first_tier_u(tf: str | None) -> str:
    t = str(tf or "15m").lower()
    if t == "4h":
        return "50"
    if t == "1h":
        return "30"
    return "10"


def action_first_line(
    *,
    action: str,
    side: str,
    entry,
    stop,
    price,
    tf: str | None,
    wind: str,
    limit_px=None,
) -> str:
    chase = "不追多" if str(side).lower() == "long" else "不追空"
    tier = first_tier_u(tf)
    px_s = "" if price is None else f"{float(price):.8g}"
    en_s = "" if entry is None else f"{float(entry):.8g}"
    lim = limit_px if limit_px is not None else entry
    lim_s = "" if lim is None else f"{float(lim):.8g}"
    if action == "neck_ok":
        return (
            f"{wind}｜贴颈可入｜官方入场 {en_s}｜挂单价 {lim_s}｜"
            f"仓位参考（双所账户总净值）逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%｜现价/收盘 {px_s}"
        )
    if action == "space_exhausted":
        return (
            f"{wind}｜已兑现放弃｜官方入场 {en_s}｜"
            f"现价/收盘 {px_s}｜距 fib 1.0 剩余空间不足 20%，降级不主推"
        )
    return (
        f"{wind}｜已离开，不追市价 → 挂 0.50/0.618 回踩单，先触 fib 1.0 或超时即撤｜"
        f"{chase}｜官方入场 {en_s}｜现价/收盘 {px_s}｜第一档仅在回踩成交后启用 {tier}U"
    )


def in_retest_zone(price, entry, fib618, *, entry_denom=None) -> bool:
    px, en, f6 = _f(price), _f(entry), _f(fib618)
    if px is None or en is None:
        return False
    if f6 is None:
        # Without 0.618, the zone collapses to the neck-proximity band around entry.
        denom = _entry_ratio_denom(en, entry_denom)
        within_1pct = denom > 0 and abs(px - en) / denom <= 0.01
        if entry_denom is None:
            within_1pct = abs(px - en) / max(abs(en), 1e-12) <= 0.01
        return near_official_entry(px, en, None, entry_denom=entry_denom) or within_1pct
    lo, hi = (en, f6) if en <= f6 else (f6, en)
    return lo <= px <= hi
