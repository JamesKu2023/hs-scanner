"""Low-timeframe bar order, EMA price-deviation guard, and one MACD text source.

OKX candles arrive newest-first. Indicators must see ascending, de-duplicated
timestamps. EMA9/EMA21 values that drift more than 25% from the reference price
are dropped and logged. MACD wording and histogram direction come from the same
(hist_prev, hist_now, dif, dea) tuple so a notice cannot say 翻红/金叉 and 由正转负
in the same breath.
"""
from __future__ import annotations

import logging

LOG = logging.getLogger("ltf_indicator_guard")
EMA_DEV_MAX = 0.25


def normalize_bars(bars: list | None) -> list:
    """Sort by timestamp ascending and drop duplicate opens. Keeps the last copy."""
    if not bars:
        return []
    by_ts: dict[int, list] = {}
    for b in bars:
        if not b:
            continue
        try:
            ts = int(b[0])
        except (TypeError, ValueError, IndexError):
            continue
        by_ts[ts] = list(b)
    return [by_ts[k] for k in sorted(by_ts)]


def prepare_ltf_bars(bars: list | None) -> list:
    """Ascending, de-duplicated bars. Every LTF indicator entry must call this first."""
    return normalize_bars(bars)


def closes_from_bars(bars: list | None) -> tuple[list, list[float]]:
    ready = prepare_ltf_bars(bars)
    closes: list[float] = []
    for b in ready:
        try:
            closes.append(float(b[4]))
        except (TypeError, ValueError, IndexError):
            continue
    return ready, closes


def guarded_ema_from_bars(bars: list | None, period: int, *, name: str | None = None, log=None) -> float | None:
    """Sort/dedupe, compute EMA, then drop values more than 25% from the last close."""
    _ready, closes = closes_from_bars(bars)
    if not closes or period <= 0 or len(closes) < 1:
        return None
    ema = None
    if len(closes) >= period:
        k = 2.0 / (period + 1.0)
        ema = sum(closes[:period]) / period
        for v in closes[period:]:
            ema = v * k + ema * (1.0 - k)
    return guard_ema(ema, closes[-1], name=name or f"EMA{period}", log=log)


def guard_ema(value, ref_price, *, name: str = "EMA", log=None) -> float | None:
    """Return the EMA, or None when it deviates from the reference price by > 25%."""
    if value is None or ref_price is None:
        return None
    try:
        ema = float(value)
        px = float(ref_price)
    except (TypeError, ValueError):
        return None
    if px == 0 or ema != ema or px != px:
        return None
    dev = abs(ema - px) / abs(px)
    if dev > EMA_DEV_MAX:
        msg = (
            f"{name} dirty value dropped: ema={ema:.8g} ref={px:.8g} "
            f"rel_dev={dev:.2%} > {EMA_DEV_MAX:.0%}"
        )
        if log:
            log(msg)
        else:
            LOG.warning(msg)
        return None
    return ema


def describe_macd(hist_prev, hist_now, dif=None, dea=None, *, side: str = "short") -> dict:
    """Single source for MACD wording and histogram direction.

    side=short describes the bearish reading used by 头肩顶做空.
    side=long is the mirror used by 倒头肩做多.
    """
    out = {
        "hist_prev": None if hist_prev is None else float(hist_prev),
        "hist_now": None if hist_now is None else float(hist_now),
        "dif": None if dif is None else float(dif),
        "dea": None if dea is None else float(dea),
        "hist_rising": None,
        "text": "",
        "flip": None,
    }
    if hist_prev is None or hist_now is None:
        out["text"] = "MACD样本不足"
        return out
    hp, hn = float(hist_prev), float(hist_now)
    out["hist_rising"] = hn > hp
    long_side = str(side).lower() == "long"
    # Histogram sign flip is authoritative. DIF/DEA only names the cross when it agrees.
    if hp > 0 and hn <= 0:
        # Bearish histogram flip: 柱由正转负. Short calls this 翻绿/死叉; long mirror is the opposite event.
        if long_side:
            out["text"] = "MACD柱翻绿/死叉（柱由正转负）"
            out["flip"] = "bear_flip"
        else:
            out["text"] = "MACD柱翻绿/死叉（柱由正转负）"
            out["flip"] = "bear_flip"
    elif hp < 0 and hn >= 0:
        out["text"] = "MACD柱翻红/金叉（柱由负转正）"
        out["flip"] = "bull_flip"
    elif hn > hp:
        out["text"] = "MACD柱伸长" if hn >= 0 else "MACD柱缩短"
    elif hn < hp:
        out["text"] = "MACD柱缩短" if hn >= 0 else "MACD柱伸长"
    else:
        out["text"] = "MACD柱持平"
    if dif is not None and dea is not None:
        d, e = float(dif), float(dea)
        if out["flip"] == "bear_flip" and not (d <= e):
            # Cross has not confirmed; keep the histogram clause, do not claim the opposite.
            out["text"] = "MACD柱由正转负"
        elif out["flip"] == "bull_flip" and not (d >= e):
            out["text"] = "MACD柱由负转正"
    # Side only selects which flip is the trade-direction confirmation. The words
    # themselves stay tied to the histogram sign so 翻红 never pairs with 由正转负.
    if long_side and out["flip"] == "bear_flip":
        out["confirms_trade"] = False
    elif (not long_side) and out["flip"] == "bull_flip":
        out["confirms_trade"] = False
    else:
        out["confirms_trade"] = out["flip"] is not None
    out["hist_dir"] = "up" if hn > hp else ("down" if hn < hp else "flat")
    return out


def macd_note_for_evidence(hist_prev, hist_now, dif=None, dea=None, *, side: str = "short") -> str | None:
    """Note used by LTF evidence. Short wants a bearish flip; long wants a bullish flip."""
    desc = describe_macd(hist_prev, hist_now, dif, dea, side=side)
    if str(side).lower() == "long":
        if desc.get("flip") == "bull_flip":
            return desc["text"]
        return None
    if desc.get("flip") == "bear_flip":
        return desc["text"]
    return None
