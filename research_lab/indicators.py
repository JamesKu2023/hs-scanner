"""Pure-Python indicators used by research_lab strategies and the engine."""

from __future__ import annotations

from typing import Sequence


def ema_series(vals: Sequence[float], period: int) -> list[float | None]:
    """EMA with SMA seed at the first index where ``i + 1 == period``.

    Bars before the seed are ``None``. ``alpha = 2 / (period + 1)``.
    """
    n = len(vals)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    seed = sum(float(vals[i]) for i in range(period)) / float(period)
    out[period - 1] = seed
    alpha = 2.0 / (period + 1.0)
    prev = seed
    for i in range(period, n):
        prev = alpha * float(vals[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def sma_series(vals: Sequence[float], period: int) -> list[float | None]:
    """Simple moving average; ``None`` until ``period`` samples exist."""
    n = len(vals)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    window = 0.0
    for i, v in enumerate(vals):
        window += float(v)
        if i >= period:
            window -= float(vals[i - period])
        if i + 1 >= period:
            out[i] = window / float(period)
    return out


def true_ranges(bars: Sequence[object]) -> list[float]:
    """True range series. ``bars[i]`` must expose ``high``, ``low``, ``close``."""
    out: list[float] = []
    prev_close: float | None = None
    for bar in bars:
        high = float(bar.high)  # type: ignore[attr-defined]
        low = float(bar.low)  # type: ignore[attr-defined]
        close = float(bar.close)  # type: ignore[attr-defined]
        if prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        out.append(tr)
        prev_close = close
    return out


def atr_wilder(bars: Sequence[object], period: int = 14) -> list[float | None]:
    """Wilder ATR seeded by the SMA of the first ``period`` true ranges."""
    n = len(bars)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    trs = true_ranges(bars)
    seed = sum(trs[:period]) / float(period)
    out[period - 1] = seed
    prev = seed
    for i in range(period, n):
        prev = (prev * (period - 1) + trs[i]) / float(period)
        out[i] = prev
    return out


def btc_regime(c: float, e20: float, e50: float, ret20: float) -> str:
    """Three-state BTC daily regime used by the v5.1 short gate."""
    if c > e50 and e20 > e50 and ret20 > 0.05:
        return "bull"
    if c < e50 and e20 < e50 and ret20 < -0.05:
        return "bear"
    return "range"


def last_defined(series: Sequence[float | None]) -> float | None:
    for value in reversed(series):
        if value is not None:
            return float(value)
    return None
