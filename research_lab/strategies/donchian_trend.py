"""Minimal 3-parameter trend-following template.

Parameters: ``donchian_n``, ``atr_mult``, ``ema_period``.
Macro direction is the last closed daily close vs daily EMA.
Entry is an N-bar Donchian breakout on the trading timeframe.
Initial stop and trailing stop are ``atr_mult * ATR``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from research_lab.indicators import atr_wilder, ema_series
from research_lab.strategies.base import BtcRegimeFn, Closed1dFn, SignalIntent

NAME = "donchian_trend"
DEFAULT_PARAMS: dict[str, Any] = {
    "donchian_n": 20,
    "atr_mult": 2.0,
    "ema_period": 50,
    "atr_period": 14,
    "cooldown_bars": 0,
}


def _macro_side(closed_1d: Sequence[Any], ema_period: int) -> str | None:
    if len(closed_1d) < ema_period:
        return None
    closes = [float(b.close) for b in closed_1d]
    ema = ema_series(closes, ema_period)
    last = ema[-1]
    if last is None:
        return None
    c = closes[-1]
    if c > last:
        return "long"
    if c < last:
        return "short"
    return None


def generate_signals(
    symbol: str,
    bars: Sequence[Any],
    closed_1d_fn: Closed1dFn,
    btc_regime_fn: BtcRegimeFn,
    params: Mapping[str, Any],
) -> list[SignalIntent]:
    del btc_regime_fn  # template uses symbol daily EMA, not BTC regime
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    n = int(p["donchian_n"])
    atr_period = int(p["atr_period"])
    atr_mult = float(p["atr_mult"])
    ema_period = int(p["ema_period"])
    warmup = max(n, atr_period) + 1
    if len(bars) < warmup:
        return []

    atr = atr_wilder(bars, atr_period)
    signals: list[SignalIntent] = []
    for i in range(warmup - 1, len(bars)):
        atr_i = atr[i]
        if atr_i is None or atr_i <= 0:
            continue
        bar = bars[i]
        close_time = int(bar.close_time)
        side = _macro_side(closed_1d_fn(close_time), ema_period)
        if side is None:
            continue
        close = float(bar.close)
        if side == "long":
            channel = max(float(bars[j].high) for j in range(i - n, i))
            if not (close > channel):
                continue
            stop = close - atr_mult * float(atr_i)
        else:
            channel = min(float(bars[j].low) for j in range(i - n, i))
            if not (close < channel):
                continue
            stop = close + atr_mult * float(atr_i)
        signals.append(
            SignalIntent(
                bar_index=i,
                signal_time_ms=close_time,
                symbol=symbol,
                strategy=NAME,
                side=side,
                stop_price=stop,
                tp1_r=None,
                tp1_frac=0.0,
                be_buffer_pct=0.0,
                trail_donchian_n=None,
                cooldown_bars=int(p["cooldown_bars"]),
                meta={
                    "trail_mode": "atr",
                    "atr_mult": atr_mult,
                    "atr": float(atr_i),
                    "channel": channel,
                    "macro": side,
                },
            )
        )
    return signals
