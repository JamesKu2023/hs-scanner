"""v5.1-SHORT benchmark plugin.

Short-only compression breakdown with BTC daily regime, symbol daily EMA
stack, 12-bar box, 20-bar low break, bearish body, and volume confirmation.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from research_lab.indicators import atr_wilder, ema_series
from research_lab.strategies.base import BtcRegimeFn, Closed1dFn, SignalIntent

NAME = "v5.1-SHORT"
DEFAULT_PARAMS: dict[str, Any] = {
    "tf": "4h",
    "box_n": 12,
    "box_atr_mult": 3.0,
    "breakdown_n": 20,
    "body_ratio_min": 0.50,
    "vol_sma_n": 20,
    "vol_mult": 1.2,
    "atr_period": 14,
    "stop_atr_pad": 0.25,
    "tp1_r": 2.0,
    "tp1_frac": 0.5,
    "be_buffer_pct": 0.0035,
    "trail_donchian_n": 10,
    "cooldown_bars": 12,
    "ema_fast": 20,
    "ema_slow": 50,
    "min_bar_index": 55,
}


def _daily_bearish(closed_1d: Sequence[Any], ema_fast: int, ema_slow: int) -> bool:
    if len(closed_1d) < ema_slow:
        return False
    closes = [float(b.close) for b in closed_1d]
    e_fast = ema_series(closes, ema_fast)
    e_slow = ema_series(closes, ema_slow)
    c = closes[-1]
    f = e_fast[-1]
    s = e_slow[-1]
    if f is None or s is None:
        return False
    return c < f < s


def generate_signals(
    symbol: str,
    bars: Sequence[Any],
    closed_1d_fn: Closed1dFn,
    btc_regime_fn: BtcRegimeFn,
    params: Mapping[str, Any],
) -> list[SignalIntent]:
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    box_n = int(p["box_n"])
    breakdown_n = int(p["breakdown_n"])
    vol_sma_n = int(p["vol_sma_n"])
    atr_period = int(p["atr_period"])
    min_bar = max(int(p.get("min_bar_index", 55)), box_n, breakdown_n, vol_sma_n, atr_period)
    if len(bars) < min_bar + 1:
        return []

    atr = atr_wilder(bars, atr_period)
    signals: list[SignalIntent] = []
    n_bars = len(bars)
    for i in range(min_bar, n_bars):
        # Baseline only emits a signal when the next bar exists for entry.
        if i + 1 >= n_bars:
            continue
        bar = bars[i]
        atr_prev = atr[i - 1]
        if atr_prev is None or atr_prev <= 0:
            continue
        close_time = int(bar.close_time)
        regime = btc_regime_fn(close_time)
        if regime == "range":
            continue
        closed_1d = closed_1d_fn(close_time)
        if not _daily_bearish(closed_1d, int(p["ema_fast"]), int(p["ema_slow"])):
            continue

        # Box window excludes the signal bar: range(i - box_n, i).
        box_slice_h = [float(bars[j].high) for j in range(i - box_n, i)]
        box_slice_l = [float(bars[j].low) for j in range(i - box_n, i)]
        box_high = max(box_slice_h)
        box_low = min(box_slice_l)
        box12 = box_high - box_low
        if box12 > float(p["box_atr_mult"]) * float(atr_prev):
            continue

        prior_low = min(float(bars[j].low) for j in range(i - breakdown_n, i))
        if not (float(bar.close) < prior_low):
            continue

        high = float(bar.high)
        low = float(bar.low)
        opn = float(bar.open)
        close = float(bar.close)
        if high <= low:
            continue
        body_ratio = (opn - close) / (high - low)
        if body_ratio < float(p["body_ratio_min"]):
            continue

        prev_vol = [float(bars[j].volume) for j in range(i - vol_sma_n, i)]
        sma_vol = sum(prev_vol) / float(vol_sma_n)
        if sma_vol <= 0 or float(bar.volume) < float(p["vol_mult"]) * sma_vol:
            continue

        stop = box_high + float(p["stop_atr_pad"]) * float(atr_prev)
        signals.append(
            SignalIntent(
                bar_index=i,
                signal_time_ms=close_time,
                symbol=symbol,
                strategy=NAME,
                side="short",
                stop_price=stop,
                tp1_r=float(p["tp1_r"]),
                tp1_frac=float(p["tp1_frac"]),
                be_buffer_pct=float(p["be_buffer_pct"]),
                trail_donchian_n=int(p["trail_donchian_n"]),
                cooldown_bars=int(p["cooldown_bars"]),
                meta={
                    "regime": regime,
                    "box12": box12,
                    "atr14": float(atr_prev),
                    "prior_low": prior_low,
                    "body_ratio": body_ratio,
                    "sma_vol": sma_vol,
                },
            )
        )
    return signals
