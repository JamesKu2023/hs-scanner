"""Shared synthetic market builders for engine tests."""

from __future__ import annotations

from research_lab.data_loader import Bar, FundingEvent, MarketData, SymbolData
from research_lab.strategies.base import SignalIntent
from research_lab.tests.conftest import TF_MS, make_bar, trending_daily


class ScriptedStrategy:
    def __init__(self, name: str, signals: list[SignalIntent]):
        self.NAME = name
        self.DEFAULT_PARAMS = {}
        self._signals = signals

    def generate_signals(self, symbol, bars, closed_1d_fn, btc_regime_fn, params):
        return [s for s in self._signals if s.symbol == symbol]


def constant_bars(n: int, start_ms: int, tf: str, px: float, width: float = 0.2, vol: float = 100.0) -> list[Bar]:
    bars = []
    t = start_ms
    for _ in range(n):
        bars.append(make_bar(t, tf, px, px + width, px - width, px, vol))
        t += TF_MS[tf]
    return bars


def market_from_bars(
    symbol_bars: dict[str, list[Bar]],
    *,
    tf: str = "4h",
    daily: dict[str, list[Bar]] | None = None,
    funding: dict[str, list[FundingEvent]] | None = None,
    btc_daily: list[Bar] | None = None,
) -> MarketData:
    start = min(b[0].open_time for b in symbol_bars.values())
    symbols = {}
    for sym, bars in symbol_bars.items():
        d = (daily or {}).get(sym) or trending_daily(80, start - 80 * TF_MS["1d"], bars[0].close, 0.0)
        f = (funding or {}).get(sym, [])
        symbols[sym] = SymbolData(symbol=sym, bars=bars, daily=d, funding=f)
    if btc_daily is None:
        btc_daily = trending_daily(80, start - 80 * TF_MS["1d"], 40000.0, 0.004)
    return MarketData(data_dir="synthetic", tf=tf, symbols=symbols, btc_daily=btc_daily)


def short_signal(symbol: str, bar_index: int, bar: Bar, stop: float, strategy: str = "scripted", **kwargs) -> SignalIntent:
    payload = dict(
        bar_index=bar_index,
        signal_time_ms=bar.close_time,
        symbol=symbol,
        strategy=strategy,
        side="short",
        stop_price=stop,
        tp1_r=2.0,
        tp1_frac=0.5,
        be_buffer_pct=0.0035,
        trail_donchian_n=10,
        cooldown_bars=12,
        meta={},
    )
    payload.update(kwargs)
    return SignalIntent(**payload)


def long_signal(symbol: str, bar_index: int, bar: Bar, stop: float, strategy: str = "scripted", **kwargs) -> SignalIntent:
    payload = dict(
        bar_index=bar_index,
        signal_time_ms=bar.close_time,
        symbol=symbol,
        strategy=strategy,
        side="long",
        stop_price=stop,
        tp1_r=2.0,
        tp1_frac=0.5,
        be_buffer_pct=0.0035,
        trail_donchian_n=10,
        cooldown_bars=0,
        meta={},
    )
    payload.update(kwargs)
    return SignalIntent(**payload)
