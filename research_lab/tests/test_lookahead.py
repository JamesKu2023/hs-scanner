from __future__ import annotations

from research_lab.data_loader import Bar, make_closed_1d_fn
from research_lab.engine import BtcRegimeLookup
from research_lab.strategies import donchian_trend, v51_short
from research_lab.tests.conftest import TF_MS, make_bar, trending_daily
from research_lab.tests.helpers import constant_bars


START = 1_704_067_200_000


def _mutate_future(bars: list[Bar], after_index: int) -> list[Bar]:
    out = []
    for i, b in enumerate(bars):
        if i > after_index:
            out.append(Bar(b.open_time, b.close_time, b.open * 1.5, b.high * 1.8, b.low * 0.5, b.close * 1.4, b.volume * 9))
        else:
            out.append(b)
    return out


def test_v51_future_bars_cannot_change_signal_at_i() -> None:
    daily_start = START - 90 * TF_MS["1d"]
    btc_daily = trending_daily(90, daily_start, 30000.0, 0.006)  # bull regime
    sym_daily = trending_daily(90, daily_start, 200.0, -0.006)  # bearish stack
    bars = constant_bars(80, START, "4h", 100.0, width=0.15, vol=100.0)
    # Build a compression breakdown at i=60 (v5.1 warmup is 55).
    i = 60
    # Keep box tight; breakdown close below prior 20 lows (~99.85).
    bars[i] = make_bar(bars[i].open_time, "4h", 99.95, 100.00, 99.60, 99.62, 220.0)
    closed_fn = make_closed_1d_fn(sym_daily)
    regime_fn = BtcRegimeLookup(btc_daily)
    base = v51_short.generate_signals("AAAUSDT", bars, closed_fn, regime_fn, v51_short.DEFAULT_PARAMS)
    mutated = _mutate_future(bars, i)
    after = v51_short.generate_signals("AAAUSDT", mutated, closed_fn, regime_fn, v51_short.DEFAULT_PARAMS)
    base_i = [s for s in base if s.bar_index == i]
    after_i = [s for s in after if s.bar_index == i]
    assert base_i, "fixture must emit a v5.1 signal at bar i"
    assert [(s.bar_index, s.stop_price, s.side) for s in base_i] == [
        (s.bar_index, s.stop_price, s.side) for s in after_i
    ]
    # Future mutation must not rewrite earlier decisions either.
    base_prev = [(s.bar_index, round(s.stop_price, 10)) for s in base if s.bar_index <= i]
    after_prev = [(s.bar_index, round(s.stop_price, 10)) for s in after if s.bar_index <= i]
    assert base_prev == after_prev


def test_donchian_future_bars_cannot_change_signal_at_i() -> None:
    daily_start = START - 90 * TF_MS["1d"]
    daily = trending_daily(90, daily_start, 100.0, 0.004)
    bars = constant_bars(40, START, "4h", 100.0, width=0.2, vol=50.0)
    i = 30
    # Break above prior 20 highs.
    bars[i] = make_bar(bars[i].open_time, "4h", 100.2, 102.0, 100.1, 101.8, 80.0)
    closed_fn = make_closed_1d_fn(daily)
    regime_fn = lambda _t: "bull"
    params = dict(donchian_trend.DEFAULT_PARAMS)
    base = donchian_trend.generate_signals("AAAUSDT", bars, closed_fn, regime_fn, params)
    after = donchian_trend.generate_signals("AAAUSDT", _mutate_future(bars, i), closed_fn, regime_fn, params)
    assert [(s.bar_index, s.side) for s in base if s.bar_index <= i] == [
        (s.bar_index, s.side) for s in after if s.bar_index <= i
    ]
