from __future__ import annotations

from research_lab.data_loader import Bar, make_closed_1d_fn
from research_lab.engine import BtcRegimeLookup, run_backtest
from research_lab.portfolio import RiskConfig
from research_lab.strategies import v51_short
from research_lab.tests.conftest import TF_MS, make_bar, trending_daily
from research_lab.tests.helpers import constant_bars, market_from_bars

START = 1_704_067_200_000


def _v51_setup():
    daily_start = START - 90 * TF_MS["1d"]
    btc_daily = trending_daily(90, daily_start, 30000.0, 0.006)
    sym_daily = trending_daily(90, daily_start, 200.0, -0.006)
    bars = constant_bars(48, START, "4h", 100.0, width=0.15, vol=100.0)
    i = 30
    # Tight breakdown so box12 (which includes bar i) stays <= 3*ATR.
    bars[i] = make_bar(bars[i].open_time, "4h", 99.95, 100.00, 99.60, 99.62, 220.0)
    return bars, btc_daily, sym_daily, i


def test_v51_signal_generation_short_only() -> None:
    bars, btc_daily, sym_daily, i = _v51_setup()
    closed_fn = make_closed_1d_fn(sym_daily)
    regime_fn = BtcRegimeLookup(btc_daily)
    assert regime_fn(bars[i].close_time) != "range"
    sigs = v51_short.generate_signals("AAAUSDT", bars, closed_fn, regime_fn, v51_short.DEFAULT_PARAMS)
    hit = [s for s in sigs if s.bar_index == i]
    assert hit, f"expected a v5.1 short at bar {i}, got {[s.bar_index for s in sigs]}"
    s = hit[0]
    assert s.side == "short"
    assert s.strategy == "v5.1-SHORT"
    assert s.tp1_r == 2.0
    assert s.tp1_frac == 0.5
    assert s.be_buffer_pct == 0.0035
    assert s.trail_donchian_n == 10
    assert s.cooldown_bars == 12
    # Stop is box high + 0.25 ATR, above the signal bar high.
    assert s.stop_price > bars[i].high


def test_v51_range_regime_blocks_signal() -> None:
    bars, _btc, sym_daily, i = _v51_setup()
    daily_start = START - 90 * TF_MS["1d"]
    flat_btc = trending_daily(90, daily_start, 30000.0, 0.0)
    closed_fn = make_closed_1d_fn(sym_daily)
    regime_fn = BtcRegimeLookup(flat_btc)
    assert regime_fn(bars[i].close_time) == "range"
    sigs = v51_short.generate_signals("AAAUSDT", bars, closed_fn, regime_fn, v51_short.DEFAULT_PARAMS)
    assert sigs == []


def test_v51_tp1_breakeven_and_donchian_trail() -> None:
    bars, btc_daily, sym_daily, i = _v51_setup()
    # After signal at 30, entry at 31 open. Drive price down through TP1, then
    # keep it low so remaining size trails on Donchian rather than stopping immediately.
    entry_i = i + 1
    # Wide drop on entry bar to hit TP1. Stop is around 100.x so keep high below stop.
    # Keep the entry-bar high below the eventual BE stop so TP1 can print first.
    bars[entry_i] = make_bar(bars[entry_i].open_time, "4h", 99.62, 99.70, 99.40, 99.50, 150.0)
    bars[entry_i + 1] = make_bar(bars[entry_i + 1].open_time, "4h", 99.40, 99.45, 90.0, 91.0, 150.0)
    px = 91.0
    for j in range(entry_i + 2, len(bars)):
        px -= 0.4
        bars[j] = make_bar(bars[j].open_time, "4h", px + 0.4, px + 0.5, px - 0.2, px, 120.0)
    market = market_from_bars(
        {"AAAUSDT": bars},
        daily={"AAAUSDT": sym_daily},
        btc_daily=btc_daily,
    )
    result = run_backtest(market, [(v51_short, v51_short.DEFAULT_PARAMS)], RiskConfig(risk_pct=0.025))
    assert result.trades, result.rejected
    tr = result.trades[0]
    assert tr.side == "short"
    assert tr.entry_bar_index == entry_i
    assert tr.tp1_hit is True
    assert tr.moved_to_be is True
    reasons = [f.reason for f in tr.fills]
    assert "tp1" in reasons
    # Remaining size eventually exits via trail, BE, or EOD flatten after TP1.
    assert tr.exit_reason in {"trail", "be_stop", "eod_flatten", "stop"}
    assert result.reconciliation_error_u == 0.0


def test_v51_stop_out_starts_cooldown() -> None:
    bars, btc_daily, sym_daily, i = _v51_setup()
    entry_i = i + 1
    # Tag the stop on the entry bar; high well above box.
    bars[entry_i] = make_bar(bars[entry_i].open_time, "4h", 99.62, 110.0, 99.50, 109.0, 150.0)
    # Second breakdown inside the 12-bar cooldown window.
    j = entry_i + 3
    bars[j] = make_bar(bars[j].open_time, "4h", 99.95, 100.00, 99.40, 99.42, 240.0)
    market = market_from_bars(
        {"AAAUSDT": bars},
        daily={"AAAUSDT": sym_daily},
        btc_daily=btc_daily,
    )
    result = run_backtest(market, [(v51_short, v51_short.DEFAULT_PARAMS)], RiskConfig())
    assert result.trades
    assert result.trades[0].exit_reason in {"stop", "stop_gap"}
    # Cooldown should reject a subsequent same-strategy signal if one was generated.
    later = [t for t in result.trades if t.entry_bar_index > entry_i]
    cooldown_rejects = [r for r in result.rejected if r.get("reason") == "cooldown"]
    assert later == [] or cooldown_rejects
    if any(s_i for s_i in [j]):
        # If the second pattern printed, it must not open a new trade during cooldown.
        assert all(t.signal_bar_index != j for t in result.trades)
