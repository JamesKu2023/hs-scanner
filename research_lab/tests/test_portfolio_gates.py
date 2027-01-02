from __future__ import annotations

from research_lab.data_loader import Bar
from research_lab.engine import run_backtest
from research_lab.portfolio import RiskConfig
from research_lab.tests.conftest import make_bar
from research_lab.tests.helpers import (
    ScriptedStrategy,
    constant_bars,
    market_from_bars,
    short_signal,
)

START = 1_704_067_200_000


def test_cross_strategy_same_symbol_dedup() -> None:
    bars = constant_bars(10, START, "4h", 100.0)
    s1 = short_signal("AAAUSDT", 3, bars[3], stop=110.0, strategy="alpha", tp1_r=None, trail_donchian_n=None)
    s2 = short_signal("AAAUSDT", 3, bars[3], stop=111.0, strategy="beta", tp1_r=None, trail_donchian_n=None)
    market = market_from_bars({"AAAUSDT": bars})
    result = run_backtest(
        market,
        [(ScriptedStrategy("alpha", [s1]), {}), (ScriptedStrategy("beta", [s2]), {})],
        RiskConfig(),
    )
    filled = [t for t in result.trades]
    assert len(filled) == 1
    assert any(r["reason"] == "same_symbol" for r in result.rejected)


def _protect_short_path(bars: list[Bar], entry_i: int, tp_low: float, hold_px: float) -> None:
    """After entry, print TP1 on the next bar without tagging the BE stop, then hold."""
    tp_i = entry_i + 1
    # High stays near hold_px so the same bar cannot reverse through the BE stop.
    bars[tp_i] = Bar(
        bars[tp_i].open_time,
        bars[tp_i].close_time,
        hold_px + 0.2,
        hold_px + 0.25,
        tp_low,
        hold_px,
        100.0,
    )
    for i in range(tp_i + 1, len(bars)):
        bars[i] = make_bar(bars[i].open_time, "4h", hold_px, hold_px + 0.05, hold_px - 0.05, hold_px, 100.0)


def test_max_unprotected_one_then_concurrent_two_after_be() -> None:
    n = 18
    a = constant_bars(n, START, "4h", 100.0, width=0.1)
    b = constant_bars(n, START, "4h", 50.0, width=0.05)
    c = constant_bars(n, START, "4h", 25.0, width=0.02)

    # A signals on bar 2, enters bar 3, TP1 on bar 4 with high below BE (~99.65).
    a[3] = make_bar(a[3].open_time, "4h", 100.0, 100.1, 99.9, 100.0, 100.0)
    _protect_short_path(a, entry_i=3, tp_low=95.5, hold_px=96.0)

    # B signals later, enters, then also reaches TP1 / BE.
    b[7] = make_bar(b[7].open_time, "4h", 50.0, 50.05, 49.95, 50.0, 100.0)
    # B entry ~50, stop 52, 2R TP1 ~46. Low must reach TP1; high must stay below BE.
    _protect_short_path(b, entry_i=7, tp_low=45.8, hold_px=46.2)

    sig_a = short_signal("AAAUSDT", 2, a[2], stop=102.0, strategy="alpha", cooldown_bars=0)
    # While A is still unprotected (bar 3 close / bar 4 open), B is rejected.
    sig_b_early = short_signal(
        "BBBUSDT", 3, b[3], stop=52.0, strategy="beta", tp1_r=2.0, trail_donchian_n=10
    )
    # After A is protected, B can enter (signal bar 6, entry bar 7).
    sig_b = short_signal("BBBUSDT", 6, b[6], stop=52.0, strategy="beta", cooldown_bars=0)
    # C tries while A is protected but B is still unprotected.
    sig_c_while_b_unprotected = short_signal(
        "CCCUSDT", 7, c[7], stop=26.0, strategy="gamma", tp1_r=None, trail_donchian_n=None
    )
    # After both A and B are protected, C is blocked by max_concurrent=2.
    sig_c_late = short_signal(
        "CCCUSDT", 10, c[10], stop=26.0, strategy="gamma", tp1_r=None, trail_donchian_n=None
    )

    market = market_from_bars({"AAAUSDT": a, "BBBUSDT": b, "CCCUSDT": c})
    result = run_backtest(
        market,
        [
            (ScriptedStrategy("alpha", [sig_a]), {}),
            (ScriptedStrategy("beta", [sig_b_early, sig_b]), {}),
            (ScriptedStrategy("gamma", [sig_c_while_b_unprotected, sig_c_late]), {}),
        ],
        RiskConfig(max_unprotected_positions=1, max_concurrent=2),
    )
    symbols_filled = [t.symbol for t in result.trades]
    assert "AAAUSDT" in symbols_filled
    assert "BBBUSDT" in symbols_filled
    assert any(r["reason"] == "max_unprotected" for r in result.rejected)
    assert any(r["reason"] == "max_concurrent" for r in result.rejected)
    assert "CCCUSDT" not in symbols_filled
    a_tr = next(t for t in result.trades if t.symbol == "AAAUSDT")
    b_tr = next(t for t in result.trades if t.symbol == "BBBUSDT")
    assert a_tr.tp1_hit and a_tr.moved_to_be
    assert b_tr.tp1_hit and b_tr.moved_to_be
