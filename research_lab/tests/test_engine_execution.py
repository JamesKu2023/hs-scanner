from __future__ import annotations

from research_lab.costs import ENTRY_SLIP, STOP_SLIP, TAKER_FEE
from research_lab.data_loader import Bar, FundingEvent
from research_lab.engine import funding_cashflow, run_backtest
from research_lab.portfolio import RiskConfig
from research_lab.tests.conftest import TF_MS, make_bar
from research_lab.tests.helpers import (
    ScriptedStrategy,
    constant_bars,
    long_signal,
    market_from_bars,
    short_signal,
)


START = 1_704_067_200_000  # 2024-01-01


def test_signal_fills_next_bar_open_with_slip() -> None:
    bars = constant_bars(8, START, "4h", 100.0)
    # Distinct next open so the fill price is observable.
    nxt = bars[4]
    bars[4] = make_bar(nxt.open_time, "4h", 101.0, 101.2, 100.8, 101.0, 100.0)
    sig = short_signal("AAAUSDT", 3, bars[3], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars})
    result = run_backtest(market, [(ScriptedStrategy("scripted", [sig]), {})], RiskConfig())
    assert result.trades, result.rejected
    tr = result.trades[0]
    assert tr.entry_bar_index == 4
    assert tr.entry_time_ms == bars[4].open_time
    expected = 101.0 * (1.0 - ENTRY_SLIP)
    assert abs(tr.entry_price - expected) < 1e-12
    assert tr.signal_bar_index == 3


def test_same_bar_stop_before_tp_conservative() -> None:
    bars = constant_bars(8, START, "4h", 100.0, width=0.1)
    # Entry at bar 4 open ~100. Stop 102, TP1 at 2R ~ 96.
    # Bar 4 range spans both 95 and 103.
    b = bars[4]
    bars[4] = Bar(b.open_time, b.close_time, 100.0, 103.0, 95.0, 99.0, 100.0)
    sig = short_signal("AAAUSDT", 3, bars[3], stop=102.0, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars})
    result = run_backtest(market, [(ScriptedStrategy("scripted", [sig]), {})], RiskConfig())
    assert len(result.trades) == 1
    tr = result.trades[0]
    assert tr.tp1_hit is False
    assert tr.exit_reason in {"stop", "stop_gap"}
    # Stop fill includes STOP_SLIP against the short.
    assert tr.exit_price is not None
    assert tr.exit_price >= 102.0 * (1.0 + STOP_SLIP) - 1e-9
    assert tr.net_pnl_u < 0


def test_funding_sign_and_cashflow_long_and_short() -> None:
    # Unit cashflow helper
    assert funding_cashflow("long", 2.0, 100.0, 0.01) == -2.0
    assert funding_cashflow("short", 2.0, 100.0, 0.01) == 2.0
    assert funding_cashflow("long", 2.0, 100.0, -0.01) == 2.0
    assert funding_cashflow("short", 2.0, 100.0, -0.01) == -2.0

    bars = constant_bars(10, START, "4h", 100.0, width=0.05)
    # Funding print strictly after entry of bar 4 and before flatten.
    fund_t = bars[6].open_time
    funding = [FundingEvent(fund_t, 0.01)]

    short_sig = short_signal(
        "AAAUSDT", 3, bars[3], stop=130.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0
    )
    m_short = market_from_bars({"AAAUSDT": bars}, funding={"AAAUSDT": funding})
    r_short = run_backtest(m_short, [(ScriptedStrategy("s", [short_sig]), {})], RiskConfig())
    assert r_short.trades
    # Positive funding: short receives.
    assert r_short.trades[0].funding_u > 0
    assert r_short.total_funding_u > 0

    long_sig = long_signal(
        "AAAUSDT", 3, bars[3], stop=70.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0
    )
    m_long = market_from_bars({"AAAUSDT": bars}, funding={"AAAUSDT": funding})
    r_long = run_backtest(m_long, [(ScriptedStrategy("s", [long_sig]), {})], RiskConfig())
    assert r_long.trades
    # Positive funding: long pays.
    assert r_long.trades[0].funding_u < 0
    assert r_long.total_funding_u < 0

    # Exact cashflow vs remaining qty * mark * rate. Mark is bar open at funding time.
    tr = r_short.trades[0]
    expected = funding_cashflow("short", tr.init_qty, bars[6].open, 0.01)
    assert abs(tr.funding_u - expected) < 1e-9


def test_equity_reconciliation_zero() -> None:
    bars = constant_bars(12, START, "4h", 100.0, width=0.3)
    # Drift down so a short can win, then flatten.
    t = bars[5].open_time
    px = 100.0
    for i in range(5, 12):
        px *= 0.99
        bars[i] = make_bar(t, "4h", px / 0.99, px / 0.99 + 0.2, px - 0.2, px, 100.0)
        t += TF_MS["4h"]
    funding = [FundingEvent(bars[7].open_time, 0.0003)]
    sig = short_signal("AAAUSDT", 3, bars[3], stop=108.0, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars}, funding={"AAAUSDT": funding})
    result = run_backtest(market, [(ScriptedStrategy("scripted", [sig]), {})], RiskConfig())
    assert result.trades
    sum_net = sum(t.net_pnl_u for t in result.trades)
    assert abs((result.final_equity - result.init_equity) - sum_net) < 1e-9
    assert result.reconciliation_error_u == 0.0
    # Fees were charged.
    assert result.total_fees_u > 0
    assert TAKER_FEE == 0.0005
