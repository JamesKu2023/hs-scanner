from __future__ import annotations

from research_lab.data_loader import FundingEvent, make_closed_1d_fn
from research_lab.engine import BtcRegimeLookup, run_backtest
from research_lab.gate_report import compute_metrics, perturb_value
from research_lab.indicators import atr_wilder
from research_lab.portfolio import RiskConfig, gate_new_entry, CircuitBreaker, OpenRiskView
from research_lab.profiles import V51_BASELINE_12_SYMBOLS, v51_baseline_12_config
from research_lab.reconcile import load_baseline_trades, reconcile_baseline
from research_lab.strategies import v51_short
from research_lab.tests.conftest import TF_MS, make_bar, trending_daily
from research_lab.tests.helpers import (
    ScriptedStrategy,
    constant_bars,
    market_from_bars,
    short_signal,
)
from research_lab.tests.test_v51_short import _v51_setup

START = 1_704_067_200_000


def test_v51_box_excludes_signal_bar_and_uses_prior_atr() -> None:
    bars, btc_daily, sym_daily, i = _v51_setup()
    closed_fn = make_closed_1d_fn(sym_daily)
    regime_fn = BtcRegimeLookup(btc_daily)
    atr = atr_wilder(bars, 14)
    atr_prev = atr[i - 1]
    atr_now = atr[i]
    assert atr_prev is not None and atr_now is not None
    box_high = max(bars[j].high for j in range(i - 12, i))
    box_low = min(bars[j].low for j in range(i - 12, i))
    sigs = v51_short.generate_signals("AAAUSDT", bars, closed_fn, regime_fn, v51_short.DEFAULT_PARAMS)
    hit = [s for s in sigs if s.bar_index == i]
    assert hit, f"expected signal at {i}, got {[s.bar_index for s in sigs]}"
    assert abs(hit[0].meta["atr14"] - float(atr_prev)) < 1e-12
    assert abs(hit[0].stop_price - (box_high + 0.25 * float(atr_prev))) < 1e-12
    # Inclusive box would use the signal bar; exclusive box must ignore it.
    inclusive_high = max(bars[j].high for j in range(i - 11, i + 1))
    inclusive_low = min(bars[j].low for j in range(i - 11, i + 1))
    assert (box_high - box_low) <= 3.0 * float(atr_prev)
    # Raising only the signal-bar high must not change the exclusive-box stop.
    mutated = list(bars)
    mutated[i] = make_bar(bars[i].open_time, "4h", 99.95, box_high + 0.02, 99.60, 99.62, 220.0)
    atr2 = atr_wilder(mutated, 14)
    sigs2 = v51_short.generate_signals("AAAUSDT", mutated, closed_fn, regime_fn, v51_short.DEFAULT_PARAMS)
    hit2 = [s for s in sigs2 if s.bar_index == i]
    assert hit2
    assert abs(hit2[0].stop_price - hit[0].stop_price) < 1e-12
    assert abs(hit2[0].meta["atr14"] - float(atr2[i - 1])) < 1e-12
    del inclusive_high, inclusive_low, atr_now


def test_bar_close_funding_uses_close_and_window() -> None:
    bars = constant_bars(10, START, "4h", 100.0, width=0.05)
    # Distinct close so mark is observable.
    b = bars[6]
    bars[6] = make_bar(b.open_time, "4h", 100.0, 100.2, 99.8, 101.5, 100.0)
    # Funding at next open after bar 6: ct+1 equals next open when close_time = open+period-1.
    fund_t = bars[6].close_time + 1
    funding = [FundingEvent(fund_t, 0.01)]
    sig = short_signal("AAAUSDT", 3, bars[3], stop=130.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars}, funding={"AAAUSDT": funding})
    risk = v51_baseline_12_config(init_equity=1000.0)
    result = run_backtest(market, [(ScriptedStrategy("s", [sig]), {})], risk)
    assert result.trades
    tr = result.trades[0]
    expected = tr.init_qty * 101.5 * 0.01
    assert abs(tr.funding_u - expected) < 1e-9


def test_realized_equity_and_five_pct_open_risk_gate() -> None:
    cfg = v51_baseline_12_config()
    assert cfg.equity_mode == "realized"
    assert cfg.max_open_risk_pct == 0.05
    assert cfg.enforce_unprotected_cap is False
    breaker = CircuitBreaker()
    open_pos = [
        OpenRiskView("AAAUSDT", "v5.1-SHORT", "short", True, 25.0, 100.0),
    ]
    # 25 + 1000*0.025 = 50 <= 1000*0.05, second unprotected allowed.
    assert (
        gate_new_entry(
            symbol="BBBUSDT",
            now_ms=START,
            open_positions=open_pos,
            cfg=cfg,
            breaker=breaker,
            equity=1000.0,
            proposed_risk_u=25.0,
        )
        is None
    )
    open_pos.append(OpenRiskView("BBBUSDT", "v5.1-SHORT", "short", True, 25.0, 100.0))
    # Concurrent cap 2 still blocks a third name.
    assert (
        gate_new_entry(
            symbol="CCCUSDT",
            now_ms=START,
            open_positions=open_pos,
            cfg=cfg,
            breaker=breaker,
            equity=1000.0,
            proposed_risk_u=25.0,
        )
        == "max_concurrent"
    )


def test_baseline_cooldown_and_five_loss_breaker() -> None:
    bars = constant_bars(90, START, "4h", 100.0, width=0.1)
    signals = []
    # Five full-loss shorts on the same symbol, spaced so each can enter after cooldown.
    idx = 2
    for n in range(6):
        signals.append(
            short_signal(
                "AAAUSDT",
                idx,
                bars[idx],
                stop=100.3,
                strategy="v5.1-SHORT",
                tp1_r=None,
                trail_donchian_n=None,
                cooldown_bars=12,
            )
        )
        entry = idx + 1
        bars[entry] = make_bar(bars[entry].open_time, "4h", 100.0, 101.0, 99.9, 100.8, 100.0)
        idx = entry + 13
        if idx >= len(bars) - 2:
            break
    market = market_from_bars({"AAAUSDT": bars})
    risk = v51_baseline_12_config(init_equity=1000.0, consecutive_full_losses=5)
    result = run_backtest(market, [(ScriptedStrategy("v5.1-SHORT", signals), {})], risk)
    losses = [t for t in result.trades if t.net_pnl_u < 0 and not t.tp1_hit]
    assert len(losses) >= 5
    assert any("consecutive_full_losses" in r for r in result.breaker_reasons)


def test_reconcile_baseline_reports_first_diff(tmp_path) -> None:
    bars = constant_bars(10, START, "4h", 100.0)
    sig = short_signal("AAAUSDT", 3, bars[3], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars})
    result = run_backtest(market, [(ScriptedStrategy("s", [sig]), {})], RiskConfig())
    assert result.trades
    tr = result.trades[0]
    baseline = [
        {
            "symbol": tr.symbol,
            "side": tr.side,
            "entry_time_ms": tr.entry_time_ms,
            "net_r": tr.net_r,
            "net_pnl_u": tr.net_pnl_u,
        }
    ]
    matched = reconcile_baseline(result, baseline, baseline_final_equity=result.final_equity)
    assert matched["matched"] is True
    assert matched["baseline_trade_count_diff"] == 0
    assert matched["baseline_final_equity_diff_u"] == 0.0
    mismatched = reconcile_baseline(
        result,
        [{**baseline[0], "net_r": tr.net_r + 1.0}],
        baseline_final_equity=result.final_equity + 5,
    )
    assert mismatched["matched"] is False
    assert mismatched["first_diff"]["index"] == 0
    assert mismatched["baseline_final_equity_diff_u"] == -5.0


def test_reconcile_matches_regardless_of_row_order(tmp_path) -> None:
    bars_a = constant_bars(12, START, "4h", 100.0)
    bars_b = constant_bars(12, START, "4h", 50.0)
    sig_a = short_signal("AAAUSDT", 2, bars_a[2], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    sig_b = short_signal("BBBUSDT", 4, bars_b[4], stop=55.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars_a, "BBBUSDT": bars_b})
    result = run_backtest(
        market,
        [(ScriptedStrategy("s", [sig_a, sig_b]), {})],
        RiskConfig(max_unprotected_positions=2, max_open_risk_pct=0.05, enforce_unprotected_cap=False),
    )
    assert len(result.trades) == 2
    # Lab emits entry order; baseline CSV is written in reverse/exit order.
    baseline_rows = []
    for tr in reversed(result.trades):
        baseline_rows.append(
            {
                "symbol": tr.symbol,
                "side": tr.side,
                "entry_time_ms": tr.entry_time_ms,
                "exit_time_ms": tr.exit_time_ms,
                "net_r": tr.net_r,
                "net_pnl_u": tr.net_pnl_u,
            }
        )
    matched = reconcile_baseline(result, baseline_rows, baseline_final_equity=result.final_equity)
    assert matched["matched"] is True
    assert matched["first_diff"] is None
    assert matched["baseline_trade_count_diff"] == 0

    csv_path = tmp_path / "baseline_trades.csv"
    csv_path.write_text(
        "symbol,side,entry_ot,exit_ct,net_r,net_u\n"
        + "\n".join(
            f"{tr.symbol},{tr.side},{tr.entry_time_ms},{tr.exit_time_ms},{tr.net_r},{tr.net_pnl_u}"
            for tr in reversed(result.trades)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_baseline_trades(csv_path)
    assert loaded[0]["exit_time_ms"] == result.trades[-1].exit_time_ms
    from_csv = reconcile_baseline(result, loaded, baseline_final_equity=result.final_equity)
    assert from_csv["matched"] is True


def test_reconcile_pairs_mixed_case_side_and_symbol() -> None:
    bars = constant_bars(10, START, "4h", 100.0)
    sig = short_signal("AAAUSDT", 3, bars[3], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars})
    result = run_backtest(market, [(ScriptedStrategy("s", [sig]), {})], RiskConfig())
    assert result.trades
    tr = result.trades[0]
    assert tr.side == "short"
    baseline = [
        {
            "symbol": tr.symbol.lower(),
            "side": "SHORT",
            "entry_time_ms": tr.entry_time_ms,
            "exit_time_ms": tr.exit_time_ms,
            "net_r": tr.net_r,
            "net_pnl_u": tr.net_pnl_u,
        }
    ]
    matched = reconcile_baseline(result, baseline, baseline_final_equity=result.final_equity)
    assert matched["matched"] is True
    assert matched["first_diff"] is None
    assert matched["baseline_trade_count_diff"] == 0


def test_v51_baseline_12_symbols() -> None:
    assert V51_BASELINE_12_SYMBOLS == (
        "AAVEUSDT",
        "ADAUSDT",
        "APTUSDT",
        "ARBUSDT",
        "ATOMUSDT",
        "DOGEUSDT",
        "DOTUSDT",
        "INJUSDT",
        "LTCUSDT",
        "NEARUSDT",
        "OPUSDT",
        "UNIUSDT",
    )
    assert "BCHUSDT" not in V51_BASELINE_12_SYMBOLS
    assert "BTCUSDT" not in V51_BASELINE_12_SYMBOLS


def test_year_tz_bj_entry_and_internal_recon_field() -> None:
    bars = constant_bars(10, START, "4h", 100.0)
    sig = short_signal("AAAUSDT", 3, bars[3], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars})
    result = run_backtest(market, [(ScriptedStrategy("s", [sig]), {})], RiskConfig())
    m_utc = compute_metrics(result, year_tz="utc_exit")
    m_bj = compute_metrics(result, year_tz="bj_entry")
    assert m_utc["internal_reconciliation_error_u"] == 0.0
    assert m_bj["year_tz"] == "bj_entry"
    assert result.internal_reconciliation_error_u == 0.0


def test_perturb_zero_cooldown_never_negative() -> None:
    assert perturb_value(0, 0.8) >= 0
    assert perturb_value(0, 1.2) >= 0
