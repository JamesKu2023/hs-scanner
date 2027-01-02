from __future__ import annotations

from research_lab.engine import BacktestResult, EquityPoint, Trade
from research_lab.gate_report import (
    GateConfig,
    compute_metrics,
    judge_gates,
    perturb_value,
    run_neighborhood,
)
from research_lab.portfolio import RiskConfig
from research_lab.tests.helpers import ScriptedStrategy, constant_bars, market_from_bars, short_signal

START = 1_704_067_200_000


def _trade(net_r: float, exit_ms: int, trade_id: int = 1) -> Trade:
    return Trade(
        trade_id=trade_id,
        symbol="AAAUSDT",
        strategy="x",
        side="short",
        signal_bar_index=1,
        signal_time_ms=exit_ms - 1,
        entry_bar_index=2,
        entry_time_ms=exit_ms - 10,
        entry_price=100.0,
        qty=0.0,
        init_qty=1.0,
        stop_price=102.0,
        init_stop=102.0,
        tp1_price=96.0,
        tp1_r=2.0,
        tp1_frac=0.5,
        be_buffer_pct=0.0035,
        trail_donchian_n=10,
        cooldown_bars=12,
        risk_u=1.0,
        notional=100.0,
        exit_time_ms=exit_ms,
        exit_price=99.0,
        exit_reason="trail",
        net_pnl_u=net_r,
        net_r=net_r,
        fees_u=0.1,
        funding_u=0.0,
    )


def _result_from_trades(trades: list[Trade], init: float = 10_000.0) -> BacktestResult:
    equity = init + sum(t.net_pnl_u for t in trades)
    curve = [EquityPoint(time_ms=t.exit_time_ms or 0, equity=init, cash=init, unrealized=0.0) for t in trades]
    if curve:
        curve[-1] = EquityPoint(time_ms=curve[-1].time_ms, equity=equity, cash=equity, unrealized=0.0)
    return BacktestResult(
        trades=trades,
        equity_curve=curve,
        init_equity=init,
        final_equity=equity,
        cash=equity,
        total_fees_u=sum(t.fees_u for t in trades),
        total_funding_u=0.0,
        reconciliation_error_u=0.0,
        internal_reconciliation_error_u=0.0,
        rejected=[],
        breaker_reasons=[],
        symbols=["AAAUSDT"],
        strategies=["x"],
        tf="4h",
        start_ms=trades[0].entry_time_ms if trades else None,
        end_ms=trades[-1].exit_time_ms if trades else None,
    )


def test_gate_pass_and_fail() -> None:
    # 30 winning trades spread across 2024/2025/2026.
    trades = []
    # 2024-06-01, 2025-06-01, 2026-06-01
    stamps = [
        1_717_200_000_000,  # 2024-06-01
        1_748_736_000_000,  # 2025-06-01
        1_780_272_000_000,  # 2026-06-01
    ]
    for i in range(30):
        trades.append(_trade(0.4, stamps[i % 3] + i * 86_400_000, trade_id=i + 1))
    metrics = compute_metrics(_result_from_trades(trades))
    judged = judge_gates(metrics)
    assert metrics["trades"] == 30
    assert metrics["expectancy_r"] >= 0.15
    assert metrics["net_r_ex_top2"] > 0
    assert judged["verdict"] == "PASS"

    fail_metrics = dict(metrics)
    fail_metrics["expectancy_r"] = 0.01
    fail_metrics["trades"] = 10
    failed = judge_gates(fail_metrics)
    assert failed["verdict"] == "FAIL_GATE"
    assert "expectancy_r" in failed["failures"]
    assert "trades" in failed["failures"]

    strict = judge_gates(metrics, GateConfig(strict_all_years_positive=True))
    assert strict["verdict"] == "PASS"


def test_perturb_value_twenty_percent() -> None:
    assert perturb_value(10, 1.2) == 12
    assert perturb_value(10, 0.8) == 8
    assert abs(perturb_value(2.0, 1.2) - 2.4) < 1e-12
    assert abs(perturb_value(2.0, 0.8) - 1.6) < 1e-12
    assert perturb_value(0, 0.8) == 0
    assert perturb_value(0, 1.2) == 1
    assert perturb_value(0, 0.8) >= 0


def test_robustness_runner_flags_neighborhood() -> None:
    bars = constant_bars(12, START, "4h", 100.0)
    sig = short_signal("AAAUSDT", 3, bars[3], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    market = market_from_bars({"AAAUSDT": bars})

    class ParamStrategy:
        NAME = "param_script"
        DEFAULT_PARAMS = {"stop_pad": 10.0, "lookback": 3}

        def generate_signals(self, symbol, bars, closed_1d_fn, btc_regime_fn, params):
            pad = float(params.get("stop_pad", 10.0))
            s = short_signal(
                symbol,
                3,
                bars[3],
                stop=100.0 + pad,
                strategy=self.NAME,
                tp1_r=None,
                trail_donchian_n=None,
                cooldown_bars=0,
            )
            return [s]

    report = run_neighborhood(
        market=market,
        strategy_mod=ParamStrategy(),
        base_params={"stop_pad": 10.0, "lookback": 3},
        risk=RiskConfig(),
        gate_cfg=GateConfig(),
    )
    assert "neighbors" in report
    assert report["neighbors"]
    params_seen = {(n["param"], n["factor"]) for n in report["neighbors"]}
    assert ("stop_pad", 0.8) in params_seen
    assert ("stop_pad", 1.2) in params_seen
    assert ("lookback", 0.8) in params_seen
    # Tiny synthetic sample cannot PASS the 25-trade gate; runner still returns verdicts.
    assert report["base_verdict"] == "FAIL_GATE"
    assert isinstance(report["fragile"], bool)
