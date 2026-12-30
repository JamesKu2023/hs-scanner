from __future__ import annotations

from pathlib import Path

from research_lab.data_loader import load_bars, resample_1h_to_2h
from research_lab.multitf import run_multitf_backtest
from research_lab.portfolio import RiskConfig
from research_lab.tests.conftest import TF_MS, make_bar, write_bars_csv
from research_lab.tests.helpers import (
    constant_bars,
    market_from_bars,
    short_signal,
)


class TfScriptedStrategy:
    def __init__(self, name: str, signals_by_tf: dict):
        self.NAME = name
        self.DEFAULT_PARAMS = {}
        self.signals_by_tf = signals_by_tf

    def generate_signals(self, symbol, bars, closed_1d_fn, btc_regime_fn, params):
        if not bars:
            return []
        span = int(bars[0].close_time - bars[0].open_time + 1)
        tf = {TF_MS["1h"]: "1h", TF_MS["2h"]: "2h", TF_MS["4h"]: "4h", TF_MS["1d"]: "1d"}[span]
        return [s for s in self.signals_by_tf.get(tf, []) if s.symbol == symbol]

START = 1_704_067_200_000


def _aligned_books(n_2h: int = 16):
    bars_2h = constant_bars(n_2h, START, "2h", 100.0, width=0.1)
    bars_4h = []
    t = START
    for i in range(n_2h // 2):
        bars_4h.append(make_bar(t, "4h", 100.0, 100.1, 99.9, 100.0, 100.0))
        t += TF_MS["4h"]
    bars_b_2h = constant_bars(n_2h, START, "2h", 50.0, width=0.05)
    bars_b_4h = []
    t = START
    for i in range(n_2h // 2):
        bars_b_4h.append(make_bar(t, "4h", 50.0, 50.05, 49.95, 50.0, 100.0))
        t += TF_MS["4h"]
    bars_c_2h = constant_bars(n_2h, START, "2h", 25.0, width=0.02)
    bars_c_4h = []
    t = START
    for i in range(n_2h // 2):
        bars_c_4h.append(make_bar(t, "4h", 25.0, 25.02, 24.98, 25.0, 100.0))
        t += TF_MS["4h"]
    markets = {
        "2h": market_from_bars(
            {"AAAUSDT": bars_2h, "BBBUSDT": bars_b_2h, "CCCUSDT": bars_c_2h},
            tf="2h",
        ),
        "4h": market_from_bars(
            {"AAAUSDT": bars_4h, "BBBUSDT": bars_b_4h, "CCCUSDT": bars_c_4h},
            tf="4h",
        ),
    }
    return markets, bars_2h, bars_4h, bars_b_2h, bars_c_2h


def test_cross_tf_same_symbol_dedup() -> None:
    markets, bars_2h, bars_4h, _b, _c = _aligned_books()
    # 4h signal on first 4h bar, fills next 2h open. 2h later tries the same symbol.
    sig_4h = short_signal("AAAUSDT", 0, bars_4h[0], stop=110.0, strategy="v5.1-SHORT", tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    sig_2h = short_signal("AAAUSDT", 3, bars_2h[3], stop=110.0, strategy="v5.1-SHORT", tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    result = run_multitf_backtest(
        markets,
        [(TfScriptedStrategy("v5.1-SHORT", {"4h": [sig_4h], "2h": [sig_2h]}), {})],
        RiskConfig(max_concurrent=2, max_unprotected_positions=2, max_open_risk_pct=0.05, enforce_unprotected_cap=True),
    )
    assert len(result.trades) == 1
    assert result.trades[0].tf == "4h"
    assert any(r["reason"] == "same_symbol" for r in result.rejected)
    assert result.internal_reconciliation_error_u == 0.0


def test_shared_unprotected_risk_cap() -> None:
    markets, bars_2h, bars_4h, bars_b_2h, bars_c_2h = _aligned_books()
    sig_a = short_signal("AAAUSDT", 0, bars_4h[0], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    sig_b = short_signal("BBBUSDT", 3, bars_b_2h[3], stop=55.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    sig_c = short_signal("CCCUSDT", 5, bars_c_2h[5], stop=27.5, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    result = run_multitf_backtest(
        markets,
        [(TfScriptedStrategy("s", {"4h": [sig_a], "2h": [sig_b, sig_c]}), {})],
        RiskConfig(
            risk_pct=0.01,
            max_unprotected_positions=3,
            max_open_risk_pct=0.021,
            max_concurrent=3,
            enforce_unprotected_cap=True,
            equity_mode="realized",
        ),
    )
    filled = {t.symbol for t in result.trades}
    assert "AAAUSDT" in filled
    assert "BBBUSDT" in filled
    assert "CCCUSDT" not in filled
    assert any(r["reason"] == "max_open_risk" for r in result.rejected)


def test_cross_tf_cooldown_after_stop() -> None:
    markets, bars_2h, bars_4h, _b, _c = _aligned_books(n_2h=20)
    # 4h entry stops out on the next 2h bars; 2h signal during cooldown must be blocked.
    bars_4h[1] = make_bar(bars_4h[1].open_time, "4h", 100.0, 100.1, 99.9, 100.0, 100.0)
    # After 4h signal at bar 0 close, fill at next 2h open (index 2). Stop that 2h bar.
    markets["2h"].symbols["AAAUSDT"].bars[2] = make_bar(
        markets["2h"].symbols["AAAUSDT"].bars[2].open_time, "2h", 100.0, 111.0, 99.9, 110.0, 100.0
    )
    sig_4h = short_signal("AAAUSDT", 0, bars_4h[0], stop=105.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=6)
    sig_2h = short_signal("AAAUSDT", 4, bars_2h[4], stop=120.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=6)
    result = run_multitf_backtest(
        markets,
        [(TfScriptedStrategy("s", {"4h": [sig_4h], "2h": [sig_2h]}), {})],
        RiskConfig(cooldown_bars=6, max_concurrent=2, max_unprotected_positions=2, max_open_risk_pct=0.05),
    )
    assert result.trades
    assert result.trades[0].exit_reason in {"stop", "stop_gap"}
    assert all(t.tf != "2h" or t.symbol != "AAAUSDT" for t in result.trades)
    assert any(r["reason"] == "cooldown" for r in result.rejected)


def test_resample_1h_to_2h_drops_incomplete_bucket(tmp_path: Path) -> None:
    start = START
    h1 = [
        make_bar(start, "1h", 10, 12, 9, 11, 5),
        make_bar(start + TF_MS["1h"], "1h", 11, 13, 10, 12, 7),
        make_bar(start + 2 * TF_MS["1h"], "1h", 12, 12.5, 11.5, 12.2, 3),
        # missing the 03:00 1h bar, so the 02:00-04:00 2h bucket must not print
    ]
    resampled = resample_1h_to_2h(h1)
    assert len(resampled) == 1
    assert resampled[0].open_time == start
    assert resampled[0].close_time == h1[1].close_time
    # Future incomplete data cannot rewrite the already closed 2h bar.
    mutated = list(h1) + [make_bar(start + 3 * TF_MS["1h"], "1h", 99, 100, 98, 99, 9)]
    again = resample_1h_to_2h(mutated)
    assert again[0] == resampled[0]
    write_bars_csv(tmp_path / "SOLUSDT_1h.csv", h1)
    loaded = load_bars(tmp_path, "SOLUSDT", "2h")
    assert loaded == resampled


def test_multitf_internal_reconciliation_zero() -> None:
    markets, bars_2h, bars_4h, bars_b_2h, _c = _aligned_books()
    sig_a = short_signal("AAAUSDT", 0, bars_4h[0], stop=110.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    sig_b = short_signal("BBBUSDT", 3, bars_b_2h[3], stop=55.0, tp1_r=None, trail_donchian_n=None, cooldown_bars=0)
    result = run_multitf_backtest(
        markets,
        [(TfScriptedStrategy("s", {"4h": [sig_a], "2h": [sig_b]}), {})],
        RiskConfig(max_concurrent=2, max_unprotected_positions=2, max_open_risk_pct=0.05),
    )
    assert result.trades
    assert result.internal_reconciliation_error_u == 0.0
    assert result.tf_breakdown is not None
    assert set(result.tf_breakdown) == {"2h", "4h"}
    sum_net = sum(t.net_pnl_u for t in result.trades)
    assert abs((result.final_equity - result.init_equity) - sum_net) < 1e-9
