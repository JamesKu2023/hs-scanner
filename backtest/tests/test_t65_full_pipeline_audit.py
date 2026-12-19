"""T-65: 全链路深度体检与集中修正回归测试。"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parents[2]
# Repo-relative paths first (GitHub Actions checkout), then box production paths.
BT = _REPO / "backtest" if (_REPO / "backtest" / "scan_runner.py").exists() else Path("/workspace/trading/backtest")
PC = _REPO / "position_calc" if (_REPO / "position_calc" / "calc.py").exists() else Path("/workspace/trading/position_calc")
for _p in (BT, PC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scan_runner as SR
import stage_tracking_followup as STF
import calc as CALC


# --------------------------------------------------------------------------- 1. Intrabar alignment
def test_okx_fetch_uses_6h_disk_cache_and_stale_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(CALC, "_SPEC_CACHE_DIR", tmp_path)
    monkeypatch.setattr(CALC, "_SPEC_CACHE_TTL_S", 21600.0)
    calls = []

    def fake_http(url, timeout=None):
        calls.append(url)
        if "/public/instruments" in url:
            return {"code": "0", "data": [{
                "instId": "ALGO-USDT-SWAP", "ctType": "linear", "settleCcy": "USDT",
                "state": "live", "instFamily": "ALGO-USDT", "ctVal": "10", "ctMult": "1",
                "lotSz": "1", "minSz": "1", "tickSz": "0.00001", "lever": "50",
            }]}
        if "/market/ticker" in url:
            return {"code": "0", "data": [{"last": "0.1000"}]}
        if "/public/funding-rate" in url:
            return {"code": "0", "data": [{"fundingRate": "0.0001", "ts": "1700000000000"}]}
        if "/public/position-tiers" in url:
            return {"code": "0", "data": [{
                "tier": "1", "minSz": "0", "maxSz": "100000", "mmr": "0.01", "maxLever": "50",
            }]}
        raise AssertionError(url)

    monkeypatch.setattr(CALC, "http_json", fake_http)
    mb1 = CALC.fetch_okx("ALGO-USDT-SWAP")
    assert mb1.instrument.symbol == "ALGO-USDT-SWAP"
    assert len(calls) == 4

    calls.clear()
    mb2 = CALC.fetch_okx("ALGO-USDT-SWAP")
    assert mb2.instrument.symbol == "ALGO-USDT-SWAP"
    assert len(calls) == 2
    assert all("/market/ticker" in u or "/public/funding-rate" in u for u in calls)

    monkeypatch.setattr(CALC, "_SPEC_CACHE_TTL_S", 0.0)

    def flaky_http(url, timeout=None):
        if "/public/instruments" in url or "/public/position-tiers" in url:
            raise CALC.CalcError("UPSTREAM", "simulated timeout")
        return fake_http(url, timeout=timeout)

    monkeypatch.setattr(CALC, "http_json", flaky_http)
    mb3 = CALC.fetch_okx("ALGO-USDT-SWAP")
    assert mb3.instrument.symbol == "ALGO-USDT-SWAP"


# --------------------------------------------------------------------------- 3. Stage tracking & IHS mirror
def test_swap_block_and_replace_size_preserve_ltf_quant_tail():
    orig = (
        "阶段：回攻颈线失败（提示第二次入场，加仓，可亏30）\n"
        "入场提示：第二次入场（加仓，可亏30）\n"
        "当前：反攻颈线失败\n"
        "正文说明\n"
        "仓位核算（旧占位）：xxx\n"
        "低周期共振理由（节点：不到颈线，5m、3m）：\n"
        "K线：看跌吞没｜总分 78/100"
    )
    new_blk = "三档综合加仓核算（第二档30U）：张数 100，锁定杠杆 20×"
    swapped = STF._swap_block(orig, new_blk)
    assert "三档综合加仓核算（第二档30U）" in swapped
    assert "低周期共振理由（节点：不到颈线，5m、3m）" in swapped
    assert "K线：看跌吞没｜总分 78/100" in swapped
    assert "旧占位" not in swapped


def test_ihs_long_text_mirrors_t62_t63_quant_phrases():
    short_txt = (
        "小级别头肩顶 破颈；小级别五浪顶 五浪冲高动能衰减 已跌破W4低；"
        "低周期五浪上涨推动；RSI超买回落 72→58；RSI顶背离；跌破EMA9；"
        "本周期MACD柱空头；MACD空头延续；反攻缩量+转弱放量"
    )
    long_txt = STF._long_text(short_txt)
    for expected in (
        "小级别倒头肩", "小级别五浪底", "五浪杀跌动能衰减", "已突破W4高",
        "低周期五浪下跌推动", "RSI超卖回升", "RSI底背离", "站上EMA9",
        "本周期MACD柱多头", "MACD多头延续", "回探缩量", "转强放量",
    ):
        assert expected in long_txt, f"missing {expected!r} in {long_txt!r}"


def test_tight_protection_stop_never_looser_short_and_long():
    bars = [[1700000000000 + i * 900_000, 100.0, 101.0, 100.0, 100.5, 100.0] for i in range(20)]
    t_s = STF.tight_protection_stop({"stop": 105.0}, bars, {"last_fail_high": 103.0}, 101.0, "short")
    assert t_s is not None and 101.0 < t_s < 105.0
    assert STF.tight_protection_stop({"stop": 105.0}, bars, {"last_fail_high": 104.8}, 101.0, "short") is None

    t_l = STF.tight_protection_stop({"stop": 95.0}, bars, {"last_fail_low": 97.0}, 99.0, "long")
    assert t_l is not None and 95.0 < t_l < 99.0
    assert STF.tight_protection_stop({"stop": 95.0}, bars, {"last_fail_low": 95.2}, 99.0, "long") is None


def test_scan_15m_demo_chart_guarded():
    src = (BT / "scan_15m.py").read_text(encoding="utf-8")
    assert "demo skipped (error:" in src


def test_stage_tracking_terminal_ticket_pruning(tmp_path, monkeypatch):
    state_p = tmp_path / "state.json"
    out_d = tmp_path / "out"
    monkeypatch.setattr(STF, "STATE_PATH", state_p)
    monkeypatch.setattr(STF, "OUT_DIR", out_d)
    monkeypatch.setattr(STF, "ensure_cutover", lambda: {
        "cutover_start_ms": 1700000000000, "cutover_start_shanghai": "2026-12-16T20:39:03+08:00"
    })
    now_ms = int(__import__("time").time() * 1000)
    stale_ticket = dict(
        event_id="evt-stale", signal_id="s1", exchange="binance", symbol="BTCUSDT",
        tf="15m", step=900_000, t1=now_ms - 500 * 900_000, y1=100.0, t2=now_ms - 490 * 900_000, y2=100.0,
        tb=now_ms - 100 * 900_000, rs_t=now_ms - 105 * 900_000, stop=105.0, entry=100.0, tp1=95.0,
        rs=104.0, delivered_ms=now_ms - 100 * 900_000, side="short",
    )
    active_ticket = dict(
        event_id="evt-active-stop", signal_id="s2", exchange="binance", symbol="ETHUSDT",
        tf="15m", step=900_000, t1=now_ms - 20 * 900_000, y1=100.0, t2=now_ms - 10 * 900_000, y2=100.0,
        tb=now_ms - 3 * 900_000, rs_t=now_ms - 8 * 900_000, stop=105.0, entry=100.0, tp1=95.0,
        rs=104.0, delivered_ms=now_ms - 3 * 900_000, side="short",
    )
    fetched = []

    def fake_fetch(x, nm):
        fetched.append(x["event_id"])
        # Return bar after tb that hits stop=105.0
        return [
            [x["tb"], 100.0, 100.5, 99.5, 99.8, 100.0],
            [x["tb"] + 900_000, 99.8, 105.5, 99.8, 105.2, 200.0],
        ]

    monkeypatch.setattr(STF, "load_tracked", lambda nm: ([stale_ticket, active_ticket], []))
    monkeypatch.setattr(STF, "fetch_bars", fake_fetch)
    monkeypatch.setattr(STF, "evaluate_ticket", lambda x, bars, cm, ts: [])

    # Run 1: stale skipped immediately, active fetched once and marked stop_hit
    rep1 = STF.run_followup(enqueue=False, dry_report_only=True, wake=False, log=lambda m: None)
    assert fetched == ["evt-active-stop"]
    assert rep1["skipped_terminal"] == 1

    # Run 2: BOTH skipped without any HTTP fetch!
    fetched.clear()
    rep2 = STF.run_followup(enqueue=False, dry_report_only=True, wake=False, log=lambda m: None)
    assert fetched == []
    assert rep2["skipped_terminal"] == 2
