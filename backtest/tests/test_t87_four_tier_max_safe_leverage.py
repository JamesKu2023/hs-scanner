"""T-79 / T-87 acceptance: 4-tier timeframe cumulative caps (15m steady/high, 1H, 4H)
+ 1.25x anti-liquidation max safe integer leverage formula (short & long mirrored).

All tests run offline (cached OKX/Binance specs or synthetic MarketBundle).
"""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from decimal import Decimal as D
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backtest"))

TS = runpy.run_path(str(ROOT / "position_calc" / "three_stage.py"))
CALC = runpy.run_path(str(ROOT / "position_calc" / "calc.py"))
import break_sizing_notify as BSN
import notify_rr_text as RRT


def _synthetic_market(exchange="okx", symbol="TEST-USDT-SWAP", ct_val="10", lot="1", tick="0.0001", mmr="0.0125", max_lev="50"):
    Inst = CALC["Instrument"]
    Tier = CALC["Tier"]
    MB = CALC["MarketBundle"]
    if exchange == "okx":
        inst = Inst(
            exchange="okx", symbol=symbol, ct_val=D(ct_val), ct_mult=D("1"),
            lot_sz=D(lot), min_sz=D(lot), tick_sz=D(tick),
            max_lever=D(max_lev), min_notional=None, qty_unit="contracts",
        )
        tiers = [Tier(tier=1, min_sz=D("0"), max_sz=D("1000000"), mmr=D(mmr), max_lever=D(max_lev), cum_fast=D("0"), unit="contracts")]
    else:
        inst = Inst(
            exchange="binance", symbol=symbol, ct_val=D("1"), ct_mult=D("1"),
            lot_sz=D(lot), min_sz=D(lot), tick_sz=D(tick),
            max_lever=D(max_lev), min_notional=D("5"), qty_unit="coins",
        )
        tiers = [Tier(tier=1, min_sz=D("0"), max_sz=D("5000000"), mmr=D(mmr), max_lever=D(max_lev), cum_fast=D("0"), unit="notional")]
    return MB(
        instrument=inst, tiers=tiers, last_price=D("0.812924"),
        funding_rate_abs=D("0.00005"), funding_rate_signed="-0.00005",
        funding_ts_ms=None, fetched_at_bj="2026-12-19 12:00:00 +0800", sources={"mock": "1"},
    )


def test_resolve_tier_profile_all_timeframes_and_15m_adaptive():
    # 15m steady (default when RR < 2.0 or score100 < 65 or missing)
    p1 = TS["resolve_tier_profile"](tf="15m", rr=1.65, score100=72)
    assert p1["key"] == "15m_steady"
    assert p1["targets"] == ["10", "20", "35", "50"]
    assert p1["names"] == ["轻仓", "正式仓", "第一加仓", "第二次重仓"]
    assert "1.65" in p1["basis"]

    p2 = TS["resolve_tier_profile"](tf="15m", rr=2.40, score100=58)
    assert p2["key"] == "15m_steady"
    assert p2["targets"] == ["10", "20", "35", "50"]
    assert "58" in p2["basis"]

    p3 = TS["resolve_tier_profile"](tf="15m")
    assert p3["key"] == "15m_steady"
    assert p3["targets"] == ["10", "20", "35", "50"]

    # 15m high quality (RR >= 2.0 and score100 >= 65; or RR >= 2.0 alone; or score100 >= 70 alone)
    p4 = TS["resolve_tier_profile"](tf="15m", rr=2.45, score100=72)
    assert p4["key"] == "15m_high"
    assert p4["targets"] == ["10", "30", "50", "70"]

    p5 = TS["resolve_tier_profile"](tf="15m", rr=2.0)
    assert p5["key"] == "15m_high"
    assert p5["targets"] == ["10", "30", "50", "70"]

    p6 = TS["resolve_tier_profile"](tf="15m", score100=70)
    assert p6["key"] == "15m_high"
    assert p6["targets"] == ["10", "30", "50", "70"]

    # 1H and 4H fixed 4-tier cumulative caps
    p1h = TS["resolve_tier_profile"](tf="1h", rr=1.2, score100=50)
    assert p1h["key"] == "1h"
    assert p1h["targets"] == ["30", "50", "70", "90"]

    p4h = TS["resolve_tier_profile"](tf="4H", rr=1.2, score100=50)
    assert p4h["key"] == "4h"
    assert p4h["targets"] == ["50", "70", "90", "110"]

    # Legacy fallback when tf and profile both None
    assert TS["resolve_tier_profile"]() is None


def test_max_safe_leverage_110_boundary_short_and_long_dgai_match():
    # Exact DGAI-USDT-SWAP 4H short parameters verified with Mac local app
    m = _synthetic_market("okx", "DGAI-USDT-SWAP", ct_val="10", lot="1", tick="0.0001", mmr="0.0125", max_lev="50")
    ass = CALC["Assumptions"](
        taker_fee_rate=D("0.0005"),
        slippage_bps=D("5"),
        funding_settlements=0,
        funding_rate_abs=D("0.00005"),
        extra_headroom_usdt=D("0.5"),
    )
    res_short = CALC["compute"](m, "short", D("0.812924"), D("0.844918"), D("15"), ass)
    assert res_short.size == "45"
    assert res_short.base_qty == "450"
    assert res_short.leverage == "15"
    assert D(res_short.estimated_stop_loss_usdt) <= D("15")
    # Verify 15x liq strictly beyond 1.25x stress safety line, and 16x violates it
    stress = D(res_short.stress)
    safe_line = max(stress + D("0.0001"), D("0.812924") + (stress - D("0.812924")) * D("1.25"))
    assert D(res_short.estimated_liq_price) >= safe_line
    m18 = D(res_short.notional_entry) / D("16")
    liq18 = CALC["okx_liq_price"]("short", D("0.812924"), D("450"), m18, D("0.0125"), D("0.0005"))
    assert liq18 < safe_line

    # Mirror long case
    res_long = CALC["compute"](m, "long", D("0.812924"), D("0.780930"), D("50"), ass)
    assert int(res_long.leverage) >= 16
    assert D(res_long.estimated_stop_loss_usdt) <= D("50")
    stress_l = D(res_long.stress)
    safe_line_l = min(stress_l - D("0.0001"), D("0.812924") - (D("0.812924") - stress_l) * D("1.25"))
    assert D(res_long.estimated_liq_price) <= safe_line_l


@pytest.mark.parametrize("tf,rr,score100,expected_targets,expected_label", [
    ("15m", 1.5, 60, ["10", "20", "35", "50"], "15m 稳健档(10/20/35/50)"),
    ("15m", 2.3, 72, ["10", "30", "50", "70"], "15m 高质档(10/30/50/70)"),
    ("1h", 1.5, 60, ["30", "50", "70", "90"], "1H 档(30/50/70/90)"),
    ("4h", 5.16, 80, ["50", "70", "90", "110"], "4H 档(50/70/90/110)"),
])
def test_four_tier_cumulative_plan_and_no_margin_text(tf, rr, score100, expected_targets, expected_label):
    m = _synthetic_market("okx", "DGAI-USDT-SWAP", ct_val="10", lot="1", tick="0.0001", mmr="0.0125", max_lev="50")
    ass = TS["_assumptions"](m, "okx")
    prof = TS["resolve_tier_profile"](tf=tf, rr=rr, score100=score100)
    rows = []
    for name, cash in zip(prof["names"], prof["targets"]):
        r = CALC["compute"](m, "short", D("0.812924"), D("0.844918"), D(cash), ass)
        rows.append({
            "stage": name, "cash_loss": cash, "ok": True,
            "base_qty": r.base_qty, "mmr": r.mmr, "tier": r.tier,
            "size": r.size, "size_unit": r.size_unit, "okx_contracts": r.okx_contracts,
            "leverage": r.leverage, "initial_margin": r.initial_margin,
            "notional_entry": r.notional_entry, "estimated_liq_price": r.estimated_liq_price,
            "estimated_stop_loss_usdt": r.estimated_stop_loss_usdt,
        })
    out = {
        "exchange": "okx", "symbol": "DGAI-USDT-SWAP", "side": "short",
        "entry": "0.812924", "stop": "0.844918", "stages": rows,
        "tier_profile": prof, "locked_leverage": TS["_locked_leverage"](rows),
    }
    TS["build_cumulative_plan"](out, m, "short", "0.812924", "0.844918", ass)
    plan = out["cumulative_plan"]
    assert [p["target_total_loss"] for p in plan] == expected_targets
    assert [p["stage"] for p in plan] == ["轻仓", "正式仓", "第一加仓", "第二次重仓"]
    # Cumulative total stop loss strictly capped at each tier's target
    for idx, p in enumerate(plan):
        cap = D(p["target_total_loss"])
        if idx == 0:
            assert D(p["standalone"]["est_stop_loss"]) <= cap
        else:
            comb = p["if_prior_filled"]["combined"]
            assert D(comb["total_est_stop_loss"]) <= cap

    # Notification text omits margin completely and includes risk discipline
    txt = TS["format_cumulative_text"](out, include_formula=False, include_margin=False)
    assert expected_label in txt
    assert "保证金" not in txt
    assert "最高安全整数杠杆（锁定）：15×" in txt
    assert "只做确认/顺势加仓，浮亏扛单时不触发后两档" in txt
    for name in ("轻仓", "正式仓", "第一加仓", "第二次重仓"):
        assert name in txt


def test_scenario_addon_merged_avg_and_numeric_rr():
    m = _synthetic_market("binance", "MORPHOUSDT", ct_val="1", lot="1", tick="0.0001", mmr="0.01", max_lev="50")
    prof = TS["resolve_tier_profile"](tf="1h")
    # Tier 1 at 1.44, Tier 2 (正式仓, cap 50U) triggered at 1.425, stop 1.48, tp1 1.32
    s1 = TS["_single"](m, "short", "1.44", "1.48", "30", TS["_assumptions"](m, "binance"))
    sp = TS["scenario_plan"](
        m, "binance", "short", "50", "1.425", "1.48",
        prior={"size": s1["size"], "avg": "1.44"},
        locked=s1["leverage"],
        tier_profile=prof, tier_index=2,
    )
    txt = TS["format_scenario_text"](sp, "binance", "MORPHOUSDT", include_margin=False)
    assert "正式仓" in txt and "1H 档(30/50/70/90)" in txt
    assert "保证金" not in txt
    assert "只做确认/顺势加仓，浮亏扛单时不触发后两档" in txt
    comb = sp["official"]["case1_entered"]["combined"]
    assert D("1.425") < D(comb["avg_entry"]) < D("1.44")

    # Verify notify_rr_text produces exact 2-decimal single & merged-avg RR (no A/B/C/D)
    ticket_state = {
        "t57b_stages": {
            "2": {"price": 1.425, "combined_avg": float(comb["avg_entry"])},
            "30": {"price": 1.425, "combined_avg": float(comb["avg_entry"])},
        }
    }
    x = {"side": "short", "entry": 1.44, "stop": 1.48, "tp1": 1.32}
    rr_line = RRT.stage_rr_line(x, "stage_second_entry_hint", ticket_state)
    assert "本次盈亏比" in rr_line and "合并盈亏比" in rr_line
    assert "合并均价" in rr_line
    for letter in ("A级", "B级", "C级", "D级"):
        assert letter not in rr_line


def test_break_sizing_notify_end_to_end_offline_cache():
    env = dict(os.environ, HS_SIM_FAPI_451="1", CALC_SPEC_CACHE_TTL_S="0")
    BSN._CACHE.clear()
    payload = {
        "kind": "signals",
        "signals": [{
            "signal_id": "binance|MORPHOUSDT|4h|2026-12-19|已破位",
            "exchange": "binance",
            "symbol": "MORPHOUSDT",
            "side": "short",
            "tf": "4h",
            "official_entry": 1.4430,
            "stop": 1.4800,
            "target_1h": 1.3000,
            "score100": 78,
            "notify_body": "4H破颈信号",
            "notify_line": "4H破颈信号",
        }],
        "notify_lines": ["4H破颈信号"],
    }
    with mock.patch.dict(os.environ, env):
        n = BSN.attach_to_payload(payload)
    assert n == 1
    body = payload["signals"][0]["notify_body"]
    assert "四档综合加仓核算（4H 档(50/70/90/110)" in body
    assert "保证金" not in body
    assert "盈亏比参考：盈亏比 3.86" in body
    assert payload["notify_lines"][0] == payload["signals"][0]["notify_line"]
