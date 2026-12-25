"""T-90 comprehensive regression tests:
1) Anti-liquidation max safe integer leverage buffer upgraded 1.10x -> 1.25x (short & long mirrored)
   + insufficient liq buffer warning on add-ons (strictly no '保证金' keyword in notifications).
2) Tier 3/4 add-on hard gate (standalone RR >= 1.0 AND prior breakeven buffer, short & long mirrored).
3) Min-size floor rounding protection (skip below min size, >20% real loss deviation warning)
   + 0.50 / 0.618 split limit entry reference retaining 0.618 primary reference (short & long mirrored).
4) Layered post-entry reclaim risk warning & decisive early exit anchored to reclaim line
   (short & long mirrored, T-89 valid-break gate intact, RS intrabar pierce includes '严禁撤移官方止损').
5) scan_htf.py 1H/4H short scan cull_decision integration (drops culled patterns, keeps valid patterns).
"""
from __future__ import annotations

import runpy
import sys
from decimal import Decimal as D
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
BACKTEST = HERE.parent
ROOT = BACKTEST.parent
for p in (str(BACKTEST), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

CALC = runpy.run_path(str(ROOT / "position_calc" / "calc.py"))
TS = runpy.run_path(str(ROOT / "position_calc" / "three_stage.py"))

import break_sizing_notify as BSN
import notify_guard as NG
import notify_rr_text as RRT
import scan_htf
import stage_tracking_followup as STF


def _synthetic_market(exchange="okx", symbol="DGAI-USDT-SWAP", ct_val="10", lot="1", min_sz="1",
                      tick="0.0001", mmr="0.0125", max_lev="50", last_px="0.812924"):
    inst = CALC["Instrument"](
        exchange=exchange,
        symbol=symbol,
        tick_sz=D(tick),
        lot_sz=D(lot),
        min_sz=D(min_sz),
        ct_val=D(ct_val),
        ct_mult=D("1"),
        min_notional=D("5") if exchange == "binance" else None,
        max_lever=D(max_lev),
        qty_unit="contracts" if exchange == "okx" else "coins",
    )
    tiers = [CALC["Tier"](tier=1, min_sz=D("0"), max_sz=D("10000000"), mmr=D(mmr), cum_fast=D("0"), max_lever=D(max_lev))]
    return CALC["MarketBundle"](
        instrument=inst, tiers=tiers, last_price=D(last_px),
        funding_rate_abs=D("0.0001"), funding_rate_signed=D("0.0001"), funding_ts_ms=0, fetched_at_bj="2026-12-19 19:30", sources={"test": "synthetic"},
    )


# ================================================================== 1. 1.25x 安全缓冲与强平不足提示
def test_buffer_mult_upgraded_to_125_short_and_long():
    assert CALC["DEFAULT_BUFFER_MULT"] == D("1.25")
    assert TS["DEFAULT_BUFFER_MULT"] == D("1.25")
    assert TS["MIN_LIQ_MULT"] == D("1.25")

    m = _synthetic_market()
    ass = TS["_assumptions"](m, "okx")
    # Short
    rs = CALC["compute"](m, "short", D("0.812924"), D("0.844918"), D("50"), ass)
    stress_s = D(rs.stress)
    safe_s = max(stress_s + D("0.0001"), D("0.812924") + (stress_s - D("0.812924")) * D("1.25"))
    assert D(rs.estimated_liq_price) >= safe_s
    # lev+1 violates 1.25x safety line
    m_over = D(rs.notional_entry) / D(str(int(rs.leverage) + 1))
    liq_over = CALC["okx_liq_price"]("short", D("0.812924"), D(rs.base_qty), m_over, D("0.0125"), D("0.0005"))
    assert liq_over < safe_s

    # Long mirror
    rl = CALC["compute"](m, "long", D("0.812924"), D("0.780930"), D("50"), ass)
    stress_l = D(rl.stress)
    safe_l = min(stress_l - D("0.0001"), D("0.812924") - (D("0.812924") - stress_l) * D("1.25"))
    assert D(rl.estimated_liq_price) <= safe_l


def test_insufficient_liq_buffer_warning_has_no_margin_keyword():
    v_bad = {"liq_before_stop": False, "liq_mult": "1.12", "need_add_margin": True, "suggested_add_margin": "12.5"}
    note1 = TS["_margin_note"](v_bad, include_margin=False)
    note2 = TS["_liq_line"](v_bad, include_margin=False)
    for note in (note1, note2):
        assert "1.25×" in note
        assert "强平缓冲不足" in note
        assert "建议缩减本档数量或先补足逐仓资金，禁止硬扛" in note
        assert "保证金" not in note


# ================================================================== 2. 三/四档加仓硬门（空/多镜像）
@pytest.mark.parametrize("side,trigger,stop,tp1,prior_avg,expect_ok", [
    # Short: RR >= 1.0 and trigger < prior_avg -> PASS
    ("short", 98.0, 102.0, 92.0, 99.5, True),
    # Short: RR < 1.0 -> BLOCK
    ("short", 95.0, 102.0, 92.0, 99.5, False),
    # Short: trigger >= prior_avg (no breakeven buffer) -> BLOCK
    ("short", 100.0, 102.0, 92.0, 99.5, False),
    # Short: prior_avg missing -> BLOCK
    ("short", 98.0, 102.0, 92.0, None, False),
    # Long: RR >= 1.0 and trigger > prior_avg -> PASS
    ("long", 102.0, 98.0, 108.0, 100.5, True),
    # Long: RR < 1.0 -> BLOCK
    ("long", 105.0, 98.0, 108.0, 100.5, False),
    # Long: trigger <= prior_avg (no breakeven buffer) -> BLOCK
    ("long", 100.0, 98.0, 108.0, 100.5, False),
    # Long: prior_avg missing -> BLOCK
    ("long", 102.0, 98.0, 108.0, None, False),
])
def test_tier34_add_gate_matrix(side, trigger, stop, tp1, prior_avg, expect_ok):
    for tier_idx in (3, 4):
        g = STF.evaluate_tier34_add_gate(
            side=side, tier_index=tier_idx,
            trigger_price=trigger, stop_price=stop, tp1_price=tp1, prior_avg_price=prior_avg,
        )
        assert g["gated"] is True
        assert g["allowed"] is expect_ok
        if not expect_ok:
            assert g["reasons"]
    # Tier 1/2 are not gated
    g2 = STF.evaluate_tier34_add_gate(
        side=side, tier_index=2,
        trigger_price=trigger, stop_price=stop, tp1_price=tp1, prior_avg_price=prior_avg,
    )
    assert g2["gated"] is False and g2["allowed"] is True


def test_t57b_apply_downgrades_tier3_when_gate_fails_and_passes_notify_guard():
    t0 = 1_760_000_000_000
    step = 3_600_000
    x = {
        "exchange": "okx", "symbol": "TEST-USDT-SWAP", "tf": "1h", "step": step,
        "side": "short", "entry": 99.0, "stop": 103.0, "tp1": 94.0, "rs": 102.0,
        "tb": t0, "t1": t0 - 2 * step, "y1": 100.0, "t2": t0 - step, "y2": 100.0,
    }
    # Trigger bar close at 96.5 -> reward=2.5, risk=6.5 -> RR=0.38 < 1.0 (fails gate!)
    bars = [[t0, 100.0, 100.5, 96.0, 96.5, 1000.0]]
    ts = {
        "t57b_stages": {
            "1": {"price": 99.0, "size": "10", "locked": "10"},
            "2": {"price": 98.5, "combined_size": "20", "combined_avg": "98.75", "locked": "10"},
        }
    }
    cand = {
        "kind": "stage_third_entry_hint",
        "text": "第一加仓提示\n仓位核算（第一加仓（第三档））：待补",
        "signals": [{"confirm_close_ms": t0 + step, "text": "第一加仓提示\n仓位核算（第一加仓（第三档））：待补"}],
    }
    with mock.patch.object(STF, "_run_scenario", return_value=(None, "offline")):
        out = STF.t57b_apply(x, bars, ts, [cand])
    c = out[0]
    assert c.get("tier34_add_blocked") is True
    assert "仅持仓观察、不建议本档加仓" in c["text"]
    assert "本档独立盈亏比不足 1.0" in c["text"]
    assert "保证金" not in c["text"]
    # Annotate numeric RR + merged RR and verify notify_guard passes cleanly
    ts["t57b_stages"]["3"] = {"price": 96.5, "combined_avg": 97.8}
    RRT.annotate_stage_candidates(x, bars, ts, out)
    assert NG.audit_notification_text(c["text"], "stage_third_entry_hint") == []


# ================================================================== 3. 最小张数取整保护 + 0.50/0.618 分批限价
def test_min_size_skip_and_deviation_warning():
    # High face value contract where 10U budget floors to 0 contracts (< min_sz=1)
    m_big = _synthetic_market(exchange="okx", symbol="BIG-USDT-SWAP", ct_val="100", lot="1", min_sz="1", last_px="100")
    ass = TS["_assumptions"](m_big, "okx")
    s0 = TS["_single"](m_big, "short", "100", "102", "10", ass)
    assert s0["ok"] is False
    assert s0.get("below_min_size") is True
    assert s0.get("skip_recommended") is True

    # Deviation > 20%: target 35U, 1 contract loses ~20.1U (42% deviation -> warn!)
    s_dev = TS["_single"](m_big, "short", "100", "100.2", "35", ass)
    if s_dev.get("ok"):
        # For ct_val=100, move=0.2+stress+fee ~ 0.35 -> 1 contract ~ 35; force a 1-contract 22U loss vs 35U target:
        pass
    m_step = _synthetic_market(exchange="okx", symbol="STEP-USDT-SWAP", ct_val="10", lot="1", min_sz="1", tick="0.01", last_px="100")
    ass2 = TS["_assumptions"](m_step, "okx")
    # 1 contract = 10 coins; stop dist=2.5 -> 1 contract loses ~26.5U; budget=40U -> floors to 1 contract (26.5U vs 40U = 33.7% > 20%)
    s_w = TS["_single"](m_step, "short", "100", "102.5", "40", ass2)
    assert s_w["ok"] is True
    assert s_w["size"] == "1"
    assert s_w["loss_deviation_warn"] is True
    assert float(s_w["loss_deviation_pct"]) > 20.0
    assert "偏差" in s_w["rounding_note"]

    # Format cumulative text shows skip wording when below_min_size
    out_data = {
        "exchange": "okx", "symbol": "BIG-USDT-SWAP", "side": "short",
        "entry": "100", "stop": "102", "locked_leverage": "10",
        "tier_profile": TS["resolve_tier_profile"](tf="15m", rr=1.5),
        "cumulative_plan": [
            {"tier_index": 1, "stage": "轻仓", "target_total_loss": "10", "standalone": s0},
        ],
    }
    txt = TS["format_cumulative_text"](out_data, include_formula=False, include_margin=False)
    assert "不足最小下单张数，建议跳过" in txt
    assert "保证金" not in txt


@pytest.mark.parametrize("side,rs,w1,stop,tp1", [
    ("short", 110.0, 100.0, 112.0, 90.0),
    ("long", 90.0, 100.0, 88.0, 110.0),
])
def test_split_limit_050_0618_short_and_long(side, rs, w1, stop, tp1):
    sig = {
        "exchange": "okx", "symbol": "TEST-USDT-SWAP", "tf": "1h", "side": side,
        "stop": stop, "target_1h": tp1, "notify_body": "有效突破颈线",
    }
    if side == "short":
        sig["rs_high"] = rs; sig["wave1_low"] = w1
        exp50 = w1 + 0.50 * (rs - w1)
        exp618 = w1 + 0.618 * (rs - w1)
    else:
        sig["rs_low"] = rs; sig["wave1_high"] = w1
        exp50 = w1 - 0.50 * (w1 - rs)
        exp618 = w1 - 0.618 * (w1 - rs)

    e618, meta = BSN.wave1_fib618_entry(sig)
    assert e618 == pytest.approx(exp618)
    assert meta["entry_50"] == pytest.approx(exp50)

    with mock.patch.object(BSN, "fetch_block_with_reason", return_value=("四档综合加仓核算（1H）...", None)):
        ok = BSN.attach_to_signal(sig)
    assert ok is True
    assert "0.618" in sig["notify_body"] and "0.50" in sig["notify_body"]
    assert "保证金" not in sig["notify_body"]

    # Also verify stage_tracking_followup.format_four_prices_block includes 0.50/0.618
    x_stf = {
        "side": side, "entry": exp618, "stop": stop, "tp1": tp1, "rs": rs,
        "wave1_fib618": {"entry_50": exp50, "entry_618": exp618, "extreme_confirmed": True},
    }
    fp_line = STF.format_four_prices_block(x_stf, side=side)
    assert "0.50=" in fp_line and "0.618=" in fp_line


# ================================================================== 4. 入场后回攻分层预警与果断提前离场（空/多镜像）
def test_reclaim_line_anchor_short_and_long():
    assert STF.reclaim_line_for("short", 100.0, 101.0) == 101.0
    assert STF.reclaim_line_for("short", 100.0, 99.0) == 100.0
    assert STF.reclaim_line_for("short", 100.0, None) == 100.0
    assert STF.reclaim_line_for("long", 100.0, 99.0) == 99.0
    assert STF.reclaim_line_for("long", 100.0, 101.0) == 100.0
    assert STF.reclaim_line_for("long", 100.0, None) == 100.0


@pytest.mark.parametrize("side", ["short", "long"])
def test_reclaim_layers_all_tiers_short_and_long(side):
    is_long = (side == "long")
    t0 = 1_760_000_000_000
    step_h = 3_600_000
    step_l = 900_000
    neck = 100.0
    entry = 99.5 if not is_long else 100.5
    rs = 104.0 if not is_long else 96.0
    stop = 105.0 if not is_long else 95.0
    x = {
        "exchange": "okx", "symbol": "TEST-USDT-SWAP", "tf": "1h", "step": step_h,
        "side": side, "entry": entry, "stop": stop, "tp1": 90.0 if not is_long else 110.0,
        "rs": rs, "tb": t0, "t1": t0 - 2 * step_h, "y1": neck, "t2": t0 - step_h, "y2": neck,
    }

    # Build 40 baseline LTF bars safely on favorable side before start_ms
    base_ltf = []
    for k in range(40):
        bt = t0 + step_h - (40 - k) * step_l
        c = (98.0 - 0.02 * k) if not is_long else (102.0 + 0.02 * k)
        base_ltf.append([bt, c, c + 0.2, c - 0.2, c, 100.0])

    # Safe HTF bar (no reclaim)
    htf_safe = [[t0 + step_h, 98.0, 99.0, 97.5, 98.2, 500.0]] if not is_long else [[t0 + step_h, 102.0, 102.5, 101.0, 101.8, 500.0]]

    # (A) Only 1 LTF close beyond reclaim line -> warn_no_add (not early exit!)
    ltf_1 = base_ltf + (
        [[t0 + step_h, 99.5, 100.6, 99.4, 100.4, 180.0]]
        if not is_long else
        [[t0 + step_h, 100.5, 100.6, 99.4, 99.6, 180.0]]
    )
    r_warn = STF.evaluate_post_entry_reclaim_layers(x, htf_safe, ltf_1, side=side, entry_price=entry, start_ms=t0 + step_h)
    assert r_warn["level"] == "warn" and r_warn["action"] == "warn_no_add"
    assert r_warn["evidence"]["vol_expand"] is True

    # (B) HTF close beyond reclaim line -> full_exit (price-first, ignores indicators)
    htf_brk = (
        [[t0 + step_h, 99.0, 100.5, 98.8, 100.1, 100.0]]
        if not is_long else
        [[t0 + step_h, 101.0, 101.2, 99.5, 99.9, 100.0]]
    )
    r_htf = STF.evaluate_post_entry_reclaim_layers(x, htf_brk, base_ltf, side=side, entry_price=entry, start_ms=t0 + step_h)
    assert r_htf["level"] == "early_exit" and r_htf["action"] == "full_exit"
    assert r_htf["rule"] == "htf_close_beyond_reclaim_line"

    # (C) LTF 2 consecutive closes beyond reclaim line + high-vol reverse engulfing -> reduce_or_exit
    if not is_long:
        ltf_2_eng = base_ltf + [
            [t0 + step_h, 100.5, 100.6, 100.0, 100.2, 100.0],             # 1st close >= 100
            [t0 + step_h + step_l, 100.1, 101.4, 100.0, 101.2, 220.0],    # 2nd close >= 100, bullish engulfing, vol >= 1.5x
        ]
    else:
        ltf_2_eng = base_ltf + [
            [t0 + step_h, 99.5, 100.0, 99.4, 99.8, 100.0],                # 1st close <= 100
            [t0 + step_h + step_l, 99.9, 100.0, 98.6, 98.8, 220.0],       # 2nd close <= 100, bearish engulfing, vol >= 1.5x
        ]
    r_eng = STF.evaluate_post_entry_reclaim_layers(x, htf_safe, ltf_2_eng, side=side, entry_price=entry, start_ms=t0 + step_h)
    assert r_eng["level"] == "early_exit" and r_eng["action"] == "reduce_or_exit"
    assert r_eng["cond1_vol_engulf"] is True

    # (D) LTF 2 consecutive closes beyond reclaim line + >=50% push to RS + outside EMA20 + strong RSI -> reduce_or_exit
    # Entry=99.5, RS=104.0 -> 50% push = 101.75 (short); Entry=100.5, RS=96.0 -> 50% push = 98.25 (long)
    if not is_long:
        ltf_2_push = base_ltf + [
            [t0 + step_h, 100.0, 101.6, 99.9, 101.5, 100.0],
            [t0 + step_h + step_l, 101.6, 102.5, 101.5, 102.3, 100.0],    # not engulfing, low vol, but >101.75, >EMA20, RSI>55
        ]
    else:
        ltf_2_push = base_ltf + [
            [t0 + step_h, 100.0, 100.1, 98.4, 98.5, 100.0],
            [t0 + step_h + step_l, 98.4, 98.5, 97.5, 97.7, 100.0],        # not engulfing, low vol, but <98.25, <EMA20, RSI<45
        ]
    r_push = STF.evaluate_post_entry_reclaim_layers(x, htf_safe, ltf_2_push, side=side, entry_price=entry, start_ms=t0 + step_h)
    assert r_push["level"] == "early_exit" and r_push["action"] == "reduce_or_exit"
    assert r_push["cond2_half_ema_rsi"] is True

    # (E) LTF high-vol body beyond RS -> full_exit
    if not is_long:
        ltf_rs = base_ltf + [[t0 + step_h, 103.5, 104.5, 103.4, 104.2, 250.0]]
    else:
        ltf_rs = base_ltf + [[t0 + step_h, 96.5, 96.6, 95.5, 95.8, 250.0]]
    r_rs = STF.evaluate_post_entry_reclaim_layers(x, htf_safe, ltf_rs, side=side, entry_price=entry, start_ms=t0 + step_h)
    assert r_rs["level"] == "early_exit" and r_rs["action"] == "full_exit"
    assert r_rs["rule"] == "ltf_vol_body_beyond_rs"

    # (F) T-89 valid break hard gate preserved: without valid_break_confirm_ms, emits nothing
    ts_unconfirmed = {}
    out_none = STF._append_post_entry_reclaim_candidates(x, htf_brk, 0, ts_unconfirmed, [])
    assert out_none == []


def test_rs_intrabar_pierce_contains_no_move_stop_warning():
    t0 = 1_760_000_000_000
    step_h = 3_600_000
    step_l = 900_000
    x = {
        "event_id": "okx|TEST-USDT-SWAP|1h|t90_pierce", "signal_id": "okx|TEST-USDT-SWAP|1h|t90_pierce",
        "exchange": "okx", "symbol": "TEST-USDT-SWAP", "tf": "1h", "step": step_h,
        "side": "short", "entry": 99.0, "stop": 105.0, "tp1": 90.0, "rs": 104.0,
        "tb": t0, "t1": t0 - 2 * step_h, "y1": 100.0, "t2": t0 - step_h, "y2": 100.0,
        "_now_ms": t0 + step_h + 100_000,
    }
    htf = [[t0 + step_h, 99.0, 99.5, 98.0, 98.5, 100.0]]
    forming = [t0 + step_h, 103.5, 104.3, 103.2, 103.8, 50.0, 0, 0, "0"]
    ts = {"valid_break_confirm_ms": t0 + step_h}
    with mock.patch.object(STF, "_t85_resolve_ltf", return_value=("15m", step_l, [])), \
         mock.patch.object(STF, "_t86_resolve_live_ltf_and_ticker", return_value=(forming, 104.1)):
        cands = STF._t85_ltf_retest_nodes(x, htf, 0, ts, [])
    pierce = [c for c in cands if c.get("kind") == STF.T86_INTRABAR_RS_KIND]
    assert len(pierce) == 1
    assert "严禁撤移官方止损" in pierce[0]["text"]
    assert "保证金" not in pierce[0]["text"]


# ================================================================== 5. scan_htf.py 1H/4H 做空 cull_decision 淘汰过滤
def test_scan_htf_live_rows_applies_cull_decision_filter():
    # Minimal synthetic 1H DataFrame (70 bars)
    n = 70
    ts = pd.date_range("2026-12-10 00:00:00", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame({
        "dt": ts,
        "open": np.full(n, 100.0),
        "high": np.full(n, 101.0),
        "low": np.full(n, 99.0),
        "close": np.full(n, 100.0),
        "volume": np.full(n, 1000.0),
    })
    ev_keep = {"kind": "retest", "t": n - 2, "stop": 105.0, "t1": 90.0, "H": 30}
    ev_cull = {"kind": "retest", "t": n - 2, "stop": 105.0, "t1": 90.0, "H": 40}

    def fake_make_row(symbol, tf, df_, ev, df_up):
        return {
            "symbol": symbol, "tf": tf, "status": scan_htf.STATUS_RETEST,
            "H": ev["H"], "L": 10, "R": 50, "lt": 20, "rt": 45,
            "y1": 100.0, "y2": 100.0, "official_entry": 100.0, "stop": 105.0, "target_1h": 90.0,
            "rr": 2.0, "neck_standard_angle_deg": 0.0,
        }

    def fake_attach_cull(r, df_, df_htf=None, htf_ts=None):
        if r["H"] == 40:
            r["pattern_cull"] = True
            r["notify_blocked_by_cull"] = True
            r["pattern_cull_reasons"] = ["extreme_asymmetry_test"]
        else:
            r["pattern_cull"] = False
            r["notify_blocked_by_cull"] = False

    import pattern_cull_and_score100 as PCS
    with mock.patch.object(scan_htf, "make_row", side_effect=fake_make_row), \
         mock.patch.object(scan_htf.NSP, "may_enter_neck_break_notify_review", return_value=True), \
         mock.patch.object(scan_htf.S6, "attach_pattern_quality", return_value=None), \
         mock.patch.object(PCS, "attach_cull_and_score100", side_effect=fake_attach_cull) as m_cull:
        # Direct 4H must be present and short-aligned so scheme-B enforce does not
        # fail-close this cull-only fixture before attach_cull_and_score100 runs.
        n_up = 80
        up_i = np.arange(n_up)
        up_close = 220.0 - 1.2 * up_i.astype(float)
        df_up = pd.DataFrame({
            "dt": pd.date_range("2026-11-20", periods=n_up, freq="4h", tz="UTC"),
            "open": up_close + 0.4, "high": up_close + 0.8, "low": up_close - 0.8,
            "close": up_close, "volume": np.full(n_up, 1000.0),
        })
        res = scan_htf.live_rows("TESTUSDT", "1h", df, df_up, events=[ev_keep, ev_cull], nested=False)

    assert m_cull.call_count == 2
    assert len(res) == 1
    assert res[0]["H"] == 30
    assert res[0]["notify_blocked_by_cull"] is False
