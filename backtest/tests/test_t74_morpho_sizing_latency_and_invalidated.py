"""T-74 regression tests:
1. Binance position sizing succeeds under HTTP 451 (US GHA runner) + expired spec_cache,
   for both long (IHS) and short (H&S) first-breakout notices, and syncs payload["notify_lines"].
2. Genuine sizing failure records explicit real reason (t57_sizing_status="failed", 非报文截断)
   instead of leaving the block blank.
3. Pre-confirmation single close back across neckline does NOT set invalidated=True (short & long
   mirrored); persisted spurious invalidated is auto-cleared so subsequent 3-bar confirmation
   (stage_first_entry_hint) and warnings work cleanly.
4. Scan speedup: PUBLISH_LAG_SEC=15, scan_15m saves _cycle_bars_cache.pkl and ihs_long_notify_path
   reuses cached 15m/1h bars without duplicate HTTP calls.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

BT = Path(__file__).resolve().parents[1]
REPO = BT.parent
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import break_sizing_notify as BSN
import gha_self_chain as CH
import ihs_long_notify_path as IHS
import merge_stage_state as MSS
import scan_15m as S15
import stage_tracking_followup as STF


# ------------------------------------------------------------------ 1. Binance 451 sizing
def test_binance_three_stage_succeeds_under_sim_451_and_expired_cache_both_sides():
    three_stage = REPO / "position_calc" / "three_stage.py"
    spec_dir = REPO / "position_calc" / "spec_cache"
    assert (spec_dir / "binance_exchange_info.json").exists()
    assert (spec_dir / "binance_brackets.json").exists()

    env = dict(os.environ)
    env["HS_SIM_FAPI_451"] = "1"
    env["CALC_SPEC_CACHE_TTL_S"] = "0"  # force stale-cache fallback path

    for side, entry, stop in [
        ("long", "1.4430", "1.4309285714285713"),
        ("short", "1.4430", "1.4550714285714287"),
    ]:
        p = subprocess.run(
            [sys.executable, str(three_stage), "--exchange", "binance", "--symbol", "MORPHOUSDT",
             "--side", side, "--entry", entry, "--stop", stop, "--json"],
            capture_output=True, text=True, timeout=15, env=env,
        )
        assert p.returncode == 0, f"{side} failed: {p.stderr}"
        data = json.loads(p.stdout)
        assert data.get("locked_leverage") == ("47" if side == "long" else "46"), data
        plan = data.get("cumulative_plan") or []
        assert [str(x["target_total_loss"]) for x in plan] == ["15", "30", "50"]
        assert all(x["standalone"]["ok"] for x in plan)


def test_break_sizing_attach_syncs_notify_lines_and_reports_real_error_on_failure():
    # Success path syncs top-level notify_lines
    BSN._CACHE.clear()
    payload = {
        "kind": "signals",
        "signals": [{
            "signal_id": "ihs-long|binance|MORPHOUSDT|15m|2026-12-18 13:15|可入场",
            "exchange": "binance",
            "symbol": "MORPHOUSDT",
            "side": "long",
            "official_entry": 1.4430,
            "stop": 1.4309285714285713,
            "notify_line": "首次破颈行",
            "notify_body": "首次破颈正文",
        }],
        "notify_lines": ["首次破颈行"],
    }
    with mock.patch.object(BSN, "fetch_block_with_reason", return_value=("三档综合加仓核算\n锁定安全杠杆：37×", None)):
        n = BSN.attach_to_payload(payload)
    assert n == 1
    sig = payload["signals"][0]
    assert sig["t57_sizing_status"] == "ok"
    assert "三档综合加仓核算" in sig["notify_body"]
    assert "三档综合加仓核算" in payload["notify_lines"][0]

    # Failure path: never leaves blank, never claims truncation
    payload_fail = {
        "kind": "signals",
        "signals": [{
            "signal_id": "hs|binance|FAKEUSDT|15m|2026-12-18 13:15|可入场",
            "exchange": "binance",
            "symbol": "FAKEUSDT",
            "side": "short",
            "official_entry": 10.0,
            "stop": 10.5,
            "notify_line": "首次破颈行",
            "notify_body": "首次破颈正文",
        }],
        "notify_lines": ["首次破颈行"],
    }
    with mock.patch.object(BSN, "fetch_block_with_reason", return_value=(None, "CalcError: NOT_FOUND")):
        n2 = BSN.attach_to_payload(payload_fail)
    assert n2 == 0
    s2 = payload_fail["signals"][0]
    assert s2["t57_sizing_status"] == "failed"
    assert "NOT_FOUND" in s2["t57_sizing_error"]
    assert "非报文截断" in s2["t57_sizing_note"]
    # 2026-12-19 09:57：核算失败也不阻断通知；正文只多出一行具体盈亏比（原文保留）
    assert s2["notify_body"].startswith("首次破颈正文")
    assert "盈亏比参考：盈亏比" in s2["notify_body"]


# ------------------------------------------------------------------ 2. Pre-confirmation invalidated fix
STEP = 900_000
TB = 1_797_585_300_000


def _bar(t, o, h, l, c, v=100.0):
    return [t, float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, pivot=100.0):
    t, o, h, l, c, v = b
    return [t, 2 * pivot - o, 2 * pivot - l, 2 * pivot - h, 2 * pivot - c, v]


def _short_ticket():
    return {
        "event_id": "ev-t74-short", "signal_id": "sig-t74-short",
        "exchange": "binance", "symbol": "MORPHOUSDT", "tf": "15m", "step": STEP,
        "side": "short", "pattern": "hs",
        "t1": TB - 10 * STEP, "y1": 100.0, "t2": TB - 4 * STEP, "y2": 100.0,
        "tb": TB, "rs_t": TB - 2 * STEP, "L_ms": TB - 12 * STEP,
        "stop": 105.0, "entry": 98.0, "tp1": 90.0, "tp2": 85.0, "rs": 104.0,
        "row": {"side": "short", "pattern": "hs", "stop": 105.0, "official_entry": 98.0, "target_1h": 90.0},
    }


def _long_ticket():
    return {
        "event_id": "ev-t74-long", "signal_id": "sig-t74-long",
        "exchange": "binance", "symbol": "MORPHOUSDT", "tf": "15m", "step": STEP,
        "side": "long", "pattern": "ihs",
        "t1": TB - 10 * STEP, "y1": 100.0, "t2": TB - 4 * STEP, "y2": 100.0,
        "tb": TB, "rs_t": TB - 2 * STEP, "L_ms": TB - 12 * STEP,
        "stop": 95.0, "entry": 102.0, "tp1": 110.0, "tp2": 115.0, "rs": 96.0, "rs_low": 96.0,
        "row": {"side": "long", "pattern": "ihs", "stop": 95.0, "official_entry": 102.0, "target_1h": 110.0},
    }


def test_pre_confirm_single_bar_dip_does_not_invalidate_and_allows_later_3bar_first_entry():
    # Pre-bars + break bar (TB: close 99 < 100) + 1 dip back above neck (close 100.5)
    # + 3 consecutive closes below neck (99.5, 99.2, 99.0 >= entry 98.0 -> near-neck first entry!)
    pre = [_bar(TB - (12 - k) * STEP, 101, 102, 100.5, 101.2, 100) for k in range(12)]
    bars_dip = pre + [
        _bar(TB, 100.2, 100.3, 98.8, 99.0, 120),
        _bar(TB + STEP, 99.0, 100.8, 98.9, 100.5, 110),
    ]
    bars_3confirm = bars_dip + [
        _bar(TB + 2 * STEP, 100.5, 100.6, 99.2, 99.5, 130),
        _bar(TB + 3 * STEP, 99.5, 99.7, 99.0, 99.2, 140),
        _bar(TB + 4 * STEP, 99.2, 99.4, 98.8, 99.0, 150),
    ]

    for x, bd, b3 in [
        (_short_ticket(), bars_dip, bars_3confirm),
        (_long_ticket(), [_flip_bar(b) for b in bars_dip], [_flip_bar(b) for b in bars_3confirm]),
    ]:
        # Even starting from MORPHO's persisted state with spurious invalidated=True
        ts = {"retest_final": "破位失效（离开颈线前收盘回到外延颈上方；既有规则，不通知）", "invalidated": True}
        with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
            STF.evaluate_ticket(x, bd, 0, ts)
        assert not ts.get("invalidated"), f"{x['side']} should clear spurious pre-confirm invalidated"

        with mock.patch.object(STF, "format_size_block", return_value="仓位核算"), \
             mock.patch.object(STF, "_first_entry_quant_gate", return_value={"ok": True, "total": 80, "pass": True, "push": True}):
            cands = STF.evaluate_ticket(x, b3, 0, ts)
        kinds = [c["kind"] for c in cands if c.get("_push")]
        assert "stage_first_entry_hint" in kinds, (x["side"], kinds, ts)
        assert ts.get("first_entry_hinted") is True
        assert not ts.get("invalidated")


def test_merge_stage_state_drops_spurious_pre_confirm_invalidated():
    merged = MSS.merge(
        {"tickets": {"m1": {"retest_final": "破位失效（...）", "t57b_stages": {}}}},
        {"tickets": {"m1": {"retest_final": "破位失效（...）", "invalidated": True, "t57b_stages": {}}}},
    )
    assert "invalidated" not in merged["tickets"]["m1"]


# ------------------------------------------------------------------ 3. Speedup checks
def test_publish_lag_and_cycle_bars_cache_reuse(tmp_path):
    assert CH.PUBLISH_LAG_SEC == 15

    # Build a minimal cached 15m DataFrame and verify ihs_long_notify_path.scan_pool uses it
    idx = pd.date_range("2026-12-18 00:00", periods=130, freq="15min", tz="UTC")
    df15 = pd.DataFrame({
        "open_time": (idx.asi8 // 10**6),
        "open": 1.0, "high": 1.01, "low": 0.99, "close": 1.0, "volume": 100.0,
        "dt": idx,
    })
    cache_file = tmp_path / "_cycle_bars_cache.pkl"
    with mock.patch.object(S15, "OUT_DIR", tmp_path), \
         mock.patch.object(S15, "CYCLE_BARS_CACHE_PATH", cache_file), \
         mock.patch.object(IHS, "OUT_DIR", tmp_path):
        S15._save_cycle_bars_cache({("binance", "MORPHOUSDT", "15m"): df15})
        assert cache_file.exists()
        with mock.patch.object(IHS, "fetch_closed_15m", side_effect=AssertionError("should not HTTP fetch")), \
             mock.patch("scan_ihs_long.detect", return_value=[]):
            sigs, stats = IHS.scan_pool(pools={"binance": ["MORPHOUSDT"], "okx": []})
        assert stats["scanned"] == 1
        assert stats["cache_hits"] == 1
        assert sigs == []


# ------------------------------------------------------------------ 4. Intrabar watchlist cap, ATR gate & wait loop
def test_chain_wait_runs_stage_every_300s_and_no_intrabar_watch():
    slept, stages = [], []
    CH._sleep_with_stage_watch(
        15 * 60,
        sleep=slept.append,
        watch=lambda: stages.append(1),
    )
    assert sum(slept) == 15 * 60
    assert len(stages) >= 2      # every ~300s during the wait

    text = (REPO / ".github" / "workflows" / "scan_chain.yml").read_text(encoding="utf-8")
    assert "HS_CHAIN_INTRABAR_WATCH" not in text
    assert 'HS_CHAIN_STAGE_WATCH: "0"' in text
    assert 'git checkout -B' in text
