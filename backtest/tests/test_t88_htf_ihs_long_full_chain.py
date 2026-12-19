"""T-82 / T-88: 1H & 4H Inverse Head-and-Shoulders (IHS) long full-chain regression tests.

Covers:
1. scan_htf saves _htf_cycle_bars_cache.pkl and ihs_long_notify_path reuses it for 1h/4h with 0 extra HTTP.
2. ihs_long_notify_path 1h/4h signal mapping, HTF gate (1h->4h, 4h->1d), dedupe signal_id per TF,
   validity window (1h=4 bars, 4h=3 bars), 2-decimal RR, and 4-tier cumulative sizing
   (1H 30/50/70/90 U, 4H 50/70/90/110 U) + 1.10x anti-liq max safe integer leverage (no margin shown).
3. scan_runner.run_once dispatches ihs_long_notify_path for htf_tfs (1h & 4h) and populates ROUND_STATS.
4. intrabar_touch_runner & intrabar_touch_notify support 1h & 4h IHS long watchlist entries,
   per-(exchange,symbol,tf) cache keying, HTF gate (1h->4h, 4h->1d), watch ticket tf=1h/4h,
   and 1H/4H payload labels.
5. stage_tracking_followup registers and evaluates 1h (1h->15m) & 4h (4h->1h) IHS long tickets
   with proper small-TF mapping, mirror 3-close light entry, and no unheld time-floor exit.
"""
from __future__ import annotations

import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

BT = Path(__file__).resolve().parents[1]
ROOT = BT.parent
for _p in (ROOT, BT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _make_closed_df(n: int = 160, freq: str = "1h", base_price: float = 100.0,
                    start: str = "2026-12-01 00:00") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    open_ms = (idx.asi8 // 10**6).astype("int64")
    step_ms = int(pd.Timedelta(freq).total_seconds() * 1000)
    close_ms = open_ms + step_ms - 1
    base = np.full(n, base_price, dtype=float)
    return pd.DataFrame({
        "open_time": open_ms,
        "close_time": close_ms,
        "open": base,
        "high": base + 0.5,
        "low": base - 0.5,
        "close": base + 0.1,
        "volume": np.full(n, 1000.0),
        "dt": idx,
        "atr": np.full(n, 0.5),
    })


def test_scan_htf_cache_reused_by_ihs_long_1h_and_4h(tmp_path):
    """scan_htf._save_htf_cycle_bars_cache writes pickle that ihs_long_notify_path reuses with 0 HTTP."""
    import scan_htf as HTF
    import ihs_long_notify_path as IHS

    df_1h = _make_closed_df(160, freq="1h", start="2026-12-01 00:00")
    df_4h = _make_closed_df(160, freq="4h", start="2026-10-01 00:00")
    df_1d = _make_closed_df(140, freq="1D", start="2026-07-01 00:00")

    cache_file = tmp_path / "_htf_cycle_bars_cache.pkl"
    with mock.patch.object(HTF, "HTF_CYCLE_BARS_CACHE_PATH", cache_file):
        HTF._save_htf_cycle_bars_cache({
            ("binance", "ETHUSDT", "1h"): df_1h,
            ("binance", "ETHUSDT", "4h"): df_4h,
            ("binance", "ETHUSDT", "1d"): df_1d,
        })
    assert cache_file.exists()

    seen_detect = []
    seen_gate_deltas = []

    def fake_detect(df, max_age_bars=None):
        seen_detect.append((len(df), max_age_bars))
        return [{
            "status": "可入场", "kind": "entry", "structure_id": "s1",
            "L": 80, "H": 100, "R": 120, "lt": 90, "rt": 110,
            "y1": 100.0, "y2": 100.0, "t": len(df) - 1, "break_i": len(df) - 1,
            "first_break_t": len(df) - 1, "neck": 100.0, "break_level": 100.0,
            "stop": 95.0, "t1": 112.0, "t2": 118.0, "rr_est": 2.4,
            "neck_standard_angle_deg": 0.0, "age": 0, "max_age_bars": max_age_bars,
            "ls_low": 96.0, "head_low": 92.0, "rs_low": 95.5, "head_height": 8.0,
            "entry_discipline": "未回踩不追多",
        }]

    def fake_gate(r, df, *, df_htf=None, htf_ts=None, htf_bar_delta=None, require_htf=False):
        seen_gate_deltas.append((htf_bar_delta, df_htf is not None, require_htf))
        r["notify_structure_gate"] = {"evaluated": True, "passes": True, "wave_case": "情形乙", "blocks": []}
        return r["notify_structure_gate"]

    with (
        mock.patch.object(IHS, "OUT_DIR", tmp_path),
        mock.patch.object(IHS, "load_pools", return_value={"binance": ["ETHUSDT"], "okx": []}),
        mock.patch.object(IHS, "fetch_closed_tf", side_effect=AssertionError("should not HTTP fetch when cached")),
        mock.patch.object(IHS.SIL, "detect", side_effect=fake_detect),
        mock.patch.object(IHS.IG, "attach_ihs_structure_gate", side_effect=fake_gate),
        mock.patch.object(IHS.IG, "filter_ihs_neck_break_notify_rows", side_effect=lambda rows: rows),
        mock.patch.object(IHS.IG, "may_enter_ihs_neck_break_notify_review", return_value=True),
        mock.patch("pattern_cull_and_score100.attach_cull_and_score100", side_effect=lambda r, df, **kw: r.update(score100_total=72)),
        mock.patch("render_ihs_long_chart.plot_ihs_long", return_value=tmp_path / "chart.png"),
        mock.patch("notify_compose.attach_annotations", return_value=None),
    ):
        sigs_1h, st_1h = IHS.scan_pool(timeframe="1h", log=lambda _m: None)
        sigs_4h, st_4h = IHS.scan_pool(timeframe="4h", log=lambda _m: None)

    assert st_1h["cache_hits"] == 1 and st_1h["htf_cache_hits"] == 1
    assert st_4h["cache_hits"] == 1 and st_4h["htf_cache_hits"] == 1
    assert seen_detect == [(160, 2), (160, 1)]
    assert seen_gate_deltas == [
        (pd.Timedelta(hours=4), True, True),
        (pd.Timedelta(days=1), True, True),
    ]
    assert len(sigs_1h) == 1 and sigs_1h[0]["timeframe"] == "1h"
    assert len(sigs_4h) == 1 and sigs_4h[0]["timeframe"] == "4h"
    assert "|1h|" in sigs_1h[0]["signal_id"]
    assert "|4h|" in sigs_4h[0]["signal_id"]
    assert sigs_1h[0]["signal_id"] != sigs_4h[0]["signal_id"]
    assert "1H" in sigs_1h[0]["notify_title"] and "盈亏比 2.40" in sigs_1h[0]["notify_line"]
    assert "4H" in sigs_4h[0]["notify_title"] and "盈亏比 2.40" in sigs_4h[0]["notify_line"]


@pytest.mark.parametrize("tf,expected_caps", [
    ("1h", [30, 50, 70, 90]),
    ("4h", [50, 70, 90, 110]),
])
def test_ihs_long_1h_4h_payload_four_tier_sizing_and_110x_leverage(tf, expected_caps):
    """1H and 4H IHS long payloads get 4-tier cumulative caps + 1.10x max safe integer leverage, no margin."""
    import ihs_long_notify_path as IHS
    import break_sizing_notify as BSN

    df = _make_closed_df(160, freq=tf, start="2026-12-01 00:00")
    row = {
        "status": "可入场", "kind": "entry", "structure_id": f"s_{tf}",
        "L": 80, "H": 100, "R": 120, "lt": 90, "rt": 110,
        "y1": 100.0, "y2": 100.0, "t": 159, "break_i": 159, "first_break_t": 159,
        "neck": 100.0, "break_level": 100.0,
        "stop": 95.0, "t1": 112.0, "t2": 118.0, "rr_est": 2.4,
        "neck_standard_angle_deg": -2.5, "age": 0, "max_age_bars": 2,
        "ls_low": 96.0, "head_low": 92.0, "rs_low": 95.5, "head_height": 8.0,
        "score100": 72, "score100_total": 72,
        "notify_structure_gate": {"evaluated": True, "passes": True, "wave_case": "情形乙"},
    }
    sig = IHS.ihs_row_to_signal(row, df, exchange="binance", symbol="ETHUSDT", timeframe=tf)
    payload = IHS.build_ihs_long_payload(
        [sig], scan_time="2026-12-19 12:30", last_bar="2026-12-19 12:00",
        quiet=False, timeframe=tf,
    )
    assert payload["timeframe"] == tf

    import runpy
    from decimal import Decimal as D
    CALC = runpy.run_path(str(ROOT / "position_calc" / "calc.py"))
    TS_MOD = runpy.run_path(str(ROOT / "position_calc" / "three_stage.py"))
    assert BSN._sig_tf(sig) == tf
    assert BSN._side(sig) == "long"
    inst = CALC["Instrument"](
        exchange="binance", symbol="ETHUSDT", ct_val=D("1"), ct_mult=D("1"),
        lot_sz=D("0.001"), min_sz=D("0.001"), tick_sz=D("0.01"),
        max_lever=D("100"), min_notional=D("5"), qty_unit="coins",
    )
    tiers = [CALC["Tier"](tier=1, min_sz=D("0"), max_sz=D("5000000"),
                          mmr=D("0.004"), max_lever=D("100"), cum_fast=D("0"), unit="notional")]
    bundle = CALC["MarketBundle"](
        instrument=inst, tiers=tiers, last_price=D("100.0"),
        funding_rate_abs=D("0.00005"), funding_rate_signed="0.00005",
        funding_ts_ms=None, fetched_at_bj="2026-12-19 12:00:00 +0800", sources={"mock": "1"},
    )
    ass = CALC["Assumptions"](
        taker_fee_rate=D("0.0005"), slippage_bps=D("5"),
        funding_settlements=0, funding_rate_abs=D("0.00005"), extra_headroom_usdt=D("0.5"),
    )
    profile = TS_MOD["resolve_tier_profile"](tf=tf, rr=2.4, score100=72)
    assert [int(x) for x in profile["targets"]] == expected_caps
    plan_data = {
        "exchange": "binance", "symbol": "ETHUSDT", "side": "long",
        "entry": "100.0", "stop": "95.0", "tier_profile": profile, "stages": [],
    }
    TS_MOD["build_cumulative_plan"](plan_data, bundle, "long", D("100.0"), D("95.0"), ass)
    assert len(plan_data["cumulative_plan"]) == 4
    caps = [int(round(float(st["target_total_loss"]))) for st in plan_data["cumulative_plan"]]
    assert caps == expected_caps
    text = TS_MOD["format_cumulative_text"](plan_data, include_formula=False, include_margin=False)
    for cap in expected_caps:
        assert f"{cap}" in text
    assert "保证金" not in text
    assert "最高安全杠杆" in text or "安全杠杆" in text or "×" in text
    # Verify attach_to_payload injects formatted block into both signal and top-level notify_lines
    with mock.patch.object(BSN, "fetch_block_with_reason", return_value=(text, None)):
        BSN.attach_to_payload(payload, log=lambda _m: None)
    assert payload["signals"][0]["t57_sizing_status"] == "ok"
    assert "保证金" not in payload["signals"][0]["notify_line"]
    assert payload["notify_lines"][0] == payload["signals"][0]["notify_line"]


def test_scan_runner_dispatches_ihs_long_for_htf_tfs(tmp_path):
    """scan_runner.run_once calls run_ihs_long_notify for 1h and 4h when htf_tfs=['1h', '4h']."""
    import scan_runner as SR
    import ihs_long_notify_path as IHS

    called = []

    def fake_ihs_run(**kw):
        called.append((kw.get("timeframe", "15m"), kw.get("catchup_valid_window", False)))
        return {"enabled": True, "timeframe": kw.get("timeframe", "15m"),
                "n_eligible": 0, "n_fresh": 0, "posted": False, "rc": 0}

    with (
        mock.patch.object(SR, "LOCK_PATH", tmp_path / "runner.lock"),
        mock.patch.object(SR, "run_htf", return_value=0),
        mock.patch.object(IHS, "run_ihs_long_notify", side_effect=fake_ihs_run),
    ):
        rc = SR.run_once(dry_run=True, htf_tfs=["1h", "4h"], skip_15m=True)

    assert rc == 0
    assert called == [("1h", False), ("4h", False)]
    assert SR.ROUND_STATS["ihs_long_1h"]["timeframe"] == "1h"
    assert SR.ROUND_STATS["ihs_long_4h"]["timeframe"] == "4h"


def test_intrabar_touch_runner_and_notify_support_1h_4h_ihs_long(tmp_path):
    """1H and 4H IHS long watchlist entries run intrabar touch, pass HTF gate, record tf ticket, and format 1H/4H."""
    import intrabar_touch_runner as ITR
    import intrabar_touch_notify as ITN

    for tf, label in (("1h", "1H"), ("4h", "4H")):
        df = _make_closed_df(140, freq=tf, base_price=100.0, start="2026-11-01 00:00")
        # Construct an IHS geometry: L=80, lt=90, H=100 (low=90), rt=110, R=120 (low=95), neck=100
        df.loc[80, "low"] = 95.0
        df.loc[90, "high"] = 100.0
        df.loc[100, "low"] = 90.0
        df.loc[110, "high"] = 100.0
        df.loc[120, "low"] = 95.0
        # All closed bars after R stay below neck=100
        df.loc[121:138, ["open", "high", "low", "close"]] = [98.0, 99.0, 97.5, 98.5]
        # Last bar (139) is forming and touches above neck=100
        df.loc[139, ["open", "high", "low", "close"]] = [99.0, 100.8, 98.8, 100.4]
        df["closed"] = True
        df.loc[139, "closed"] = False

        entry = ITR.build_watchlist_entry(
            exchange="okx", symbol="ETH-USDT-SWAP", side="long", pattern="ihs",
            timeframe=tf,
            L_ms=int(df["open_time"].iloc[80]),
            H_ms=int(df["open_time"].iloc[100]),
            R_ms=int(df["open_time"].iloc[120]),
            lt_ms=int(df["open_time"].iloc[90]),
            rt_ms=int(df["open_time"].iloc[110]),
            y1=100.0, y2=100.0,
        )
        assert entry["timeframe"] == tf
        assert f"|{tf}|long|" in entry["structure_key"]

        seen_up_tf = []

        def fake_up(ex, sym, t):
            seen_up_tf.append(t)
            return None

        tickets_file = tmp_path / f"tickets_{tf}.json"
        ledger_file = tmp_path / f"ledger_{tf}.json"
        dry_file = tmp_path / f"dry_{tf}.json"
        with (
            mock.patch.object(ITR, "WATCH_TICKETS", tickets_file),
            mock.patch("htf_board_fill_candidate.fetch_up_frame_cached", side_effect=fake_up),
            mock.patch("ihs_notify_gate.attach_ihs_structure_gate",
                       side_effect=lambda row, d, **kw: row.update(
                           notify_structure_gate={"evaluated": True, "passes": True, "wave_case": "情形乙", "blocks": []}
                       )),
            mock.patch("pattern_cull_and_score100.attach_cull_and_score100",
                       side_effect=lambda row, d, **kw: row.update(score100_total=75, score100_summary_line="总分 75")),
        ):
            res = ITR.run_intrabar_check(
                watchlist=[entry],
                fetch_fn=lambda ex, sym, t: df,
                ledger_path=ledger_file,
                out_path=dry_file,
            )

        assert seen_up_tf == [tf]
        touch_evs = [e for e in res["events"] if e.get("kind") == "touch"]
        assert len(touch_evs) == 1
        assert touch_evs[0]["timeframe"] == tf
        # Ticket saved with correct tf
        tk_data = __import__("json").loads(tickets_file.read_text(encoding="utf-8"))
        tk = next(iter(tk_data["tickets"].values()))
        assert tk["tf"] == tf and tk["side"] == "long" and tk["pattern"] == "ihs"
        # Notify payload formats 1H / 4H cleanly
        pay = ITN.compose_touch_payload(touch_evs, quiet=False)
        assert pay["signals"][0]["timeframe"] == tf
        assert f"|{tf}|long|" in pay["signals"][0]["signal_id"]
        assert f" {label} 盘中触线" in pay["notify_lines"][0]


@pytest.mark.parametrize("tf,expected_ltf", [
    ("1h", "15m"),
    ("4h", "1h"),
])
def test_stage_tracking_evaluates_1h_4h_ihs_long_with_ltf_mapping(tf, expected_ltf):
    """stage_tracking_followup evaluates 1h (1h->15m) & 4h (4h->1h) IHS long tickets without unheld time-floor exit."""
    import stage_tracking_followup as STF

    step_ms = STF.STEP[tf]
    ltf_tf, ltf_step = STF.EXTREME_LTF_MAP[tf]
    assert ltf_tf == expected_ltf

    t0 = int(pd.Timestamp("2026-12-18 00:00", tz="UTC").timestamp() * 1000)
    # Build 10 HTF bars as (open_time, open, high, low, close, volume) tuples; price stays > neck=100
    bars = []
    for i in range(10):
        ot = t0 + i * step_ms
        bars.append((ot, 100.5 + 0.1 * i, 101.5 + 0.1 * i, 100.2 + 0.1 * i, 101.0 + 0.1 * i, 1000.0))
    # Build 6 LTF bars after tb with 3 consecutive closes > neck=100
    ltf_bars = []
    for j in range(6):
        ot = t0 + step_ms + j * ltf_step
        ltf_bars.append((ot, 100.4, 101.2, 100.2, 100.9 + 0.05 * j, 500.0))

    ticket = {
        "event_id": f"ihs-long|binance|ETHUSDT|{tf}|2026-12-17 12:00|可入场",
        "signal_id": f"ihs-long|binance|ETHUSDT|{tf}|2026-12-17 12:00|可入场",
        "exchange": "binance", "symbol": "ETHUSDT",
        "tf": tf, "step": step_ms,
        "side": "long", "pattern": "ihs",
        "t1": t0 - 20 * step_ms, "y1": 100.0,
        "t2": t0 - 10 * step_ms, "y2": 100.0,
        "tb": t0, "rs_t": t0 - 5 * step_ms, "L_ms": t0 - 30 * step_ms,
        "stop": 95.0, "entry": 100.0, "tp1": 112.0, "tp2": 118.0,
        "rs": 95.5, "rs_low": 95.5,
        "delivered_ms": t0 + step_ms,
        "row": {"side": "long", "pattern": "ihs", "timeframe": tf, "score100": 72},
        "_ltf_extreme_force": True,
    }
    tstate = {}
    cut_ms = t0
    with mock.patch("ltf_retest_confirm.fetch_ltf_bars", return_value=ltf_bars):
        cands = STF.evaluate_ticket(ticket, bars, cut_ms, tstate)
    kinds = [c.get("kind") for c in cands]
    # Unheld ticket MUST NOT emit time-floor or span-stall exit
    assert "stage_time_floor_exit" not in kinds
    assert "stage_span_stall_exit" not in kinds
    # Small-TF 3 consecutive closes above neck triggers light entry hint
    assert "stage_three_close_left" in kinds
    c3 = next(c for c in cands if c.get("kind") == "stage_three_close_left")
    assert c3.get("side") == "long" or all(s.get("side") == "long" for s in c3.get("signals") or [])
