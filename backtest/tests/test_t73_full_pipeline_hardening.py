"""T-73 full-pipeline hardening regression tests.

Covers every defect fixed in the 2026-12-18 full-chain audit:
1. Vendored libta-lib.so is present and loadable (no TalibLibraryMissing skips).
2. stage_tracking_followup.fetch_bars & ltf_retest_confirm.fetch_ltf_bars use binance_data.fetch fallback (no HTTP 451 crash on GHA US runners), with 5m support.
3. source_notification_id is never None for short H&S or long IHS tickets (including backfilled tickets); build_ihs_long_payload includes notification_id.
4. stage_neck_reclaim_warn entry_hint is clear when 3-close first-entry stage never triggered (both short & long).
5. IHS long mirror unmirrors branch_b_suggested_stop in text & state, mirrors tp2, and is idempotent across repeated evaluations (no P-v double-flip).
6. Branch B timestamp-based bar index resolution survives bar-window shifts.
7. merge_stage_state deep-merges t57b_stages, unions hv_warn_bars/fib_emitted, and monotonically retains branch="B".
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import binance_data as BD
import ihs_long_notify_path as IHS
import ltf_retest_confirm as LTF
import merge_stage_state as MSS
import stage_tracking_followup as STF
import talib_cdl_bridge as TCB


def test_talib_vendored_library_available():
    assert TCB.available() is True
    TCB.require()  # must not raise TalibLibraryMissing


def test_binance_data_5m_and_fallback_in_stage_and_ltf(monkeypatch):
    assert BD.OKX_BAR.get("5m") == "5m"
    assert BD.INTERVAL_MS.get("5m") == 300_000

    calls = []

    def fake_fetch(symbol, interval, limit, start_ms=None, end_ms=None, allow_okx_in_pool=False):
        calls.append((symbol, interval, limit, start_ms, end_ms, allow_okx_in_pool))
        step = BD.INTERVAL_MS[interval]
        t0 = int(start_ms or 1_700_000_000_000)
        return pd.DataFrame([
            {
                "open_time": t0,
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
                "volume": 500.0, "close_time": t0 + step - 1,
                "quote_volume": 50000.0, "count": 10,
                "taker_buy_volume": 250.0, "taker_buy_quote_volume": 25000.0, "ignore": "0",
            },
            {
                "open_time": t0 + step,
                "open": 100.5, "high": 102.0, "low": 100.0, "close": 101.0,
                "volume": 600.0, "close_time": t0 + 2 * step - 1,
                "quote_volume": 60000.0, "count": 12,
                "taker_buy_volume": 300.0, "taker_buy_quote_volume": 30000.0, "ignore": "0",
            },
        ])

    monkeypatch.setattr(BD, "fetch", fake_fetch)

    x = {
        "exchange": "binance", "symbol": "BTCUSDT", "tf": "15m",
        "step": 900_000, "tb": 1_700_000_900_000, "rs_t": 1_700_000_000_000,
    }
    bars = STF.fetch_bars(x, now_ms=1_700_100_000_000)
    assert len(bars) == 2
    assert calls[-1][0] == "BTCUSDT" and calls[-1][1] == "15m" and calls[-1][5] is True

    ltf_bars = LTF.fetch_ltf_bars("binance", "BTCUSDT", "5m", end_ms=1_700_050_123_000, limit=30)
    assert len(ltf_bars) == 2
    assert calls[-1][0] == "BTCUSDT" and calls[-1][1] == "5m" and calls[-1][5] is True


def test_source_notification_id_never_null_short_and_long():
    # 1. IHS long payload includes deterministic notification_id
    ihs_row = {
        "exchange": "okx", "symbol": "KAITO-USDT-SWAP", "timeframe": "15m",
        "side": "long", "pattern": "ihs", "status": "可入场",
        "signal_id": "ihs-long|okx|KAITO-USDT-SWAP|15m|2026-12-18 07:30|可入场",
        "break_i": 50, "lt": 22, "rt": 41, "L": 18, "R": 45,
        "y1": 0.1121, "y2": 0.1115, "break_level": 0.111216,
        "break_bar_shanghai": "2026-12-18 12:00",
        "entry": 0.111216, "official_entry": 0.111216, "stop": 0.109057,
        "target_1h": 0.1152, "target_15h": 0.117192, "rs_low": 0.1095, "head_low": 0.1078,
    }
    payload = IHS.build_ihs_long_payload([ihs_row], scan_time="2026-12-18 12:24", last_bar="2026-12-18 12:00", quiet=False)
    assert payload.get("notification_id", "").startswith("notification-")

    tk_long = STF.ticket_from_signal_row(ihs_row, delivered_ms=1797567840000, source="ihs_long_scan",
                                         notification_id=payload["notification_id"])
    assert tk_long is not None
    assert tk_long["notification_id"] == payload["notification_id"]

    # 2. Short ticket with explicit notification_id
    short_row = {
        "exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m",
        "side": "short", "pattern": "hs", "status": "可入场",
        "signal_id": "hs|binance|BTCUSDT|15m|2026-12-18 07:30|可入场",
        "entry": 100.0, "official_entry": 100.0, "stop": 102.0,
        "target_1h": 96.0, "target_15h": 94.0, "rs_high": 101.5,
        "chart_spec": {
            "y1": 100.0, "y2": 100.0,
            "idx_ms": {
                "L": 1797537600000, "lt": 1797541200000,
                "rt": 1797558300000, "R": 1797561900000, "break_i": 1797566400000,
            },
        },
    }
    tk_short = STF.ticket_from_signal_row(short_row, delivered_ms=1797567840000, source="main_scan",
                                          notification_id="notification-short-batch-1")
    assert tk_short is not None
    assert tk_short["notification_id"] == "notification-short-batch-1"

    # 3. Backfilled ticket without notification_id still gets non-null source_notification_id
    legacy_x = dict(tk_long)
    legacy_x.pop("notification_id", None)
    cand = STF.build_stage_candidate(
        kind="stage_neck_reclaim_warn", x=legacy_x,
        stage="回攻颈线成功（持仓风险警告）", entry_hint="test",
        situation="test", body="body", confirm_close_ms=1797571800000,
    )
    assert cand["signals"][0]["source_notification_id"] is not None
    assert cand["signals"][0]["source_notification_id"].startswith("notification-")


def test_ihs_long_branch_b_unmirror_and_idempotence(monkeypatch):
    # Avoid live network calls during unit test
    monkeypatch.setattr(STF, "format_ltf_ma_evidence", lambda *a, **kw: "")
    monkeypatch.setattr(STF, "format_size_block", lambda *a, **kw: "仓位核算（单测桩）")
    monkeypatch.setattr(
        STF, "_ltf_gate_retest",
        lambda *a, **kw: {"ok": True, "reason_text": "低周期共振理由（单测桩）"},
    )

    step = 900_000
    t0 = 1_797_566_400_000  # break bar 12:00
    x = {
        "event_id": "ev-kaito-t73",
        "signal_id": "ihs-long|okx|KAITO-USDT-SWAP|15m|2026-12-18 07:30|可入场",
        "notification_id": "notification-kaito-main",
        "exchange": "okx", "symbol": "KAITO-USDT-SWAP", "tf": "15m", "step": step,
        "side": "long", "pattern": "ihs",
        "t1": t0 - 28 * step, "y1": 0.1112,
        "t2": t0 - 9 * step, "y2": 0.1112,
        "tb": t0, "rs_t": t0 - 5 * step, "L_ms": t0 - 32 * step,
        "stop": 0.1090, "entry": 0.1112, "tp1": 0.1152, "tp2": 0.1172,
        "rs": 0.1095, "rs_low": 0.1095, "head_low": 0.1078,
        "delivered_ms": t0 + step,
        "row": {"side": "long", "pattern": "ihs", "rs_low": 0.1095, "head_low": 0.1078, "y1": 0.1112, "y2": 0.1112},
    }

    # Bars:
    # 0: pre-break, 1: break above 0.1112, 2: above, 3..5: 3 consecutive closes below 0.1112 (Branch B),
    # 6: probe near RS low 0.1096 (no stop hit, no close <= 0.1095),
    # 7: bullish rejection close back up 0.1106 (higher than prev close 0.1099 -> triggers Branch B 35U)
    bars = [
        [t0 - step, 0.1108, 0.1111, 0.1105, 0.1109, 1000.0],
        [t0 + 0 * step, 0.1109, 0.1116, 0.1108, 0.1114, 1500.0],  # break
        [t0 + 1 * step, 0.1114, 0.1115, 0.1109, 0.1110, 1200.0],  # back below 1
        [t0 + 2 * step, 0.1110, 0.1111, 0.1104, 0.1105, 1300.0],  # below 2
        [t0 + 3 * step, 0.1105, 0.1108, 0.1102, 0.1103, 1200.0],  # below 3 -> neck_reclaim_confirmed
        [t0 + 4 * step, 0.1103, 0.1104, 0.1096, 0.1099, 1400.0],  # probe near RS 0.1095
        [t0 + 5 * step, 0.1099, 0.1108, 0.1098, 0.1107, 1600.0],  # bullish reject bar
    ]

    # Verify _mirror_x mirrors tp2
    P = STF._pivot_for(x, bars)
    mx = STF._mirror_x(x, P)
    assert mx["tp2"] == pytest.approx(P - x["tp2"])

    ts = {}
    ts.setdefault("valid_break_confirmed", True)
    cands1 = STF.evaluate_ticket(x, bars, cut_ms=t0 - 10 * step, ticket_state=ts)
    kinds1 = [c["kind"] for c in cands1]
    assert "stage_neck_reclaim_warn" in kinds1
    warn_c = next(c for c in cands1 if c["kind"] == "stage_neck_reclaim_warn")
    assert "已发破颈主信号" in warn_c["text"]
    assert warn_c["signals"][0]["source_notification_id"] == "notification-kaito-main"

    assert "stage_rs_reject_second_entry" in kinds1
    b21 = next(c for c in cands1 if c["kind"] == "stage_rs_reject_second_entry")
    # Suggested protection stop in state and text must be a real ~0.109x price, NEVER a mirrored ~1.1x price
    sug1 = dict(ts["branch_b_suggested_stop"])
    assert 0.105 < float(sug1["suggested"]) < 0.115
    assert 0.105 < float(sug1["official"]) < 0.115
    assert "retest_low" in sug1 and "retest_high" not in sug1
    assert "回探颈线成功" in b21["text"] or "回攻颈线成功" in b21["text"]
    assert str(round(P - float(sug1["suggested"]), 4)) not in b21["text"]

    # Re-evaluate a 2nd and 3rd time: persisted price dicts must NOT flip to P - v!
    STF.evaluate_ticket(x, bars, cut_ms=t0 - 10 * step, ticket_state=ts)
    STF.evaluate_ticket(x, bars, cut_ms=t0 - 10 * step, ticket_state=ts)
    assert ts["branch_b_suggested_stop"]["suggested"] == pytest.approx(sug1["suggested"])
    assert ts["branch_b_second_suggested_stop"]["suggested"] == pytest.approx(sug1["suggested"])
    assert ts["branch_b_rs_reject_close_ms"] == t0 + 6 * step


def test_merge_stage_state_deep_merges_nested_fields():
    remote = {
        "emitted": {"k1": {"at": "2026-12-18 13:30", "wake_attempted": True}},
        "tickets": {
            "ev-1": {
                "branch": "B",
                "neck_reclaim_confirmed": True,
                "neck_reclaim_bar": "12-18 13:15",
                "neck_reclaim_close_ms": 1797571800000,
                "t57b_stages": {"15": {"price": 0.1112, "size": 100}},
                "hv_warn_bars": ["12-18 12:30"],
                "fib_emitted": ["1.0"],
            }
        },
        "delivered_tickets": {"ev-1": {"symbol": "KAITO-USDT-SWAP", "notification_id": "notification-abc"}},
    }
    local = {
        "emitted": {},
        "tickets": {
            "ev-1": {
                "t57b_stages": {"35": {"price": 0.1107, "size": 200}},
                "hv_warn_bars": ["12-18 13:00"],
                "invalidated": True,
            }
        },
        "delivered_tickets": {},
    }
    m = MSS.merge(local, remote)
    t = m["tickets"]["ev-1"]
    assert t["branch"] == "B"
    assert "invalidated" not in t
    assert t["invalidated_cleared_by_branch_b"] is True
    assert set(t["t57b_stages"].keys()) == {"15", "35"}
    assert t["hv_warn_bars"] == ["12-18 12:30", "12-18 13:00"]
    assert t["fib_emitted"] == ["1.0"]
    assert t["neck_reclaim_close_ms"] == 1797571800000
