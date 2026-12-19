"""T-88: Stage-tracking exit discipline, off-by-one bar count fix, MOVRUSDT cleanup,
IHS 4-tier sizing replacement, and 4-tier timeframe-aware stage summaries.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import notify_rr_text as RRT
import stage_tracking_followup as STF


STEP_4H = 14_400_000
STEP_15M = 900_000


def _cst_ms(year: int, month: int, day: int, h: int, m: int = 0) -> int:
    return int(dt.datetime(year, month, day, h, m, tzinfo=STF.NRT.CST).timestamp() * 1000)


def _dgai_4h_ticket(**extra) -> dict:
    tb = _cst_ms(2026, 12, 19, 0, 0)  # 00:00-04:00 4H break bar
    tk = dict(
        event_id="evt-dgai-4h-test",
        signal_id="okx|DGAI-USDT-SWAP|4h|2026-12-13 08:00|可入场",
        exchange="okx",
        symbol="DGAI-USDT-SWAP",
        tf="4h",
        step=STEP_4H,
        side="short",
        pattern="hs",
        t1=_cst_ms(2026, 12, 11, 0, 0),
        y1=0.7423,
        t2=_cst_ms(2026, 12, 17, 0, 0),
        y2=0.7714,
        tb=tb,
        rs_t=_cst_ms(2026, 12, 18, 0, 0),
        L_ms=_cst_ms(2026, 12, 10, 8, 0),
        stop=0.844918,
        entry=0.7787,
        tp1=0.64775,
        tp2=0.580267,
        rs=0.8355,
        valid_until_shanghai="2026-12-19 12:00",
        delivered_ms=_cst_ms(2026, 12, 19, 4, 15),
        row={"exchange": "okx", "symbol": "DGAI-USDT-SWAP", "stop": 0.844918,
             "official_entry": 0.7787, "target_1h": 0.64775, "valid_until_shanghai": "2026-12-19 12:00"},
    )
    tk.update(extra)
    return tk


def _dgai_4h_bars(include_third_after: bool = False) -> list:
    # 00:00-04:00 (break bar, closes at 04:00), 04:00-08:00 (#1 after), 08:00-12:00 (#2 after)
    bars = [
        [_cst_ms(2026, 12, 18, 20, 0), 0.81, 0.82, 0.785, 0.79, 1000.0],
        [_cst_ms(2026, 12, 19, 0, 0), 0.79, 0.795, 0.7764, 0.7787, 1500.0],   # break bar, close=04:00
        [_cst_ms(2026, 12, 19, 4, 0), 0.7787, 0.782, 0.7729, 0.779, 1200.0],  # +1 bar, close=08:00
        [_cst_ms(2026, 12, 19, 8, 0), 0.779, 0.785, 0.777, 0.7807, 1100.0],   # +2 bar, close=12:00
    ]
    if include_third_after:
        bars.append([_cst_ms(2026, 12, 19, 12, 0), 0.7807, 0.786, 0.778, 0.781, 1000.0])  # +3 bar, close=16:00
    return bars


def test_unheld_stage_tracking_never_emits_time_floor_or_span_stall():
    """Without has_live_position=True, stage tracking MUST NEVER emit time-floor or span-stall exit."""
    x = _dgai_4h_ticket()
    bars = _dgai_4h_bars(include_third_after=True)
    # Add even more sideways bars to also satisfy span-stall if it were enabled
    last_t = bars[-1][0]
    for i in range(1, 25):
        bars.append([last_t + i * STEP_4H, 0.780, 0.784, 0.778, 0.781, 900.0])
    ts = {
        "first_entry_hinted": True,
        "first_entry_close_ms": _cst_ms(2026, 12, 19, 4, 0),
    }
    with mock.patch.object(STF, "format_size_block", return_value="四档综合加仓核算 mock"):
        cands = STF.evaluate_ticket(x, bars, cut_ms=_cst_ms(2026, 12, 19, 0, 0), ticket_state=ts)
    kinds = [c.get("kind") for c in cands]
    assert "stage_time_floor_exit" not in kinds
    assert "stage_span_stall_exit" not in kinds
    assert not ts.get("time_exit_emitted")


def test_live_position_time_floor_exact_bar_count_no_off_by_one():
    """When has_live_position=True, 04:00 confirm -> 12:00 is only 2 closed 4H bars (NOT 3);
    16:00 is the 3rd closed 4H bar and triggers stage_time_floor_exit."""
    x = _dgai_4h_ticket()
    cut_ms = _cst_ms(2026, 12, 19, 0, 0)

    # At 12:00: only 2 closed bars strictly after 04:00 (04:00-08:00 and 08:00-12:00)
    ts_12 = {
        "has_live_position": True,
        "first_entry_hinted": True,
        "first_entry_close_ms": _cst_ms(2026, 12, 19, 4, 0),
    }
    with mock.patch.object(STF, "format_size_block", return_value="四档综合加仓核算 mock"):
        cands_12 = STF.evaluate_ticket(x, _dgai_4h_bars(include_third_after=False), cut_ms=cut_ms, ticket_state=ts_12)
    assert "stage_time_floor_exit" not in [c.get("kind") for c in cands_12]
    assert not ts_12.get("time_exit_emitted")

    # At 16:00: 3 closed bars strictly after 04:00 -> triggers stage_time_floor_exit
    ts_16 = {
        "has_live_position": True,
        "first_entry_hinted": True,
        "first_entry_close_ms": _cst_ms(2026, 12, 19, 4, 0),
    }
    with mock.patch.object(STF, "format_size_block", return_value="四档综合加仓核算 mock"):
        cands_16 = STF.evaluate_ticket(x, _dgai_4h_bars(include_third_after=True), cut_ms=cut_ms, ticket_state=ts_16)
    tf_cands = [c for c in cands_16 if c.get("kind") == "stage_time_floor_exit"]
    assert len(tf_cands) == 1
    assert tf_cands[0]["signals"][0]["confirm_close_ms"] == _cst_ms(2026, 12, 19, 16, 0)
    assert ts_16.get("time_exit_emitted") is True


def test_load_tracked_and_run_followup_filter_non_tradable_movrusdt():
    """Settling/delisted contracts like MOVRUSDT are filtered out in load_tracked,
    list_active_tickets, and run_followup without raising errors."""
    now_ms = _cst_ms(2026, 12, 19, 12, 15)
    movr_eid = "intrabar|binance|MOVRUSDT|15m|long|1797553800000"
    movr_tk = {
        "event_id": movr_eid,
        "signal_id": movr_eid,
        "exchange": "binance",
        "symbol": "MOVRUSDT",
        "tf": "15m",
        "side": "long",
        "t1": now_ms - 10 * STEP_15M,
        "y1": 1.20,
        "t2": now_ms - 4 * STEP_15M,
        "y2": 1.22,
        "tb": now_ms - 2 * STEP_15M,
        "stop": 1.15,
        "delivered_ms": now_ms - 2 * STEP_15M,
    }
    dgai_tk = _dgai_4h_ticket()

    def _fake_tradable(exch, sym):
        return sym != "MOVRUSDT"

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ib_path = tdp / "intrabar_watch_tickets.json"
        ib_path.write_text(json.dumps({"tickets": {movr_eid: movr_tk}}))
        st_path = tdp / "state.json"
        st_path.write_text(json.dumps({
            "emitted": {},
            "tickets": {
                movr_eid: {"neck_reclaim_confirmed": True, "branch": "B"},
                dgai_tk["event_id"]: {"first_entry_hinted": True, "first_entry_close_ms": _cst_ms(2026, 12, 19, 4, 0)},
            },
            "delivered_tickets": {
                dgai_tk["event_id"]: dgai_tk,
            },
        }))
        with (
            mock.patch.object(STF, "PROD_DB", tdp / "no_db.sqlite"),
            mock.patch.object(STF, "PROD_DB", tdp / "missing_delivery.sqlite"),
            mock.patch.object(STF, "STATE_PATH", st_path),
            mock.patch.object(STF, "OUT_DIR", tdp / "out"),
            mock.patch.object(STF, "_is_contract_tradable", side_effect=_fake_tradable),
            mock.patch.object(STF, "ensure_cutover", return_value={"cutover_start_ms": _cst_ms(2026, 12, 19, 0, 0), "cutover_start_shanghai": "x"}),
            mock.patch.object(STF, "fetch_bars", return_value=_dgai_4h_bars(include_third_after=False)),
            mock.patch.object(STF, "time") as mtime,
        ):
            mtime.time.return_value = now_ms / 1000.0
            tracked, skipped = STF.load_tracked(now_ms)
            assert tracked == []
            assert tracked == []  # T-89: intrabar_watch_tickets removed

            # DGAI 4H remains active at 12:15 (past 12:00 initial valid_until, within 24+2 bar horizon)
            active = STF.list_active_tickets(now_ms)
            assert [a["symbol"] for a in active] == ["DGAI-USDT-SWAP"]

            # run_followup retires MOVRUSDT in state["tickets"] and runs cleanly with 0 errors
            rep = STF.run_followup(enqueue=False, dry_report_only=True, wake=False, log=lambda m: None)
            assert rep["errors"] == []
            saved = json.loads(st_path.read_text())
            assert saved["tickets"][movr_eid]["terminal_reason"] == "contract_not_tradable"
            assert "terminal_reason" not in saved["tickets"][dgai_tk["event_id"]]


def test_ihs_long_replace_size_block_handles_four_tier_header():
    """_replace_size_block must replace '\n四档综合加仓核算' blocks on IHS long notices."""
    cand = {
        "text": "概要：测试\n正文\n四档综合加仓核算（镜像假价格）\n旧内容\n四价位参考：1.0",
        "signals": [{"text": "概要：测试\n正文\n四档综合加仓核算（镜像假价格）\n旧内容\n四价位参考：1.0"}],
    }
    with mock.patch.object(STF, "format_size_block", return_value="四档综合加仓核算（真实做多价）"):
        out = STF._replace_size_block(cand, {"exchange": "binance", "symbol": "BTCUSDT", "tf": "15m"}, "15")
    assert "四档综合加仓核算（真实做多价）" in out["text"]
    assert "镜像假价格" not in out["text"]
    assert "四价位参考：1.0" in out["text"]
    assert "四档综合加仓核算（真实做多价）" in out["signals"][0]["text"]


def test_stage_cash_includes_nonideal_and_rr_tier4_tight_stop():
    assert STF._STAGE_CASH_BY_KIND.get("stage_retest_fail_nonideal") == "30"
    x = {"exchange": "okx", "symbol": "DGAI-USDT-SWAP", "side": "short", "entry": 0.78, "stop": 0.85, "tp1": 0.65}
    ts = {
        "t57b_stages": {
            "4": {"price": 0.76, "combined_avg": 0.77, "tight_stop": 0.82},
        }
    }
    line = RRT.stage_rr_line(x, "stage_fourth_entry_hint", ts)
    assert "合并盈亏比" in line
    assert "按官方止损" in line


def test_four_tier_summaries_match_timeframe_caps_and_no_legacy_15_30_50():
    cases = [
        ({"tf": "15m", "entry": 100.0, "stop": 105.0, "tp1": 92.5, "score100": 60}, ("10", "20", "35", "50")),
        ({"tf": "15m", "entry": 100.0, "stop": 105.0, "tp1": 85.0, "score100": 72}, ("10", "30", "50", "70")),
        ({"tf": "1h", "entry": 100.0, "stop": 105.0, "tp1": 90.0}, ("30", "50", "70", "90")),
        ({"tf": "4h", "entry": 100.0, "stop": 105.0, "tp1": 90.0}, ("50", "70", "90", "110")),
    ]
    for tk, (t1, t2, t3, t4) in cases:
        s1 = STF._summary_for_stage("stage_first_entry_hint", "", "", x=tk)
        s2 = STF._summary_for_stage("stage_second_entry_hint", "", "", x=tk)
        s3 = STF._summary_for_stage("stage_third_entry_hint", "", "", x=tk)
        srb = STF._summary_for_stage("stage_rebreak_third_entry", "", "", x=tk)
        s4 = STF._summary_for_stage("stage_fourth_entry_hint", "", "", x=tk)
        assert f"累计可亏上限 {t1}U" in s1
        assert f"累计可亏上限 {t2}U" in s2
        assert f"累计可亏上限 {t3}U" in s3
        assert f"累计可亏上限 {t2}U" in srb and "第三次通知" not in srb
        assert f"累计可亏上限 {t4}U" in s4
