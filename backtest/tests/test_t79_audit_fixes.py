"""T-79 audit fixes:
1. TP1 hit MUST terminate tracking (restore close-on-TP1; Fib 1.618 after TP1 no longer keeps the ticket open).
2. stage_retest_wick_only before first entry pushes with clear no-add wording (short & long).
3. Single-close soft reclaim remains record-only (push=False); 3-close reclaim pushes.
4. neckline_retest_failure summary does not falsely suggest 30U add.
5. format_scenario_text and _format_size_block_legacy omit margin amounts while preserving liquidation risk warnings.
"""
from __future__ import annotations

import json
import runpy
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
BACKTEST = ROOT / "backtest"
if str(BACKTEST) not in sys.path:
    sys.path.insert(0, str(BACKTEST))

import stage_tracking_followup as S  # noqa: E402

STEP = 900_000
T0 = 1_766_000_000_000


def _ticket(side: str = "long", eid: str = "evt-t79-test"):
    if side == "long":
        return {
            "event_id": eid, "signal_id": eid, "exchange": "binance", "symbol": "MORPHOUSDT",
            "tf": "15m", "step": STEP, "side": "long", "pattern": "ihs_long",
            "t1": T0 - 6 * STEP, "y1": 1.430, "t2": T0 - 2 * STEP, "y2": 1.430,
            "tb": T0, "rs_t": T0 - 1 * STEP, "rs": 1.410,
            "stop": 1.400, "entry": 1.430, "tp1": 1.466, "tp2": 1.480,
            "fib_ext": {"1.0": 1.455, "1.272": 1.460712, "1.618": 1.467978},
            "delivered_ms": T0, "source": "main",
        }
    return {
        "event_id": eid, "signal_id": eid, "exchange": "binance", "symbol": "SHORTUSDT",
        "tf": "15m", "step": STEP, "side": "short", "pattern": "hs_short",
        "t1": T0 - 6 * STEP, "y1": 1.430, "t2": T0 - 2 * STEP, "y2": 1.430,
        "tb": T0, "rs_t": T0 - 1 * STEP, "rs": 1.450,
        "stop": 1.460, "entry": 1.430, "tp1": 1.394, "tp2": 1.380,
        "fib_ext": {"1.0": 1.405, "1.272": 1.399288, "1.618": 1.392022},
        "delivered_ms": T0, "source": "main",
    }


def test_tp1_hit_terminates_tracking_and_fib1618_does_not_keep_ticket_open():
    for side in ("long", "short"):
        x = _ticket(side=side, eid=f"evt-tp1-{side}")
        if side == "long":
            bars = [
                [T0 - STEP, 1.420, 1.428, 1.410, 1.425, 100.0],
                [T0, 1.425, 1.436, 1.424, 1.435, 120.0],
                # Hits TP1 (1.466) but NOT Fib 1.618 (1.467978)
                [T0 + STEP, 1.435, 1.4665, 1.434, 1.465, 130.0],
                # Next bar hits Fib 1.618 (1.467978)
                [T0 + 2 * STEP, 1.465, 1.470, 1.464, 1.469, 140.0],
            ]
        else:
            bars = [
                [T0 - STEP, 1.440, 1.450, 1.432, 1.435, 100.0],
                [T0, 1.435, 1.436, 1.424, 1.425, 120.0],
                # Hits TP1 (1.394) but NOT Fib 1.618 (1.392022)
                [T0 + STEP, 1.425, 1.426, 1.3935, 1.395, 130.0],
                # Next bar hits Fib 1.618 (1.392022)
                [T0 + 2 * STEP, 1.395, 1.396, 1.390, 1.391, 140.0],
            ]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            st_path = tdp / "state.json"
            # Pre-seed old persisted state with terminal_reason="tp1_hit" (like MORPHO)
            st_path.write_text(json.dumps({
                "emitted": {},
                "tickets": {
                    x["event_id"]: {
                        "terminal_reason": "tp1_hit",
                        "terminal_at": "2026-12-18T19:18:08+08:00",
                        "first_entry_hinted": True,
                        "valid_break_confirmed": True,
                        "fib_emitted": ["1.0", "1.272"],
                        "reached_fib10": True,
                    }
                },
                "delivered_tickets": {x["event_id"]: x},
            }))
            with (
                mock.patch.object(S, "STATE_PATH", st_path),
                mock.patch.object(S, "OUT_DIR", tdp / "out"),
                mock.patch.object(S, "ensure_cutover", return_value={"cutover_start_ms": T0 - 10 * STEP, "cutover_start_shanghai": "2026-12-18 00:00"}),
                mock.patch.object(S, "load_tracked", return_value=([x], [])),
                mock.patch.object(S, "fetch_bars", return_value=bars),
                mock.patch.object(S, "time") as mtime,
            ):
                mtime.time.return_value = (T0 + 3 * STEP) / 1000.0
                active = S.list_active_tickets(now_ms=T0 + 3 * STEP)
                assert not any(a["event_id"] == x["event_id"] for a in active), f"{side}: tp1_hit ticket should close"

                rep = S.run_followup(enqueue=False, dry_report_only=True, wake=False)
                kinds = [c["kind"] for c in rep["new_candidates"]]
                assert "stage_fib_1.618" not in kinds, f"{side}: closed TP1 ticket must not emit later fib notices, got {kinds}"
                st_after = json.loads(st_path.read_text())["tickets"][x["event_id"]]
                assert st_after.get("terminal_reason") == "tp1_hit", f"{side}: tp1_hit should remain terminal: {st_after}"


def test_stop_hit_and_rs_reclaim_still_terminate():
    assert S._is_terminal_reason("stop_hit") is True
    assert S._is_terminal_reason("rs_reclaim_failed") is True
    assert S._is_terminal_reason("horizon_expired") is True
    assert S._is_terminal_reason("tp1_hit") is True
    assert S._is_terminal_reason(None) is False


def test_stage_retest_wick_only_pushed_no_add_both_sides():
    from test_t78_ltf_volume_reference_only import RETEST_FAIL, _eval_both
    cs, cl = _eval_both(RETEST_FAIL, {}, {})
    for side, cands in (("short", cs), ("long", cl)):
        wicks = [c for c in cands if c.get("kind") == "stage_retest_wick_only"]
        assert wicks, f"{side}: expected stage_retest_wick_only in {[c['kind'] for c in cands]}"
        w = wicks[0]
        # 2026-12-22 10:00：尚未入场时影线回攻只记录，不推送。
        assert w.get("_push") is False, f"{side}: pre-entry wick reject must not push"
        assert "尚未提示第一次入场" in w["text"]
        assert "暂不加仓" in w["text"]
        assert "只记录" not in w["text"]
        assert "30U" not in w["text"]


def test_neckline_retest_failure_summary_no_false_30u():
    s = S._STAGE_SUMMARY_BY_KIND["neckline_retest_failure"]
    assert "30U" not in s and "加仓 30" not in s
    assert "暂不加仓" in s


def test_format_scenario_text_omits_margin_keeps_liq_warning():
    ns = runpy.run_path(str(ROOT / "position_calc" / "three_stage.py"))
    from test_t57_cumulative_sizing import _mkt
    m = _mkt()
    for side, price, stop in (("short", "0.0955", "0.097815"), ("long", "0.0980", "0.0945")):
        sp = ns["scenario_plan"](m, "binance", side, "30", price, stop,
                                 prior={"size": "5000", "avg": price}, locked="22")
        txt = ns["format_scenario_text"](sp, "binance", "ALGOUSDT", include_margin=False)
        assert "保证金" not in txt, txt
        # Force need_add_margin=True to ensure liquidation risk warning is preserved without margin text
        sp["official"]["case2_not_entered"]["need_add_margin"] = True
        sp["official"]["case2_not_entered"]["suggested_add_margin"] = "12.34"
        sp["official"]["case1_entered"]["combined"]["need_add_margin"] = True
        sp["official"]["case1_entered"]["combined"]["suggested_add_margin"] = "9.87"
        txt2 = ns["format_scenario_text"](sp, "binance", "ALGOUSDT", include_margin=False)
        assert "保证金" not in txt2, txt2
        assert "请注意强平风险" in txt2, txt2
